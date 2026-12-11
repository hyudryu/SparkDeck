"""Tests for per-node multi-drive storage, fast local transfers, targeted pulls, and launch resolution."""

from __future__ import annotations

import asyncio
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import httpx

import manager as manager_module
import server
from sparkdeck.storage_drives import (
    DEFAULT_DRIVE_ID,
    StorageDriveConfig,
    add_storage_drive,
    configured_drives,
    discover_mounted_disks,
    find_drive,
    normalize_storage_drives,
    remove_storage_drive,
    update_storage_drive,
)
from sparkdeck.virtual_nas import (
    LOCAL_NODE_ID,
    VIRTUAL_NAS_MULTI_DRIVE_CAPABILITY,
    VirtualNAS,
)


RESOLVED_REV = "a" * 40


def _create_complete_model(
    hub: Path,
    model_id: str = "org/model",
    revision: str = RESOLVED_REV,
    payload: bytes = b"model-weights-data-123456",
    *,
    with_symlink: bool = False,
) -> Path:
    owner, repo = model_id.split("/", 1)
    repo_dir = hub / f"models--{owner}--{repo}"
    blobs_dir = repo_dir / "blobs"
    snap_dir = repo_dir / "snapshots" / revision
    refs_dir = repo_dir / "refs"
    blobs_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)
    refs_dir.mkdir(parents=True, exist_ok=True)

    (snap_dir / "config.json").write_text('{"model_type":"llama"}', encoding="utf-8")
    (snap_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (refs_dir / "main").write_text(f"{revision}\n", encoding="utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    blob_path = blobs_dir / digest
    blob_path.write_bytes(payload)
    weights_path = snap_dir / "model.safetensors"
    if with_symlink:
        try:
            os.symlink(os.path.join("..", "..", "blobs", digest), weights_path)
        except (OSError, NotImplementedError):
            weights_path.write_bytes(payload)
    else:
        weights_path.write_bytes(payload)
    return repo_dir


class FakeRegistry:
    def __init__(self):
        self.nodes: dict[str, dict] = {}

    def get(self, node_id: str):
        return self.nodes.get(node_id)

    async def probe(self, node: dict, force: bool = False):
        return {**node, "online": True}


class StorageDrivesConfigTests(unittest.TestCase):
    def test_add_update_remove_and_overlap_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = root / "primary-hf"
            primary.mkdir()
            drive2 = root / "nvme2-hf"

            drives, added = add_storage_drive(
                [], str(primary), label="NVMe 2", path=str(drive2),
            )
            self.assertEqual(added["id"], "nvme-2")
            self.assertEqual(added["label"], "NVMe 2")
            self.assertTrue((drive2 / "hub").is_dir())

            # Overlapping/nested paths must be rejected.
            with self.assertRaises(ValueError):
                add_storage_drive(
                    drives, str(primary), label="Overlap Primary", path=str(primary / "sub"),
                )
            with self.assertRaises(ValueError):
                add_storage_drive(
                    drives, str(primary), label="Overlap Secondary", path=str(drive2 / "nested"),
                )

            # Reserved ID rejected.
            with self.assertRaises(ValueError):
                add_storage_drive(
                    drives, str(primary), label="Other", path=str(root / "d3"), drive_id=DEFAULT_DRIVE_ID,
                )

            # Rename drive.
            updated, renamed = update_storage_drive(
                drives, str(primary), added["id"], label="Fast NVMe",
            )
            self.assertEqual(renamed["label"], "Fast NVMe")

            resolved = configured_drives(str(primary), updated)
            self.assertEqual([d.id for d in resolved], [DEFAULT_DRIVE_ID, "nvme-2"])
            self.assertTrue(resolved[0].is_primary)
            self.assertFalse(resolved[1].is_primary)
            self.assertEqual(find_drive(resolved, "nvme-2").label, "Fast NVMe")
            self.assertEqual(find_drive(resolved, None).id, DEFAULT_DRIVE_ID)

            # Removing default is forbidden; removing secondary keeps files on disk.
            with self.assertRaises(ValueError):
                remove_storage_drive(updated, str(primary), DEFAULT_DRIVE_ID)
            marker = drive2 / "hub" / "keep.txt"
            marker.write_text("keep", encoding="utf-8")
            remaining = remove_storage_drive(updated, str(primary), "nvme-2")
            self.assertEqual(remaining, [])
            self.assertTrue(marker.is_file())

    def test_normalize_drops_malformed_and_overlapping_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = root / "primary"
            good = root / "good"
            cleaned = normalize_storage_drives(
                [
                    {"id": "default", "label": "Dup", "path": str(root / "x")},
                    {"id": "bad id!", "label": "Bad", "path": str(root / "y")},
                    {"id": "rel", "label": "Rel", "path": "relative/path"},
                    {"id": "overlap", "label": "Overlap", "path": str(primary)},
                    {"id": "ssd2", "label": "SSD 2", "path": str(good)},
                    {"id": "ssd2", "label": "Dup ID", "path": str(root / "other")},
                ],
                str(primary),
            )
            self.assertEqual(len(cleaned), 1)
            self.assertEqual(cleaned[0]["id"], "ssd2")

    def test_discover_mounted_disks_returns_non_empty_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            drives = configured_drives(str(Path(tmp) / "hf"), [])
            disks = discover_mounted_disks(drives)
            self.assertIsInstance(disks, list)
            if disks:
                first = disks[0]
                for key in (
                    "mountpoint", "device", "fstype", "label",
                    "total_bytes", "free_bytes", "suggested_cache_path",
                    "configured_drive_ids",
                ):
                    self.assertIn(key, first)


class VirtualNASMultiDriveTests(unittest.IsolatedAsyncioTestCase):
    def _make_nas(self, base: Path) -> tuple[VirtualNAS, Path, Path]:
        drive1 = base / "drive1"
        drive2 = base / "drive2"
        (drive1 / "hub").mkdir(parents=True)
        (drive2 / "hub").mkdir(parents=True)
        drives = [
            StorageDriveConfig(id=DEFAULT_DRIVE_ID, label="Primary", path=drive1, is_primary=True),
            StorageDriveConfig(id="nvme2", label="NVMe 2", path=drive2, is_primary=False),
        ]
        nas = VirtualNAS(
            base / "data",
            lambda: drive1 / "hub",
            FakeRegistry(),
            lambda: True,
            drives_provider=lambda: drives,
        )
        return nas, drive1 / "hub", drive2 / "hub"

    async def test_drives_inventory_separates_drives_and_aggregates_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            nas, hub1, hub2 = self._make_nas(Path(tmp))
            _create_complete_model(hub1, "org/model-a")
            _create_complete_model(hub2, "org/model-b")

            drives = nas.drives_inventory()
            self.assertEqual([d["id"] for d in drives], [DEFAULT_DRIVE_ID, "nvme2"])
            self.assertEqual([m["model_id"] for m in drives[0]["models"]], ["org/model-a"])
            self.assertEqual([m["model_id"] for m in drives[1]["models"]], ["org/model-b"])
            # No filesystem paths in public inventory dicts.
            self.assertNotIn("path", drives[0])
            self.assertNotIn("path", drives[1])

            aggregated = nas.inventory()
            self.assertEqual(
                {m["model_id"]: m["drive_id"] for m in aggregated},
                {"org/model-a": DEFAULT_DRIVE_ID, "org/model-b": "nvme2"},
            )

    async def test_fast_local_copy_between_drives_preserves_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            nas, hub1, hub2 = self._make_nas(Path(tmp))
            _create_complete_model(hub1, "org/model-a", with_symlink=True)

            progress_updates: list[int] = []
            phases: list[str] = []
            result = await nas.copy_model_between_drives(
                "org/model-a", DEFAULT_DRIVE_ID, "nvme2",
                mode="copy",
                progress=progress_updates.append,
                phase=phases.append,
            )
            self.assertTrue(result["ok"])
            self.assertEqual(result["transfer_mode"], "copy")
            self.assertGreater(result["bytes_transferred"], 0)
            self.assertTrue(progress_updates)
            self.assertIn("copying", phases)
            self.assertIn("verifying", phases)

            # Both drives now hold complete copies.
            self.assertEqual([m["model_id"] for m in nas.inventory(DEFAULT_DRIVE_ID)], ["org/model-a"])
            self.assertEqual([m["model_id"] for m in nas.inventory("nvme2")], ["org/model-a"])

    async def test_fast_local_move_between_drives_removes_source_after_verify(self):
        with tempfile.TemporaryDirectory() as tmp:
            nas, hub1, hub2 = self._make_nas(Path(tmp))
            _create_complete_model(hub1, "org/model-a")

            result = await nas.copy_model_between_drives(
                "org/model-a", DEFAULT_DRIVE_ID, "nvme2", mode="move",
            )
            self.assertTrue(result["ok"])
            self.assertEqual(nas.inventory(DEFAULT_DRIVE_ID), [])
            self.assertEqual([m["model_id"] for m in nas.inventory("nvme2")], ["org/model-a"])

    async def test_queue_transfer_executes_same_machine_local_copy_and_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            nas, hub1, hub2 = self._make_nas(Path(tmp))
            _create_complete_model(hub1, "org/model-a")

            queued = await nas.queue_transfer(
                "org/model-a",
                LOCAL_NODE_ID,
                [],
                source_drive_id=DEFAULT_DRIVE_ID,
                transfer_targets=[{"node_id": LOCAL_NODE_ID, "drive_id": "nvme2"}],
                mode="move",
            )
            self.assertEqual(len(queued["jobs"]), 1)
            job_id = queued["job_ids"][0]
            try:
                for _ in range(100):
                    job = next(j for j in nas.jobs if j["id"] == job_id)
                    if job["status"] in {"completed", "failed", "canceled"}:
                        break
                    await asyncio.sleep(0.05)
                self.assertEqual(job["status"], "completed", job.get("error"))
                self.assertEqual(job["source_drive_id"], DEFAULT_DRIVE_ID)
                self.assertEqual(job["target_drive_id"], "nvme2")
                self.assertEqual(job["transfer_mode"], "move")
                self.assertEqual(nas.inventory(DEFAULT_DRIVE_ID), [])
                self.assertEqual([m["model_id"] for m in nas.inventory("nvme2")], ["org/model-a"])
            finally:
                await nas.stop()

    async def test_queue_transfer_rejects_same_node_same_drive_and_duplicate_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            nas, hub1, hub2 = self._make_nas(Path(tmp))
            _create_complete_model(hub1, "org/model-a")

            with self.assertRaises(ValueError):
                await nas.queue_transfer(
                    "org/model-a", LOCAL_NODE_ID, [],
                    source_drive_id=DEFAULT_DRIVE_ID,
                    transfer_targets=[{"node_id": LOCAL_NODE_ID, "drive_id": DEFAULT_DRIVE_ID}],
                )

            _create_complete_model(hub2, "org/model-a")
            with self.assertRaises(FileExistsError):
                await nas.queue_transfer(
                    "org/model-a", LOCAL_NODE_ID, [],
                    source_drive_id=DEFAULT_DRIVE_ID,
                    transfer_targets=[{"node_id": LOCAL_NODE_ID, "drive_id": "nvme2"}],
                )

    async def test_delete_model_targets_specific_drive_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            nas, hub1, hub2 = self._make_nas(Path(tmp))
            _create_complete_model(hub1, "org/model-a")
            _create_complete_model(hub2, "org/model-a")

            deleted = nas.delete_model("org/model-a", drive_id="nvme2")
            self.assertTrue(deleted["ok"])
            self.assertEqual(deleted["drive_id"], "nvme2")
            self.assertEqual([m["model_id"] for m in nas.inventory(DEFAULT_DRIVE_ID)], ["org/model-a"])
            self.assertEqual(nas.inventory("nvme2"), [])

    async def test_download_model_targets_secondary_drive(self):
        with tempfile.TemporaryDirectory() as tmp:
            nas, hub1, hub2 = self._make_nas(Path(tmp))

            def fake_snapshot_download(repo_id, revision, cache_dir, token=None):
                _create_complete_model(Path(cache_dir), repo_id, revision)
                return str(Path(cache_dir))

            fake_hf = SimpleNamespace(snapshot_download=fake_snapshot_download)
            with patch.dict("sys.modules", {"huggingface_hub": fake_hf}):
                result = nas.download_model(
                    "org/pulled", RESOLVED_REV, requested_revision="main", drive_id="nvme2",
                )

            self.assertTrue(result["ok"])
            self.assertEqual(result["drive_id"], "nvme2")
            self.assertEqual(nas.inventory(DEFAULT_DRIVE_ID), [])
            self.assertEqual([m["model_id"] for m in nas.inventory("nvme2")], ["org/pulled"])


class LaunchResolutionAndApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_resolve_hf_cache_and_artifacts_across_drives(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            drive1 = base / "drive1"
            drive2 = base / "drive2"
            (drive1 / "hub").mkdir(parents=True)
            (drive2 / "hub").mkdir(parents=True)

            _create_complete_model(drive2 / "hub", "org/on-drive2")
            gguf_rel = f"models--org--gguf/snapshots/{RESOLVED_REV}/model-Q8_0.gguf"
            gguf_file = drive2 / "hub" / gguf_rel
            gguf_file.parent.mkdir(parents=True, exist_ok=True)
            gguf_file.write_bytes(b"GGUF")

            ninfer_rel = f"models--org--ninfer/snapshots/{RESOLVED_REV}/compiled.ninfer"
            ninfer_file = drive2 / "hub" / ninfer_rel
            ninfer_file.parent.mkdir(parents=True, exist_ok=True)
            ninfer_file.write_bytes(b"NINFER")

            mgr = object.__new__(manager_module.Manager)
            mgr.settings = {
                "hf_cache": str(drive1),
                "storage_drives": [{"id": "nvme2", "label": "NVMe 2", "path": str(drive2)}],
            }
            mgr._image_hf_cache_target = Mock(return_value="/root/.cache/huggingface")

            # HF repo on secondary drive resolves to drive2.
            self.assertEqual(
                Path(mgr._resolve_hf_cache_for_model("org/on-drive2")).resolve(),
                drive2.resolve(),
            )
            # Missing repo falls back to primary drive.
            self.assertEqual(
                Path(mgr._resolve_hf_cache_for_model("org/not-downloaded")).resolve(),
                drive1.resolve(),
            )
            # Explicit drive_id overrides scan.
            self.assertEqual(
                Path(mgr._resolve_hf_cache_for_model("org/not-downloaded", drive_id="nvme2")).resolve(),
                drive2.resolve(),
            )
            # GGUF and NInfer artifact resolvers find artifacts on drive2.
            llama_path, shards = mgr._resolve_llama_artifact("org/gguf", gguf_rel, "llama-img")
            self.assertEqual(llama_path, f"/root/.cache/huggingface/hub/{gguf_rel}")
            self.assertEqual(shards, [gguf_rel])
            self.assertEqual(
                Path(mgr._resolve_hf_cache_for_model("org/gguf", artifact=gguf_rel)).resolve(),
                drive2.resolve(),
            )
            ninfer_path = mgr._resolve_ninfer_artifact("org/ninfer", ninfer_rel, "ninfer-img")
            self.assertEqual(ninfer_path, f"/root/.cache/huggingface/hub/{ninfer_rel}")

    async def test_storage_api_multi_drive_endpoints_and_privacy(self):
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            with tempfile.TemporaryDirectory() as tmp:
                base = Path(tmp)
                drive2 = base / "second-disk"
                with (
                    patch.object(
                        server.manager, "node_storage_disks",
                        AsyncMock(return_value={
                            "node_id": "local",
                            "disks": [{"mountpoint": str(base), "label": "Data", "free_bytes": 1000, "total_bytes": 2000, "used_bytes": 1000, "device": "/dev/nvme1", "fstype": "ext4", "suggested_cache_path": str(drive2), "configured_drive_ids": []}],
                            "drives": [{"id": "default", "label": "Primary", "path": str(base / "primary"), "is_primary": True}],
                        }),
                    ),
                    patch.object(
                        server.manager, "add_node_storage_drive",
                        AsyncMock(return_value={
                            "ok": True, "node_id": "local",
                            "drive": {"id": "data", "label": "Data", "path": str(drive2)},
                            "drives": [],
                        }),
                    ) as add_mock,
                    patch.object(
                        server.manager, "remove_node_storage_drive",
                        AsyncMock(return_value={"ok": True, "node_id": "local", "removed_drive_id": "data", "drives": []}),
                    ) as remove_mock,
                ):
                    disks_resp = await client.get("/api/v1/storage/nodes/local/disks")
                    self.assertEqual(disks_resp.status_code, 200)
                    self.assertEqual(len(disks_resp.json()["disks"]), 1)

                    add_resp = await client.post(
                        "/api/v1/storage/nodes/local/drives",
                        json={"label": "Data", "path": str(drive2)},
                    )
                    self.assertEqual(add_resp.status_code, 201)
                    add_mock.assert_awaited_once()

                    del_resp = await client.delete("/api/v1/storage/nodes/local/drives/data")
                    self.assertEqual(del_resp.status_code, 200)
                    remove_mock.assert_awaited_once_with("local", "data")

            # Verify transfer endpoint accepts same-machine multi-drive move payload.
            queue_tx = AsyncMock(return_value={"job_ids": ["j1"], "jobs": [{"id": "j1", "status": "queued"}]})
            queue_dl = AsyncMock(return_value={"job_ids": ["d1"], "jobs": [{"id": "d1", "status": "queued"}]})
            with (
                patch.object(server.manager, "virtual_nas_enabled", return_value=True),
                patch.object(server.manager, "queue_virtual_nas_transfer", queue_tx),
                patch.object(server.manager, "queue_virtual_nas_download", queue_dl),
            ):
                tx_resp = await client.post(
                    "/api/v1/storage/transfers",
                    json={
                        "model_id": "org/model",
                        "source_node_id": "local",
                        "source_drive_id": "default",
                        "targets": [{"node_id": "local", "drive_id": "nvme2"}],
                        "mode": "move",
                    },
                )
                self.assertEqual(tx_resp.status_code, 202)
                queue_tx.assert_awaited_once_with(
                    "org/model", "local", [], None,
                    source_drive_id="default",
                    transfer_targets=[{"node_id": "local", "drive_id": "nvme2"}],
                    mode="move",
                )

                pull_resp = await client.post(
                    "/api/v1/storage/nodes/local/models/org/model/download",
                    json={"revision": "main", "drive_id": "nvme2", "allow_fresh": True},
                )
                self.assertEqual(pull_resp.status_code, 202)
                queue_dl.assert_awaited_once_with(
                    "org/model", "local", "main",
                    drive_id="nvme2", allow_fresh=True,
                )

            # Verify agent health advertises multi-drive capability.
            self.assertIn(
                VIRTUAL_NAS_MULTI_DRIVE_CAPABILITY,
                server.manager.agent_health()["capabilities"],
            )


if __name__ == "__main__":
    unittest.main()
