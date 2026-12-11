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

    async def test_cancel_committed_remote_move_preserves_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            nas, hub1, hub2 = VirtualNASMultiDriveTests._make_nas(self, Path(tmp))
            _create_complete_model(hub1, "org/model", payload=b"move-keep")

            result = await nas.copy_model_between_drives(
                "org/model", DEFAULT_DRIVE_ID, "nvme2",
                mode="move", transfer_id="tx-move-1",
            )
            self.assertTrue(result["ok"])
            self.assertFalse((hub1 / "models--org--model").exists())
            self.assertTrue((hub2 / "models--org--model").is_dir())

            # A racing cancellation after the move committed source cleanup
            # must preserve the verified target and report completed/committed.
            cancel_resp = await nas.cancel_local_transfer("tx-move-1")
            self.assertEqual(cancel_resp["status"], "completed")
            self.assertTrue(cancel_resp["committed"])
            self.assertFalse(cancel_resp["rollback_confirmed"])
            self.assertTrue((hub2 / "models--org--model").is_dir())

    async def test_move_rejects_model_in_use_by_active_deployment(self):
        with tempfile.TemporaryDirectory() as tmp:
            nas, hub1, hub2 = VirtualNASMultiDriveTests._make_nas(self, Path(tmp))
            _create_complete_model(hub1, "org/model", payload=b"in-use-weights")
            nas._model_in_use_checker = AsyncMock(return_value=True)

            with self.assertRaisesRegex(RuntimeError, "in use"):
                await nas.copy_model_between_drives(
                    "org/model", DEFAULT_DRIVE_ID, "nvme2", mode="move",
                )
            # Source remains intact and target was not created.
            self.assertTrue((hub1 / "models--org--model").is_dir())
            self.assertFalse((hub2 / "models--org--model").exists())
            # Copy mode is still permitted while a deployment uses the source.
            copy_result = await nas.copy_model_between_drives(
                "org/model", DEFAULT_DRIVE_ID, "nvme2", mode="copy",
            )
            self.assertTrue(copy_result["ok"])
            self.assertTrue((hub1 / "models--org--model").is_dir())
            self.assertTrue((hub2 / "models--org--model").is_dir())

    def test_resolve_hf_cache_requires_complete_gguf_shard_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            d1 = base / "primary"
            d2 = base / "nvme2"
            d1.mkdir()
            d2.mkdir()
            rev = "a" * 40
            # Primary drive has only shard 1 of 2; secondary has both shards.
            s1 = d1 / "hub" / "models--org--sharded" / "snapshots" / rev
            s1.mkdir(parents=True)
            (s1 / "model-Q4_K_M-00001-of-00002.gguf").write_bytes(b"s1-only")

            s2 = d2 / "hub" / "models--org--sharded" / "snapshots" / rev
            s2.mkdir(parents=True)
            (s2 / "model-Q4_K_M-00001-of-00002.gguf").write_bytes(b"s1")
            (s2 / "model-Q4_K_M-00002-of-00002.gguf").write_bytes(b"s2")

            mgr = manager_module.Manager.__new__(manager_module.Manager)
            mgr.settings = {
                "hf_cache": str(d1),
                "storage_drives": [{"id": "nvme2", "label": "NVMe 2", "path": str(d2)}],
            }
            artifact = f"models--org--sharded/snapshots/{rev}/model-Q4_K_M-00001-of-00002.gguf"
            resolved_cache = mgr._resolve_hf_cache_for_model("org/sharded", artifact=artifact)
            self.assertEqual(Path(resolved_cache).resolve(), d2.resolve())
            model_path, siblings = mgr._resolve_llama_artifact("org/sharded", artifact)
            self.assertEqual(len(siblings), 2)
            self.assertIn("00001-of-00002.gguf", model_path)

    async def test_preflight_scopes_active_preparation_to_target_drive(self):
        mgr = manager_module.Manager.__new__(manager_module.Manager)
        mgr.settings = {"virtual_nas_enabled": True}
        mgr.virtual_nas = AsyncMock()
        mgr.virtual_nas.resolve_download_revision = AsyncMock(return_value={
            "requested_revision": "main",
            "resolved_revision": RESOLVED_REV,
            "size_bytes": 1000,
        })
        mgr.virtual_nas_transfers = lambda: {
            "items": [{
                "id": "active-on-default",
                "kind": "download",
                "model_id": "org/model",
                "source_node_id": "huggingface",
                "target_node_id": "local",
                "target_drive_id": DEFAULT_DRIVE_ID,
                "revision": RESOLVED_REV,
                "requested_revision": "main",
                "status": "running",
            }],
        }
        mgr.model_cache_inventory = AsyncMock(return_value=[{
            "id": "local",
            "name": "Controller",
            "online": True,
            "virtual_nas_download_capable": True,
            "multi_drive_capable": True,
            "cache_free_size": 10**10,
            "free_size": 10**10,
            "total_size": 10**11,
            "models": [],
            "drives": [
                {
                    "id": DEFAULT_DRIVE_ID, "label": "Primary", "is_primary": True,
                    "free_size": 10**10, "total_size": 10**11, "models": [],
                },
                {
                    "id": "nvme2", "label": "NVMe 2", "is_primary": False,
                    "free_size": 10**10, "total_size": 10**11, "models": [],
                },
            ],
        }])

        preflight = await mgr.virtual_nas_transfer_preflight(
            "org/model", "main", target_drive_ids={"local": "nvme2"},
        )
        target = preflight["targets"][0]
        drives_by_id = {d["id"]: d for d in target["drives"]}
        self.assertFalse(drives_by_id[DEFAULT_DRIVE_ID]["download_eligible"])
        self.assertEqual(drives_by_id[DEFAULT_DRIVE_ID]["active_job_id"], "active-on-default")
        self.assertTrue(drives_by_id["nvme2"]["download_eligible"])
        self.assertIsNone(drives_by_id["nvme2"]["active_job_id"])
        self.assertTrue(target["download_eligible"])
        self.assertEqual(target["drive_id"], "nvme2")

    async def test_multi_node_gguf_preparation_threads_target_drive_ids(self):
        transport = httpx.ASGITransport(app=server.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            plan = {
                "eligible": True,
                "action": "download",
                "model_id": "org/gguf",
                "revision": "main",
                "resolved_revision": RESOLVED_REV,
                "download": {"size_bytes": 1000},
                "targets": [
                    {"node_id": "local", "drive_id": "nvme2"},
                    {"node_id": "worker-1", "drive_id": "data"},
                ],
            }
            captured_coros = []

            def fake_spawn(coro):
                captured_coros.append(coro)
                coro.close()

            dist_mock = AsyncMock(return_value={"status": "complete"})
            with (
                patch.object(server.manager, "virtual_nas_enabled", return_value=True),
                patch.object(
                    server.manager, "selected_cluster_nodes",
                    AsyncMock(return_value=[{"id": "local"}, {"id": "worker-1"}]),
                ),
                patch.object(
                    server.sparkdeck, "public_gguf_pull_files",
                    return_value=["model-Q4_K_M.gguf"],
                ),
                patch.object(
                    server.manager, "recipe_model_preparation_preflight",
                    AsyncMock(return_value=plan),
                ),
                patch.object(server.sparkdeck, "distribute_gguf_pull", dist_mock),
                patch.object(server, "_spawn_artifact_pull", side_effect=fake_spawn),
            ):
                resp = await client.post(
                    "/api/v1/storage/preparations",
                    json={
                        "model_id": "org/gguf",
                        "revision": "main",
                        "node_ids": ["local", "worker-1"],
                        "download_node_id": "local",
                        "artifact": "model-Q4_K_M.gguf",
                        "target_drive_ids": {"local": "nvme2", "worker-1": "data"},
                    },
                )
                self.assertEqual(resp.status_code, 202)
                dist_mock.assert_called_once_with(
                    "org/gguf", "model-Q4_K_M.gguf", "main",
                    ["local", "worker-1"], "local",
                    target_drive_ids={"local": "nvme2", "worker-1": "data"},
                )

    def test_scan_gguf_models_scans_secondary_drive_past_stale_primary_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            d1 = base / "primary"
            d2 = base / "nvme2"
            # Primary has a stale empty repo dir without snapshots.
            (d1 / "hub" / "models--org--demo-gguf").mkdir(parents=True)
            # Secondary has a usable GGUF snapshot.
            snap = d2 / "hub" / "models--org--demo-gguf" / "snapshots" / RESOLVED_REV
            snap.mkdir(parents=True)
            (snap / "demo-Q4_K_M.gguf").write_bytes(b"gguf-bytes")

            mgr = manager_module.Manager.__new__(manager_module.Manager)
            mgr.settings = {
                "hf_cache": str(d1),
                "storage_drives": [{"id": "nvme2", "label": "NVMe 2", "path": str(d2)}],
            }
            found = mgr._scan_gguf_models()
            self.assertEqual(len(found), 1)
            self.assertEqual(found[0]["id"], "org/demo-gguf")
            self.assertEqual(found[0]["variants"][0]["quant"], "Q4_K_M")

    def test_resolve_hf_cache_prefers_drive_holding_prepared_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            d1 = base / "primary"
            d2 = base / "nvme2"
            old_rev = "1" * 40
            new_rev = "2" * 40
            _create_complete_model(d1 / "hub", "org/model", revision=old_rev, payload=b"old")
            _create_complete_model(d2 / "hub", "org/model", revision=new_rev, payload=b"new")

            mgr = manager_module.Manager.__new__(manager_module.Manager)
            mgr.settings = {
                "hf_cache": str(d1),
                "storage_drives": [{"id": "nvme2", "label": "NVMe 2", "path": str(d2)}],
            }
            self.assertEqual(
                Path(mgr._resolve_hf_cache_for_model("org/model", revision=new_rev)).resolve(),
                d2.resolve(),
            )
            self.assertEqual(
                Path(mgr._resolve_hf_cache_for_model("org/model", revision=old_rev)).resolve(),
                d1.resolve(),
            )

    async def test_preflight_discovers_cached_source_on_secondary_drive_at_target_revision(self):
        old_rev = "1" * 40
        new_rev = "2" * 40
        mgr = manager_module.Manager.__new__(manager_module.Manager)
        mgr.settings = {"virtual_nas_enabled": True}
        mgr.virtual_nas = AsyncMock()
        mgr.virtual_nas.resolve_download_revision = AsyncMock(return_value={
            "requested_revision": new_rev,
            "resolved_revision": new_rev,
            "size_bytes": 2000,
        })
        mgr.virtual_nas_transfers = lambda: {"items": []}
        mgr.model_cache_inventory = AsyncMock(return_value=[
            {
                "id": "local",
                "name": "Controller",
                "online": True,
                "virtual_nas_download_capable": True,
                "multi_drive_capable": True,
                "cache_free_size": 10**10,
                "free_size": 10**10,
                "total_size": 10**11,
                # Aggregated models list reflects only primary drive's older rev.
                "models": [{
                    "model_id": "org/model", "drive_id": DEFAULT_DRIVE_ID,
                    "size_bytes": 1000, "partial": False,
                    "revisions": [old_rev], "revision_refs": {"main": old_rev},
                }],
                "drives": [
                    {
                        "id": DEFAULT_DRIVE_ID, "label": "Primary", "is_primary": True,
                        "free_size": 10**10, "total_size": 10**11,
                        "models": [{
                            "model_id": "org/model", "drive_id": DEFAULT_DRIVE_ID,
                            "size_bytes": 1000, "partial": False,
                            "revisions": [old_rev], "revision_refs": {"main": old_rev},
                        }],
                    },
                    {
                        "id": "nvme2", "label": "NVMe 2", "is_primary": False,
                        "free_size": 10**10, "total_size": 10**11,
                        "models": [{
                            "model_id": "org/model", "drive_id": "nvme2",
                            "size_bytes": 2000, "partial": False,
                            "revisions": [new_rev], "revision_refs": {"main": new_rev},
                        }],
                    },
                ],
            },
            {
                "id": "worker-1",
                "name": "Worker 1",
                "online": True,
                "virtual_nas_download_capable": True,
                "multi_drive_capable": True,
                "cache_free_size": 10**10,
                "free_size": 10**10,
                "total_size": 10**11,
                "models": [],
                "drives": [{
                    "id": DEFAULT_DRIVE_ID, "label": "Primary", "is_primary": True,
                    "free_size": 10**10, "total_size": 10**11, "models": [],
                }],
            },
        ])

        preflight = await mgr.virtual_nas_transfer_preflight("org/model", new_rev)
        self.assertIsNotNone(preflight["source"])
        self.assertEqual(preflight["source"]["node_id"], "local")
        self.assertEqual(preflight["source"]["drive_id"], "nvme2")
        local_target = next(t for t in preflight["targets"] if t["node_id"] == "local")
        worker_target = next(t for t in preflight["targets"] if t["node_id"] == "worker-1")
        self.assertTrue(local_target["has_required_weights"])
        self.assertEqual(local_target["drive_id"], "nvme2")
        self.assertTrue(worker_target["eligible"])

    async def test_unmounted_secondary_drive_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            d1 = base / "primary"
            d2 = base / "mnt_nvme2" / "hf-cache"
            (d1 / "hub").mkdir(parents=True)
            (d2 / "hub").mkdir(parents=True)
            drives = [
                StorageDriveConfig(id=DEFAULT_DRIVE_ID, label="Primary", path=d1, is_primary=True),
                StorageDriveConfig(id="nvme2", label="NVMe 2", path=d2, is_primary=False),
            ]
            nas = VirtualNAS(
                base / "data", lambda: d1 / "hub", FakeRegistry(), lambda: True,
                drives_provider=lambda: drives,
            )
            self.assertIsNotNone(nas.free_bytes("nvme2"))
            # Simulate drive unmount: the secondary cache path vanishes while
            # its parent mountpoint directory remains on the system disk.
            import shutil
            shutil.rmtree(d2)
            self.assertIsNone(nas.free_bytes("nvme2"))
            self.assertIsNone(nas.total_bytes("nvme2"))
            inv = {d["id"]: d for d in nas.drives_inventory()}
            self.assertFalse(inv["nvme2"]["available"])
            self.assertIsNone(inv["nvme2"]["free_size"])
            with self.assertRaisesRegex(RuntimeError, "unavailable or unmounted"):
                nas._hub("nvme2")
            # Missing directory must NOT have been recreated on the parent disk.
            self.assertFalse(d2.exists())

    async def test_remove_drive_rejected_while_active_deployment_mounts_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            d1 = base / "primary"
            d2 = base / "nvme2"
            (d1 / "hub").mkdir(parents=True)
            (d2 / "hub").mkdir(parents=True)
            mgr = manager_module.Manager.__new__(manager_module.Manager)
            mgr.lock = asyncio.Lock()
            mgr.settings = {
                "hf_cache": str(d1),
                "storage_drives": [{"id": "nvme2", "label": "NVMe 2", "path": str(d2)}],
            }
            mgr.virtual_nas = Mock()
            mgr.virtual_nas.list_transfers.return_value = {"items": []}
            mgr.virtual_nas.inventory.return_value = []
            mgr.list_containers = AsyncMock(return_value=[{
                "status": "running",
                "model": "org/model",
                "mounts": [{"Source": str(d2), "Destination": "/root/.cache/huggingface"}],
            }])
            with self.assertRaisesRegex(RuntimeError, "active deployment"):
                await mgr.remove_local_storage_drive("nvme2")

    async def test_cancel_peer_import_checks_target_drive_when_record_evicted(self):
        with tempfile.TemporaryDirectory() as tmp:
            nas, hub1, hub2 = VirtualNASMultiDriveTests._make_nas(self, Path(tmp))
            _create_complete_model(hub2, "org/model", payload=b"on-secondary")
            # Primary drive does NOT have org/model, secondary DOES.
            # Evicted record cancellation targeting nvme2 must fail closed.
            with self.assertRaisesRegex(RuntimeError, "rollback cannot be confirmed"):
                await nas.cancel_peer_import("org/model", "evicted-tx", drive_id="nvme2")
            # Primary check succeeds since primary has no copy.
            ok = await nas.cancel_peer_import("org/model", "evicted-tx", drive_id=DEFAULT_DRIVE_ID)
            self.assertTrue(ok["rollback_confirmed"])

    def test_public_settings_strips_secondary_drive_paths(self):
        mgr = manager_module.Manager.__new__(manager_module.Manager)
        mgr.settings = {
            "hf_token": "hf_secret",
            "hf_cache": "/home/user/.cache/huggingface",
            "storage_drives": [
                {"id": "nvme2", "label": "NVMe 2", "path": "/mnt/nvme2/hf-cache", "mountpoint": "/mnt/nvme2"},
            ],
        }
        mgr._resolved_hf_token = lambda: "hf_secret"
        public = mgr.public_settings()
        self.assertEqual(public["storage_drives"], [{"id": "nvme2", "label": "NVMe 2"}])
        self.assertNotIn("path", public["storage_drives"][0])
        self.assertNotIn("mountpoint", public["storage_drives"][0])

    async def test_local_copy_supports_external_comfyui_bundle(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            d1 = base / "drive1"
            d2 = base / "drive2"
            (d1 / "hub").mkdir(parents=True)
            (d2 / "hub").mkdir(parents=True)
            comfy_root = base / "comfyui-models"
            # Create a recognized ComfyUI bundle (Comfy-Org/MiniMax-Music-3).
            bundle_files = {
                "diffusion_models/minimax_music3_dit_fp16.safetensors": b"dit-weights",
                "text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors": b"encoder-weights",
                "vae/minimax_music3_dav.safetensors": b"vae-weights",
            }
            for relative, content in bundle_files.items():
                path = comfy_root.joinpath(*relative.split("/"))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)

            drives = [
                StorageDriveConfig(id=DEFAULT_DRIVE_ID, label="Primary", path=d1, is_primary=True),
                StorageDriveConfig(id="nvme2", label="NVMe 2", path=d2, is_primary=False),
            ]
            nas = VirtualNAS(
                base / "data", lambda: d1 / "hub", FakeRegistry(), lambda: True,
                external_model_roots_provider=lambda: [comfy_root],
                drives_provider=lambda: drives,
            )
            # Move is rejected for externally managed ComfyUI bundles.
            with self.assertRaisesRegex(RuntimeError, "only be copied"):
                await nas.copy_model_between_drives(
                    "Comfy-Org/MiniMax-Music-3", DEFAULT_DRIVE_ID, "nvme2", mode="move",
                )
            # Copy succeeds and places a managed copy on nvme2.
            res = await nas.copy_model_between_drives(
                "Comfy-Org/MiniMax-Music-3", DEFAULT_DRIVE_ID, "nvme2", mode="copy",
            )
            self.assertTrue(res["ok"])
            nvme2_models = [m["model_id"] for m in nas.inventory("nvme2")]
            self.assertIn("Comfy-Org/MiniMax-Music-3", nvme2_models)

    async def test_selective_resume_uses_target_drive_when_primary_has_older_complete(self):
        old_rev = "1" * 40
        new_rev = "2" * 40
        mgr = manager_module.Manager.__new__(manager_module.Manager)
        mgr.settings = {"virtual_nas_enabled": True}
        mgr.node_supports_selective_downloads = AsyncMock(return_value=True)
        mgr.virtual_nas = Mock()
        mgr.virtual_nas.list_transfers.return_value = {"items": []}
        mgr.virtual_nas.estimate_download_size = AsyncMock(return_value=10_000)
        mgr.virtual_nas.estimate_selected_files_size = AsyncMock(return_value=1_000)
        mgr.virtual_nas.queue_download_and_transfer = AsyncMock(return_value={
            "job_ids": ["job-sel-nvme2"],
            "jobs": [{
                "id": "job-sel-nvme2", "kind": "download", "model_id": "org/gguf",
                "source_node_id": "huggingface", "target_node_id": "local",
                "target_drive_id": "nvme2", "revision": new_rev,
                "requested_revision": "main",
                "selected_files": ["Q4/model.gguf"],
                "status": "queued", "bytes_total": 1_000, "bytes_transferred": 200,
                "created_at": 1.0,
            }],
        })
        mgr.model_cache_inventory = AsyncMock(return_value=[{
            "id": "local", "name": "Controller", "online": True,
            "cache_free_size": 10**10, "free_size": 10**10, "total_size": 10**11,
            "virtual_nas_download_capable": True, "multi_drive_capable": True,
            # Node-level aggregated models prefers the older complete primary copy.
            "models": [{
                "model_id": "org/gguf", "drive_id": DEFAULT_DRIVE_ID,
                "size_bytes": 5_000, "partial": False,
                "revisions": [old_rev], "revision_refs": {"main": old_rev},
            }],
            "drives": [
                {
                    "id": DEFAULT_DRIVE_ID, "label": "Primary", "is_primary": True,
                    "free_size": 10**10, "total_size": 10**11,
                    "models": [{
                        "model_id": "org/gguf", "drive_id": DEFAULT_DRIVE_ID,
                        "size_bytes": 5_000, "partial": False,
                        "revisions": [old_rev], "revision_refs": {"main": old_rev},
                    }],
                },
                {
                    "id": "nvme2", "label": "NVMe 2", "is_primary": False,
                    "free_size": 10**10, "total_size": 10**11,
                    "models": [{
                        "model_id": "org/gguf", "drive_id": "nvme2",
                        "size_bytes": 200, "partial": True, "has_partial_download": True,
                        "revision": "main",
                        "partial_revision_refs": {"main": new_rev},
                        "partial_revisions": [new_rev],
                        "partial_revision_size_bytes": {new_rev: 200},
                        "selective_files_by_revision": {new_rev: ["Q4/model.gguf"]},
                    }],
                },
            ],
        }])

        result = await mgr.queue_virtual_nas_download(
            "org/gguf", "local", drive_id="nvme2",
        )
        self.assertEqual(result["resumed_files"], ["Q4/model.gguf"])
        mgr.virtual_nas.queue_download_and_transfer.assert_awaited_once_with(
            "org/gguf", new_rev, "local", [], 1_000,
            requested_revision="main",
            require_partial_cache=True,
            download_cache_baseline_bytes=None,
            files=["Q4/model.gguf"],
            target_drive_ids={"local": "nvme2"},
        )

    def test_same_filesystem_drives_share_scheduling_endpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            nas, _hub1, _hub2 = VirtualNASMultiDriveTests._make_nas(self, Path(tmp))
            # Both local drives live in the same TemporaryDirectory filesystem,
            # so their resolved scheduling endpoints collapse to serialize work.
            job_a = {
                "kind": "download", "target_node_id": LOCAL_NODE_ID,
                "target_drive_id": DEFAULT_DRIVE_ID,
            }
            job_b = {
                "kind": "download", "target_node_id": LOCAL_NODE_ID,
                "target_drive_id": "nvme2",
            }
            self.assertEqual(
                nas._resolved_job_endpoints(job_a),
                nas._resolved_job_endpoints(job_b),
            )
            # Remote drives on distinct filesystems (fs_group 0 vs 1) get
            # distinct scheduling endpoints and can run concurrently.
            nas._record_node_fs_groups("worker-1", [
                {"id": DEFAULT_DRIVE_ID, "fs_group": 0},
                {"id": "nvme2", "fs_group": 1},
                {"id": "alias-on-primary", "fs_group": 0},
            ])
            ep_default = nas._resolve_endpoint_key("worker-1", DEFAULT_DRIVE_ID)
            ep_nvme2 = nas._resolve_endpoint_key("worker-1", "nvme2")
            ep_alias = nas._resolve_endpoint_key("worker-1", "alias-on-primary")
            self.assertNotEqual(ep_default, ep_nvme2)
            self.assertEqual(ep_default, ep_alias)

    async def test_gguf_deployment_preparation_plans_and_distributes_to_secondary_drive(self):
        from sparkdeck.service import SparkDeckService

        svc = SparkDeckService.__new__(SparkDeckService)
        svc.manager = Mock()
        svc.manager.model_cache_inventory = AsyncMock(return_value=[{
            "id": "local",
            "name": "Controller",
            "online": True,
            "virtual_nas_download_capable": True,
            "multi_drive_capable": True,
            # Primary is full; secondary has plenty of room.
            "cache_free_size": 100,
            "free_size": 100,
            "total_size": 10**11,
            "models": [],
            "drives": [
                {
                    "id": DEFAULT_DRIVE_ID, "label": "Primary", "is_primary": True,
                    "free_size": 100, "total_size": 10**11, "models": [],
                },
                {
                    "id": "nvme2", "label": "NVMe 2", "is_primary": False,
                    "free_size": 50 * 1024**3, "total_size": 100 * 1024**3, "models": [],
                },
            ],
        }])
        svc.manager.cluster_nodes = AsyncMock(return_value=[{
            "id": "local", "name": "Controller", "online": True,
        }])
        svc.manager.node_has_model_files = AsyncMock(return_value=False)
        svc._resolved_model_revision = AsyncMock(return_value=RESOLVED_REV)
        svc._selected_files_size = AsyncMock(return_value=10 * 1024**3)
        svc._distribute_gguf_artifact = AsyncMock()

        # Without explicit target_drive_ids, preflight auto-recommends nvme2.
        plan = await svc._llama_preparation_plan(
            "org/gguf", "main", ["model-Q4_K_M.gguf"], ["local"],
        )
        self.assertTrue(plan["eligible"])
        self.assertEqual(plan["targets"][0]["drive_id"], "nvme2")
        self.assertEqual(len(plan["targets"][0]["drives"]), 2)
        self.assertFalse(plan["targets"][0]["drives"][0]["download_eligible"])
        self.assertTrue(plan["targets"][0]["drives"][1]["download_eligible"])

        # Prepare threads target_drive_ids through _distribute_gguf_artifact.
        await svc._prepare_llama_files(
            {"settings": {}}, "org/gguf", "main", ["model-Q4_K_M.gguf"], ["local"],
            target_drive_ids={"local": "nvme2"},
        )
        svc._distribute_gguf_artifact.assert_awaited_once_with(
            "org/gguf", RESOLVED_REV, ["model-Q4_K_M.gguf"], ["local"], None, "main",
            target_drive_ids={"local": "nvme2"},
        )

        # An unmounted/unavailable secondary drive must be rejected as ineligible.
        svc.manager.model_cache_inventory = AsyncMock(return_value=[{
            "id": "local", "name": "Controller", "online": True,
            "virtual_nas_download_capable": True, "multi_drive_capable": True,
            "cache_free_size": 100, "free_size": 100, "total_size": 10**11,
            "models": [],
            "drives": [
                {
                    "id": DEFAULT_DRIVE_ID, "label": "Primary", "is_primary": True,
                    "available": True, "free_size": 100, "total_size": 10**11, "models": [],
                },
                {
                    "id": "nvme2", "label": "NVMe 2", "is_primary": False,
                    "available": False, "free_size": None, "total_size": None, "models": [],
                },
            ],
        }])
        unmounted_plan = await svc._llama_preparation_plan(
            "org/gguf", "main", ["model-Q4_K_M.gguf"], ["local"],
        )
        self.assertFalse(unmounted_plan["eligible"])
        self.assertFalse(unmounted_plan["targets"][0]["drives"][1]["download_eligible"])
        self.assertIn("unavailable", unmounted_plan["targets"][0]["drives"][1]["download_reason"])


if __name__ == "__main__":
    unittest.main()
