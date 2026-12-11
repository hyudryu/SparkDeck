"""Secure, durable model-cache transfers between SparkDeck nodes.

The transfer queue copies between independent node pairs at the same time. A
queued job waits while any node it names as its source or destination is
already occupied by a running job, so one node's disk and link carry a single
copy at a time.
"""

from __future__ import annotations

import asyncio
import hashlib
import httpx
import json
import os
import posixpath
import queue
import re
import shutil
import secrets
import stat
import struct
import subprocess
import sys
import signal
import tempfile
import threading
import time
import uuid
import weakref
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path, PurePosixPath
from typing import Any, AsyncIterator, Awaitable, Callable
from urllib.parse import quote, urlencode

from .catalog import quantization_from_text
from .download_throttle import (
    acquire_dispatch_slot,
    bandwidth_bytes_per_second,
    capped_transfer_timeout_seconds,
    dispatch_slot_held,
    parse_bandwidth_mbps,
)
from .embeddings import CachedEmbedding, embedding_descriptor
from .storage_drives import (
    DEFAULT_DRIVE_ID,
    DEFAULT_DRIVE_LABEL,
    StorageDriveConfig,
    drive_fs_group_map,
    drive_usage,
    find_drive,
    is_drive_available,
    validate_drive_id,
)


LOCAL_NODE_ID = "local"
_MODEL_PART = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_COMMIT_SHA = re.compile(r"^[0-9a-fA-F]{40}$")
_HUB_BLOB_KEY = re.compile(r"^(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})$")
_SHARED_BLOB_NORMALIZATION_LOCK = threading.Lock()
VIRTUAL_NAS_DOWNLOAD_CAPABILITY = "virtual-nas-download-v1"
VIRTUAL_NAS_DOWNLOAD_CANCEL_CAPABILITY = "virtual-nas-download-cancel-v1"
VIRTUAL_NAS_DOWNLOAD_BASELINE_CAPABILITY = "virtual-nas-download-baseline-v1"
VIRTUAL_NAS_FILES_DOWNLOAD_CAPABILITY = "virtual-nas-files-download-v1"
# The download endpoint accepts ``max_download_bandwidth_mbps``. Agents
# without it reject unknown download request fields, so the controller may
# only send the field when the probed agent health advertises this capability.
VIRTUAL_NAS_DOWNLOAD_BANDWIDTH_CAPABILITY = "virtual-nas-download-bandwidth-v1"
VIRTUAL_NAS_DIRECT_TRANSFER_CAPABILITY = "virtual-nas-direct-file-transfer-v2"
VIRTUAL_NAS_MULTI_DRIVE_CAPABILITY = "virtual-nas-multi-drive-v1"
_VALID_TRANSFER_MODES = frozenset({"copy", "move"})
FILE_STREAM_CHUNK_BYTES = 4 * 1024 * 1024
FILE_STREAM_CONTENT_TYPE = "application/vnd.sparkdeck.file-stream"
_FILE_STREAM_MAGIC = b"SPARKDECK-FILE-STREAM/1\n"
_FILE_STREAM_HEADER_MAX_BYTES = 1024 * 1024
_FILE_STREAM_METADATA_MAX_BYTES = 32 * 1024 * 1024
_FILE_STREAM_PAYLOAD_OVERHEAD_BYTES = 1024 * 1024
_ACTIVE_TRANSFER_STATES = {"queued", "running"}
_FINAL_TRANSFER_STATES = {"completed", "failed", "canceled"}
_PEER_IMPORT_TERMINAL_RETENTION_SECONDS = 60.0
_WEIGHT_SHARD = re.compile(
    r"^(?P<prefix>.+)-(?P<part>\d{5})-of-(?P<total>\d{5})"
    r"(?P<suffix>\.(?:safetensors|bin|gguf))$",
    re.IGNORECASE,
)
_TOKENIZER_FILES = {
    "tokenizer.json", "tokenizer.model", "spiece.model",
    "sentencepiece.bpe.model", "tekken.json", "vocab.txt",
}
# Transfers write each source file directly into a staging repository, then
# atomically rename that repository into place. The bounded additive reserve
# covers ordinary staging metadata plus one conservative 64 KiB allocation
# allowance for every permitted path; it never adds a second model copy.
_FILE_STREAM_BASE_RESERVE_BYTES = 64 * 1024 * 1024
_FILE_STREAM_ENTRY_ALLOCATION_BYTES = 64 * 1024
_FILE_STREAM_MAX_ENTRIES = 4_096
TRANSFER_STAGING_RESERVE_BYTES = (
    _FILE_STREAM_BASE_RESERVE_BYTES
    + _FILE_STREAM_ENTRY_ALLOCATION_BYTES * _FILE_STREAM_MAX_ENTRIES
)
DOWNLOAD_STAGING_RESERVE_BYTES = 64 * 1024 * 1024
_SELECTIVE_SNAPSHOT_MARKER = ".sparkdeck-selective.incomplete"
_SELECTIVE_MARKER_CONTENT = b"selective\n"
# Marks a snapshot exported from an externally managed ComfyUI install: bare
# weight files under a synthetic pseudo-revision with no Hugging Face
# metadata, so completeness is judged by the weight checks alone.
_EXTERNAL_SNAPSHOT_MARKER = ".sparkdeck-external"
_EXTERNAL_MARKER_CONTENT = b"comfyui\n"
_EXTERNAL_PSEUDO_REVISION = "comfyui"
_HF_XET_HIGH_PERFORMANCE = "HF_XET_HIGH_PERFORMANCE"
# Dead CDN sockets leave the Hub writer blocked forever without ever raising,
# so a writer whose cache bytes do not advance within this window is killed
# and relaunched; the replacement resumes from the retained partials.
_DOWNLOAD_STALL_TIMEOUT_SECONDS = 900.0
_DOWNLOAD_STALL_POLL_SECONDS = 15.0
_DOWNLOAD_STALL_RETRIES = 3
_DOWNLOAD_STALL_BACKOFF_SECONDS = (15.0, 30.0, 60.0)
# A healthy writer capped at N bytes/s may take chunk_size/N seconds to
# persist anything visible, so the stall window must not be shorter than
# that accumulation time (with slack) at the effective cap.
_DOWNLOAD_STALL_MIN_PROGRESS_BYTES = 64 * 1024 * 1024
_DOWNLOAD_STALL_WINDOW_FACTOR = 2.0


def _stall_window_seconds(timeout_seconds: float, worker_bps: float) -> float:
    """Widen the stall window enough for a capped writer to commit a chunk."""
    if worker_bps > 0:
        return max(timeout_seconds, _DOWNLOAD_STALL_WINDOW_FACTOR
                   * _DOWNLOAD_STALL_MIN_PROGRESS_BYTES / worker_bps)
    return timeout_seconds
_COMFYUI_MODEL_BUNDLES = (
    (
        "Lightricks/LTX-2.5",
        (
            "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors",
            "text_encoders/gemma4_e2b_it_bf16.safetensors",
            "vae/LTX2.5/ltx-2.5-video-vae-bf16.safetensors",
            "vae/LTX2.5/ltx-2.5-audio-vae-bf16.safetensors",
        ),
        (
            (
                "diffusion_models/LTX2.5/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
                "diffusion_models/LTX2.5/ltx-2.5-22b-distilled-transformer-nvfp4.safetensors",
                "diffusion_models/LTX2.5/LTX-2.5-Distilled-Q8_0.gguf",
            ),
        ),
        (
            "vae/LTX2.5/ltx-2.5-video-vae-conv-bf16.safetensors",
            "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
        ),
    ),
    (
        "Comfy-Org/MiniMax-Music-3",
        (
            "diffusion_models/minimax_music3_dit_fp16.safetensors",
            "text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors",
            "vae/minimax_music3_dav.safetensors",
        ),
        (),
        (),
    ),
)
# Conventional ComfyUI model-store sections scanned by the generic fallback
# inventory. The scan stays bounded to these directories only. ``loras`` is
# deliberately excluded: LoRAs are workflow add-ons the user manages in
# ComfyUI, not node weights SparkDeck accounts or deletes.
_COMFYUI_SECTION_DIRS = (
    "checkpoints", "diffusion_models", "unet", "vae",
    "text_encoders", "clip", "clip_vision", "controlnet", "upscale_models",
    "embeddings", "latent_upscale_models", "style_models", "hypernetworks",
)
# Every file referenced by a known bundle, relative to a ComfyUI model root.
# The generic fallback never reports these, even while a bundle is incomplete.
_COMFYUI_BUNDLE_PATHS = frozenset(
    relative
    for _, required, alternative_groups, optional in _COMFYUI_MODEL_BUNDLES
    for relative in (
        *required, *optional,
        *(path for group in alternative_groups for path in group),
    )
)


def _enable_hf_xet_high_performance() -> None:
    """Use the Hub's highest-throughput downloader settings on SparkDeck nodes.

    SparkDeck targets NVMe-equipped, high-memory nodes for large model pulls.
    Set this before importing Hugging Face download helpers so hf-xet can apply
    its high-performance configuration to every new download process.
    """
    os.environ[_HF_XET_HIGH_PERFORMANCE] = "1"


# The process must set this before any lazy huggingface_hub import. Every
# SparkDeck controller and agent imports this module on startup, so restarting
# nodes applies the high-throughput Xet configuration uniformly.
_enable_hf_xet_high_performance()


def _default_comfyui_model_roots() -> list[Path]:
    """Return the ComfyUI model stores configured for scanning, if any.

    The generic ComfyUI fallback inventory is opt-in: SparkDeck scans only
    the roots listed in ``SPARKDECK_COMFYUI_MODELS_ROOTS`` (``os.pathsep``
    separated). Unset means no ComfyUI scanning at all — ComfyUI manages its
    own weights and they do not belong in SparkDeck storage accounting.
    """
    configured = str(os.environ.get("SPARKDECK_COMFYUI_MODELS_ROOTS") or "")
    roots = []
    seen = set()
    for value in configured.split(os.pathsep):
        value = value.strip()
        if not value:
            continue
        expanded = Path(value).expanduser()
        key = os.path.normcase(str(expanded))
        if key not in seen:
            seen.add(key)
            roots.append(expanded)
    return roots


def holds_requested_revision(
    model: dict[str, Any] | None, resolved_revision: str | None,
    requested_revision: str | None,
) -> bool:
    """Return whether a cache holds the weights a resolved revision asks for.

    ``resolved_revision`` is the immutable commit the Hub currently resolves
    ``requested_revision`` to, so a complete snapshot of that commit is exactly
    the requested weight set.  The cache's own revision aliases can only veto
    the answer when one of them records the requested ref as some other
    snapshot; a ref the cache never recorded is not a conflict.  Caches
    materialized by a plain copy, by an older transfer, or by a download
    interrupted after its snapshot landed carry no refs at all, and treating
    that as "weights missing" would both misreport a node that demonstrably
    holds them and leave a plan with no transfer source to fill the nodes that
    really are empty.
    """
    if not model or not resolved_revision:
        return False
    if model.get("partial") or resolved_revision not in (model.get("revisions") or []):
        return False
    if not requested_revision or requested_revision == resolved_revision:
        return True
    if requested_revision in (model.get("partial_revision_refs") or {}):
        # The cache's own ref resolves to an incomplete snapshot, which is not
        # the commit the request resolved to.
        return False
    recorded = (model.get("revision_refs") or {}).get(requested_revision)
    return recorded is None or recorded == resolved_revision


def partial_download_size_bytes(
    model: dict[str, Any] | None, revision: str | None = None,
) -> int:
    """Return bytes already reusable by a resumable Hub download."""
    if not model or not (model.get("partial") or model.get("has_partial_download")):
        return 0
    if revision is not None:
        return _nonnegative_int(
            (model.get("partial_revision_size_bytes") or {}).get(revision)
        )
    value = model.get("size_bytes") if model.get("partial") else model.get("partial_size_bytes")
    return _nonnegative_int(value)


def download_required_free_bytes(expected_bytes: int, cached_bytes: int = 0) -> int:
    """Return staging capacity needed after accounting for reusable cache data.

    Hub downloads stream straight into the cache filesystem (hf-xet >= 1.2
    no longer stages a separate chunk cache; older versions LRU-evict one
    bounded near 10 GiB), so only the download itself plus bounded staging
    metadata must fit.
    """
    expected = _nonnegative_int(expected_bytes)
    cached = min(expected, _nonnegative_int(cached_bytes))
    return expected + DOWNLOAD_STAGING_RESERVE_BYTES - cached


def transfer_required_free_bytes(expected_bytes: int) -> int:
    """Return target capacity for a direct-to-staging file transfer."""
    return _nonnegative_int(expected_bytes) + TRANSFER_STAGING_RESERVE_BYTES


def cached_download_bytes(
    model: dict[str, Any] | None, baseline_bytes: int | None = None,
    revision: str | None = None,
) -> int:
    """Return target-download bytes added since its immutable attempt began."""
    if baseline_bytes is None:
        return partial_download_size_bytes(model, revision)
    current = _nonnegative_int((model or {}).get("size_bytes"))
    return max(0, current - _nonnegative_int(baseline_bytes))


def has_selected_files_marker(
    model: dict[str, Any] | None, revision: str | None,
    selected: list[str] | None,
) -> bool:
    """Return whether the cache's selective marker recorded exactly ``selected``.

    A failed selected-file download writes the marker before any blob
    bytes, so marker presence — not byte count — proves the matching
    partial cache exists.
    """
    if not selected or revision is None:
        return False
    selective = (model or {}).get("selective_files_by_revision")
    if not isinstance(selective, dict):
        return False
    recorded = selective.get(revision)
    if not isinstance(recorded, list):
        return False
    recorded_set = sorted({
        str(item) for item in recorded if isinstance(item, str) and item
    })
    return recorded_set == sorted(set(selected))


def selected_files_cache_bytes(
    model: dict[str, Any] | None, revision: str | None,
    selected: list[str] | None,
) -> int:
    """Return reusable bytes a selected-file download can honestly claim.

    Revision-wide partial credit is only attributable to the selected file
    set when the cache's own selective marker recorded exactly those files.
    A node caching another quantization of the same revision may hold more
    bytes than the selection needs, and none of them may belong to it, so
    that case credits zero and lets the file-scoped download account for
    its own resume state.
    """
    if not has_selected_files_marker(model, revision, selected):
        return 0
    return partial_download_size_bytes(model, revision)


class TransferCanceled(Exception):
    pass


class DownloadStalled(Exception):
    """The supervised writer made no cache progress and was killed for retry."""


def validate_model_id(model_id: str) -> str:
    """Validate the canonical two-component Hugging Face repository ID."""
    value = str(model_id or "").strip()
    parts = value.split("/")
    if (
        len(parts) != 2
        or any(part in {".", ".."} or "--" in part for part in parts)
        or any(not _MODEL_PART.fullmatch(part) for part in parts)
    ):
        raise ValueError("model_id must be a safe Hugging Face owner/repository ID")
    return value


def validate_storage_model_id(model_id: str) -> str:
    """Validate an inventory identity accepted by storage-only operations.

    Most inventory entries are canonical Hugging Face repository IDs. Generic
    ComfyUI entries instead use ``section/group`` and the group can contain a
    display-space (for example ``checkpoints/Minimax Video``). Those identities
    never become cache paths; delete re-resolves their files from the bounded
    ComfyUI roots. Keep the broader form limited to known ComfyUI sections.
    """
    value = str(model_id or "").strip()
    try:
        return validate_model_id(value)
    except ValueError as error:
        parts = value.split("/")
        if (
            len(parts) != 2
            or parts[0] not in _COMFYUI_SECTION_DIRS
            or not parts[1]
            or parts[1] != parts[1].strip()
            or parts[1] in {".", ".."}
            or len(parts[1]) > 255
            or "\\" in parts[1]
            or any(ord(character) < 32 or ord(character) == 127 for character in parts[1])
        ):
            raise error
        return value


def validate_revision(revision: str | None) -> str:
    value = str(revision or "main").strip() or "main"
    components = value.split("/")
    if (
        len(value) > 200
        or any(ord(character) < 32 or ord(character) == 127 for character in value)
        or any(character.isspace() for character in value)
        or any(character in "~^:?*[\\<>|\"" for character in value)
        or value == "@"
        or ".." in value
        or "//" in value
        or "@{" in value
        or value.startswith("/")
        or value.endswith("/")
        or value.endswith(".")
        or any(
            component in {"", ".", ".."}
            or component.startswith(".")
            or component.endswith(".lock")
            for component in components
        )
    ):
        raise ValueError("revision must be a bounded Hugging Face revision")
    return value


def _is_commit_sha(revision: str | None) -> bool:
    return bool(
        isinstance(revision, str) and _COMMIT_SHA.fullmatch(revision.strip())
    )


def _cache_name(model_id: str) -> str:
    owner, repository = validate_model_id(model_id).split("/", 1)
    return f"models--{owner}--{repository}"


def _atomic_json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        try:
            path.chmod(0o600)
        except OSError:
            pass
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def _file_stream_header(value: dict[str, Any]) -> bytes:
    raw = json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if not raw or len(raw) > _FILE_STREAM_HEADER_MAX_BYTES:
        raise ValueError("file stream metadata is too large")
    return struct.pack(">I", len(raw)) + raw


def _file_stream_path_entry(
    source: Path,
    name: str,
    repository: Path | None = None,
    hardlinks: dict[tuple[int, int], PurePosixPath] | None = None,
) -> dict[str, Any]:
    if source.is_symlink():
        if repository is None:
            resolved = source.resolve(strict=True)
            if not resolved.is_file():
                raise ValueError("external model contains an unsupported directory link")
            source_stat = resolved.stat()
            return {
                "path": name, "type": "file", "size": source_stat.st_size,
                "mode": stat.S_IMODE(source_stat.st_mode) & 0o777,
                "source": resolved,
            }
        repository_root = repository.resolve(strict=True)
        # strict=False preserves a dangling final target while still resolving
        # existing symlink prefixes, so a link cannot hide an escape through
        # another in-repository link.
        lexical_target = source.resolve(strict=False)
        try:
            relative_target = lexical_target.relative_to(repository_root)
        except ValueError as exc:
            raise ValueError("model link escapes its repository") from exc
        wire_path = PurePosixPath(name)
        wire_target = PurePosixPath(wire_path.parts[0], *relative_target.parts)
        target = posixpath.relpath(str(wire_target), str(wire_path.parent))
        return {"path": name, "type": "symlink", "target": target}
    if source.is_dir():
        return {"path": name, "type": "directory"}
    if source.is_file():
        source_stat = source.stat()
        identity = (source_stat.st_dev, source_stat.st_ino)
        wire_path = PurePosixPath(name)
        if hardlinks is not None and source_stat.st_nlink > 1:
            previous = hardlinks.get(identity)
            if previous is not None:
                return {
                    "path": name, "type": "hardlink",
                    "target": posixpath.relpath(
                        str(previous), str(wire_path.parent),
                    ),
                }
            hardlinks[identity] = wire_path
        return {
            "path": name, "type": "file", "size": source_stat.st_size,
            "mode": stat.S_IMODE(source_stat.st_mode) & 0o777,
            "source": source,
        }
    raise ValueError("model contains an unsupported special file")


def _validate_file_stream_entry_budget(
    entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(entries) > _FILE_STREAM_MAX_ENTRIES:
        raise ValueError(
            "model repository exceeds the direct transfer entry limit"
        )
    return entries


def _validate_file_stream_sources(entries: list[dict[str, Any]]) -> None:
    """Fail before shipping weights if a required source file cannot be read."""
    for entry in entries:
        if entry["type"] != "file" or "source" not in entry:
            continue
        try:
            with entry["source"].open("rb"):
                pass
        except OSError as exc:
            raise ValueError(
                f"cannot read source model file {entry['path']}: {exc.strerror or str(exc)}"
            ) from exc


def _open_file_stream_destination(destination: Path):
    """Create an incoming file without transiently widening its permissions."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    descriptor = os.open(destination, flags, 0o600)
    return os.fdopen(descriptor, "wb")


def _validate_file_stream_path(name: Any, root_name: str) -> PurePosixPath:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("file stream contains an unsafe path")
    path = PurePosixPath(name)
    if (
        path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
        or not path.parts
        or path.parts[0] != root_name
    ):
        raise ValueError("file stream contains an unsafe path")
    return path


def _validate_file_stream_link(path: PurePosixPath, target: Any, root_name: str) -> str:
    if (
        not isinstance(target, str)
        or not target
        or "\\" in target
        or re.match(r"^[A-Za-z]:", target)
    ):
        raise ValueError("file stream contains an unsafe link")
    link = PurePosixPath(target)
    if link.is_absolute():
        raise ValueError("file stream contains an unsafe link")
    normalized = PurePosixPath(os.path.normpath(str(path.parent / link)).replace("\\", "/"))
    if not normalized.parts or normalized.parts[0] != root_name or ".." in normalized.parts:
        raise ValueError("file stream link escapes its repository")
    return target


def _create_file_stream_link(destination: Path, target: str, stage: Path) -> None:
    """Create a safe relative link, falling back to a zero-copy hardlink."""
    link_target = os.path.normpath(target) if os.name == "nt" else target
    try:
        os.symlink(link_target, destination)
        return
    except (NotImplementedError, PermissionError, OSError) as exc:
        # Windows service accounts commonly lack symlink privileges. Hugging
        # Face snapshot links point to cache-local blob files, so a hardlink
        # preserves one physical payload copy without requiring elevation.
        target_path = (destination.parent / Path(target)).resolve(strict=True)
        try:
            target_path.relative_to(stage.resolve(strict=True))
        except ValueError:
            raise ValueError("file stream link escapes its repository") from exc
        if not target_path.is_file():
            raise RuntimeError(
                "target filesystem cannot create the model directory link"
            ) from exc
        try:
            os.link(target_path, destination)
        except OSError:
            raise exc


class _AsyncFileStreamReader:
    """Read exact framed values from arbitrarily chunked request bodies."""

    def __init__(
        self, chunks: AsyncIterator[bytes], progress: Callable[[int], None] | None = None,
    ):
        self._chunks = chunks.__aiter__()
        self._buffer = bytearray()
        self.received = 0
        self._progress = progress

    async def readexactly(self, size: int, *, context: str = "stream header") -> bytes:
        while len(self._buffer) < size:
            try:
                chunk = await self._chunks.__anext__()
            except StopAsyncIteration as exc:
                raise ValueError(
                    f"file stream ended unexpectedly while reading {context} "
                    f"at byte {self.received - len(self._buffer)} "
                    f"({len(self._buffer)} of {size} bytes available); "
                    "the source disconnected or stopped exporting before the copy was complete"
                ) from exc
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise ValueError("file stream yielded non-bytes data")
            data = bytes(chunk)
            if not data:
                continue
            self.received += len(data)
            if self._progress:
                self._progress(self.received)
            self._buffer.extend(data)
        result = bytes(self._buffer[:size])
        del self._buffer[:size]
        return result

    async def require_eof(self) -> None:
        if self._buffer:
            raise ValueError("file stream contains trailing data")
        async for chunk in self._chunks:
            if not isinstance(chunk, (bytes, bytearray, memoryview)):
                raise ValueError("file stream yielded non-bytes data")
            if bytes(chunk):
                raise ValueError("file stream contains trailing data")


class _TrackedExport:
    def __init__(self, owner: "VirtualNAS", model_id: str, stream: AsyncIterator[bytes]):
        self._stream = stream
        self._finalizer = weakref.finalize(self, owner._release_stream, model_id)

    def __aiter__(self) -> "_TrackedExport":
        return self

    async def __anext__(self) -> bytes:
        try:
            return await self._stream.__anext__()
        except BaseException:
            await self.aclose()
            raise

    async def aclose(self) -> None:
        try:
            await self._stream.aclose()
        finally:
            self._finalizer()


def _transfer_operation(method):
    """Keep downloads and relays admitted until all their nested work finishes."""
    @wraps(method)
    async def guarded(self, model_id, *args, **kwargs):
        with self.transfer_operation(model_id):
            return await method(self, model_id, *args, **kwargs)
    return guarded


_FOREIGN_OWNER_REASON = (
    "the cached files are owned by another user (model containers run as root "
    "and write into the mounted Hugging Face cache)"
)


def _current_user_id() -> int | None:
    """Return this process's POSIX user id, or ``None`` where unsupported."""
    getuid = getattr(os, "getuid", None)
    return getuid() if getuid is not None else None


def _metadata_owner_id(metadata: os.stat_result) -> int | None:
    """Return the owning POSIX user id of an ``lstat`` result, if it has one."""
    return getattr(metadata, "st_uid", None)


def _remove_repository_with_privilege(repository: Path, hub: Path) -> None:
    """Remove a cache tree that contains entries owned by another user.

    Model containers run as root, and SparkDeck mounts the host Hugging Face
    cache into them, so a repository that has ever been served accumulates
    root-owned hub metadata (``refs``, ``.no_exist``, ``trees``). Only the
    owner may ``chmod`` a path, so permission repair cannot unlock those and
    the unprivileged agent cannot unlink them. The repository is therefore
    removed through the node's passwordless sudo.

    The target is re-validated here, immediately before elevating, so this
    privileged removal can only ever act on the repository itself: a real
    directory whose resolved parent is the Hugging Face hub. The path is
    passed as one argv element and never through a shell.
    """
    if repository.is_symlink() or not repository.is_dir():
        raise ValueError("cached model repository is not a safe directory")
    if repository.resolve().parent != hub:
        raise ValueError("model cache path escapes the Hugging Face hub")
    sudo = shutil.which("sudo")
    if not sudo:
        raise RuntimeError(
            "could not delete cached model files; " + _FOREIGN_OWNER_REASON
            + " and passwordless sudo is unavailable"
        )
    completed = subprocess.run(
        [sudo, "-n", "rm", "-rf", "--", str(repository)],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False,
    )
    if completed.returncode == 0 and not repository.exists():
        return
    detail = (completed.stderr or completed.stdout or "").strip()
    raise RuntimeError(
        "could not delete cached model files; " + _FOREIGN_OWNER_REASON
        + " and passwordless sudo could not remove them"
        + (f" ({detail})" if detail else "")
    )


class VirtualNAS:
    """Inventory, safe file streaming, and the controller's durable transfer queue."""

    def __init__(
        self,
        data_dir: Path,
        hub_path_provider: Callable[[], Path],
        node_registry: Any,
        enabled_provider: Callable[[], bool],
        token_provider: Callable[[], str] | None = None,
        external_model_roots_provider: Callable[[], list[Path]] | None = None,
        ownership_reclaimer: Callable[[Path], bool] | None = None,
        download_bandwidth_provider: Callable[[], Any] | None = None,
        internet_transfer_lock: asyncio.Lock | None = None,
        dispatched_download_lock: asyncio.Lock | None = None,
        drives_provider: Callable[[], list[StorageDriveConfig]] | None = None,
        model_in_use_checker: Callable[[str, str], Awaitable[bool]] | None = None,
    ):
        self.data_dir = Path(data_dir)
        self._hub_path_provider = hub_path_provider
        self._drives_provider = drives_provider
        self._model_in_use_checker = model_in_use_checker
        self.node_registry = node_registry
        self._enabled_provider = enabled_provider
        self._token_provider = token_provider or (lambda: "")
        # Node-local megabits-per-second cap for Hub downloads started
        # without an explicit value. The controller supplies its configured
        # cap on every request it dispatches to another node, so on agents
        # this provider is only the fallback for direct calls.
        self._download_bandwidth_provider = (
            download_bandwidth_provider or (lambda: 0)
        )
        # Shared with the Manager so every capped internet transfer on this
        # node (Hub weights and Docker image pulls) queues behind one budget.
        self._internet_transfer_lock = internet_transfer_lock
        # Every controller-dispatched download is sent the full node-wide
        # cap, and a per-node lock cannot coordinate separate agents, so
        # downloads run one at a time cluster-wide while this lock is held
        # across each dispatched operation. The Manager passes its own
        # instance so controller dispatches outside the queue (image
        # fan-outs, GGUF seed dispatches) share the same budget.
        self._dispatched_download_lock = (
            dispatched_download_lock or asyncio.Lock()
        )
        self._external_model_roots_provider = (
            external_model_roots_provider or _default_comfyui_model_roots
        )
        self._ownership_reclaimer = ownership_reclaimer
        self.path = self.data_dir / "virtual_nas_transfers.json"
        self.jobs = self._load_jobs()
        self._wake = asyncio.Event()
        self._dispatcher: asyncio.Task | None = None
        self._active: dict[str, asyncio.Task] = {}
        self._active_endpoints: dict[str, frozenset[str]] = {}
        self._node_drive_fs_groups: dict[str, dict[str, str]] = {}
        self._direct_export_capabilities: dict[str, dict[str, Any]] = {}
        self._peer_imports: dict[str, dict[str, Any]] = {}
        self._local_transfers: dict[str, dict[str, Any]] = {}
        self._cancel_events: dict[str, asyncio.Event] = {}
        self._last_progress_save: dict[str, float] = {}
        self._streaming_models: dict[str, int] = {}
        self._update_reserved = False
        self._update_loop: asyncio.AbstractEventLoop | None = None
        self._update_generation = 0
        self._transfer_tasks: dict[asyncio.Task, int] = {}
        self._download_locks: dict[str, threading.Lock] = {}
        self._download_locks_guard = threading.Lock()
        self._download_size_cache: dict[
            tuple[str, str], tuple[float, str, int]
        ] = {}
        self._queue_lock = asyncio.Lock()
        self._download_operations: dict[str, dict[str, Any]] = {}
        # key -> (rate file, its directory) for capped workers in flight;
        # apply_download_bandwidth_cap rewrites these when the setting moves,
        # scaled by each worker's share factor of the cluster cap.
        self._download_rate_files: dict[str, tuple[Path, Path, float]] = {}
        self._process_download_locks: dict[str, asyncio.Lock] = {}
        self._download_tombstone_path = self.data_dir / "virtual_nas_canceled_downloads.json"
        self._download_tombstone_error = False
        try:
            canceled_ids = json.loads(self._download_tombstone_path.read_text(encoding="utf-8"))
            if not isinstance(canceled_ids, list):
                raise ValueError("invalid cancellation registry")
            self._canceled_download_ids = {str(uuid.UUID(value)) for value in canceled_ids}
        except FileNotFoundError:
            self._canceled_download_ids = set()
        except (OSError, ValueError, TypeError, AttributeError):
            self._canceled_download_ids = set()
            self._download_tombstone_error = True

    @property
    def enabled(self) -> bool:
        return bool(self._enabled_provider())

    def configured_drives(self) -> list[StorageDriveConfig]:
        if self._drives_provider is not None:
            drives = list(self._drives_provider() or [])
            if drives:
                return drives
        hub = Path(self._hub_path_provider()).expanduser().resolve()
        cache_root = hub.parent if hub.name == "hub" else hub
        return [
            StorageDriveConfig(
                id=DEFAULT_DRIVE_ID,
                label=DEFAULT_DRIVE_LABEL,
                path=cache_root,
                is_primary=True,
            )
        ]

    def _hub(self, drive_id: str | None = None) -> Path:
        target = validate_drive_id(drive_id)
        if target == DEFAULT_DRIVE_ID:
            return Path(self._hub_path_provider()).expanduser().resolve()
        drive = find_drive(self.configured_drives(), target)
        if not is_drive_available(drive):
            raise RuntimeError(
                f"storage drive '{drive.label}' ({drive.id}) is unavailable or unmounted"
            )
        return drive.hub_path.expanduser().resolve()

    async def _await_uncancelable(self, operation: Awaitable[Any]) -> Any:
        """Finish work that cannot be safely stopped after it has begun."""
        parent = asyncio.current_task()
        task = asyncio.ensure_future(operation)
        admitted = parent in self._transfer_tasks or parent in self._active.values()
        if admitted:
            # Downloads run in a shielded child task. Carry its parent's
            # admission across that task boundary so a pending update does
            # not reject work belonging to an already running transfer.
            self._transfer_tasks[task] = self._transfer_tasks.get(task, 0) + 1
        try:
            while True:
                try:
                    return await asyncio.shield(task)
                except asyncio.CancelledError:
                    # Repeated caller cancellation must not cancel a remote
                    # download or release its update reservation prematurely.
                    if task.done():
                        return task.result()
        finally:
            if admitted:
                remaining = self._transfer_tasks[task] - 1
                if remaining:
                    self._transfer_tasks[task] = remaining
                else:
                    self._transfer_tasks.pop(task, None)

    def _model_path(self, model_id: str, drive_id: str | None = None) -> Path:
        hub = self._hub(drive_id)
        candidate = hub / _cache_name(model_id)
        if candidate.parent.resolve() != hub:
            raise ValueError("model cache path escapes the Hugging Face hub")
        return candidate

    @staticmethod
    def _has_revision(
        model: dict[str, Any], resolved_revision: str,
        requested_revision: str | None = None,
    ) -> bool:
        """Return whether a cache already reflects the requested revision ref.

        Stricter than :func:`holds_requested_revision` by one alias check, and
        deliberately so: the Hub download path uses this to decide whether a
        cache still needs its ref written, so a ref the cache never recorded
        must keep that download running instead of short-circuiting it.
        """
        if not holds_requested_revision(model, resolved_revision, requested_revision):
            return False
        if not requested_revision or requested_revision == resolved_revision:
            return True
        return (model.get("revision_refs") or {}).get(requested_revision) == resolved_revision

    def _write_revision_ref(
        self, model_id: str, requested_revision: str, resolved_revision: str,
        drive_id: str | None = None,
    ) -> None:
        requested_revision = validate_revision(requested_revision)
        resolved_revision = validate_revision(resolved_revision)
        if requested_revision == resolved_revision:
            return
        repository = self._model_path(model_id, drive_id=drive_id)
        snapshot = repository / "snapshots" / resolved_revision
        if not snapshot.is_dir() or snapshot.is_symlink():
            raise RuntimeError("download finished without the resolved snapshot")
        refs_root = repository / "refs"
        if refs_root.exists() and (not refs_root.is_dir() or refs_root.is_symlink()):
            raise RuntimeError("Hugging Face refs directory is not safe")
        refs_root.mkdir(parents=True, exist_ok=True)
        parts = PurePosixPath(requested_revision).parts
        parent = refs_root
        for component in parts[:-1]:
            candidate = parent / component
            if candidate.exists():
                if not candidate.is_dir() or candidate.is_symlink():
                    raise RuntimeError("Hugging Face revision ref contains an unsafe directory")
            else:
                candidate.mkdir()
            parent = candidate
        destination = parent / parts[-1]
        refs_resolved = refs_root.resolve()
        try:
            destination.parent.resolve().relative_to(refs_resolved)
        except ValueError as exc:
            raise RuntimeError("Hugging Face revision ref escapes the cache") from exc
        if destination.exists() and (destination.is_symlink() or not destination.is_file()):
            raise RuntimeError("Hugging Face revision ref is not a safe file")
        handle, temporary = tempfile.mkstemp(prefix=".sparkdeck-ref-", dir=destination.parent)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as stream:
                stream.write(f"{resolved_revision}\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass

    def _load_jobs(self) -> list[dict[str, Any]]:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(value, list):
            return []
        recovered = False
        jobs = []
        for raw in value:
            if not isinstance(raw, dict):
                continue
            try:
                validate_model_id(raw.get("model_id"))
                revision = validate_revision(raw.get("revision")) if raw.get("revision") else None
                requested_revision = (
                    validate_revision(raw.get("requested_revision"))
                    if raw.get("requested_revision") else revision
                )
            except ValueError:
                continue
            status = str(raw.get("status") or "failed")
            selected_files: list[str] | None = None
            if raw.get("selected_files") is not None:
                if not isinstance(raw.get("selected_files"), list):
                    continue
                try:
                    selected_files = list(dict.fromkeys(
                        _validate_repo_relative_file(str(item))
                        for item in raw["selected_files"]
                    ))
                except ValueError:
                    continue
                if not selected_files:
                    continue
            legacy_mutable_workflow = bool(
                raw.get("workflow_id")
                and revision
                and not _is_commit_sha(revision)
                and status in _ACTIVE_TRANSFER_STATES
            )
            if legacy_mutable_workflow:
                status = "failed"
                raw["completed_at"] = time.time()
                raw["error"] = (
                    "model preparation was created before immutable revision "
                    "pinning; retry the recipe preparation"
                )
                recovered = True
            if status == "running":
                status = "queued"
                raw["bytes_transferred"] = 0
                recovered = True
            if status not in _ACTIVE_TRANSFER_STATES | _FINAL_TRANSFER_STATES:
                status = "failed"
            try:
                source_drive_id = validate_drive_id(raw.get("source_drive_id"))
                target_drive_id = validate_drive_id(raw.get("target_drive_id"))
            except ValueError:
                source_drive_id = DEFAULT_DRIVE_ID
                target_drive_id = DEFAULT_DRIVE_ID
            transfer_mode = (
                "move" if raw.get("transfer_mode") == "move" else "copy"
            )
            jobs.append({
                "id": str(raw.get("id") or uuid.uuid4()),
                "kind": "download" if raw.get("kind") == "download" else "transfer",
                "model_id": raw["model_id"],
                "source_node_id": str(raw.get("source_node_id") or LOCAL_NODE_ID),
                "source_drive_id": source_drive_id,
                "target_node_id": str(raw.get("target_node_id") or ""),
                "target_drive_id": target_drive_id,
                "transfer_mode": transfer_mode,
                "revision": revision,
                "requested_revision": requested_revision,
                "depends_on_job_id": raw.get("depends_on_job_id"),
                "workflow_id": raw.get("workflow_id"),
                "workflow_node_ids": list(raw.get("workflow_node_ids") or []),
                "require_partial_cache": bool(raw.get("require_partial_cache")),
                "selected_files": selected_files,
                "download_cache_baseline_bytes": (
                    _nonnegative_int(raw.get("download_cache_baseline_bytes"))
                    if raw.get("download_cache_baseline_bytes") is not None else None
                ),
                "download_attempted_at": raw.get("download_attempted_at"),
                "download_attempt_start_bytes": (
                    _nonnegative_int(raw.get("download_attempt_start_bytes"))
                    if raw.get("download_attempt_start_bytes") is not None else None
                ),
                "legacy_download_attempt_tracking": bool(
                    raw.get(
                        "legacy_download_attempt_tracking",
                        "download_attempted_at" not in raw,
                    )
                ),
                "status": status,
                "bytes_total": _nonnegative_int(raw.get("bytes_total")),
                "bytes_transferred": _nonnegative_int(raw.get("bytes_transferred")),
                "created_at": float(raw.get("created_at") or time.time()),
                "started_at": raw.get("started_at"),
                "completed_at": raw.get("completed_at"),
                "error": raw.get("error"),
            })
        if recovered:
            _atomic_json_write(self.path, jobs)
        return jobs

    def _save(self) -> None:
        _atomic_json_write(self.path, self.jobs)

    def start(self) -> None:
        if not self.enabled or (self._dispatcher and not self._dispatcher.done()):
            return
        self._dispatcher = asyncio.create_task(self._dispatch_loop())
        self._wake.set()

    async def stop_dispatcher(self) -> None:
        """Stop admitting queued work before application teardown begins."""
        dispatcher = self._dispatcher
        self._dispatcher = None
        if dispatcher and not dispatcher.done():
            dispatcher.cancel()
        if dispatcher:
            await asyncio.gather(dispatcher, return_exceptions=True)

    async def stop(self) -> None:
        await self.stop_dispatcher()
        active = list(self._active.values())
        for task in active:
            task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)
        self._active.clear()
        self._active_endpoints.clear()

    def list_transfers(self) -> dict[str, Any]:
        return {"items": [dict(job) for job in self.jobs]}

    async def resolve_download_revision(
        self, model_id: str, revision: str = "main",
        explicit_token: str | None = None,
        *, force_refresh: bool = False,
    ) -> dict[str, Any]:
        """Resolve a requested Hub ref once to an immutable commit and size."""
        model_id = validate_model_id(model_id)
        revision = validate_revision(revision)
        cache_key = (model_id, revision)
        cached = self._download_size_cache.get(cache_key)
        if (
            _is_commit_sha(revision)
            and not force_refresh
            and cached
            and time.monotonic() - cached[0] < 300
        ):
            return {
                "requested_revision": revision,
                "resolved_revision": cached[1],
                "size_bytes": cached[2],
            }
        token = str(
            explicit_token if explicit_token is not None else self._token_provider() or ""
        ).strip()

        def inspect() -> tuple[str, int]:
            try:
                from huggingface_hub import HfApi
            except ImportError as exc:
                raise RuntimeError("huggingface-hub is required to download model weights") from exc
            try:
                info = HfApi(token=token or None).model_info(
                    model_id, revision=revision, files_metadata=True,
                )
                resolved_value = getattr(info, "sha", None)
                if not isinstance(resolved_value, str) or not _COMMIT_SHA.fullmatch(
                    resolved_value.strip()
                ):
                    raise RuntimeError("Hugging Face did not report an immutable revision")
                resolved_revision = resolved_value.strip().lower()
                siblings = list(getattr(info, "siblings", None) or [])
                sizes = [getattr(item, "size", None) for item in siblings]
                if not siblings or any(
                    isinstance(size, bool) or not isinstance(size, int) or size < 0
                    for size in sizes
                ):
                    raise RuntimeError("Hugging Face did not report complete file sizes")
                total = sum(sizes)
                if total <= 0:
                    raise RuntimeError("Hugging Face reported an empty model repository")
                return resolved_revision, total
            except Exception as exc:
                if isinstance(exc, RuntimeError):
                    raise
                raise RuntimeError(
                    "could not inspect Hugging Face model; verify repository access, revision, credentials, and network"
                ) from exc

        resolved_revision, size_bytes = await asyncio.to_thread(inspect)
        if _is_commit_sha(revision):
            self._download_size_cache[cache_key] = (
                time.monotonic(), resolved_revision, size_bytes,
            )
        return {
            "requested_revision": revision,
            "resolved_revision": resolved_revision,
            "size_bytes": size_bytes,
        }

    async def estimate_download_size(
        self, model_id: str, revision: str = "main",
        explicit_token: str | None = None,
        *, force_refresh: bool = False,
    ) -> int:
        """Return the exact Hub file total or fail closed when it is unknown."""
        resolved = await self.resolve_download_revision(
            model_id, revision, explicit_token, force_refresh=force_refresh,
        )
        return int(resolved["size_bytes"])

    async def estimate_selected_files_size(
        self, model_id: str, revision: str, filenames: list[str],
        explicit_token: str | None = None,
    ) -> int:
        """Sum the Hub-reported sizes of exactly the requested files."""
        model_id = validate_model_id(model_id)
        revision = validate_revision(revision)
        selected = list(dict.fromkeys(
            _validate_repo_relative_file(filename) for filename in filenames
        ))
        if not selected:
            raise ValueError("at least one repository file must be selected")
        token = str(
            explicit_token if explicit_token is not None else self._token_provider() or ""
        ).strip()

        def inspect() -> int:
            try:
                from huggingface_hub import HfApi
            except ImportError as exc:
                raise RuntimeError("huggingface-hub is required to download model weights") from exc
            try:
                info = HfApi(token=token or None).model_info(
                    model_id, revision=revision, files_metadata=True,
                )
                sizes: dict[str, int] = {}
                for sibling in list(getattr(info, "siblings", None) or []):
                    filename = getattr(sibling, "rfilename", None)
                    size = getattr(sibling, "size", None)
                    if isinstance(filename, str) and isinstance(size, int) and size >= 0:
                        sizes[filename] = size
                missing = [name for name in selected if name not in sizes]
                if missing:
                    raise RuntimeError(
                        "Hugging Face did not report every selected repository file: "
                        + ", ".join(missing)
                    )
                return sum(sizes[name] for name in selected)
            except Exception as exc:
                if isinstance(exc, RuntimeError):
                    raise
                raise RuntimeError(
                    "could not inspect Hugging Face model; verify repository access, revision, credentials, and network"
                ) from exc

        return await asyncio.to_thread(inspect)

    def _download_bandwidth_bytes_per_second(
        self, bandwidth_mbps: float | None = None,
    ) -> float:
        """Resolve a megabits-per-second cap to bytes per second.

        ``None`` falls back to the node-local provider. An unparseable
        persisted value must never block a download, so it is treated as
        unlimited.
        """
        value = bandwidth_mbps if bandwidth_mbps is not None else (
            self._download_bandwidth_provider()
        )
        try:
            return bandwidth_bytes_per_second(value)
        except ValueError:
            return 0.0

    def _download_bandwidth_mbps(self) -> float:
        """The node-local cap in megabits per second; unlimited reads as 0."""
        try:
            return parse_bandwidth_mbps(self._download_bandwidth_provider())
        except ValueError:
            return 0.0

    def _register_download_rate_file(
        self, key: str, bytes_per_second: float,
        cluster_bytes_per_second: float | None = None,
    ) -> Path | None:
        """The live-cap file a capped worker watches, or None when uncapped.

        The parent rewrites the file through apply_download_bandwidth_cap
        when the setting changes; the worker's throttle watcher re-reads it.
        The registration records the worker's SHARE of the cluster cap
        (worker/cluster, 1.0 when the worker runs the full local cap), so a
        re-rate of a dispatched member share stays a share of the new
        cluster value instead of becoming the full new cluster value per
        member. The cluster reference is this node's own setting value,
        which the settings route forwards on every save, so it tracks the
        controller's cap; a node whose local file is stale re-rates by a
        slightly off share but never multiplies the cluster budget by the
        member count. A worker that started unlimited has no file: its
        socket throttle (and the Xet disable that goes with it) is decided
        at start, so enabling a cap can only apply to subsequent transfers.
        """
        if bytes_per_second <= 0:
            return None
        factor = 1.0
        try:
            cluster = float(cluster_bytes_per_second or 0)
        except (TypeError, ValueError):
            cluster = 0.0
        if cluster > 0:
            factor = max(min(float(bytes_per_second) / cluster, 1.0), 1e-9)
        rate_dir = Path(tempfile.mkdtemp(prefix="sparkdeck-dl-rate-"))
        rate_file = rate_dir / "rate.txt"
        try:
            rate_file.write_text(str(float(bytes_per_second)), encoding="utf-8")
        except OSError:
            shutil.rmtree(rate_dir, ignore_errors=True)
            return None
        self._download_rate_files[key] = (rate_file, rate_dir, factor)
        return rate_file

    def _release_download_rate_file(self, key: str) -> None:
        entry = self._download_rate_files.pop(key, None)
        if entry is not None:
            shutil.rmtree(entry[1], ignore_errors=True)

    def apply_download_bandwidth_cap(self, bytes_per_second: float) -> None:
        """Re-rate the capped Hub weight downloads running on this node.

        The value is the new CLUSTER cap; each registered worker takes its
        share of it (1.0 for workers running the full local cap). Weight
        transfers that started without a cap finish uncapped: the socket
        throttle and the Xet fallback are chosen at worker start and cannot
        be retrofitted onto a running Xet client, so the newly enabled limit
        applies from the next transfer.
        """
        cluster = float(bytes_per_second)
        for rate_file, _directory, factor in self._download_rate_files.values():
            value = str(cluster * factor)
            try:
                tmp = rate_file.with_name("rate.txt.tmp")
                tmp.write_text(value, encoding="utf-8")
                os.replace(tmp, rate_file)
            except OSError:
                pass

    @asynccontextmanager
    async def _capped_internet_transfer(self, bytes_per_second: float):
        """Serialize one node's capped internet transfers behind one budget.

        The dispatcher runs transfer jobs concurrently, so N capped jobs each
        throttled to the node cap would multiply the real uplink usage. When
        a cap is active, only one capped transfer may hold the wire at a
        time; unlimited transfers keep running concurrently as before.
        """
        lock = (
            self._internet_transfer_lock
            if bytes_per_second > 0 and self._internet_transfer_lock is not None
            else None
        )
        if lock is None:
            yield
            return
        async with lock:
            yield

    @asynccontextmanager
    async def dispatched_download_slot(self, capped: bool):
        """Hold the cluster-wide dispatch budget for one capped operation.

        Every controller dispatch (queued weight download, GGUF seed, image
        fan-out) carries the full node-wide cap, so only one may run at a
        time while a cap is active; unlimited dispatches keep the pre-cap
        parallel behavior. async with owns the release: a caller cancelled
        while queued never frees a holder's lock. The slot is reentrant
        within one holder's task tree (the same lock is shared with the
        manager helpers), so a deployment launch that already reserved the
        budget passes through instead of deadlocking on its nested seeds.
        """
        async with acquire_dispatch_slot(self._dispatched_download_lock, capped):
            yield

    @asynccontextmanager
    async def _cancellable_dispatch_slot(self, capped: bool, event):
        """Hold the cluster dispatch slot, abortable via a job cancel event.

        A cancelable job is already marked running when it reaches the slot
        wait, but nothing has been dispatched yet (the worker future is only
        created inside the slot), so pressing Stop during the wait must end
        the job rather than leave it stuck in canceling — and holding a node
        busy — for the duration of another holder's multi-day transfer.
        Race the lock acquisition against the event; cancellation before
        acquisition has no remote writer to confirm. The reservation itself
        is identical to dispatched_download_slot, including task-tree
        reentrancy.
        """
        lock = self._dispatched_download_lock
        if not capped or lock is None or dispatch_slot_held.get():
            yield
            return
        acquire = asyncio.ensure_future(lock.acquire())
        stop = asyncio.ensure_future(event.wait())
        try:
            done, _ = await asyncio.wait(
                {acquire, stop}, return_when=asyncio.FIRST_COMPLETED,
            )
            if acquire not in done:
                # The cancel won: abandon the pending acquisition (asyncio.Lock
                # removes a cancelled waiter and hands the lock to the next
                # one) and end the job — nothing was dispatched, so there is
                # no remote writer to confirm.
                raise TransferCanceled()
            # The lock is ours now; if the cancel also landed, give the slot
            # back before ending the job.
            stop.cancel()
            await asyncio.gather(stop, return_exceptions=True)
            if event.is_set():
                raise TransferCanceled()
            token = dispatch_slot_held.set(True)
            try:
                yield
            finally:
                dispatch_slot_held.reset(token)
        finally:
            # The owner task can also be cancelled while it waits (Virtual
            # NAS disabled or stopped mid-queue), which does not reach the
            # separately spawned waiter tasks: an orphaned acquire would later
            # consume the lock handed over by the current holder and exit
            # without a release, permanently blocking every later capped
            # dispatch. Cancel both waiters and drain them on every exit, and
            # release the lock whenever this call actually obtained it, body
            # completed or not.
            acquire.cancel()
            stop.cancel()
            await asyncio.gather(acquire, stop, return_exceptions=True)
            got = False
            if acquire.done() and not acquire.cancelled():
                try:
                    got = bool(acquire.result())
                except (Exception, asyncio.CancelledError):
                    got = False
            if got:
                lock.release()

    @_transfer_operation
    async def download_model_checked(
        self, model_id: str, revision: str = "main",
        explicit_token: str | None = None,
        requested_revision: str | None = None,
        download_cache_baseline_bytes: int | None = None,
        bandwidth_mbps: float | None = None,
        cluster_bandwidth_mbps: float | None = None,
        *, operation_id: str | None = None,
        drive_id: str | None = None,
    ) -> dict[str, Any]:
        """Agent-side capacity gate using only the target drive's cache filesystem."""
        model_id = validate_model_id(model_id)
        revision = validate_revision(revision)
        target_drive = validate_drive_id(drive_id)
        if not _is_commit_sha(revision):
            raise ValueError("download revision must be an immutable Hugging Face commit SHA")
        requested_revision = validate_revision(requested_revision or revision)
        inventory = await asyncio.to_thread(self.inventory, target_drive)
        cached_model = next((
            item for item in inventory if item.get("model_id") == model_id
        ), None)
        existing = next((
            item for item in inventory
            if item.get("model_id") == model_id
            and self._has_revision(item, revision, requested_revision)
        ), None)
        if existing is None:
            expected_bytes = await self.estimate_download_size(
                model_id, revision, explicit_token, force_refresh=True,
            )
            free_bytes = await asyncio.to_thread(self.free_bytes, target_drive)
            required = download_required_free_bytes(
                expected_bytes,
                cached_download_bytes(
                    cached_model, download_cache_baseline_bytes, revision,
                ),
            )
            if free_bytes is None:
                raise RuntimeError("download node did not report free cache capacity")
            if free_bytes < required:
                raise RuntimeError(
                    f"download node has insufficient free cache space "
                    f"({free_bytes} bytes available; {required} bytes required)"
                )
        return await self._download_model_process(
            model_id, revision, explicit_token, requested_revision,
            bandwidth_mbps=bandwidth_mbps,
            cluster_bandwidth_mbps=cluster_bandwidth_mbps,
            operation_id=operation_id,
            drive_id=target_drive,
        )

    async def cancel_download_operation(self, operation_id: str) -> dict[str, Any]:
        """Stop a managed writer and retain a tombstone for delayed HTTP starts."""
        operation_id = str(uuid.UUID(operation_id))
        if self._download_tombstone_error:
            raise RuntimeError("download cancellation registry is unavailable; repair node state before downloading")
        self._canceled_download_ids.add(operation_id)
        _atomic_json_write(self._download_tombstone_path, sorted(self._canceled_download_ids))
        state = self._download_operations.setdefault(operation_id, {
            "cancel": asyncio.Event(), "done": asyncio.Event(), "active": False,
        })
        state["cancel"].set()
        if state["active"]:
            try:
                await asyncio.wait_for(state["done"].wait(), timeout=15)
            except asyncio.TimeoutError as exc:
                raise RuntimeError("download writer has not confirmed exit; retry cancellation") from exc
        if state.get("stop_error"):
            raise RuntimeError(state["stop_error"])
        return {"operation_id": operation_id, "status": "canceled"}

    async def _stop_download_process(self, process: asyncio.subprocess.Process) -> None:
        if process.returncode is None:
            try:
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            await asyncio.wait_for(process.wait(), timeout=10)
        except asyncio.TimeoutError as exc:
            raise RuntimeError("download worker did not confirm exit; cancellation is not complete") from exc

    def _run_selective_download_process(
        self, model_id: str, revision: str, files: list[str], token: str,
        bytes_per_second: float = 0.0,
        cluster_bandwidth_mbps: float | None = None,
        drive_id: str | None = None,
    ) -> None:
        """Fetch one capped file subset through the supervised download worker.

        A bandwidth-limited subset runs in the worker subprocess (rather
        than this thread) so the socket throttle is installed only in the
        writer: the agent's transfer, registry, and API sockets stay
        unthrottled while a capped pull is in flight.
        """
        launch_options = (
            {"creationflags": subprocess.CREATE_NO_WINDOW}
            if os.name == "nt" else {"start_new_session": True}
        )
        rate_key = uuid.uuid4().hex
        # The denominator is the CLUSTER cap the dispatching controller
        # carried alongside this share (falling back to the node-local
        # setting for local launches): a later settings re-rate scales the
        # worker by its dispatched share of THAT value, so a stale
        # node-local setting (or 0, which would make the factor 1.0) can
        # never turn a member share back into the full cluster rate.
        rate_file = self._register_download_rate_file(
            rate_key, bytes_per_second,
            cluster_bytes_per_second=self._download_bandwidth_bytes_per_second(
                cluster_bandwidth_mbps,
            ),
        )
        payload_fields = {
            "model_id": model_id, "revision": revision,
            "parent_pid": os.getpid(), "cache_dir": str(self._hub(drive_id)),
            "files": files, "bytes_per_second": bytes_per_second,
            "token": token,
        }
        if rate_file is not None:
            payload_fields["rate_file"] = str(rate_file)
        payload = json.dumps(payload_fields)
        try:
            completed = subprocess.run(
                [sys.executable, "-m", "sparkdeck.hf_download_worker"],
                input=payload.encode(), stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=str(Path(__file__).resolve().parent.parent),
                check=False, **launch_options,
            )
        finally:
            self._release_download_rate_file(rate_key)
        if completed.returncode != 0:
            raise RuntimeError(
                "Hugging Face download failed; verify repository access, "
                "revision, credentials, and network"
            )

    async def _download_model_process(
        self, model_id: str, revision: str, explicit_token: str | None = None,
        requested_revision: str | None = None, bandwidth_mbps: float | None = None,
        cluster_bandwidth_mbps: float | None = None,
        *, operation_id: str | None = None,
        stall_timeout_seconds: float | None = None,
        stall_poll_seconds: float | None = None,
        stall_retries: int | None = None,
        drive_id: str | None = None,
    ) -> dict[str, Any]:
        model_id = validate_model_id(model_id)
        target_drive = validate_drive_id(drive_id)
        lock_key = f"{target_drive}::{model_id}" if target_drive != DEFAULT_DRIVE_ID else model_id
        lock = self._process_download_locks.setdefault(lock_key, asyncio.Lock())
        # Retain this per-repository reservation through process teardown,
        # including failed stop attempts; another writer must never overlap.
        async with lock:
            async with self._capped_internet_transfer(
                self._download_bandwidth_bytes_per_second(bandwidth_mbps),
            ):
                return await self._supervised_download_model_process(
                    model_id, revision, explicit_token, requested_revision,
                    bandwidth_mbps=bandwidth_mbps,
                    cluster_bandwidth_mbps=cluster_bandwidth_mbps,
                    operation_id=operation_id,
                    stall_timeout_seconds=stall_timeout_seconds,
                    stall_poll_seconds=stall_poll_seconds,
                    stall_retries=stall_retries,
                    drive_id=target_drive,
                )

    def _worker_io_counter(self, pid: int) -> int | None:
        """rchar+wchar of the writer process, when the platform exposes it.

        This attributes bytes to THIS writer: a concurrent pull sharing the
        same cache can neither mask a stall nor fake progress on deployed
        Linux agents, where this is the authoritative signal.
        """
        if not sys.platform.startswith("linux"):
            return None
        totals: dict[str, int] = {}
        try:
            with open(f"/proc/{pid}/io", encoding="ascii") as handle:
                for line in handle:
                    key, _, value = line.partition(":")
                    try:
                        totals[key] = int(value)
                    except ValueError:
                        pass
        except OSError:
            return None
        return totals.get("rchar", 0) + totals.get("wchar", 0)

    def _download_cache_progress(self, model_id: str,
                                 shared: bool,
                                 drive_id: str | None = None) -> tuple[int, int, int]:
        """(total bytes, newest write time, file count) for this download.

        The whole repository is walked, not just blobs/: in no-symlink cache
        mode the finished file lands directly under snapshots/. When no
        per-process IO accounting exists (non-Linux), the cache-wide
        `hub/blobs` and `hub/xet` staging trees join in, since Xet payloads
        may land there instead of the repository; with worker-attributed
        accounting they would only mask stalls from concurrent pulls. The
        newest mtime matters as much as the total too: Xet parallel
        direct-addressed writes can push a blob's logical size to its final
        value while interior ranges are still landing, so logical size alone
        would read as frozen on a healthy pull.
        """
        roots = [self._model_path(model_id, drive_id=drive_id)]
        if shared:
            hub = self._hub(drive_id)
            roots.extend([hub / "blobs", hub / "xet"])
        total = 0
        newest_ns = 0
        count = 0
        for root in roots:
            for dirpath, _directories, filenames in os.walk(root):
                for name in filenames:
                    try:
                        info = os.stat(os.path.join(dirpath, name))
                    except OSError:
                        continue
                    total += info.st_size
                    count += 1
                    newest_ns = max(newest_ns, info.st_mtime_ns)
        return total, newest_ns, count

    async def _watch_download_stall(
        self, model_id: str, pid: int, stall_event: asyncio.Event, *,
        timeout_seconds: float, poll_seconds: float,
        rate_file: Path | None = None, initial_bps: float = 0.0,
        drive_id: str | None = None,
    ) -> None:
        last_progress: tuple[int, int, int] | None = None
        last_io: int | None = None
        last_change = time.monotonic()
        while True:
            await asyncio.sleep(poll_seconds)
            # Re-read the live cap each poll and derive the window from the
            # base timeout every time, so both lowering and raising/removing
            # a mid-pull cap take effect at the next kill decision. The
            # worker throttles from its payload even when the live file was
            # never written or has gone unreadable, so fall back to the
            # dispatched cap rather than treating such a worker as uncapped.
            bps = initial_bps
            if rate_file is not None:
                try:
                    bps = max(float(rate_file.read_text(encoding="utf-8")), 0.0)
                except (OSError, ValueError):
                    pass
            try:
                io_counter = self._worker_io_counter(pid)
                progress = await asyncio.to_thread(
                    self._download_cache_progress, model_id,
                    io_counter is None, drive_id)
            except OSError:
                continue
            # The worker's own rate-file poller keeps rchar creeping even on
            # dead sockets: require the delta to look like network traffic
            # before it counts as progress. The floor stays at the larger of
            # the live and dispatched caps because a worker that started
            # capped keeps its poller thread even after the cap is removed;
            # the window above still tracks the live value.
            io_floor = max(bps, initial_bps)
            io_moved = io_counter is not None and (
                last_io is None or (io_counter != last_io
                                    and io_counter - last_io
                                    >= max(1.0, io_floor * poll_seconds * 0.25)))
            now = time.monotonic()
            if progress != last_progress or io_moved:
                last_progress = progress
                last_io = io_counter
                last_change = now
            elif now - last_change >= _stall_window_seconds(timeout_seconds, bps):
                stall_event.set()
                return

    async def _supervised_download_model_process(
        self, model_id: str, revision: str, explicit_token: str | None = None,
        requested_revision: str | None = None, bandwidth_mbps: float | None = None,
        cluster_bandwidth_mbps: float | None = None,
        *, operation_id: str | None = None,
        stall_timeout_seconds: float | None = None,
        stall_poll_seconds: float | None = None,
        stall_retries: int | None = None,
        drive_id: str | None = None,
    ) -> dict[str, Any]:
        """Run Hub's writer in an owned process; never cancel a writer thread.

        A writer whose CDN sockets die without raising would otherwise block
        forever, so one that stops advancing the cache is killed and
        relaunched up to the retry budget; each relaunch resumes from the
        retained partials.
        """
        model_id = validate_model_id(model_id)
        revision = validate_revision(revision)
        if not _is_commit_sha(revision):
            raise ValueError("download revision must be an immutable Hugging Face commit SHA")
        requested_revision = validate_revision(requested_revision or revision)
        operation_id = str(uuid.UUID(operation_id)) if operation_id else str(uuid.uuid4())
        if self._download_tombstone_error:
            raise RuntimeError("download cancellation registry is unavailable; repair node state before downloading")
        if operation_id in self._canceled_download_ids:
            raise TransferCanceled()
        state = self._download_operations.setdefault(operation_id, {
            "cancel": asyncio.Event(), "done": asyncio.Event(), "active": False,
        })
        if state["active"]:
            raise RuntimeError("download operation is already active")
        if state["cancel"].is_set():
            raise TransferCanceled()
        state["done"].clear()
        state["active"] = True
        timeout = (_DOWNLOAD_STALL_TIMEOUT_SECONDS if stall_timeout_seconds is None
                   else stall_timeout_seconds)
        poll = (_DOWNLOAD_STALL_POLL_SECONDS if stall_poll_seconds is None
                else stall_poll_seconds)
        attempts = 1 + max(0, _DOWNLOAD_STALL_RETRIES if stall_retries is None
                           else stall_retries)
        rate_file = None
        try:
            worker_bps = self._download_bandwidth_bytes_per_second(bandwidth_mbps)
            # Share of the dispatched CLUSTER cap (see the selective worker
            # above): the re-rate scales by the controller's value, never
            # this node's possibly stale local setting. One rate file spans
            # every relaunch, so a settings re-rate steers the replacement
            # writer too.
            rate_file = self._register_download_rate_file(
                operation_id, worker_bps,
                cluster_bytes_per_second=(
                    self._download_bandwidth_bytes_per_second(
                        cluster_bandwidth_mbps)
                ),
            )
            for attempt in range(attempts):
                try:
                    return await self._run_supervised_download_attempt(
                        model_id, revision, explicit_token, requested_revision,
                        state, worker_bps=worker_bps, rate_file=rate_file,
                        stall_timeout_seconds=timeout, stall_poll_seconds=poll,
                        drive_id=drive_id,
                    )
                except DownloadStalled:
                    if state["cancel"].is_set():
                        raise TransferCanceled()
                    if attempt + 1 >= attempts:
                        raise RuntimeError(
                            "Hugging Face download stalled: the writer made no "
                            f"cache progress for {timeout:.0f}s across "
                            f"{attempts} attempts; retry the download"
                        )
                    backoff = _DOWNLOAD_STALL_BACKOFF_SECONDS[min(
                        attempt, len(_DOWNLOAD_STALL_BACKOFF_SECONDS) - 1)]
                    try:
                        await asyncio.wait_for(state["cancel"].wait(), backoff)
                    except asyncio.TimeoutError:
                        continue
                    raise TransferCanceled()
        finally:
            if rate_file is not None:
                self._release_download_rate_file(operation_id)
            state["active"] = False
            state["done"].set()

    async def _run_supervised_download_attempt(
        self, model_id: str, revision: str, explicit_token: str | None,
        requested_revision: str, state: dict[str, Any], *,
        worker_bps: float, rate_file: Path | None,
        stall_timeout_seconds: float, stall_poll_seconds: float,
        drive_id: str | None = None,
    ) -> dict[str, Any]:
        target_drive = validate_drive_id(drive_id)
        process = None
        completion = None
        watch_tasks: list[asyncio.Task] = []
        try:
            if state["cancel"].is_set():
                raise TransferCanceled()
            await asyncio.to_thread(
                self._reclaim_if_foreign, self._model_path(model_id, drive_id=target_drive),
            )
            if state["cancel"].is_set():
                raise TransferCanceled()
            launch_options = ({"creationflags": subprocess.CREATE_NO_WINDOW}
                              if os.name == "nt" else {"start_new_session": True})
            launch = asyncio.create_task(asyncio.create_subprocess_exec(
                sys.executable, "-m", "sparkdeck.hf_download_worker",
                cwd=str(Path(__file__).resolve().parent.parent),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL, **launch_options,
            ))
            try:
                process = await asyncio.shield(launch)
            except asyncio.CancelledError:
                # Capture the handle even if cancellation races spawn, then
                # propagate cancellation through cleanup rather than starting
                # a long download after swallowing the request cancellation.
                process = await self._await_uncancelable(launch)
                state["cancel"].set()
                raise
            target_hub = self._hub(target_drive)
            target_hub.mkdir(parents=True, exist_ok=True)
            payload_fields = {
                "model_id": model_id, "revision": revision,
                "parent_pid": os.getpid(),
                "cache_dir": str(target_hub),
                "bytes_per_second": worker_bps,
                "token": (explicit_token if explicit_token is not None
                          else self._token_provider() or ""),
            }
            if rate_file is not None:
                payload_fields["rate_file"] = str(rate_file)
            payload = json.dumps(payload_fields)
            completion = asyncio.create_task(process.communicate(payload.encode()))
            stall_event = asyncio.Event()
            watch_tasks = [
                asyncio.create_task(state["cancel"].wait()),
                asyncio.create_task(stall_event.wait()),
                asyncio.create_task(self._watch_download_stall(
                    model_id, process.pid, stall_event,
                    timeout_seconds=stall_timeout_seconds,
                    poll_seconds=stall_poll_seconds,
                    rate_file=rate_file, initial_bps=worker_bps,
                    drive_id=target_drive,
                )),
            ]
            await asyncio.wait({completion, *watch_tasks},
                              return_when=asyncio.FIRST_COMPLETED)
            if state["cancel"].is_set():
                await self._stop_download_process(process)
                await completion
                raise TransferCanceled()
            # A worker that finished in the same event-loop iteration as the
            # stall fired has genuinely completed: prefer its result over a
            # pointless relaunch.
            if completion.done() or not stall_event.is_set():
                await completion
                if process.returncode != 0:
                    raise RuntimeError("Hugging Face download failed; verify repository access, revision, credentials, and network")
                (self._model_path(model_id, drive_id=target_drive) / "snapshots" / revision / _SELECTIVE_SNAPSHOT_MARKER).unlink(missing_ok=True)
                self._write_revision_ref(model_id, requested_revision, revision, drive_id=target_drive)
                inventory = await asyncio.to_thread(self.inventory, target_drive)
                model = next((item for item in inventory if item.get("model_id") == model_id
                              and self._has_revision(item, revision, requested_revision)), None)
                if model is None:
                    raise RuntimeError("download finished without a complete requested revision")
                return {"ok": True, "model_id": model_id, "revision": revision,
                        "drive_id": target_drive,
                        "size_bytes": _nonnegative_int(model.get("size_bytes"))}
            # A dead CDN socket never raises. The finally block reaps this
            # writer (retrying a stop that transiently fails to confirm
            # exit) before the exception reaches the retry loop, so a
            # relaunch can never overlap a surviving writer; the next
            # attempt resumes from the retained partials.
            raise DownloadStalled()
        finally:
            for task in watch_tasks:
                task.cancel()
            if watch_tasks:
                # Drain the watcher before the reservation can be released: a
                # second cancellation here must not leave the attempt
                # teardown half-done with the writer still running.
                await self._await_uncancelable(
                    asyncio.gather(*watch_tasks, return_exceptions=True))
            async def finish_writer():
                while process is not None and process.returncode is None:
                    try:
                        await self._stop_download_process(process)
                    except Exception:
                        # An endpoint may time out, but the supervisor
                        # keeps the model reservation until actual exit.
                        state["stop_error"] = "download worker has not confirmed exit"
                        await asyncio.sleep(1)
                state.pop("stop_error", None)

            try:
                await self._await_uncancelable(finish_writer())
                if completion is not None:
                    await self._await_uncancelable(completion)
            except Exception as exc:
                state["stop_error"] = str(exc)
                raise

    @_transfer_operation
    async def download_model_files_checked(
        self, model_id: str, revision: str, filenames: list[str],
        explicit_token: str | None = None,
        requested_revision: str | None = None,
        bandwidth_mbps: float | None = None,
        cluster_bandwidth_mbps: float | None = None,
        drive_id: str | None = None,
    ) -> dict[str, Any]:
        """Download an exact subset of one immutable Hub revision.

        Selective snapshots remain explicitly partial so the normal model
        preparation path cannot mistake one GGUF quantization for a complete
        repository and skip a later unrestricted download.
        """
        model_id = validate_model_id(model_id)
        revision = validate_revision(revision)
        target_drive = validate_drive_id(drive_id)
        if not _is_commit_sha(revision):
            raise ValueError("download revision must be an immutable Hugging Face commit SHA")
        requested_revision = validate_revision(requested_revision or revision)
        selected = list(dict.fromkeys(
            _validate_repo_relative_file(filename) for filename in filenames
        ))
        if not selected:
            raise ValueError("at least one repository file must be selected")
        token = str(
            explicit_token if explicit_token is not None else self._token_provider() or ""
        ).strip()

        def inspect() -> tuple[dict[str, int], list[str], dict[str, str]]:
            try:
                from huggingface_hub import HfApi
            except ImportError as exc:
                raise RuntimeError(
                    "huggingface-hub is required to download model weights"
                ) from exc
            try:
                info = HfApi(token=token or None).model_info(
                    model_id, revision=revision, files_metadata=True,
                )
                resolved_value = getattr(info, "sha", None)
                if (
                    not isinstance(resolved_value, str)
                    or resolved_value.strip().lower() != revision.lower()
                ):
                    raise RuntimeError(
                        "Hugging Face did not report the requested immutable revision"
                    )
                repository_files: list[str] = []
                sizes: dict[str, int] = {}
                blob_keys: dict[str, str] = {}
                for sibling in list(getattr(info, "siblings", None) or []):
                    filename = getattr(sibling, "rfilename", None)
                    if not isinstance(filename, str):
                        continue
                    repository_files.append(filename)
                    if filename not in selected:
                        continue
                    size = getattr(sibling, "size", None)
                    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                        raise RuntimeError(
                            "Hugging Face did not report complete selected file sizes"
                        )
                    sizes[filename] = size
                    lfs = getattr(sibling, "lfs", None)
                    if lfs is not None:
                        cache_key = getattr(lfs, "sha256", None)
                        if (
                            isinstance(cache_key, str)
                            and re.fullmatch(r"[0-9a-fA-F]{64}", cache_key)
                        ):
                            blob_keys[filename] = cache_key.lower()
                    else:
                        cache_key = getattr(sibling, "blob_id", None)
                        if (
                            isinstance(cache_key, str)
                            and _HUB_BLOB_KEY.fullmatch(cache_key)
                        ):
                            blob_keys[filename] = cache_key.lower()
                missing = [filename for filename in selected if filename not in sizes]
                if missing:
                    raise RuntimeError(
                        "Hugging Face did not report every selected repository file"
                    )
                return sizes, repository_files, blob_keys
            except Exception as exc:
                if isinstance(exc, RuntimeError):
                    raise
                raise RuntimeError(
                    "could not inspect Hugging Face model; verify repository access, revision, credentials, and network"
                ) from exc

        sizes, repository_files, blob_keys = await asyncio.to_thread(inspect)

        def download_selected() -> dict[str, Any]:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise RuntimeError(
                    "huggingface-hub is required to download model weights"
                ) from exc
            # A capped subset is fetched by the download worker subprocess,
            # whose socket throttle is scoped to that process; an unlimited
            # subset downloads here exactly as before.
            bytes_per_second = self._download_bandwidth_bytes_per_second(bandwidth_mbps)
            lock_key = f"{target_drive}::{model_id}" if target_drive != DEFAULT_DRIVE_ID else model_id
            with self._download_locks_guard:
                download_lock = self._download_locks.setdefault(lock_key, threading.Lock())
            with download_lock:
                target_hub = self._hub(target_drive)
                target_hub.mkdir(parents=True, exist_ok=True)
                repository = self._model_path(model_id, drive_id=target_drive)
                # Same ownership repair as the full-snapshot download: Hub
                # writes must not collide with root-written cache entries.
                self._reclaim_if_foreign(repository)
                snapshot = repository / "snapshots" / revision
                repository_complete = bool(repository_files) and all(
                    _safe_cached_snapshot_file(repository, revision, filename) is not None
                    for filename in repository_files
                )
                missing = [
                    filename for filename in selected
                    if _safe_cached_snapshot_file(repository, revision, filename) is None
                ]
                if missing:
                    expected_bytes = sum(sizes[filename] for filename in missing)
                    cached_bytes = sum(
                        _safe_incomplete_blob_bytes(
                            repository, blob_keys.get(filename), sizes[filename],
                        )
                        for filename in missing
                    )
                    free_bytes = self.free_bytes(target_drive)
                    required = download_required_free_bytes(
                        expected_bytes, cached_bytes,
                    )
                    if free_bytes is None:
                        raise RuntimeError(
                            "download node did not report free cache capacity"
                        )
                    if free_bytes < required:
                        raise RuntimeError(
                            f"download node has insufficient free cache space "
                            f"({free_bytes} bytes available; {required} bytes required)"
                        )
                marker = snapshot / _SELECTIVE_SNAPSHOT_MARKER
                if repository_complete:
                    marker.unlink(missing_ok=True)
                else:
                    _ensure_safe_snapshot_directory(repository, revision)
                    if marker.is_symlink() or (
                        marker.exists() and not marker.is_file()
                    ):
                        raise RuntimeError(
                            "Hugging Face selective snapshot marker is not safe"
                        )
                    existing_files = _selective_files_by_revision(
                        repository, _snapshot_files_by_revision(repository),
                    ).get(revision, [])
                    marker.write_text(
                        json.dumps(
                            {"files": list(dict.fromkeys((*existing_files, *selected)))},
                            separators=(",", ":"),
                        ),
                        encoding="utf-8",
                    )
                if missing:
                    try:
                        if bytes_per_second > 0:
                            selective_kwargs: dict[str, Any] = {
                                "cluster_bandwidth_mbps": cluster_bandwidth_mbps,
                            }
                            if target_drive != DEFAULT_DRIVE_ID:
                                selective_kwargs["drive_id"] = target_drive
                            self._run_selective_download_process(
                                model_id, revision, missing, token,
                                bytes_per_second,
                                **selective_kwargs,
                            )
                        else:
                            for filename in missing:
                                hf_hub_download(
                                    repo_id=model_id,
                                    filename=filename,
                                    revision=revision,
                                    cache_dir=str(target_hub),
                                    token=token or None,
                                )
                    except Exception as exc:
                        raise RuntimeError(
                            "Hugging Face download failed; verify repository access, revision, credentials, and network"
                        ) from exc
                if any(
                    _safe_cached_snapshot_file(repository, revision, filename) is None
                    for filename in selected
                ):
                    raise RuntimeError(
                        "download finished without every selected repository file"
                    )
                if repository_files and all(
                    _safe_cached_snapshot_file(repository, revision, filename) is not None
                    for filename in repository_files
                ):
                    marker.unlink(missing_ok=True)
                self._write_revision_ref(
                    model_id, requested_revision, revision, drive_id=target_drive,
                )
                return {
                    "ok": True,
                    "model_id": model_id,
                    "revision": revision,
                    "drive_id": target_drive,
                    "size_bytes": sum(sizes.values()),
                    "files": selected,
                }

        async with self._capped_internet_transfer(
            self._download_bandwidth_bytes_per_second(bandwidth_mbps),
        ):
            return await self._await_uncancelable(
                asyncio.to_thread(download_selected),
            )

    def has_model_files(
        self, model_id: str, revision: str, filenames: list[str],
        drive_id: str | None = None,
    ) -> dict[str, Any]:
        """Report which selected files of one revision are already cached.

        A pure local filesystem check so the controller can decide between
        transferring an existing copy and seeding a fresh Hub download
        without touching the network. When ``drive_id`` is omitted, scans all
        configured drives and prefers a drive that holds the complete file set.
        """
        model_id = validate_model_id(model_id)
        revision = validate_revision(revision)
        selected = list(dict.fromkeys(
            _validate_repo_relative_file(filename) for filename in filenames
        ))
        if not selected:
            raise ValueError("at least one repository file must be selected")
        candidate_drives = (
            [find_drive(self.configured_drives(), drive_id)]
            if drive_id is not None
            else self.configured_drives()
        )
        best: dict[str, Any] | None = None
        for drive in candidate_drives:
            repository = self._model_path(model_id, drive_id=drive.id)
            present = [
                filename for filename in selected
                if _safe_cached_snapshot_file(repository, revision, filename) is not None
            ]
            result = {
                "model_id": model_id,
                "revision": revision,
                "drive_id": drive.id,
                "present_files": present,
                "missing_files": [
                    filename for filename in selected if filename not in present
                ],
                "complete": not any(filename not in present for filename in selected),
            }
            if result["complete"]:
                return result
            if best is None or len(present) > len(best["present_files"]):
                best = result
        assert best is not None
        return best

    def download_model(
        self, model_id: str, revision: str = "main", explicit_token: str | None = None,
        requested_revision: str | None = None,
        drive_id: str | None = None,
    ) -> dict[str, Any]:
        """Resume a Hub snapshot into the specified (or primary) cache drive."""
        model_id = validate_model_id(model_id)
        revision = validate_revision(revision)
        target_drive = validate_drive_id(drive_id)
        requested_revision = validate_revision(requested_revision or revision)
        token = str(
            explicit_token if explicit_token is not None else self._token_provider() or ""
        ).strip()
        existing = next((
            item for item in self.inventory(target_drive)
            if item.get("model_id") == model_id
            and self._has_revision(item, revision, requested_revision)
        ), None)
        if existing is not None:
            return {
                "ok": True, "model_id": model_id, "revision": revision,
                "drive_id": target_drive,
                "size_bytes": _nonnegative_int(existing.get("size_bytes")),
            }
        try:
            _enable_hf_xet_high_performance()
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise RuntimeError("huggingface-hub is required to download model weights") from exc
        try:
            lock_key = f"{target_drive}::{model_id}" if target_drive != DEFAULT_DRIVE_ID else model_id
            with self._download_locks_guard:
                download_lock = self._download_locks.setdefault(lock_key, threading.Lock())
            # snapshot_download uses resumable temporary blobs and Hub file
            # locks. This additional per-process lock makes controller retries
            # idempotent when an earlier HTTP request is still unwinding.
            with download_lock:
                target_hub = self._hub(target_drive)
                target_hub.mkdir(parents=True, exist_ok=True)
                # A previously served repository holds root-written hub
                # metadata the unprivileged download cannot replace.
                self._reclaim_if_foreign(self._model_path(model_id, drive_id=target_drive))
                snapshot_download(
                    repo_id=model_id,
                    revision=revision,
                    cache_dir=str(target_hub),
                    token=token or None,
                )
                (
                    self._model_path(model_id, drive_id=target_drive) / "snapshots" / revision
                    / _SELECTIVE_SNAPSHOT_MARKER
                ).unlink(missing_ok=True)
                self._write_revision_ref(
                    model_id, requested_revision, revision, drive_id=target_drive,
                )
        except Exception as exc:
            raise RuntimeError(
                "Hugging Face download failed; verify repository access, revision, credentials, and network"
            ) from exc
        model = next((
            item for item in self.inventory(target_drive)
            if item.get("model_id") == model_id
            and self._has_revision(item, revision, requested_revision)
        ), None)
        if model is None:
            raise RuntimeError("download finished without a complete requested revision")
        return {
            "ok": True, "model_id": model_id, "revision": revision,
            "drive_id": target_drive,
            "size_bytes": _nonnegative_int(model.get("size_bytes")),
        }

    def free_bytes(self, drive_id: str | None = None) -> int | None:
        """Free space on the filesystem hosting the requested cache hub.

        Measured at the hub path rather than "/" because the cache commonly
        lives on its own mount; None means the reading is unavailable.
        Secondary drives fail closed when unmounted rather than walking up to
        a parent filesystem.
        """
        try:
            target = validate_drive_id(drive_id)
            if target == DEFAULT_DRIVE_ID:
                return _local_free_bytes(self._hub(target))
            drive = find_drive(self.configured_drives(), target)
            if not is_drive_available(drive):
                return None
            free_size, _ = drive_usage(
                drive.hub_path.expanduser().resolve(),
                allow_parent_fallback=False,
            )
            return free_size
        except (OSError, RuntimeError, LookupError):
            return None

    def total_bytes(self, drive_id: str | None = None) -> int | None:
        """Total capacity of the filesystem hosting the requested cache hub."""
        try:
            target = validate_drive_id(drive_id)
            if target == DEFAULT_DRIVE_ID:
                _, total = drive_usage(self._hub(target))
                return total
            drive = find_drive(self.configured_drives(), target)
            if not is_drive_available(drive):
                return None
            _, total = drive_usage(
                drive.hub_path.expanduser().resolve(),
                allow_parent_fallback=False,
            )
            return total
        except (OSError, RuntimeError, LookupError):
            return None

    def drives_inventory(self) -> list[dict[str, Any]]:
        """Inventory every configured drive on this node (path-free)."""
        configured = self.configured_drives()
        fs_groups = drive_fs_group_map(configured)
        result: list[dict[str, Any]] = []
        for drive in configured:
            if not is_drive_available(drive):
                result.append({
                    "id": drive.id,
                    "label": drive.label,
                    "is_primary": drive.is_primary,
                    "available": False,
                    "fs_group": fs_groups.get(drive.id),
                    "free_size": None,
                    "total_size": None,
                    "models": [],
                })
                continue
            hub = (
                self._hub(DEFAULT_DRIVE_ID)
                if drive.is_primary
                else drive.hub_path.expanduser().resolve()
            )
            models = self._inventory_hub(
                hub,
                drive_id=drive.id,
                drive_label=drive.label,
                include_external=drive.is_primary,
            )
            free_size, total_size = drive_usage(
                hub, allow_parent_fallback=drive.is_primary,
            )
            result.append({
                "id": drive.id,
                "label": drive.label,
                "is_primary": drive.is_primary,
                "available": True,
                "fs_group": fs_groups.get(drive.id),
                "free_size": free_size,
                "total_size": total_size,
                "models": models,
            })
        return result

    def inventory(self, drive_id: str | None = None) -> list[dict[str, Any]]:
        if drive_id is not None:
            drive = find_drive(self.configured_drives(), drive_id)
            if not is_drive_available(drive):
                return []
            hub = (
                self._hub(DEFAULT_DRIVE_ID)
                if drive.is_primary
                else drive.hub_path.expanduser().resolve()
            )
            return self._inventory_hub(
                hub,
                drive_id=drive.id,
                drive_label=drive.label,
                include_external=drive.is_primary,
            )
        drives = self.configured_drives()
        if len(drives) == 1:
            primary = drives[0]
            return self._inventory_hub(
                self._hub(primary.id),
                drive_id=primary.id,
                drive_label=primary.label,
                include_external=True,
            )
        # Aggregate across all configured drives for backward-compatible
        # node-level callers: prefer a complete copy over a partial one, and
        # primary over secondary when both are complete. Record all drives
        # holding the model in ``drive_ids``.
        aggregated: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for drive in drives:
            if not is_drive_available(drive):
                continue
            hub = (
                self._hub(DEFAULT_DRIVE_ID)
                if drive.is_primary
                else drive.hub_path.expanduser().resolve()
            )
            for model in self._inventory_hub(
                hub,
                drive_id=drive.id,
                drive_label=drive.label,
                include_external=drive.is_primary,
            ):
                mid = model["model_id"]
                existing = aggregated.get(mid)
                if existing is None:
                    entry = dict(model)
                    entry["drive_ids"] = [drive.id]
                    aggregated[mid] = entry
                    order.append(mid)
                else:
                    drive_ids = list(existing.get("drive_ids") or [existing.get("drive_id") or DEFAULT_DRIVE_ID])
                    if drive.id not in drive_ids:
                        drive_ids.append(drive.id)
                    if existing.get("partial") and not model.get("partial"):
                        entry = dict(model)
                        entry["drive_ids"] = drive_ids
                        aggregated[mid] = entry
                    else:
                        existing["drive_ids"] = drive_ids
        return [aggregated[mid] for mid in order]

    def _inventory_hub(
        self,
        hub: Path,
        *,
        drive_id: str = DEFAULT_DRIVE_ID,
        drive_label: str = DEFAULT_DRIVE_LABEL,
        include_external: bool = True,
    ) -> list[dict[str, Any]]:
        if not hub.is_dir():
            if not include_external:
                return []
            return _external_comfyui_inventory(self._external_model_roots_provider())
        try:
            hub_device: int | None = os.stat(hub).st_dev or None
        except OSError:
            hub_device = None
        # Node-wide (device, inode) set: a payload shared by several
        # repositories (two facades over one staging tree, cache-wide
        # hardlinks) must charge the cache mount's capacity only once.
        cache_mount_file_keys: set[tuple[int, int]] = set()
        models = []
        for repository in sorted(hub.glob("models--*--*")):
            if not repository.is_dir() or repository.is_symlink():
                continue
            encoded = repository.name.removeprefix("models--")
            parts = encoded.split("--")
            if len(parts) != 2:
                continue
            try:
                model_id = validate_model_id(f"{parts[0]}/{parts[1]}")
            except ValueError:
                continue
            snapshot_revisions = _complete_snapshot_revisions(repository)
            partial = not bool(snapshot_revisions)
            incomplete_revisions = _safe_incomplete_snapshot_revisions(
                repository, set(snapshot_revisions),
            )
            size_bytes = 0
            incomplete_size_bytes = 0
            file_count = 0
            transfer_entry_count = 1
            last_modified = 0.0
            # size_bytes above stays the export/wire accounting (lstat). The
            # fields below report the distinct bytes that actually exist on
            # this node: each symlink is followed once and every regular file
            # counts once per (device, inode), so hardlinked snapshot entries
            # are not double-counted and a symlink facade over real weights
            # (for example a /models staging tree) is not reported as only
            # its link bytes.
            resolved_repository = repository.resolve()
            resolved_size_bytes = 0
            resolved_mounted_bytes = 0
            counted_file_keys: set[tuple[int, int]] = set()
            symlink_file_count = 0
            dangling_file_count = 0
            plain_file_count = 0
            linked_outside_cache = False
            payload_truncated = False
            for root, directories, files in os.walk(repository, followlinks=False):
                if Path(root) == repository:
                    # Match export's exclusion before counting entries/bytes:
                    # API listing caches consume neither wire nor staging space.
                    directories[:] = [name for name in directories if name != "trees"]
                transfer_entry_count += len(directories) + len(files)
                kept_directories = []
                for name in directories:
                    source = Path(root) / name
                    if source.is_symlink():
                        # Export preserves directory links that stay inside the
                        # repository (it rejects only escaping links), so flag
                        # containment here rather than every directory link.
                        try:
                            target = os.path.realpath(source)
                            escaped = not Path(target).is_relative_to(
                                resolved_repository,
                            )
                        except OSError:
                            escaped = True
                            target = ""
                        if escaped:
                            linked_outside_cache = True
                            # The walk never descends a directory link, so the
                            # payload below an external directory target would
                            # go uncounted without this charge.
                            if target and os.path.isdir(target):
                                added, mounted, cut_short = (
                                    _external_directory_payload(
                                        Path(target), hub_device,
                                        counted_file_keys, cache_mount_file_keys,
                                    )
                                )
                                resolved_size_bytes += added
                                resolved_mounted_bytes += mounted
                                if cut_short:
                                    payload_truncated = True
                        elif target and not os.path.isdir(target):
                            # Contained but broken: a transfer would recreate
                            # the dangling link at the receiving node.
                            dangling_file_count += 1
                    else:
                        kept_directories.append(name)
                directories[:] = kept_directories
                for name in files:
                    link = Path(root) / name
                    try:
                        entry_stat = link.lstat()
                    except OSError:
                        continue
                    size_bytes += entry_stat.st_size
                    if (
                        name.endswith(".incomplete")
                        and name != _SELECTIVE_SNAPSHOT_MARKER
                    ):
                        incomplete_size_bytes += entry_stat.st_size
                    file_count += 1
                    last_modified = max(last_modified, entry_stat.st_mtime)
                    if stat.S_ISLNK(entry_stat.st_mode):
                        symlink_file_count += 1
                        try:
                            target_stat = os.stat(link)
                            target = os.path.realpath(link)
                        except OSError:
                            dangling_file_count += 1
                            continue
                        if not stat.S_ISREG(target_stat.st_mode):
                            dangling_file_count += 1
                            continue
                        added = _count_distinct_file_bytes(
                            target_stat, counted_file_keys,
                        )
                        resolved_size_bytes += added
                        resolved_mounted_bytes += _charge_mount_bytes(
                            target_stat, added, hub_device, cache_mount_file_keys,
                        )
                        if not Path(target).is_relative_to(resolved_repository):
                            linked_outside_cache = True
                    elif stat.S_ISREG(entry_stat.st_mode):
                        plain_file_count += 1
                        added = _count_distinct_file_bytes(
                            entry_stat, counted_file_keys,
                        )
                        resolved_size_bytes += added
                        resolved_mounted_bytes += _charge_mount_bytes(
                            entry_stat, added, hub_device, cache_mount_file_keys,
                        )
            incomplete_revision_bytes = _incomplete_snapshot_reusable_bytes(
                repository, set(snapshot_revisions), incomplete_revisions,
            )
            if len(incomplete_revisions) == 1:
                only_revision = next(iter(incomplete_revisions))
                incomplete_revision_bytes[only_revision] = (
                    incomplete_revision_bytes.get(only_revision, 0)
                    + incomplete_size_bytes
                )
            revisions = set(snapshot_revisions)
            revision_refs: dict[str, str] = {}
            partial_revision_refs: dict[str, str] = {}
            refs_root = repository / "refs"
            if refs_root.is_dir() and not refs_root.is_symlink():
                for ref in refs_root.rglob("*"):
                    try:
                        if not ref.is_file() or ref.is_symlink() or ref.stat().st_size > 4096:
                            continue
                        target = ref.read_text(encoding="utf-8").strip()
                        if target in snapshot_revisions:
                            ref_name = ref.relative_to(refs_root).as_posix()
                            revisions.add(ref_name)
                            revision_refs[ref_name] = target
                        elif target in incomplete_revisions:
                            ref_name = ref.relative_to(refs_root).as_posix()
                            partial_revision_refs[ref_name] = target
                    except (OSError, UnicodeError, ValueError):
                        continue
            partial_revision = None
            if len(incomplete_revisions) == 1:
                incomplete_revision = next(iter(incomplete_revisions))
                aliases = sorted(
                    name for name, target in partial_revision_refs.items()
                    if target == incomplete_revision
                )
                partial_revision = aliases[0] if aliases else incomplete_revision
            snapshot_files = _snapshot_files_by_revision(repository)
            quantizations: set[str] = set()
            for files in snapshot_files.values():
                for filename in files:
                    folded_filename = filename.replace("\\", "/").casefold()
                    if (
                        not folded_filename.endswith(".gguf")
                        or "mmproj" in folded_filename
                        or folded_filename.startswith("mtp/")
                        or "/mtp-" in folded_filename
                    ):
                        continue
                    if quantization := quantization_from_text(filename):
                        quantizations.add(quantization)
            selective_files = _selective_files_by_revision(
                repository, snapshot_files,
            )
            model = {
                "model_id": model_id,
                "size_bytes": size_bytes,
                "resolved_size_bytes": resolved_size_bytes,
                # Resolved payload occupying the cache mount's own filesystem
                # after node-wide (device, inode) deduplication, so the
                # capacity bar stays honest even when repositories share one
                # staging payload. Off-mount bytes are excluded.
                "cache_mount_size_bytes": resolved_mounted_bytes,
                "symlink_file_count": symlink_file_count,
                "dangling_file_count": dangling_file_count,
                # Regular (non-link) file entries: tells a pure link facade
                # from a mixed repository whose local files also sit in the
                # cache and would be removed by a delete.
                "plain_file_count": plain_file_count,
                "linked_outside_cache": linked_outside_cache,
                "file_count": file_count,
                "transfer_entry_count": transfer_entry_count,
                "snapshot_files": snapshot_files,
                "quantizations": sorted(quantizations),
                "partial": partial,
                "has_partial_download": (
                    partial or bool(incomplete_revisions)
                ),
                "partial_size_bytes": (
                    size_bytes if partial else sum(incomplete_revision_bytes.values())
                ),
                "partial_revision_size_bytes": incomplete_revision_bytes,
                "partial_revisions": sorted(incomplete_revisions),
                "partial_revision_refs": partial_revision_refs,
                "revision": partial_revision,
                "revisions": sorted(revisions),
                "revision_refs": revision_refs,
                "last_modified": (
                    datetime.fromtimestamp(last_modified, timezone.utc).isoformat()
                    if last_modified else None
                ),
            }
            if selective_files:
                model["selective_files_by_revision"] = selective_files
            if payload_truncated:
                # An external directory traversal hit the entry cap, so the
                # resolved sizes are a lower bound, not an exact payload size.
                model["resolved_size_truncated"] = True
            if (
                transfer_entry_count > _FILE_STREAM_MAX_ENTRIES
                or linked_outside_cache
                or dangling_file_count
            ):
                # Export only sends bytes the receiving node can use: links to
                # payloads outside the repository (or to nothing) would arrive
                # as dangling entries, so such caches are not transferable.
                model["transferable"] = False
            # A SentenceTransformers repository is served through
            # /v1/embeddings. The marker is evaluated here, on the node that
            # holds the files, and is path-free so inventory responses keep
            # cache locations agent-private.
            embedding = embedding_descriptor(repository, snapshot_revisions)
            if embedding is not None:
                model["embedding"] = embedding.public()
            model["drive_id"] = drive_id
            model["drive_label"] = drive_label
            models.append(model)
        if not include_external:
            return models
        external_models = _external_comfyui_inventory(
            self._external_model_roots_provider()
        )
        model_indexes = {
            model["model_id"]: index for index, model in enumerate(models)
        }
        for external in external_models:
            index = model_indexes.get(external["model_id"])
            if index is None:
                model_indexes[external["model_id"]] = len(models)
                models.append(external)
            elif models[index].get("partial"):
                # A usable external installation is authoritative for runtime
                # availability even if the same repository also has resumable
                # Hugging Face cache residue on this node.
                models[index] = {
                    **external,
                    "size_bytes": external["size_bytes"] + models[index]["size_bytes"],
                    "file_count": external["file_count"] + models[index]["file_count"],
                    "has_partial_download": True,
                    "partial_size_bytes": models[index]["partial_size_bytes"],
                    "partial_revision_size_bytes": models[index][
                        "partial_revision_size_bytes"
                    ],
                    "partial_revisions": models[index]["partial_revisions"],
                    "partial_revision_refs": models[index]["partial_revision_refs"],
                }
        return models

    def model_info(self, model_id: str, drive_id: str | None = None) -> dict[str, Any]:
        model_id = validate_model_id(model_id)
        model = next(
            (item for item in self.inventory(drive_id) if item["model_id"] == model_id),
            None,
        )
        if model is None:
            raise LookupError("cached model not found")
        return model

    def embedding_snapshot(
        self, model_id: str, revision: str | None = None,
    ) -> CachedEmbedding | None:
        """Resolve one cached model into the snapshot an embedding worker loads.

        Scans all configured drives (primary first) so embedding models stored
        on secondary drives resolve without copying.
        """
        validated = validate_model_id(model_id)
        for drive in self.configured_drives():
            repository = self._model_path(validated, drive_id=drive.id)
            revisions = _complete_snapshot_revisions(repository)
            if revision is not None:
                revisions = {revision} if revision in revisions else set()
            descriptor = embedding_descriptor(repository, revisions)
            if descriptor is not None:
                return descriptor
        return None

    def export_model(
        self, model_id: str, drive_id: str | None = None,
    ) -> AsyncIterator[bytes]:
        model_id = validate_model_id(model_id)
        source_drive = validate_drive_id(drive_id)
        repository = self._model_path(model_id, drive_id=source_drive)
        external_files: dict[str, Path] | None = None
        if (
            not repository.is_dir() or repository.is_symlink()
            or not _is_complete_repository(repository)
        ):
            # Fall back to an externally managed ComfyUI install on the primary
            # drive: its files stream as a synthetic Hugging Face cache so the
            # target imports a normal SparkDeck-managed copy. Re-resolved on
            # every export.
            if source_drive == DEFAULT_DRIVE_ID:
                external_files = _external_comfyui_bundle_files(
                    self._external_model_roots_provider(), model_id,
                )
            if external_files is None:
                raise LookupError("cached model not found")
        self._reserve_stream(model_id)
        return _TrackedExport(
            self, model_id, self._export_file_stream(
                lambda: self._whole_model_stream_entries(repository, external_files),
            ),
        )

    @staticmethod
    def _whole_model_stream_entries(
        repository: Path, external_files: dict[str, Path] | None,
    ) -> list[dict[str, Any]]:
        """Collect stream entries in the producer thread, off the event loop."""
        entries: list[dict[str, Any]] = []
        if external_files is None:
            hardlinks: dict[tuple[int, int], PurePosixPath] = {}
            entries.append({"path": repository.name, "type": "directory"})
            for root, directories, files in os.walk(repository, followlinks=False):
                directories.sort()
                files.sort()
                root_path = Path(root)
                if root_path == repository:
                    # Hub's trees/ is a disposable API listing cache, not model
                    # data. Container-created listings may be root-only and
                    # must not abort a completed weights copy at its very end.
                    directories[:] = [name for name in directories if name != "trees"]
                for name in list(directories):
                    source = root_path / name
                    relative = source.relative_to(repository).as_posix()
                    entries.append(_file_stream_path_entry(
                        source, f"{repository.name}/{relative}", repository,
                        hardlinks,
                    ))
                    if source.is_symlink():
                        directories.remove(name)
                for name in files:
                    source = root_path / name
                    relative = source.relative_to(repository).as_posix()
                    entries.append(_file_stream_path_entry(
                        source, f"{repository.name}/{relative}", repository,
                        hardlinks,
                    ))
        else:
            root = repository.name
            snapshot = f"{root}/snapshots/{_EXTERNAL_PSEUDO_REVISION}"
            entries.extend([
                {"path": root, "type": "directory"},
                {"path": f"{root}/snapshots", "type": "directory"},
                {"path": snapshot, "type": "directory"},
            ])
            directories: set[str] = set()
            for relative in external_files:
                parts = PurePosixPath(relative).parts
                for depth in range(1, len(parts)):
                    directory = "/".join(parts[:depth])
                    if directory not in directories:
                        directories.add(directory)
                        entries.append({
                            "path": f"{snapshot}/{directory}", "type": "directory",
                        })
            for relative, source in external_files.items():
                entries.append(_file_stream_path_entry(
                    source, f"{snapshot}/{relative}",
                ))
            entries.extend([
                {
                    "path": f"{snapshot}/{_EXTERNAL_SNAPSHOT_MARKER}",
                    "type": "file", "size": len(_EXTERNAL_MARKER_CONTENT),
                    "mode": 0o644,
                    "content": _EXTERNAL_MARKER_CONTENT,
                },
                {"path": f"{root}/refs", "type": "directory"},
                {
                    "path": f"{root}/refs/main", "type": "file",
                    "size": len(_EXTERNAL_PSEUDO_REVISION.encode("utf-8")),
                    "mode": 0o644,
                    "content": _EXTERNAL_PSEUDO_REVISION.encode("utf-8"),
                },
            ])
        return _validate_file_stream_entry_budget(entries)

    @staticmethod
    async def _export_file_stream(
        entries: list[dict[str, Any]] | Callable[[], list[dict[str, Any]]],
    ) -> AsyncIterator[bytes]:
        """Stream file metadata and raw payload bytes directly."""
        chunks: queue.Queue[Any] = queue.Queue(maxsize=8)
        stopped = threading.Event()
        finished = object()

        def publish(value: Any) -> None:
            while not stopped.is_set():
                try:
                    chunks.put(value, timeout=0.1)
                    return
                except queue.Full:
                    continue
            raise BrokenPipeError("file stream consumer closed")

        def produce() -> None:
            try:
                stream_entries = entries() if callable(entries) else entries
                _validate_file_stream_entry_budget(stream_entries)
                _validate_file_stream_sources(stream_entries)
                publish(_FILE_STREAM_MAGIC)
                for entry in stream_entries:
                    public = {
                        key: value for key, value in entry.items()
                        if key not in {"source", "content"}
                    }
                    publish(_file_stream_header(public))
                    if entry["type"] != "file":
                        continue
                    remaining = int(entry["size"])
                    content = entry.get("content")
                    digest = hashlib.sha256()
                    if content is not None:
                        data = bytes(content)
                        if len(data) != remaining:
                            raise RuntimeError(
                                "generated model file changed during transfer"
                            )
                        if data:
                            digest.update(data)
                            publish(data)
                        publish(digest.digest())
                        continue
                    source = entry["source"]
                    with source.open("rb") as stream:
                        while remaining:
                            chunk = stream.read(
                                min(FILE_STREAM_CHUNK_BYTES, remaining),
                            )
                            if not chunk:
                                raise RuntimeError("model file changed during transfer")
                            remaining -= len(chunk)
                            digest.update(chunk)
                            publish(chunk)
                    publish(digest.digest())
                publish(struct.pack(">I", 0))
            except BrokenPipeError:
                pass
            except BaseException as exc:
                try:
                    publish(exc)
                except BrokenPipeError:
                    pass
            finally:
                try:
                    publish(finished)
                except BrokenPipeError:
                    pass

        producer = asyncio.create_task(asyncio.to_thread(produce))
        try:
            while True:
                item = await asyncio.to_thread(chunks.get)
                if item is finished:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            stopped.set()
            await asyncio.gather(producer, return_exceptions=True)

    async def import_model(
        self,
        model_id: str,
        chunks: AsyncIterator[bytes],
        expected_bytes: int | None = None,
        required_model_bytes: int | None = None,
        progress: Callable[[int], None] | None = None,
        phase: Callable[[str], None] | None = None,
        cancel: asyncio.Event | None = None,
        registered: Callable[[tuple[int, int]], None] | None = None,
        drive_id: str | None = None,
    ) -> dict[str, Any]:
        model_id = validate_model_id(model_id)
        target_drive = validate_drive_id(drive_id)
        self._reserve_stream(model_id)
        hub = self._hub(target_drive)
        try:
            free_bytes = self.free_bytes(target_drive)
            if required_model_bytes is not None:
                model_bytes = _nonnegative_int(required_model_bytes)
                required_free = transfer_required_free_bytes(model_bytes)
                if free_bytes is None or free_bytes < required_free:
                    raise RuntimeError(
                        "target cache volume no longer has enough free space for import"
                    )
                max_file_bytes = min(
                    required_free,
                    model_bytes + _FILE_STREAM_PAYLOAD_OVERHEAD_BYTES,
                )
            else:
                max_file_bytes = (
                    max(0, free_bytes - TRANSFER_STAGING_RESERVE_BYTES)
                    if free_bytes is not None else None
                )
            hub.mkdir(parents=True, exist_ok=True)
            root_name = _cache_name(model_id)
            if (hub / root_name).exists():
                raise FileExistsError("cached model already exists on target node")
            stage = Path(tempfile.mkdtemp(prefix=".sparkdeck-vnas-stage-", dir=hub))
            try:
                if phase:
                    phase("receiving")
                received = await self._receive_file_stream(
                    chunks, stage, root_name, expected_bytes, progress,
                    max_file_bytes=max_file_bytes, cancel=cancel,
                )
                if cancel is not None and cancel.is_set():
                    raise TransferCanceled()
                if phase:
                    phase("syncing")
                await self._await_uncancelable(
                    asyncio.to_thread(
                        self._finalize_received_model,
                        stage, root_name, phase, cancel, registered, hub,
                    ),
                )
                return {
                    "ok": True, "model_id": model_id,
                    "drive_id": target_drive, "bytes_received": received,
                }
            finally:
                shutil.rmtree(stage, ignore_errors=True)
        finally:
            self._release_stream(model_id)

    @_transfer_operation
    async def import_model_from_peer(
        self,
        model_id: str,
        source_agent_url: str,
        source_capability: str,
        coordinator_id: str,
        required_model_bytes: int | None = None,
        transfer_id: str | None = None,
        target_drive_id: str | None = None,
    ) -> dict[str, Any]:
        """Pull raw model files from a source agent without controller relaying."""
        model_id = validate_model_id(model_id)
        target_drive = validate_drive_id(target_drive_id)
        source_agent_url = str(source_agent_url or "").strip().rstrip("/")
        source_capability = str(source_capability or "").strip()
        transfer_id = str(transfer_id or "").strip()
        coordinator_id = str(coordinator_id or "").strip()
        if not source_agent_url.startswith("http://") or not source_capability or not coordinator_id or not transfer_id:
            raise ValueError("direct transfer requires an authenticated HTTP peer endpoint")
        record = {
            "status": "running", "phase": "receiving",
            "phase_started_at": time.time(), "bytes_transferred": 0,
            "cancel": asyncio.Event(), "done": asyncio.Event(),
            "model_id": model_id, "target_drive_id": target_drive,
            "destination_identity": None,
        }
        self._peer_imports[transfer_id] = record
        url = f"{source_agent_url}/api/agent/virtual-nas/models/{quote(model_id, safe='')}/export-direct"
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(3600, connect=15), trust_env=False,
            ) as client:
                async with client.stream("GET", url, headers={
                    "X-SparkDeck-Direct-Transfer-Capability": source_capability,
                }) as response:
                    response.raise_for_status()
                    async def close_on_cancel() -> None:
                        await record["cancel"].wait()
                        await response.aclose()

                    cancel_watcher = asyncio.create_task(close_on_cancel())
                    async def tracked() -> AsyncIterator[bytes]:
                        try:
                            async for chunk in response.aiter_bytes(
                                chunk_size=FILE_STREAM_CHUNK_BYTES,
                            ):
                                if record["cancel"].is_set():
                                    raise TransferCanceled()
                                record["bytes_transferred"] += len(chunk)
                                yield chunk
                        except httpx.HTTPError:
                            if record["cancel"].is_set():
                                raise TransferCanceled()
                            raise
                    try:
                        result = await self.import_model(
                            model_id, tracked(), required_model_bytes=required_model_bytes,
                            phase=lambda value: self._set_peer_import_phase(record, value),
                            cancel=record["cancel"],
                            registered=lambda identity: record.__setitem__(
                                "destination_identity", identity,
                            ),
                            drive_id=target_drive,
                        )
                    finally:
                        cancel_watcher.cancel()
                        await asyncio.gather(cancel_watcher, return_exceptions=True)
                    if record["cancel"].is_set():
                        await self._rollback_peer_import_destination(record)
                        raise TransferCanceled()
                    record["status"] = "completed"
                    self._set_peer_import_phase(record, "completed")
                    return result
        except TransferCanceled:
            record["status"] = "canceled"
            raise
        except httpx.HTTPStatusError as exc:
            raise RuntimeError(
                f"source peer rejected direct transfer (HTTP {exc.response.status_code})"
            ) from exc
        except httpx.HTTPError as exc:
            raise RuntimeError(f"could not reach source peer for direct transfer: {exc}") from exc
        finally:
            if record["status"] == "running":
                record["status"] = "failed"
            record["done"].set()
            asyncio.get_running_loop().call_later(
                _PEER_IMPORT_TERMINAL_RETENTION_SECONDS,
                self._forget_peer_import, transfer_id, record,
            )

    def _forget_peer_import(
        self, transfer_id: str, record: dict[str, Any],
    ) -> None:
        if self._peer_imports.get(transfer_id) is record:
            self._peer_imports.pop(transfer_id, None)

    async def _rollback_peer_import_destination(
        self, record: dict[str, Any],
    ) -> None:
        identity = record.get("destination_identity")
        if identity is None:
            return
        destination = self._model_path(
            record["model_id"], drive_id=record.get("target_drive_id"),
        )
        try:
            destination_stat = await asyncio.to_thread(destination.lstat)
        except FileNotFoundError:
            record["destination_identity"] = None
            return
        if (
            not stat.S_ISDIR(destination_stat.st_mode)
            or (destination_stat.st_dev, destination_stat.st_ino) != identity
        ):
            raise RuntimeError("direct transfer rollback cannot be confirmed")
        await self._await_uncancelable(
            asyncio.to_thread(shutil.rmtree, destination),
        )
        if destination.exists() or destination.is_symlink():
            raise RuntimeError("direct transfer rollback cannot be confirmed")
        record["destination_identity"] = None

    def peer_import_status(self, transfer_id: str) -> dict[str, Any]:
        record = self._peer_imports.get(str(transfer_id or ""))
        if record is None:
            raise LookupError("direct transfer is not active")
        return {
            "status": record["status"], "bytes_transferred": record["bytes_transferred"],
            "phase": record.get("phase"), "phase_started_at": record.get("phase_started_at"),
        }

    @staticmethod
    def _set_peer_import_phase(record: dict[str, Any], phase: str) -> None:
        if record.get("phase") != phase:
            record["phase"] = phase
            record["phase_started_at"] = time.time()

    async def cancel_peer_import(
        self, model_id: str, transfer_id: str, *, drive_id: str | None = None,
    ) -> dict[str, Any]:
        model_id = validate_model_id(model_id)
        transfer_id = str(transfer_id or "")
        record = self._peer_imports.get(transfer_id)
        if record is None:
            # When the in-memory record was already evicted, check the
            # requested target drive (and fail closed if that drive cannot be
            # inspected or still holds the repository).
            destination = self._model_path(model_id, drive_id=drive_id)
            if destination.exists() or destination.is_symlink():
                raise RuntimeError(
                    "direct transfer rollback cannot be confirmed"
                )
            return {"status": "canceled", "rollback_confirmed": True}
        if record.get("model_id") != model_id:
            raise LookupError("direct transfer is not active")
        record["cancel"].set()
        if record["status"] == "running":
            await record["done"].wait()
        await self._rollback_peer_import_destination(record)
        record["status"] = "canceled"
        self._set_peer_import_phase(record, "canceled")
        return {"status": "canceled", "rollback_confirmed": True}

    def issue_direct_export_capability(
        self, model_id: str, revision: str | None, drive_id: str | None = None,
    ) -> str:
        """Create a single-use, short-lived capability for a fabric peer pull."""
        model_id = validate_model_id(model_id)
        source_drive = validate_drive_id(drive_id)
        revision = validate_revision(revision) if revision else None
        model = next(
            (item for item in self.inventory(source_drive) if item.get("model_id") == model_id),
            None,
        )
        if (
            model is None
            or model.get("partial")
            or model.get("transferable") is False
            or (revision and not self._has_revision(model, revision, revision))
        ):
            raise LookupError("source node does not have the complete requested revision")
        repository = self._model_path(model_id, drive_id=source_drive)
        external_files = None
        if (
            not repository.is_dir() or repository.is_symlink()
            or not _is_complete_repository(repository)
        ):
            if source_drive == DEFAULT_DRIVE_ID:
                external_files = _external_comfyui_bundle_files(
                    self._external_model_roots_provider(), model_id,
                )
            if external_files is None:
                raise LookupError("cached model not found")
        _validate_file_stream_sources(
            self._whole_model_stream_entries(repository, external_files),
        )
        capability = secrets.token_urlsafe(32)
        self._direct_export_capabilities[hashlib.sha256(capability.encode()).hexdigest()] = {
            "model_id": model_id, "revision": revision,
            "drive_id": source_drive, "expires_at": time.monotonic() + 300,
        }
        return capability

    def export_model_with_capability(
        self, model_id: str, capability: str,
    ) -> AsyncIterator[bytes]:
        model_id = validate_model_id(model_id)
        key = hashlib.sha256(str(capability or "").encode()).hexdigest()
        grant = self._direct_export_capabilities.pop(key, None)
        if (
            grant is None or grant.get("model_id") != model_id
            or time.monotonic() > float(grant.get("expires_at") or 0)
        ):
            raise PermissionError("direct transfer capability is invalid or expired")
        return self.export_model(model_id, drive_id=grant.get("drive_id"))

    async def _receive_file_stream(
        self,
        chunks: AsyncIterator[bytes],
        stage: Path,
        root_name: str,
        expected_bytes: int | None = None,
        progress: Callable[[int], None] | None = None,
        max_file_bytes: int | None = None,
        cancel: asyncio.Event | None = None,
    ) -> int:
        reader = _AsyncFileStreamReader(chunks, progress)
        if await reader.readexactly(len(_FILE_STREAM_MAGIC)) != _FILE_STREAM_MAGIC:
            raise ValueError("model transfer is not a SparkDeck file stream")
        seen: set[PurePosixPath] = set()
        links: list[tuple[Path, str, str]] = []
        declared_file_bytes = 0
        metadata_bytes = 0
        entry_count = 0
        while True:
            if cancel is not None and cancel.is_set():
                raise TransferCanceled()
            header_size = struct.unpack(
                ">I", await reader.readexactly(4, context="next entry or completion marker"),
            )[0]
            if header_size == 0:
                break
            if header_size > _FILE_STREAM_HEADER_MAX_BYTES:
                raise ValueError("file stream metadata is too large")
            metadata_bytes += header_size + 4
            entry_count += 1
            if (
                metadata_bytes > _FILE_STREAM_METADATA_MAX_BYTES
                or entry_count > _FILE_STREAM_MAX_ENTRIES
            ):
                raise ValueError("file stream contains too much metadata")
            try:
                entry = json.loads((await reader.readexactly(header_size)).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("file stream metadata is invalid") from exc
            if not isinstance(entry, dict):
                raise ValueError("file stream metadata is invalid")
            path = _validate_file_stream_path(entry.get("path"), root_name)
            if path in seen:
                raise ValueError("file stream contains a duplicate path")
            seen.add(path)
            destination = stage.joinpath(*path.parts)
            entry_type = entry.get("type")
            if entry_type == "directory" and set(entry) == {"path", "type"}:
                destination.mkdir(parents=True, exist_ok=False)
                continue
            if entry_type in {"symlink", "hardlink"} and set(entry) == {
                "path", "type", "target",
            }:
                if len(path.parts) == 1:
                    raise ValueError("file stream repository root cannot be a link")
                target = _validate_file_stream_link(path, entry.get("target"), root_name)
                links.append((destination, target, entry_type))
                continue
            file_keys = set(entry)
            if entry_type != "file" or file_keys not in (
                {"path", "type", "size"},
                {"path", "type", "size", "mode"},
            ):
                raise ValueError("file stream metadata is invalid")
            size = entry.get("size")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise ValueError("file stream file size is invalid")
            # Older framed senders did not include mode; keep their files
            # private rather than widening them through the process umask.
            mode = entry.get("mode", 0o600)
            if (
                isinstance(mode, bool)
                or not isinstance(mode, int)
                or mode < 0
                or mode > 0o777
            ):
                raise ValueError("file stream file mode is invalid")
            declared_file_bytes += size
            if (
                max_file_bytes is not None
                and declared_file_bytes > max_file_bytes
            ):
                raise ValueError("file stream exceeds the admitted transfer size")
            if len(path.parts) == 1:
                raise ValueError("file stream repository root cannot be a file")
            destination.parent.mkdir(parents=True, exist_ok=True)
            remaining = size
            digest = hashlib.sha256()
            output = await asyncio.to_thread(
                _open_file_stream_destination, destination,
            )
            try:
                while remaining:
                    if cancel is not None and cancel.is_set():
                        raise TransferCanceled()
                    data = await reader.readexactly(
                        min(FILE_STREAM_CHUNK_BYTES, remaining),
                        context=f"file {path} payload ({size - remaining} of {size} bytes copied)",
                    )
                    await asyncio.to_thread(output.write, data)
                    digest.update(data)
                    remaining -= len(data)
                await asyncio.to_thread(output.flush)
                await asyncio.to_thread(os.fsync, output.fileno())
            finally:
                await asyncio.to_thread(output.close)
            expected_digest = await reader.readexactly(
                hashlib.sha256().digest_size, context=f"file {path} checksum",
            )
            if not secrets.compare_digest(digest.digest(), expected_digest):
                raise ValueError("model file failed transfer integrity verification")
            await asyncio.to_thread(os.chmod, destination, mode)
        await reader.require_eof()
        if expected_bytes is not None and reader.received != int(expected_bytes):
            raise ValueError("file stream byte count does not match expected size")
        if not seen:
            raise ValueError("model file stream is empty")
        if cancel is not None and cancel.is_set():
            raise TransferCanceled()
        for destination, target, link_type in links:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists() or destination.is_symlink():
                raise ValueError("file stream link conflicts with another entry")
            if link_type == "hardlink":
                target_path = (destination.parent / Path(target)).resolve(strict=True)
                try:
                    target_path.relative_to(stage.resolve(strict=True))
                except ValueError as exc:
                    raise ValueError("file stream link escapes its repository") from exc
                await asyncio.to_thread(os.link, target_path, destination)
            else:
                await asyncio.to_thread(
                    _create_file_stream_link, destination, target, stage,
                )
        return reader.received

    def _finalize_received_model(
        self, stage: Path, root_name: str,
        phase: Callable[[str], None] | None = None,
        cancel: asyncio.Event | None = None,
        registered: Callable[[tuple[int, int]], None] | None = None,
        target_hub: Path | None = None,
    ) -> None:
        extracted = stage / root_name
        if phase:
            phase("validating")
        if not extracted.is_dir() or extracted.is_symlink():
            raise ValueError("model stream does not contain the expected repository")
        if not _is_complete_repository(extracted):
            raise ValueError("model stream does not contain a complete Hugging Face cache")
        if cancel is not None and cancel.is_set():
            raise TransferCanceled()
        destination = (target_hub if target_hub is not None else self._hub()) / root_name
        if destination.exists():
            raise FileExistsError("cached model already exists on target node")
        if phase:
            phase("registering")
        if cancel is not None and cancel.is_set():
            raise TransferCanceled()
        extracted_stat = extracted.lstat()
        identity = (extracted_stat.st_dev, extracted_stat.st_ino)
        os.replace(extracted, destination)
        if registered:
            registered(identity)

    @_transfer_operation
    async def copy_model_between_drives(
        self,
        model_id: str,
        source_drive_id: str,
        target_drive_id: str,
        *,
        mode: str = "copy",
        revision: str | None = None,
        requested_revision: str | None = None,
        progress: Callable[[int], None] | None = None,
        phase: Callable[[str], None] | None = None,
        cancel: asyncio.Event | None = None,
        transfer_id: str | None = None,
    ) -> dict[str, Any]:
        """Fast local disk-to-disk copy (or move) between two drives on this node.

        Copies directly via OS file-to-file transfer into an atomic staging
        directory on the destination drive, bypassing HTTP framing and network
        overhead completely. In ``move`` mode, deletes the source copy only
        after the destination repository has been atomically placed and verified.
        """
        model_id = validate_model_id(model_id)
        source_drive = validate_drive_id(source_drive_id)
        target_drive = validate_drive_id(target_drive_id)
        if source_drive == target_drive:
            raise ValueError("source and target drives must be different")
        transfer_mode = str(mode or "copy").strip().lower()
        if transfer_mode not in _VALID_TRANSFER_MODES:
            raise ValueError("transfer mode must be 'copy' or 'move'")
        revision = validate_revision(revision) if revision else None
        requested_revision = (
            validate_revision(requested_revision or revision)
            if revision else None
        )
        source_hub = self._hub(source_drive)
        target_hub = self._hub(target_drive)
        source_repo = self._model_path(model_id, drive_id=source_drive)
        external_files: dict[str, Path] | None = None
        if (
            not source_repo.is_dir() or source_repo.is_symlink()
            or not _is_complete_repository(source_repo)
        ):
            # Support copying externally managed ComfyUI bundles from the
            # primary drive into a SparkDeck-managed cache on another drive.
            if source_drive == DEFAULT_DRIVE_ID:
                external_files = _external_comfyui_bundle_files(
                    self._external_model_roots_provider(), model_id,
                )
            if external_files is None:
                raise LookupError("cached source model not found on source drive")
            if transfer_mode == "move":
                raise RuntimeError(
                    "externally managed ComfyUI bundles can only be copied, not moved"
                )
        source_inventory = await asyncio.to_thread(self.inventory, source_drive)
        source_model = next(
            (
                item for item in source_inventory
                if item.get("model_id") == model_id
                and (
                    not revision
                    or holds_requested_revision(item, revision, requested_revision)
                )
            ),
            None,
        )
        if source_model is None or source_model.get("partial"):
            raise LookupError("source drive does not have the complete requested revision")
        if source_model.get("transferable") is False:
            raise RuntimeError(
                "model weights cannot be transferred from their current storage location"
            )
        model_size = _nonnegative_int(
            source_model.get("transfer_size_bytes") or source_model.get("size_bytes")
        )
        if model_size <= 0:
            raise RuntimeError("source drive did not report a usable cached model size")

        target_root_name = _cache_name(model_id)
        target_repo = target_hub / target_root_name
        if target_repo.exists() or target_repo.is_symlink():
            raise FileExistsError("cached model already exists on target drive")
        free_bytes = await asyncio.to_thread(self.free_bytes, target_drive)
        required_free = transfer_required_free_bytes(model_size)
        if free_bytes is None or free_bytes < required_free:
            raise RuntimeError(
                f"target drive '{target_drive}' has insufficient free space "
                f"({free_bytes or 0} bytes available; {required_free} bytes required)"
            )

        if transfer_mode == "move" and self._model_in_use_checker is not None:
            if await self._model_in_use_checker(model_id, source_drive):
                raise RuntimeError(
                    "model is in use by a local deployment and cannot be moved"
                )

        record: dict[str, Any] | None = None
        if transfer_id:
            record = {
                "status": "running",
                "phase": "copying",
                "phase_started_at": time.time(),
                "bytes_transferred": 0,
                "bytes_total": model_size,
                "cancel": cancel or asyncio.Event(),
                "done": asyncio.Event(),
                "model_id": model_id,
                "source_drive_id": source_drive,
                "target_drive_id": target_drive,
                "transfer_mode": transfer_mode,
                "destination_identity": None,
                "source_cleanup_started": False,
                "committed": False,
            }
            cancel = record["cancel"]
            self._local_transfers[transfer_id] = record

        def set_phase(value: str) -> None:
            if record is not None:
                self._set_peer_import_phase(record, value)
            if phase is not None:
                phase(value)

        def report_progress(total_copied: int) -> None:
            if record is not None:
                record["bytes_transferred"] = total_copied
            if progress is not None:
                progress(total_copied)

        cancel_flag = threading.Event()
        cancel_watcher: asyncio.Task | None = None
        if cancel is not None:
            async def watch_cancel() -> None:
                await cancel.wait()
                cancel_flag.set()
            cancel_watcher = asyncio.create_task(watch_cancel())

        self._reserve_stream(model_id)
        try:
            entries = await asyncio.to_thread(
                self._whole_model_stream_entries, source_repo, external_files,
            )
            await asyncio.to_thread(_validate_file_stream_sources, entries)
            target_hub.mkdir(parents=True, exist_ok=True)
            stage = Path(tempfile.mkdtemp(prefix=".sparkdeck-vnas-local-", dir=target_hub))
            try:
                set_phase("copying")

                def do_copy() -> int:
                    copied = 0
                    links: list[tuple[Path, str, str]] = []
                    seen_files: set[Path] = set()
                    for entry in entries:
                        if cancel_flag.is_set():
                            raise TransferCanceled()
                        rel_path = _validate_file_stream_path(
                            entry["path"], target_root_name,
                        )
                        destination = stage.joinpath(*rel_path.parts)
                        entry_type = entry["type"]
                        if entry_type == "directory":
                            destination.mkdir(parents=True, exist_ok=True)
                        elif entry_type in {"symlink", "hardlink"}:
                            target = _validate_file_stream_link(
                                rel_path, entry["target"], target_root_name,
                            )
                            links.append((destination, target, entry_type))
                        elif entry_type == "file":
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            mode_bits = int(entry.get("mode", 0o644)) & 0o777
                            if "content" in entry:
                                data = bytes(entry["content"])
                                with _open_file_stream_destination(destination) as out:
                                    out.write(data)
                                    out.flush()
                                copied += len(data)
                                report_progress(copied)
                            else:
                                def on_chunk(delta: int) -> None:
                                    nonlocal copied
                                    copied += delta
                                    report_progress(copied)
                                _copy_file_fast(
                                    entry["source"], destination,
                                    cancel_flag=cancel_flag, on_bytes=on_chunk,
                                )
                            try:
                                os.chmod(destination, mode_bits)
                            except OSError:
                                pass
                            seen_files.add(destination)
                        else:
                            raise ValueError(f"unsupported local copy entry: {entry_type}")
                    for destination, target, link_type in links:
                        if cancel_flag.is_set():
                            raise TransferCanceled()
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        if destination.exists() or destination.is_symlink():
                            raise ValueError("local copy link conflicts with another entry")
                        if link_type == "hardlink":
                            target_path = (destination.parent / Path(target)).resolve(strict=True)
                            target_path.relative_to(stage.resolve(strict=True))
                            os.link(target_path, destination)
                        else:
                            _create_file_stream_link(destination, target, stage)
                    # Best-effort fsync of copied files before atomic swap.
                    set_phase("syncing")
                    for file_path in seen_files:
                        if cancel_flag.is_set():
                            raise TransferCanceled()
                        try:
                            fd = os.open(file_path, os.O_RDONLY)
                            try:
                                os.fsync(fd)
                            finally:
                                os.close(fd)
                        except OSError:
                            pass
                    return copied

                bytes_copied = await asyncio.to_thread(do_copy)
                if cancel is not None and cancel.is_set():
                    raise TransferCanceled()

                destination_identity: list[tuple[int, int]] = []

                def on_registered(identity: tuple[int, int]) -> None:
                    destination_identity.append(identity)
                    if record is not None:
                        record["destination_identity"] = identity

                await self._await_uncancelable(
                    asyncio.to_thread(
                        self._finalize_received_model,
                        stage, target_root_name, set_phase, cancel, on_registered, target_hub,
                    ),
                )
            finally:
                shutil.rmtree(stage, ignore_errors=True)

            if cancel is not None and cancel.is_set():
                if record is not None:
                    await self._rollback_peer_import_destination(record)
                elif destination_identity:
                    await self._await_uncancelable(
                        asyncio.to_thread(shutil.rmtree, target_repo, True),
                    )
                raise TransferCanceled()

            set_phase("verifying")
            verified = await asyncio.to_thread(
                lambda: any(
                    item.get("model_id") == model_id
                    and not item.get("partial")
                    and (
                        not revision
                        or holds_requested_revision(item, revision, requested_revision)
                    )
                    for item in self.inventory(target_drive)
                )
            )
            if not verified:
                raise RuntimeError(
                    "target drive did not verify the complete copied model"
                )

            if transfer_mode == "move":
                # Check cancellation and active-deployment guard before
                # removing the source cache; once source cleanup starts, the
                # move is committed and the verified target must be preserved.
                if cancel is not None and cancel.is_set():
                    if record is not None:
                        await self._rollback_peer_import_destination(record)
                    elif destination_identity:
                        await self._await_uncancelable(
                            asyncio.to_thread(shutil.rmtree, target_repo, True),
                        )
                    raise TransferCanceled()
                if self._model_in_use_checker is not None:
                    if await self._model_in_use_checker(model_id, source_drive):
                        if record is not None:
                            await self._rollback_peer_import_destination(record)
                        elif destination_identity:
                            await self._await_uncancelable(
                                asyncio.to_thread(shutil.rmtree, target_repo, True),
                            )
                        raise RuntimeError(
                            "model is in use by a local deployment and cannot be moved"
                        )
                if record is not None:
                    record["source_cleanup_started"] = True
                    record["committed"] = True
                set_phase("cleaning_source")
                await self._await_uncancelable(
                    asyncio.to_thread(
                        self._delete_cached_repository, source_repo, source_hub,
                    )
                )

            if record is not None:
                record["status"] = "completed"
                record["committed"] = True
                record["bytes_transferred"] = max(bytes_copied, model_size)
                set_phase("completed")
            return {
                "ok": True,
                "model_id": model_id,
                "source_drive_id": source_drive,
                "target_drive_id": target_drive,
                "transfer_mode": transfer_mode,
                "bytes_transferred": max(bytes_copied, model_size),
            }
        except TransferCanceled:
            if record is not None:
                record["status"] = "canceled"
            raise
        finally:
            if cancel_watcher is not None:
                cancel_watcher.cancel()
                await asyncio.gather(cancel_watcher, return_exceptions=True)
            self._release_stream(model_id)
            if record is not None:
                if record["status"] == "running":
                    record["status"] = "failed"
                record["done"].set()
                asyncio.get_running_loop().call_later(
                    _PEER_IMPORT_TERMINAL_RETENTION_SECONDS,
                    self._forget_local_transfer, transfer_id, record,
                )

    def _forget_local_transfer(
        self, transfer_id: str, record: dict[str, Any],
    ) -> None:
        if self._local_transfers.get(transfer_id) is record:
            self._local_transfers.pop(transfer_id, None)

    def local_transfer_status(self, transfer_id: str) -> dict[str, Any]:
        record = self._local_transfers.get(str(transfer_id or ""))
        if record is None:
            raise LookupError("local drive transfer is not active")
        return {
            "status": record["status"],
            "bytes_transferred": record["bytes_transferred"],
            "bytes_total": record.get("bytes_total", 0),
            "phase": record.get("phase"),
            "phase_started_at": record.get("phase_started_at"),
        }

    async def cancel_local_transfer(self, transfer_id: str) -> dict[str, Any]:
        record = self._local_transfers.get(str(transfer_id or ""))
        if record is None:
            raise LookupError("local drive transfer is not active")
        record["cancel"].set()
        try:
            await asyncio.wait_for(record["done"].wait(), timeout=30)
        except TimeoutError as exc:
            raise RuntimeError("local drive transfer has not confirmed cancellation") from exc
        # Once a Move has entered source cleanup (or completed), the source
        # copy is already being/has been removed; never roll back the verified
        # target or both copies would be lost.
        if (
            record.get("transfer_mode") == "move"
            and (record.get("committed") or record.get("source_cleanup_started"))
        ):
            return {
                "status": "completed",
                "committed": True,
                "rollback_confirmed": False,
                "bytes_transferred": record.get("bytes_transferred", 0),
            }
        if record.get("destination_identity") is not None:
            await self._rollback_peer_import_destination(record)
        record["status"] = "canceled"
        self._set_peer_import_phase(record, "canceled")
        return {"status": "canceled", "rollback_confirmed": True}

    def _selected_snapshot_entries(
        self, repository: Path, revision: str, filenames: list[str],
    ) -> tuple[dict[str, Path], bool]:
        """Resolve selected snapshot entries plus whether the snapshot is selective."""
        snapshot = repository / "snapshots" / revision
        entries: dict[str, Path] = {}
        for filename in filenames:
            resolved = _safe_cached_snapshot_file(repository, revision, filename)
            if resolved is None:
                raise LookupError(
                    "snapshot does not contain every requested repository file"
                )
            entries[filename] = snapshot / filename
        marker = snapshot / _SELECTIVE_SNAPSHOT_MARKER
        selective = marker.is_file() and not marker.is_symlink()
        return entries, selective

    def _model_files_members(
        self, repository: Path, revision: str, filenames: list[str],
        requested_revision: str,
    ) -> tuple[list[Path], list[str], int, bool]:
        """Collect entries for one file-scoped snapshot transfer.

        Returns the filesystem paths to stream, their destination names, the byte
        total of the real files, and whether the target snapshot must carry
        the selective marker. A file-scoped export is selective unless it
        ships every file of an already-complete source snapshot, otherwise
        targets would advertise a partial copy as a complete revision.
        """
        entries, marker_present = self._selected_snapshot_entries(
            repository, revision, filenames,
        )
        snapshot = repository / "snapshots" / revision
        marker = snapshot / _SELECTIVE_SNAPSHOT_MARKER
        snapshot_files = {
            item.relative_to(snapshot).as_posix()
            for item in snapshot.rglob("*")
            if (item.is_symlink() or item.is_file())
            and item != marker
        }
        ships_whole_snapshot = snapshot_files == set(filenames)
        selective = marker_present or not ships_whole_snapshot
        synthetic_marker = selective and not marker_present
        paths: list[Path] = []
        arcnames: list[str] = []
        total = 0
        streamed_reals: set[Path] = set()
        snapshot = repository / "snapshots" / revision

        def add(path: Path, arcname: str, *, size: bool) -> None:
            nonlocal total
            paths.append(path)
            arcnames.append(arcname)
            if size and not path.is_symlink():
                total += path.stat().st_size

        root = repository.name
        add(repository, root, size=False)
        snapshots_dir = repository / "snapshots"
        blobs_dir = repository / "blobs"
        if blobs_dir.is_dir() and not blobs_dir.is_symlink():
            add(blobs_dir, f"{root}/blobs", size=False)
        add(snapshots_dir, f"{root}/snapshots", size=False)
        add(snapshot, f"{root}/snapshots/{revision}", size=False)
        directories: set[str] = set()
        for filename, entry in entries.items():
            relative = PurePosixPath(filename).parts
            for depth in range(1, len(relative)):
                directory = "/".join(relative[:depth])
                if directory not in directories:
                    directories.add(directory)
                    add(
                        snapshot / directory,
                        f"{root}/snapshots/{revision}/{directory}",
                        size=False,
                    )
        for filename, entry in entries.items():
            real = entry.resolve(strict=True)
            if real.is_file() and real not in streamed_reals:
                streamed_reals.add(real)
                blob_relative = real.relative_to(repository).as_posix()
                add(real, f"{root}/{blob_relative}", size=True)
        for filename, entry in entries.items():
            if entry in streamed_reals:
                # A regular-file entry (degraded symlink layouts) was already
                # streamed under its snapshot path; adding it again would
                # duplicate the payload.
                continue
            add(
                entry,
                f"{root}/snapshots/{revision}/{filename}",
                size=True,
            )
        if marker_present:
            add(
                marker,
                f"{root}/snapshots/{revision}/{_SELECTIVE_SNAPSHOT_MARKER}",
                size=False,
            )
        refs_root = repository / "refs"
        if refs_root.is_dir() and not refs_root.is_symlink():
            for ref in sorted(refs_root.rglob("*")):
                if not ref.is_file() or ref.is_symlink():
                    continue
                try:
                    content = ref.read_text(encoding="utf-8").strip()
                except OSError:
                    continue
                if content == revision:
                    add(
                        ref,
                        f"{root}/refs/{ref.relative_to(refs_root).as_posix()}",
                        size=True,
                    )
        return paths, arcnames, total, synthetic_marker

    def export_model_files(
        self, model_id: str, revision: str, filenames: list[str],
        requested_revision: str | None = None,
        drive_id: str | None = None,
    ) -> AsyncIterator[bytes]:
        """Stream exactly one snapshot's selected files and blobs."""
        model_id = validate_model_id(model_id)
        revision = validate_revision(revision)
        requested_revision = validate_revision(requested_revision or revision)
        selected = list(dict.fromkeys(
            _validate_repo_relative_file(filename) for filename in filenames
        ))
        if not selected:
            raise ValueError("at least one repository file must be selected")
        repository = self._find_model_files_repository(model_id, revision, selected, drive_id)
        if not repository.is_dir() or repository.is_symlink():
            raise LookupError("cached model not found")
        entries, _ = self._selected_snapshot_entries(
            repository, revision, selected,
        )
        paths, arcnames, total, synthetic_marker = self._model_files_members(
            repository, revision, selected, requested_revision,
        )
        hardlinks: dict[tuple[int, int], PurePosixPath] = {}
        stream_entries = [
            _file_stream_path_entry(path, name, repository, hardlinks)
            for path, name in zip(paths, arcnames)
        ]
        if synthetic_marker:
            stream_entries.append({
                "path": (
                    f"{repository.name}/snapshots/{revision}/"
                    f"{_SELECTIVE_SNAPSHOT_MARKER}"
                ),
                "type": "file", "size": len(_SELECTIVE_MARKER_CONTENT),
                "mode": 0o644,
                "content": _SELECTIVE_MARKER_CONTENT,
            })
        _validate_file_stream_entry_budget(stream_entries)
        self._reserve_stream(model_id)
        return _TrackedExport(
            self, model_id, self._export_file_stream(stream_entries),
        )

    async def import_model_files(
        self,
        model_id: str,
        chunks: AsyncIterator[bytes],
        expected_bytes: int | None = None,
        required_model_bytes: int | None = None,
        drive_id: str | None = None,
    ) -> dict[str, Any]:
        """Receive selected files directly, placing or merging them atomically.

        Targets without the repository receive the staged tree as-is; targets
        already caching the repository (for example a different GGUF
        quantization) get the missing blobs, snapshot entries, and revision
        refs merged in without touching their existing content.
        """
        model_id = validate_model_id(model_id)
        target_drive = validate_drive_id(drive_id)
        self._reserve_stream(model_id)
        hub = self._hub(target_drive)
        try:
            free_bytes = self.free_bytes(target_drive)
            if required_model_bytes is not None:
                model_bytes = _nonnegative_int(required_model_bytes)
                required_free = transfer_required_free_bytes(model_bytes)
                if free_bytes is None or free_bytes < required_free:
                    raise RuntimeError(
                        "target cache volume no longer has enough free space for import"
                    )
                max_file_bytes = min(
                    required_free,
                    model_bytes + _FILE_STREAM_PAYLOAD_OVERHEAD_BYTES,
                )
            else:
                max_file_bytes = (
                    max(0, free_bytes - TRANSFER_STAGING_RESERVE_BYTES)
                    if free_bytes is not None else None
                )
            hub.mkdir(parents=True, exist_ok=True)
            root_name = _cache_name(model_id)
            stage = Path(tempfile.mkdtemp(prefix=".sparkdeck-vnas-stage-", dir=hub))
            try:
                received = await self._receive_file_stream(
                    chunks, stage, root_name, expected_bytes,
                    max_file_bytes=max_file_bytes,
                )
                await self._await_uncancelable(
                    asyncio.to_thread(
                        self._place_or_merge_model_files, stage, root_name, hub,
                    ),
                )
                return {
                    "ok": True, "model_id": model_id,
                    "drive_id": target_drive, "bytes_received": received,
                }
            finally:
                shutil.rmtree(stage, ignore_errors=True)
        finally:
            self._release_stream(model_id)

    def _find_model_files_repository(
        self, model_id: str, revision: str, filenames: list[str],
        drive_id: str | None = None,
    ) -> Path:
        if drive_id is not None:
            return self._model_path(model_id, drive_id=drive_id)
        for drive in self.configured_drives():
            candidate = self._model_path(model_id, drive_id=drive.id)
            if candidate.is_dir() and not candidate.is_symlink() and all(
                _safe_cached_snapshot_file(candidate, revision, filename) is not None
                for filename in filenames
            ):
                return candidate
        return self._model_path(model_id)

    def _place_or_merge_model_files(
        self, stage: Path, root_name: str, target_hub: Path | None = None,
    ) -> None:
        extracted = stage / root_name
        if not extracted.is_dir() or extracted.is_symlink():
            raise ValueError("model stream does not contain the expected repository")
        snapshot_dirs = [
            item for item in (extracted / "snapshots").iterdir()
            if item.is_dir() and not item.is_symlink()
        ]
        if not snapshot_dirs:
            raise ValueError("model stream does not contain a snapshot")
        destination = (target_hub if target_hub is not None else self._hub()) / root_name
        if not destination.exists():
            # Capacity was gated before the stream started; the staging copy
            # is already part of that budget, so placement is a rename. The
            # The stream's own marker state defines snapshot completeness.
            os.replace(extracted, destination)
            return
        # Mirror the download, inventory, and delete paths: a repository
        # entry that is not a real cache-local directory must never be
        # written through, or a tampered link would export merge writes
        # outside the configured Hub directory.
        if destination.is_symlink() or not destination.is_dir():
            raise RuntimeError("cached model repository is not a safe directory")
        # A previously served repository may hold root-written metadata the
        # unprivileged merge could not replace or extend; repair first.
        self._reclaim_if_foreign(destination)
        self._merge_model_directory(extracted, destination)
        shutil.rmtree(extracted, ignore_errors=True)

    def _merge_model_directory(self, extracted: Path, destination: Path) -> None:
        """Merge one cached repository into an existing one, never deleting.

        Snapshot markers are governed by the destination for pre-existing
        snapshot directories (they keep their own marker state so an
        incoming selective subset can never downgrade a complete target
        snapshot), while snapshot directories newly created by this merge
        take the stream's marker because they hold only the shipped
        subset. Revision refs are updated to the incoming alias mapping
        when it differs.
        """
        destination_snapshots = destination / "snapshots"
        pre_existing = {
            item.name
            for item in destination_snapshots.iterdir()
            if item.is_dir() and not item.is_symlink()
        } if destination_snapshots.is_dir() else set()

        for source_path in sorted(extracted.rglob("*")):
            relative = source_path.relative_to(extracted)
            target_path = destination / relative
            if (
                len(relative.parts) >= 3
                and relative.parts[0] == "snapshots"
                and relative.parts[2] == _SELECTIVE_SNAPSHOT_MARKER
                and relative.parts[1] in pre_existing
            ):
                # Pre-existing snapshots keep their own marker state so an
                # incoming selective subset cannot downgrade a complete
                # target snapshot; newly created snapshots accept the
                # stream's marker because they hold only a subset.
                continue
            if source_path.is_dir() and not source_path.is_symlink():
                target_path.mkdir(parents=True, exist_ok=True)
                continue
            target_path.parent.mkdir(parents=True, exist_ok=True)
            if not target_path.exists():
                os.replace(source_path, target_path)
                continue
            if relative.parts[0] == "refs" and source_path.is_file():
                content = source_path.read_text(encoding="utf-8").strip()
                if (
                    target_path.is_file()
                    and target_path.read_text(encoding="utf-8").strip() == content
                ):
                    continue
                if re.fullmatch(r"[0-9a-fA-F]{40}", content):
                    staging_ref = target_path.with_name(
                        target_path.name + ".sparkdeck-ref"
                    )
                    staging_ref.write_text(content + "\n", encoding="utf-8")
                    os.replace(staging_ref, target_path)
                continue
            if source_path.is_symlink() or target_path.is_symlink():
                if source_path.is_symlink() and target_path.is_symlink() and (
                    os.readlink(source_path) == os.readlink(target_path)
                ):
                    continue
                raise RuntimeError(
                    "refusing to merge a snapshot entry that differs on the target"
                )
            if (
                source_path.is_file() and target_path.is_file()
                and source_path.stat().st_size == target_path.stat().st_size
            ):
                continue
            raise RuntimeError(
                "refusing to merge a cached file that differs on the target"
            )
        shutil.rmtree(extracted, ignore_errors=True)

    @_transfer_operation
    async def transfer_model_files(
        self, model_id: str, revision: str, filenames: list[str],
        source_node_id: str, target_node_id: str,
        requested_revision: str | None = None,
        *,
        source_drive_id: str | None = None,
        target_drive_id: str | None = None,
    ) -> dict[str, Any]:
        """Stream one file-scoped snapshot subset between two cluster nodes.

        Unlike the whole-repository transfer jobs, this path accepts
        selective (marker-flagged) snapshots and merges into targets that
        already cache the same repository under another quantization.
        """
        model_id = validate_model_id(model_id)
        revision = validate_revision(revision)
        requested_revision = validate_revision(requested_revision or revision)
        source_drive = validate_drive_id(source_drive_id)
        target_drive = validate_drive_id(target_drive_id)
        selected = list(dict.fromkeys(
            _validate_repo_relative_file(filename) for filename in filenames
        ))
        if not selected:
            raise ValueError("at least one repository file must be selected")
        if source_node_id == target_node_id and source_drive == target_drive:
            return {"ok": True, "model_id": model_id, "bytes_transferred": 0}
        expected = await self._model_files_transfer_bytes(
            model_id, revision, selected, source_node_id,
            drive_id=(source_drive if source_drive != DEFAULT_DRIVE_ID else None),
        )
        target_storage = self._select_drive_storage(
            await self._node_storage(target_node_id), target_drive,
        )
        free_bytes = _optional_nonnegative_int(target_storage.get("free_size"))
        if free_bytes is None:
            raise RuntimeError("target node did not report free cache capacity")
        required = transfer_required_free_bytes(expected)
        if free_bytes < required:
            raise RuntimeError(
                f"target node has insufficient free cache space "
                f"({free_bytes} bytes available; "
                f"{required} bytes required)"
            )
        source_response = None
        target_response = None
        source: AsyncIterator[bytes] | None = None
        try:
            if source_node_id == LOCAL_NODE_ID:
                export_kwargs = (
                    {"drive_id": source_drive}
                    if source_drive != DEFAULT_DRIVE_ID else {}
                )
                source = self.export_model_files(
                    model_id, revision, selected, requested_revision,
                    **export_kwargs,
                )
            else:
                query_params = [
                    ("revision", revision),
                    ("requested_revision", requested_revision),
                    *[("files", filename) for filename in selected],
                ]
                if source_drive != DEFAULT_DRIVE_ID:
                    query_params.append(("drive_id", source_drive))
                query = urlencode(query_params)
                source_response = await self.node_registry.open_stream(
                    source_node_id, "GET",
                    f"{self._model_agent_path(model_id, 'files/export')}?{query}",
                    timeout=3600, use_fabric=True,
                )
                await _raise_remote_status(source_response, "source")
                source = source_response.aiter_bytes(
                    chunk_size=FILE_STREAM_CHUNK_BYTES,
                )
            if target_node_id == LOCAL_NODE_ID:
                import_kwargs = (
                    {"drive_id": target_drive}
                    if target_drive != DEFAULT_DRIVE_ID else {}
                )
                return await self.import_model_files(
                    model_id, source, required_model_bytes=expected,
                    **import_kwargs,
                )
            import_path = self._model_agent_path(model_id, "files/import")
            if target_drive != DEFAULT_DRIVE_ID:
                import_path = f"{import_path}?{urlencode({'drive_id': target_drive})}"
            target_response = await self.node_registry.open_stream(
                target_node_id, "PUT",
                import_path,
                content=source,
                headers={
                    "Content-Type": FILE_STREAM_CONTENT_TYPE,
                    "X-SparkDeck-Model-Bytes": str(expected),
                },
                timeout=3600, use_fabric=True,
            )
            await _raise_remote_status(target_response, "target")
            await target_response.aread()
            imported_storage = self._select_drive_storage(
                await self._node_storage(target_node_id), target_drive,
            )
            if not any(
                item.get("model_id") == model_id
                for item in imported_storage.get("models") or []
            ):
                raise RuntimeError("target did not report the merged repository")
            return {"ok": True, "model_id": model_id, "bytes_transferred": expected}
        finally:
            if source is not None and hasattr(source, "aclose"):
                await source.aclose()
            if target_response is not None:
                await target_response.aclose()
            if source_response is not None:
                await source_response.aclose()

    def estimate_model_files_bytes(
        self, model_id: str, revision: str, filenames: list[str],
        drive_id: str | None = None,
    ) -> dict[str, Any]:
        """Report the byte total of the real files backing selected snapshot entries.

        Blobs shared by several snapshot entries are counted once, matching
        what a file-scoped stream actually contains.
        """
        model_id = validate_model_id(model_id)
        revision = validate_revision(revision)
        selected = list(dict.fromkeys(
            _validate_repo_relative_file(filename) for filename in filenames
        ))
        if not selected:
            raise ValueError("at least one repository file must be selected")
        repository = self._find_model_files_repository(
            model_id, revision, selected, drive_id,
        )
        entries, _ = self._selected_snapshot_entries(repository, revision, selected)
        total = 0
        seen: set[Path] = set()
        for entry in entries.values():
            real = entry.resolve(strict=True)
            if real in seen or not real.is_file():
                continue
            seen.add(real)
            total += real.stat().st_size
        if total <= 0:
            raise RuntimeError("source node did not report a usable cached size")
        return {"model_id": model_id, "revision": revision, "size_bytes": total}

    async def _model_files_transfer_bytes(
        self, model_id: str, revision: str, filenames: list[str],
        source_node_id: str,
        *,
        drive_id: str | None = None,
    ) -> int:
        if source_node_id == LOCAL_NODE_ID:
            est_kwargs = (
                {"drive_id": drive_id}
                if drive_id is not None and drive_id != DEFAULT_DRIVE_ID
                else {}
            )
            result = await asyncio.to_thread(
                self.estimate_model_files_bytes, model_id, revision, filenames,
                **est_kwargs,
            )
            return _nonnegative_int(result["size_bytes"])
        query_params = [
            ("revision", revision),
            *[("files", filename) for filename in filenames],
        ]
        if drive_id is not None and drive_id != DEFAULT_DRIVE_ID:
            query_params.append(("drive_id", drive_id))
        result = await self.node_registry.request(
            source_node_id, "GET",
            f"{self._model_agent_path(model_id, 'files/size')}?"
            + urlencode(query_params),
            timeout=60,
        )
        size = _nonnegative_int((result or {}).get("size_bytes"))
        if size <= 0:
            raise RuntimeError("source node did not report a usable cached size")
        return size

    @staticmethod
    def _model_lock_dir(repository: Path) -> Path:
        """Hugging Face keeps per-model download locks beside the repository."""
        return repository.parent / ".locks" / repository.name

    def _entry_is_foreign(self, path: Path) -> bool:
        """Whether one directory entry itself is root-written, no traversal.

        A root-created hub or lock root blocks creating any new model entry
        inside it, so the parents of a model repository need their own check
        even when the model's repository does not exist yet.
        """
        current_uid = _current_user_id()
        if current_uid is None or current_uid == 0:
            return False
        try:
            metadata = path.stat(follow_symlinks=False)
        except OSError:
            return False
        return _metadata_owner_id(metadata) == 0

    def reclaim_cached_model_ownership(self, model_id: str) -> bool:
        """Repair one cached repository's ownership after container writes.

        Model containers run as root against the same mounted hub, so serving
        a model leaves root-owned hub metadata behind. Called when a model's
        containers are gone so the cache is agent-owned again before the next
        download or delete needs it.
        """
        try:
            repository = self._model_path(validate_model_id(model_id))
        except ValueError:
            return False
        if repository.is_symlink() or not repository.is_dir():
            return False
        if not self._needs_ownership_repair(repository):
            return False
        return self._reclaim_repository_ownership(repository)

    def _needs_ownership_repair(self, repository: Path) -> bool:
        """Whether root-written entries surround or fill this repository."""
        if self._entry_is_foreign(repository.parent):
            return True
        if self._entry_is_foreign(self._model_lock_dir(repository).parent):
            return True
        if self._repository_has_foreign_owner(repository):
            return True
        return self._repository_has_foreign_owner(
            self._model_lock_dir(repository),
        )

    def _repository_has_foreign_owner(self, repository: Path) -> bool:
        current_uid = _current_user_id()
        if current_uid is None or repository.is_symlink() or not repository.is_dir():
            return False

        def foreign(metadata: os.stat_result) -> bool:
            # Only the privileged model runtime writes as root; entries owned
            # by another real user in a deliberately shared cache must not be
            # re-owned by an automatic repair. A root agent can act on every
            # entry itself, so nothing counts as foreign to it.
            return _metadata_owner_id(metadata) == 0 and current_uid != 0

        try:
            # The repository itself can be the root-written entry: an empty
            # or wholly root-owned tree has no child to report it.
            if foreign(repository.stat(follow_symlinks=False)):
                return True
        except OSError:
            # An unreadable root cannot be proven clean either.
            return True
        pending = [repository]
        while pending:
            current = pending.pop()
            try:
                with os.scandir(current) as entries:
                    for entry in entries:
                        try:
                            metadata = entry.stat(follow_symlinks=False)
                        except OSError:
                            return True
                        if foreign(metadata):
                            return True
                        if stat.S_ISDIR(metadata.st_mode):
                            pending.append(Path(entry.path))
            except OSError:
                # An unsearchable subtree cannot be proven clean; require
                # repair rather than skipping it.
                return True
        return False

    def _reclaim_if_foreign(self, repository: Path) -> None:
        """Restore ownership before Hub writes into a previously served tree."""
        if self._needs_ownership_repair(repository):
            self._reclaim_repository_ownership(repository)

    def _reclaim_repository_ownership(self, repository: Path) -> bool:
        """Run the host-provided reclaimer over one cache tree.

        Failures are reported as ``False`` rather than raised so cache
        operations can fall back to the privileged removal path instead of
        failing only because the repair channel is unavailable.
        """
        reclaimer = self._ownership_reclaimer
        if reclaimer is None:
            return False
        try:
            return bool(reclaimer(repository))
        except Exception:
            return False

    def delete_model(
        self, model_id: str, drive_id: str | None = None,
    ) -> dict[str, Any]:
        model_id = validate_storage_model_id(model_id)
        if self.model_in_transfer(model_id, LOCAL_NODE_ID):
            raise RuntimeError("model is in use by a virtual NAS transfer")
        target_drive = validate_drive_id(drive_id) if drive_id is not None else None
        if target_drive is not None:
            hub = self._hub(target_drive)
            try:
                repository = self._model_path(validate_model_id(model_id), drive_id=target_drive)
            except ValueError:
                repository = None
            if repository is not None and repository.exists():
                if repository.is_symlink() or not repository.is_dir():
                    raise ValueError("cached model repository is not a safe directory")
                if repository.resolve().parent != hub:
                    raise ValueError("model cache path escapes the Hugging Face hub")
                if target_drive != DEFAULT_DRIVE_ID:
                    self._delete_cached_repository(repository, hub)
                    return {"ok": True, "model_id": model_id, "drive_id": target_drive}
                external_roots = self._external_model_roots_provider()
                has_external_copy = (
                    _external_comfyui_bundle_files(external_roots, model_id)
                    is not None
                    or bool(_external_comfyui_fallback_copies(
                        external_roots, model_id,
                    ))
                )
                if _is_complete_repository(repository) or not has_external_copy:
                    self._delete_cached_repository(repository, hub)
                    return {"ok": True, "model_id": model_id, "drive_id": target_drive}
            if target_drive == DEFAULT_DRIVE_ID:
                return self._delete_external_model(model_id)
            raise LookupError("cached model not found")
        # Legacy/unspecified drive_id: check primary first, then secondary drives.
        for drive in self.configured_drives():
            hub = drive.hub_path.expanduser().resolve()
            try:
                repository = self._model_path(validate_model_id(model_id), drive_id=drive.id)
            except ValueError:
                repository = None
            if repository is not None and repository.exists():
                if repository.is_symlink() or not repository.is_dir():
                    raise ValueError("cached model repository is not a safe directory")
                if repository.resolve().parent != hub:
                    raise ValueError("model cache path escapes the Hugging Face hub")
                if not drive.is_primary:
                    self._delete_cached_repository(repository, hub)
                    return {"ok": True, "model_id": model_id, "drive_id": drive.id}
                external_roots = self._external_model_roots_provider()
                has_external_copy = (
                    _external_comfyui_bundle_files(external_roots, model_id)
                    is not None
                    or bool(_external_comfyui_fallback_copies(
                        external_roots, model_id,
                    ))
                )
                if _is_complete_repository(repository) or not has_external_copy:
                    self._delete_cached_repository(repository, hub)
                    return {"ok": True, "model_id": model_id, "drive_id": drive.id}
                return self._delete_external_model(model_id)
        return self._delete_external_model(model_id)

    def _delete_cached_repository(self, repository: Path, hub: Path) -> None:
        """Delete a validated cache tree, repairing exact failed paths."""

        current_uid = _current_user_id()
        foreign_owned: list[Path] = []

        def repair_failed_path(function, raw_path, exc_info) -> None:
            path = Path(raw_path)
            try:
                metadata = path.lstat()
                reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
                if stat.S_ISLNK(metadata.st_mode) or (
                    reparse_flag
                    and getattr(metadata, "st_file_attributes", 0) & reparse_flag
                ):
                    raise OSError(
                        "refusing to change permissions through a link or reparse point"
                    )
                repairs = [(path, metadata)]
                # Removing an entry needs write access to the directory that
                # holds it, and rmtree reports the entry rather than that
                # directory. Repair the parent too, but never above the
                # repository this call already validated.
                if function in {os.rmdir, os.unlink}:
                    parent = path.parent
                    if parent != repository and parent.is_relative_to(repository):
                        repairs.append((parent, parent.lstat()))
                for candidate, candidate_metadata in repairs:
                    owner = _metadata_owner_id(candidate_metadata)
                    if (
                        current_uid is not None
                        and owner is not None
                        and owner != current_uid
                    ):
                        # Only the owner may change a path's mode, so an entry
                        # written by root cannot be repaired from this process.
                        foreign_owned.append(candidate)
                        raise OSError("cached model entry is owned by another user")
                for candidate, candidate_metadata in repairs:
                    permissions = stat.S_IWUSR
                    if stat.S_ISDIR(candidate_metadata.st_mode):
                        permissions |= stat.S_IRUSR | stat.S_IXUSR
                    candidate.chmod(candidate_metadata.st_mode | permissions)
            except OSError as repair_error:
                raise repair_error from exc_info[1]

        def attempt_removal() -> None:
            # A scandir permission failure cannot resume traversal from an
            # onerror callback. The first pass repairs only paths reported by
            # rmtree; a second pass then traverses the now-accessible tree.
            for _attempt in range(2):
                if not repository.exists():
                    return
                shutil.rmtree(repository, onerror=repair_failed_path)
            if repository.exists():
                raise PermissionError("cached model repository remains")

        try:
            attempt_removal()
            return
        except OSError as exc:
            if not foreign_owned:
                raise RuntimeError(
                    "could not delete cached model files; check cache ownership "
                    "and permissions"
                ) from exc
        # A root-writing model container leaves root-owned hub metadata in the
        # cache this node mounts into it. Restore this process's ownership
        # through the node's own Docker access and try again; passwordless
        # sudo stays as the fallback for agents that can elevate directly.
        if self._reclaim_repository_ownership(repository):
            try:
                attempt_removal()
                return
            except OSError:
                pass
        _remove_repository_with_privilege(repository, hub)

    def _delete_external_model(self, model_id: str) -> dict[str, Any]:
        """Unlink an externally managed ComfyUI bundle's real files.

        Every complete copy across the configured roots is re-resolved at
        delete time and every path is re-verified before anything is
        removed: regular files only, never symlinks, and always inside one
        of the currently configured, resolved ComfyUI model roots. Files are
        then staged by an in-directory rename and only unlinked once every
        copy staged successfully, so a mid-delete failure rolls back instead
        of leaving a half-deleted bundle. Directories and unrelated files
        are left untouched.
        """
        raw_roots = self._external_model_roots_provider()
        roots = []
        for raw_root in raw_roots:
            try:
                if raw_root.is_symlink() or not raw_root.is_dir():
                    continue
                roots.append(raw_root.resolve(strict=True))
            except OSError:
                continue
        copies = _external_comfyui_bundle_copies(raw_roots, model_id)
        if not copies:
            copies = _external_comfyui_fallback_copies(raw_roots, model_id)
        if not copies:
            raise LookupError("cached model not found")
        paths = [path for files in copies for path in files.values()]
        for path in paths:
            if path.is_symlink() or not path.is_file():
                raise ValueError("external model file is not a safe regular file")
            if not any(path.is_relative_to(root) for root in roots):
                raise ValueError("external model file escapes the ComfyUI model roots")
        staged: list[tuple[Path, Path]] = []
        try:
            for path in paths:
                staged_path = path.with_name(f"{path.name}.sparkdeck-deleting")
                os.replace(path, staged_path)
                staged.append((staged_path, path))
        except OSError as exc:
            for staged_path, original in reversed(staged):
                try:
                    os.replace(staged_path, original)
                except OSError:
                    pass
            raise RuntimeError(
                "could not stage external model files for deletion"
            ) from exc
        for staged_path, _ in staged:
            staged_path.unlink()
        return {"ok": True, "model_id": model_id}

    async def queue_transfer(
        self, model_id: str, source_node_id: str,
        target_node_ids: list[str], revision: str | None = None,
        workflow_id: str | None = None,
        workflow_node_ids: list[str] | None = None,
        requested_revision: str | None = None,
        *,
        source_drive_id: str | None = None,
        target_drive_ids: dict[str, str] | None = None,
        target_drive_id: str | None = None,
        transfer_targets: list[dict[str, str]] | None = None,
        mode: str = "copy",
    ) -> dict[str, Any]:
        async with self._queue_lock:
            return await self._queue_transfer(
                model_id, source_node_id, target_node_ids, revision,
                workflow_id, workflow_node_ids, requested_revision,
                source_drive_id=source_drive_id,
                target_drive_ids=target_drive_ids,
                target_drive_id=target_drive_id,
                transfer_targets=transfer_targets,
                mode=mode,
            )

    async def _queue_transfer(
        self, model_id: str, source_node_id: str,
        target_node_ids: list[str], revision: str | None = None,
        workflow_id: str | None = None,
        workflow_node_ids: list[str] | None = None,
        requested_revision: str | None = None,
        *,
        source_drive_id: str | None = None,
        target_drive_ids: dict[str, str] | None = None,
        target_drive_id: str | None = None,
        transfer_targets: list[dict[str, str]] | None = None,
        mode: str = "copy",
    ) -> dict[str, Any]:
        if not self.enabled:
            raise RuntimeError("virtual NAS is disabled")
        model_id = validate_model_id(model_id)
        revision = validate_revision(revision) if revision else None
        requested_revision = (
            validate_revision(requested_revision or revision)
            if revision else None
        )
        transfer_mode = str(mode or "copy").strip().lower()
        if transfer_mode not in _VALID_TRANSFER_MODES:
            raise ValueError("transfer mode must be 'copy' or 'move'")
        source_node_id = str(source_node_id or LOCAL_NODE_ID)
        source_drive = (
            validate_drive_id(source_drive_id)
            if source_drive_id is not None else None
        )
        resolved_targets: list[tuple[str, str]] = []
        seen_target_pairs: set[tuple[str, str]] = set()
        if transfer_targets:
            for item in transfer_targets:
                node_val = str(item.get("node_id") or "").strip()
                if not node_val:
                    continue
                drive_val = validate_drive_id(item.get("drive_id"))
                pair = (node_val, drive_val)
                if pair not in seen_target_pairs:
                    seen_target_pairs.add(pair)
                    resolved_targets.append(pair)
        else:
            drive_map = target_drive_ids or {}
            for raw_node in target_node_ids:
                node_val = str(raw_node or "").strip()
                if not node_val:
                    continue
                drive_val = validate_drive_id(
                    drive_map.get(node_val)
                    if node_val in drive_map
                    else target_drive_id
                )
                pair = (node_val, drive_val)
                if pair not in seen_target_pairs:
                    seen_target_pairs.add(pair)
                    resolved_targets.append(pair)
        if not resolved_targets:
            raise ValueError("target_node_ids must contain at least one node")
        if transfer_mode == "move" and len(resolved_targets) > 1:
            raise ValueError("move transfers support only a single target drive")
        source_status = await self._validate_online_node(source_node_id)
        target_statuses: dict[str, dict[str, Any]] = {}
        for target_node, _target_drive in resolved_targets:
            if target_node not in target_statuses:
                target_statuses[target_node] = (
                    source_status
                    if target_node == source_node_id
                    else await self._validate_online_node(target_node)
                )
        source_storage = await self._node_storage(source_node_id)
        if source_drive is not None:
            source_drive_info = self._select_drive_storage(source_storage, source_drive)
            source_candidates = source_drive_info["models"]
        else:
            source_candidates = source_storage["models"]
        source_model = next(
            (
                item for item in source_candidates
                if item.get("model_id") == model_id
                and (not revision or holds_requested_revision(
                    item, revision, requested_revision,
                ))
            ),
            None,
        )
        if source_model is None:
            raise LookupError("cached source model revision not found")
        if source_drive is None:
            source_drive = validate_drive_id(source_model.get("drive_id"))
        for target_node, target_drive in resolved_targets:
            if target_node == source_node_id and target_drive == source_drive:
                raise ValueError(
                    "source and target nodes must be different"
                    if source_drive == DEFAULT_DRIVE_ID and len(source_storage.get("drives") or []) <= 1
                    else "source and target drives must be different"
                )
            if (
                target_node == source_node_id
                and source_node_id != LOCAL_NODE_ID
                and VIRTUAL_NAS_MULTI_DRIVE_CAPABILITY
                not in (source_status.get("capabilities") or [])
            ):
                raise RuntimeError(
                    f"node '{source_status.get('name', source_node_id)}' must be updated "
                    "before transferring between local drives"
                )
            if (
                source_node_id != LOCAL_NODE_ID
                and source_drive != DEFAULT_DRIVE_ID
                and VIRTUAL_NAS_MULTI_DRIVE_CAPABILITY
                not in (source_status.get("capabilities") or [])
            ):
                raise RuntimeError(
                    f"node '{source_status.get('name', source_node_id)}' must be updated "
                    "to export from a secondary drive"
                )
            if (
                target_node != LOCAL_NODE_ID
                and target_drive != DEFAULT_DRIVE_ID
                and VIRTUAL_NAS_MULTI_DRIVE_CAPABILITY
                not in (target_statuses[target_node].get("capabilities") or [])
            ):
                raise RuntimeError(
                    f"node '{target_statuses[target_node].get('name', target_node)}' must be updated "
                    "to import to a secondary drive"
                )
        if source_model.get("partial"):
            raise RuntimeError("partial cached models cannot be transferred")
        if source_model.get("transferable") is False:
            raise RuntimeError(
                "model weights cannot be transferred from their current storage location"
            )
        model_size = _nonnegative_int(
            source_model.get("transfer_size_bytes")
            or source_model.get("size_bytes")
        )
        if model_size <= 0:
            raise RuntimeError("source node did not report a usable cached model size")
        existing_targets: list[str] = []
        node_storages: dict[str, dict[str, Any]] = {source_node_id: source_storage}
        target_drive_storages: dict[tuple[str, str], dict[str, Any]] = {}
        for target_node, target_drive in resolved_targets:
            duplicate = next((
                job for job in self.jobs
                if job["model_id"] == model_id
                and job["target_node_id"] == target_node
                and validate_drive_id(job.get("target_drive_id")) == target_drive
                and job["status"] in _ACTIVE_TRANSFER_STATES
            ), None)
            if duplicate:
                raise ValueError(
                    f"an active model preparation for '{model_id}' to node "
                    f"'{target_node}' already exists"
                )
            storage = node_storages.get(target_node)
            if storage is None:
                storage = await self._node_storage(target_node)
                node_storages[target_node] = storage
            drive_storage = self._select_drive_storage(storage, target_drive)
            target_drive_storages[(target_node, target_drive)] = drive_storage
            if any(
                item.get("model_id") == model_id for item in drive_storage["models"]
            ):
                label = (
                    f"{target_node}:{target_drive}"
                    if target_drive != DEFAULT_DRIVE_ID else target_node
                )
                existing_targets.append(label)
        if existing_targets:
            raise FileExistsError(
                f"cached model already exists on target node(s): {', '.join(existing_targets)}"
            )
        required_free = transfer_required_free_bytes(model_size)
        for target_node, target_drive in resolved_targets:
            raw_free = target_drive_storages[(target_node, target_drive)].get("free_size")
            free_bytes = None if raw_free is None else _nonnegative_int(raw_free)
            if free_bytes is None:
                raise RuntimeError(
                    f"target node '{target_node}' did not report free disk capacity"
                )
            if free_bytes < required_free:
                raise RuntimeError(
                    f"target node '{target_node}' has insufficient free disk space "
                    f"({free_bytes} bytes available; {required_free} bytes required "
                    "for direct file staging)"
                )

        created = time.time()
        jobs = []
        for target_node, target_drive in resolved_targets:
            job = {
                "id": str(uuid.uuid4()), "kind": "transfer", "model_id": model_id,
                "source_node_id": source_node_id,
                "source_drive_id": source_drive,
                "target_node_id": target_node,
                "target_drive_id": target_drive,
                "transfer_mode": transfer_mode,
                "revision": revision,
                "requested_revision": requested_revision,
                "depends_on_job_id": None,
                "workflow_id": workflow_id,
                "workflow_node_ids": list(workflow_node_ids or []),
                "status": "queued",
                "bytes_total": model_size,
                "bytes_transferred": 0, "created_at": created,
                "started_at": None,
                "completed_at": None, "error": None,
            }
            self.jobs.append(job)
            jobs.append(dict(job))
        self._save()
        self.start()
        self._wake.set()
        return {"job_ids": [job["id"] for job in jobs], "jobs": jobs}

    async def queue_download_and_transfer(
        self,
        model_id: str,
        revision: str,
        download_node_id: str,
        transfer_target_node_ids: list[str],
        expected_bytes: int,
        workflow_id: str | None = None,
        workflow_node_ids: list[str] | None = None,
        additional_download_node_ids: list[str] | None = None,
        source_node_id: str | None = None,
        requested_revision: str | None = None,
        require_partial_cache: bool = False,
        download_cache_baseline_bytes: int | None = None,
        files: list[str] | None = None,
        target_drive_ids: dict[str, str] | None = None,
        source_drive_id: str | None = None,
    ) -> dict[str, Any]:
        async with self._queue_lock:
            return await self._queue_download_and_transfer(
                model_id, revision, download_node_id,
                transfer_target_node_ids, expected_bytes, workflow_id,
                workflow_node_ids, additional_download_node_ids,
                source_node_id, requested_revision, require_partial_cache,
                download_cache_baseline_bytes, files,
                target_drive_ids=target_drive_ids,
                source_drive_id=source_drive_id,
            )

    async def _queue_download_and_transfer(
        self,
        model_id: str,
        revision: str,
        download_node_id: str,
        transfer_target_node_ids: list[str],
        expected_bytes: int,
        workflow_id: str | None = None,
        workflow_node_ids: list[str] | None = None,
        additional_download_node_ids: list[str] | None = None,
        source_node_id: str | None = None,
        requested_revision: str | None = None,
        require_partial_cache: bool = False,
        download_cache_baseline_bytes: int | None = None,
        files: list[str] | None = None,
        target_drive_ids: dict[str, str] | None = None,
        source_drive_id: str | None = None,
    ) -> dict[str, Any]:
        """Persist resumable Hub downloads and any dependent NAS fan-out.

        ``files`` narrows the Hub download to one selected file set (a GGUF
        quantization): the job stays file-scoped end to end instead of
        pulling the whole repository.
        """
        if not self.enabled:
            raise RuntimeError("virtual NAS is disabled")
        model_id = validate_model_id(model_id)
        revision = validate_revision(revision)
        if not _is_commit_sha(revision):
            raise ValueError("download revision must be an immutable Hugging Face commit SHA")
        requested_revision = validate_revision(requested_revision or revision)
        expected_bytes = _nonnegative_int(expected_bytes)
        if expected_bytes <= 0:
            raise ValueError("expected_bytes must be positive")
        selected_files = None
        if files is not None:
            selected_files = list(dict.fromkeys(
                _validate_repo_relative_file(filename) for filename in files
            ))
            if not selected_files:
                raise ValueError("at least one repository file must be selected")
        drive_map = {
            str(k): validate_drive_id(v)
            for k, v in (target_drive_ids or {}).items()
            if k
        }
        download_node_id = str(download_node_id or LOCAL_NODE_ID)
        download_nodes = list(dict.fromkeys([
            download_node_id,
            *(str(value) for value in (additional_download_node_ids or []) if value),
        ]))
        explicit_baseline = (
            _nonnegative_int(download_cache_baseline_bytes)
            if download_cache_baseline_bytes is not None else None
        )
        download_baselines: dict[str, int] = {}
        download_progress_bytes: dict[str, int] = {}
        targets = list(dict.fromkeys(
            str(value) for value in transfer_target_node_ids if value
        ))
        overlap = sorted(set(download_nodes) & set(targets))
        if overlap:
            raise ValueError(
                "download nodes cannot also be transfer targets: "
                + ", ".join(overlap)
            )
        transfer_source = str(source_node_id) if source_node_id else download_node_id
        if transfer_source in targets:
            raise ValueError("source node cannot also be a transfer target")

        for node_id in download_nodes:
            status = await self._validate_download_node(node_id)
            target_drive = drive_map.get(node_id, DEFAULT_DRIVE_ID)
            if (
                node_id != LOCAL_NODE_ID
                and target_drive != DEFAULT_DRIVE_ID
                and VIRTUAL_NAS_MULTI_DRIVE_CAPABILITY
                not in (status.get("capabilities") or [])
            ):
                raise RuntimeError(
                    f"node '{status.get('name', node_id)}' must be updated "
                    "before downloading to a secondary drive"
                )
        if targets and transfer_source not in download_nodes:
            await self._validate_online_node(transfer_source)
        for target in targets:
            status = await self._validate_online_node(target)
            target_drive = drive_map.get(target, DEFAULT_DRIVE_ID)
            if (
                target != LOCAL_NODE_ID
                and target_drive != DEFAULT_DRIVE_ID
                and VIRTUAL_NAS_MULTI_DRIVE_CAPABILITY
                not in (status.get("capabilities") or [])
            ):
                raise RuntimeError(
                    f"node '{status.get('name', target)}' must be updated "
                    "before transferring to a secondary drive"
                )

        active_target_pairs = {
            (job["target_node_id"], validate_drive_id(job.get("target_drive_id")))
            for job in self.jobs
            if job.get("model_id") == model_id
            and job.get("status") in _ACTIVE_TRANSFER_STATES
        }
        requested_pairs = {
            (node_id, drive_map.get(node_id, DEFAULT_DRIVE_ID))
            for node_id in (*download_nodes, *targets)
        }
        duplicate_nodes = sorted({
            node_id for node_id, drive_id in (active_target_pairs & requested_pairs)
        })
        if duplicate_nodes:
            raise ValueError(
                "an active model preparation already exists for node(s): "
                + ", ".join(duplicate_nodes)
            )

        for node_id in download_nodes:
            target_drive = drive_map.get(node_id, DEFAULT_DRIVE_ID)
            download_storage = self._select_drive_storage(
                await self._node_storage(node_id), target_drive,
            )
            cached_model = next((
                item for item in download_storage["models"]
                if item.get("model_id") == model_id
            ), None)
            if require_partial_cache and not (
                cached_model
                and (cached_model.get("partial") or cached_model.get("has_partial_download"))
            ):
                raise LookupError(
                    f"partial model cache no longer exists on node '{node_id}'"
                )
            if selected_files is not None and node_id == download_node_id:
                baseline = _nonnegative_int((cached_model or {}).get("size_bytes"))
                cached_bytes = min(
                    expected_bytes,
                    selected_files_cache_bytes(
                        cached_model, revision, selected_files,
                    ),
                )
            else:
                fallback_cached = partial_download_size_bytes(cached_model, revision)
                baseline = (
                    explicit_baseline
                    if node_id == download_node_id and explicit_baseline is not None
                    else max(
                        0,
                        _nonnegative_int((cached_model or {}).get("size_bytes"))
                        - fallback_cached,
                    )
                )
                cached_bytes = min(
                    expected_bytes,
                    cached_download_bytes(cached_model, baseline, revision),
                )
            download_baselines[node_id] = baseline
            download_progress_bytes[node_id] = cached_bytes
            download_required = download_required_free_bytes(
                expected_bytes, cached_bytes,
            )
            download_free = _optional_nonnegative_int(download_storage.get("free_size"))
            if download_free is None:
                raise RuntimeError(
                    f"download node '{node_id}' did not report free cache capacity"
                )
            if download_free < download_required:
                raise RuntimeError(
                    f"download node '{node_id}' has insufficient free cache space "
                    f"({download_free} bytes available; {download_required} bytes required)"
                )

        transfer_bytes = expected_bytes
        resolved_source_drive = (
            validate_drive_id(source_drive_id)
            if source_drive_id is not None
            else drive_map.get(transfer_source, DEFAULT_DRIVE_ID)
        )
        if targets and transfer_source not in download_nodes:
            source_storage = await self._node_storage(transfer_source)
            source_candidates = (
                self._select_drive_storage(source_storage, resolved_source_drive)["models"]
                if source_drive_id is not None
                else source_storage["models"]
            )
            source_model = next((
                item for item in source_candidates
                if item.get("model_id") == model_id
                and holds_requested_revision(item, revision, requested_revision)
            ), None)
            if source_model is None:
                raise LookupError("cached source model revision not found")
            if source_drive_id is None:
                resolved_source_drive = validate_drive_id(source_model.get("drive_id"))
            transfer_bytes = _nonnegative_int(source_model.get("size_bytes"))
            if transfer_bytes <= 0:
                raise RuntimeError("source node did not report a usable cached model size")
        transfer_required = transfer_required_free_bytes(transfer_bytes)
        for target in targets:
            target_drive = drive_map.get(target, DEFAULT_DRIVE_ID)
            storage = self._select_drive_storage(
                await self._node_storage(target), target_drive,
            )
            if any(item.get("model_id") == model_id for item in storage["models"]):
                raise FileExistsError(
                    f"cached model already exists on target node '{target}'"
                )
            free_bytes = _optional_nonnegative_int(storage.get("free_size"))
            if free_bytes is None:
                raise RuntimeError(
                    f"target node '{target}' did not report free cache capacity"
                )
            if free_bytes < transfer_required:
                raise RuntimeError(
                    f"target node '{target}' has insufficient free cache space "
                    f"({free_bytes} bytes available; {transfer_required} bytes required)"
                )

        created = time.time()
        jobs = [{
            "id": str(uuid.uuid4()), "kind": "download", "model_id": model_id,
            "source_node_id": "huggingface",
            "source_drive_id": DEFAULT_DRIVE_ID,
            "target_node_id": node_id,
            "target_drive_id": drive_map.get(node_id, DEFAULT_DRIVE_ID),
            "transfer_mode": "copy",
            "revision": revision, "depends_on_job_id": None,
            "requested_revision": requested_revision,
            "require_partial_cache": bool(require_partial_cache),
            # Only the primary download node pulls the selected file set;
            # additional download nodes keep whole-repository semantics.
            "selected_files": (
                list(selected_files)
                if selected_files is not None and node_id == download_node_id
                else None
            ),
            "download_cache_baseline_bytes": download_baselines[node_id],
            "download_attempted_at": None,
            "download_attempt_start_bytes": None,
            "legacy_download_attempt_tracking": False,
            "workflow_id": workflow_id,
            "workflow_node_ids": list(workflow_node_ids or []),
            "status": "queued", "bytes_total": expected_bytes,
            "bytes_transferred": download_progress_bytes[node_id],
            "created_at": created,
            "started_at": None, "completed_at": None, "error": None,
        } for node_id in download_nodes]
        primary_download_job = jobs[0]
        for target in targets:
            jobs.append({
                "id": str(uuid.uuid4()), "kind": "transfer", "model_id": model_id,
                "source_node_id": transfer_source,
                "source_drive_id": resolved_source_drive,
                "target_node_id": target,
                "target_drive_id": drive_map.get(target, DEFAULT_DRIVE_ID),
                "transfer_mode": "copy",
                "revision": revision,
                "requested_revision": requested_revision,
                "depends_on_job_id": (
                    None if source_node_id else primary_download_job["id"]
                ),
                "workflow_id": workflow_id,
                "workflow_node_ids": list(workflow_node_ids or []),
                "status": "queued", "bytes_total": transfer_bytes,
                "bytes_transferred": 0, "created_at": created,
                "started_at": None, "completed_at": None, "error": None,
            })
        self.jobs.extend(jobs)
        self._save()
        self.start()
        self._wake.set()
        return {"job_ids": [job["id"] for job in jobs], "jobs": [dict(job) for job in jobs]}

    async def cancel_transfer(self, job_id: str) -> dict[str, Any]:
        job = next((item for item in self.jobs if item["id"] == job_id), None)
        if job is None:
            raise LookupError("transfer not found")
        if job["status"] in _FINAL_TRANSFER_STATES:
            return dict(job)
        if job.get("kind") == "download" and job["status"] == "running" and not job.get("download_cancelable"):
            raise RuntimeError(
                "a running Hugging Face download cannot be canceled safely; "
                "it is resumable and will finish or fail"
            )
        if job["status"] == "running":
            job["phase"] = "canceling"
            job["phase_started_at"] = time.time()
            job["error"] = None
            event = self._cancel_events.get(job_id)
            if event:
                event.set()
            self._save()
            self._wake.set()
            return dict(job)
        job["status"] = "canceled"
        job["completed_at"] = time.time()
        job["error"] = None
        self._cancel_download_dependents(job_id)
        event = self._cancel_events.get(job_id)
        if event:
            event.set()
        self._save()
        self._wake.set()
        return dict(job)

    def _cancel_download_dependents(self, job_id: str) -> None:
        for dependent in self.jobs:
            if dependent.get("depends_on_job_id") == job_id and dependent["status"] == "queued":
                dependent.update(status="canceled", completed_at=time.time(), error=None)
                self._cancel_download_dependents(dependent["id"])

    async def _await_download_with_cancel(self, operation, event: asyncio.Event, cancel_writer, job: dict) -> Any:
        worker = asyncio.ensure_future(operation)
        stop = asyncio.create_task(event.wait())
        pending_error = None
        try:
            while True:
                await asyncio.wait({stop} if pending_error else {worker, stop}, return_when=asyncio.FIRST_COMPLETED)
                if event.is_set():
                    try:
                        await cancel_writer()
                    except Exception:
                        # Retain queue ownership of the live HTTP/writer. A
                        # retry can send Stop again; no terminal state is safe.
                        job["phase"] = "canceling"
                        job["error"] = "Could not confirm download cancellation; retry Stop or check the node"
                        self._save()
                        event.clear()
                        stop = asyncio.create_task(event.wait())
                        continue
                    if not worker.done():
                        # The agent has acknowledged writer exit. Closing the
                        # now-unneeded HTTP waiter cannot leave cache writes.
                        worker.cancel()
                    await asyncio.gather(worker, return_exceptions=True)
                    if pending_error is not None:
                        raise pending_error
                    raise TransferCanceled()
                try:
                    return await worker
                except Exception as exc:
                    # A dropped HTTP connection does not establish that an
                    # agent writer stopped. Confirm exit before releasing the
                    # model/node reservation or surfacing a terminal failure.
                    pending_error = exc
                    event.set()
        except asyncio.CancelledError:
            async def stop_before_shutdown():
                while True:
                    try:
                        await cancel_writer()
                        break
                    except Exception:
                        job["phase"] = "canceling"
                        job["error"] = "Could not confirm download cancellation; retry Stop or check the node"
                        self._save()
                        await asyncio.sleep(1)
                if not worker.done():
                    worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)

            await self._await_uncancelable(stop_before_shutdown())
            raise
        finally:
            stop.cancel()
            await asyncio.gather(stop, return_exceptions=True)

    def model_in_transfer(self, model_id: str, node_id: str | None = None) -> bool:
        # Delete also calls this guard for generic ComfyUI inventory entries,
        # whose storage-only identity may contain a display-space.
        model_id = validate_storage_model_id(model_id)
        local_stream = bool(
            node_id in (None, LOCAL_NODE_ID)
            and self._streaming_models.get(model_id, 0)
        )
        return local_stream or any(
            job["model_id"] == model_id and job["status"] in _ACTIVE_TRANSFER_STATES
            and (
                node_id is None
                or node_id in {job["source_node_id"], job["target_node_id"]}
            )
            for job in self.jobs
        )

    @contextmanager
    def transfer_operation(self, model_id: str):
        """Admit controller operations outside the durable transfer queue."""
        task = asyncio.current_task()
        self._reserve_stream(model_id)
        self._transfer_tasks[task] = self._transfer_tasks.get(task, 0) + 1
        try:
            yield
        finally:
            remaining = self._transfer_tasks[task] - 1
            if remaining:
                self._transfer_tasks[task] = remaining
            else:
                self._transfer_tasks.pop(task, None)
            self._release_stream(model_id)

    def _reserve_stream(self, model_id: str) -> None:
        try:
            task = asyncio.current_task()
        except RuntimeError:
            task = None
        if self._update_reserved and not (
            task is not None
            and (task in self._transfer_tasks or task in self._active.values())
        ):
            raise RuntimeError("node update is pending; retry the transfer after the update")
        self._streaming_models[model_id] = self._streaming_models.get(model_id, 0) + 1

    def _release_stream(self, model_id: str) -> None:
        remaining = self._streaming_models.get(model_id, 0) - 1
        if remaining > 0:
            self._streaming_models[model_id] = remaining
        else:
            self._streaming_models.pop(model_id, None)

    def reserve_update(self) -> None:
        """Atomically stop admitting new work before waiting for current copies."""
        self._update_loop = asyncio.get_running_loop()
        self._update_generation += 1
        self._update_reserved = True
        self._wake.set()

    async def wait_for_transfers(self) -> None:
        """Include both endpoint streams and controller-coordinated peer jobs."""
        while self._streaming_models or any(
            not task.done() for task in self._active.values()
        ):
            await asyncio.sleep(0.1)

    def end_update(self) -> None:
        """Release on the owning loop, including status checks in worker threads."""
        owner = self._update_loop
        generation = self._update_generation
        try:
            current = asyncio.get_running_loop()
        except RuntimeError:
            current = None
        if owner is not None and owner is not current:
            try:
                owner.call_soon_threadsafe(self._end_update_on_loop, generation)
            except RuntimeError:
                if not owner.is_closed():
                    raise
            return
        self._end_update_on_loop(generation)

    def _end_update_on_loop(self, generation: int) -> None:
        if generation != self._update_generation:
            return
        self._update_reserved = False
        self._wake.set()

    def _validate_node(self, node_id: str) -> None:
        if node_id == LOCAL_NODE_ID:
            return
        node = self.node_registry.get(node_id)
        if not node:
            raise ValueError(f"unknown node_id '{node_id}'")
        if not node.get("enabled", True):
            raise ValueError(f"node_id '{node_id}' is disabled")

    async def _validate_online_node(self, node_id: str) -> dict[str, Any]:
        self._validate_node(node_id)
        if node_id == LOCAL_NODE_ID:
            return {
                "id": LOCAL_NODE_ID, "online": True,
                "disk": {"free": _local_free_bytes(self._hub())},
            }
        node = self.node_registry.get(node_id)
        # Queueing is preceded by a cluster/preflight inventory. Reuse that
        # fresh status instead of bypassing the probe cache and allowing a
        # second transient callback failure to misclassify a live node.
        status = await self.node_registry.probe(node)
        if not status.get("online"):
            raise RuntimeError(f"node '{node.get('name', node_id)}' is offline")
        return status

    async def _validate_download_node(self, node_id: str) -> dict[str, Any]:
        status = await self._validate_online_node(node_id)
        if (
            node_id != LOCAL_NODE_ID
            and VIRTUAL_NAS_DOWNLOAD_CAPABILITY
            not in (status.get("capabilities") or [])
        ):
            raise RuntimeError(
                f"node '{status.get('name', node_id)}' must be updated before "
                "it can download models from Hugging Face"
            )
        return status

    def _record_node_fs_groups(
        self, node_id: str, drives: list[dict[str, Any]],
    ) -> None:
        """Map each drive on *node_id* to its canonical filesystem drive ID."""
        group_owner: dict[Any, str] = {}
        mapping: dict[str, str] = {}
        for drive in drives:
            d_id = validate_drive_id(drive.get("id"))
            fg = drive.get("fs_group")
            if fg is None:
                mapping[d_id] = d_id
            elif fg in group_owner:
                mapping[d_id] = group_owner[fg]
            else:
                group_owner[fg] = d_id
                mapping[d_id] = d_id
        self._node_drive_fs_groups[node_id] = mapping

    async def _node_storage(self, node_id: str) -> dict[str, Any]:
        if node_id == LOCAL_NODE_ID:
            drives = await asyncio.to_thread(self.drives_inventory)
            self._record_node_fs_groups(LOCAL_NODE_ID, drives)
            models = await asyncio.to_thread(self.inventory)
            primary_free = (
                drives[0].get("free_size")
                if drives else await asyncio.to_thread(self.free_bytes)
            )
            return {
                "models": models,
                "free_size": primary_free,
                "drives": drives,
            }
        payload = await self.node_registry.request(
            node_id, "GET", "/api/agent/virtual-nas/inventory", timeout=30,
        )
        models = list((payload or {}).get("models") or [])
        free_size = (payload or {}).get("free_size")
        raw_drives = (payload or {}).get("drives")
        if isinstance(raw_drives, list) and raw_drives:
            drives = [dict(item) for item in raw_drives if isinstance(item, dict)]
        else:
            drives = [{
                "id": DEFAULT_DRIVE_ID,
                "label": DEFAULT_DRIVE_LABEL,
                "is_primary": True,
                "free_size": free_size,
                "total_size": None,
                "models": models,
            }]
        self._record_node_fs_groups(node_id, drives)
        return {
            "models": models,
            "free_size": free_size,
            "drives": drives,
        }

    @staticmethod
    def _select_drive_storage(
        storage: dict[str, Any], drive_id: str | None = None,
    ) -> dict[str, Any]:
        target_drive = validate_drive_id(drive_id)
        drives = storage.get("drives") or []
        for drive in drives:
            if str(drive.get("id") or DEFAULT_DRIVE_ID) == target_drive:
                return drive
        if target_drive == DEFAULT_DRIVE_ID:
            return {
                "id": DEFAULT_DRIVE_ID,
                "label": DEFAULT_DRIVE_LABEL,
                "is_primary": True,
                "free_size": storage.get("free_size"),
                "total_size": None,
                "models": list(storage.get("models") or []),
            }
        raise LookupError(f"storage drive '{target_drive}' not found on node")

    @staticmethod
    def _endpoint_key(node_id: str, drive_id: str | None = None) -> str:
        drive = validate_drive_id(drive_id)
        return node_id if drive == DEFAULT_DRIVE_ID else f"{node_id}::{drive}"

    def _resolve_endpoint_key(self, node_id: str, drive_id: str | None = None) -> str:
        """Resolve a scheduling endpoint, collapsing drives sharing a filesystem."""
        drive = validate_drive_id(drive_id)
        if node_id == LOCAL_NODE_ID:
            configured = self.configured_drives()
            fs_groups = drive_fs_group_map(configured)
            target_group = fs_groups.get(drive)
            if target_group is not None:
                for cfg in configured:
                    if fs_groups.get(cfg.id) == target_group:
                        drive = cfg.id
                        break
        else:
            drive = self._node_drive_fs_groups.get(node_id, {}).get(drive, drive)
        return self._endpoint_key(node_id, drive)

    def _resolved_job_endpoints(self, job: dict[str, Any]) -> frozenset[str]:
        """Filesystem-aware endpoints one queue job occupies while running."""
        endpoints = {
            self._resolve_endpoint_key(
                job["target_node_id"], job.get("target_drive_id"),
            )
        }
        source = job.get("source_node_id")
        if source and job.get("kind") != "download":
            endpoints.add(
                self._resolve_endpoint_key(source, job.get("source_drive_id"))
            )
        return frozenset(endpoints)

    @classmethod
    def _job_endpoints(cls, job: dict[str, Any]) -> frozenset[str]:
        """Cluster (node, drive) endpoints one queue job occupies while running.

        A Hub download reads from Hugging Face instead of a paired node, so it
        occupies only the receiving (node, drive). Same-machine local transfers
        occupy both their source and destination drives without blocking
        unrelated drives on the same machine.
        """
        endpoints = {
            cls._endpoint_key(job["target_node_id"], job.get("target_drive_id"))
        }
        source = job.get("source_node_id")
        if source and job.get("kind") != "download":
            endpoints.add(
                cls._endpoint_key(source, job.get("source_drive_id"))
            )
        return frozenset(endpoints)

    def _busy_nodes(self) -> set[str]:
        """Endpoints already occupied by a running job."""
        busy: set[str] = set()
        for endpoints in self._active_endpoints.values():
            busy |= endpoints
        return busy

    def _next_queue_job(self, busy: set[str]) -> dict[str, Any] | None:
        """Oldest queued job whose dependency and drive endpoints are free."""
        for candidate in self.jobs:
            if candidate["status"] != "queued":
                continue
            dependency_id = candidate.get("depends_on_job_id")
            if dependency_id:
                dependency = next((
                    item for item in self.jobs
                    if item["id"] == dependency_id
                ), None)
                if dependency is None or dependency["status"] in {"failed", "canceled"}:
                    candidate["status"] = "failed"
                    candidate["completed_at"] = time.time()
                    candidate["error"] = "required source download did not complete"
                    self._save()
                    continue
                if dependency["status"] != "completed":
                    continue
            if self._resolved_job_endpoints(candidate) & busy:
                continue
            return candidate
        return None

    async def _dispatch_loop(self) -> None:
        try:
            while True:
                for active_key, task in list(self._active.items()):
                    if task.done():
                        self._active.pop(active_key, None)
                        self._active_endpoints.pop(active_key, None)
                # Jobs on independent (node, filesystem) endpoints run concurrently.
                while not self._update_reserved:
                    job = self._next_queue_job(self._busy_nodes())
                    if job is None:
                        break
                    active_key = self._resolve_endpoint_key(
                        job["target_node_id"], job.get("target_drive_id"),
                    )
                    runner = self._run_download if job.get("kind") == "download" else self._run_transfer
                    task = asyncio.create_task(runner(job))
                    self._active[active_key] = task
                    self._active_endpoints[active_key] = self._resolved_job_endpoints(job)
                    task.add_done_callback(lambda _task: self._wake.set())
                self._wake.clear()
                try:
                    # Keep cancellation in this task. On Python 3.11 wait_for
                    # can swallow shutdown cancellation when its child waiter
                    # completes at the same moment a transfer wakes the queue.
                    async with asyncio.timeout(0.5):
                        await self._wake.wait()
                except TimeoutError:
                    pass
        except asyncio.CancelledError:
            raise

    async def _download_selected_files(self, job: dict[str, Any], token: str) -> None:
        """Run one selected-file Hub download to its durable conclusion.

        The whole-repository runner is built around complete-revision
        inventory checks and Hub size refreshes; a selected GGUF
        quantization gates on exactly its own files at queue time, so this
        branch only dispatches the file-scoped download. Progress comes
        from the inventory overlay the Storage page already reports for
        running download jobs.
        """
        selected = list(dict.fromkeys(
            _validate_repo_relative_file(filename)
            for filename in job["selected_files"]
        ))
        if not selected:
            raise ValueError("download job does not name any selected repository file")
        revision = job.get("revision") or "main"
        target_drive = validate_drive_id(job.get("target_drive_id"))
        if job.get("require_partial_cache"):
            storage = self._select_drive_storage(
                await self._node_storage(job["target_node_id"]), target_drive,
            )
            cached_model = next((
                item for item in storage["models"]
                if item.get("model_id") == job["model_id"]
            ), None)
            if not has_selected_files_marker(
                cached_model, revision, selected,
            ):
                raise LookupError("partial model cache no longer exists")
        requested_revision = job.get("requested_revision") or revision
        bandwidth_mbps = self._download_bandwidth_mbps()
        if job["target_node_id"] == LOCAL_NODE_ID:
            dl_kwargs: dict[str, Any] = {
                "explicit_token": token,
                "requested_revision": requested_revision,
            }
            if target_drive != DEFAULT_DRIVE_ID:
                dl_kwargs["drive_id"] = target_drive
            operation = self.download_model_files_checked(
                job["model_id"], revision, selected, **dl_kwargs,
            )
        else:
            download_status = await self._validate_download_node(
                job["target_node_id"],
            )
            json_body = {
                "revision": revision,
                "requested_revision": requested_revision,
                "hf_token": token,
                "files": selected,
            }
            if target_drive != DEFAULT_DRIVE_ID:
                if VIRTUAL_NAS_MULTI_DRIVE_CAPABILITY not in (
                    download_status.get("capabilities") or []
                ):
                    raise RuntimeError(
                        f"node '{download_status.get('name', job['target_node_id'])}' "
                        "must be updated before downloading to a secondary drive"
                    )
                json_body["drive_id"] = target_drive
            if VIRTUAL_NAS_DOWNLOAD_BANDWIDTH_CAPABILITY in (
                download_status.get("capabilities") or []
            ):
                # An explicit 0 overrides a stale node-local cap; omitting the
                # field (old agents that would reject it) keeps node-local.
                json_body["max_download_bandwidth_mbps"] = bandwidth_mbps
                # The full controller cap rides along as the re-rate
                # denominator: the agent scales this dispatch by its share
                # of THAT value, not of its own (possibly stale) setting.
                json_body["cluster_bandwidth_mbps"] = bandwidth_mbps
            elif bandwidth_mbps > 0:
                # An older agent would apply its node-local (usually
                # unlimited) setting and silently bypass the cluster cap.
                raise RuntimeError(
                    "cluster node cannot enforce the download bandwidth "
                    f"limit; upgrade the agent on node {job['target_node_id']} "
                    "or set the limit to 0"
                )
            operation = self.node_registry.request(
                job["target_node_id"], "POST",
                self._model_agent_path(job["model_id"], "download"),
                json_body=json_body,
                timeout=capped_transfer_timeout_seconds(
                    bandwidth_mbps, job.get("bytes_total"),
                    default=24 * 60 * 60, floor=24 * 60 * 60,
                ),
            )
        # Every dispatched download carries the full node-wide cap, so only
        # one may run cluster-wide at a time (see the constructor lock note).
        # Unlimited dispatches take no slot: serializing them would regress
        # the per-node parallelism the dispatcher is built for.
        async with self.dispatched_download_slot(bandwidth_mbps > 0):
            result = await self._await_uncancelable(operation)
        if (result or {}).get("status") == "canceled":
            raise TransferCanceled()
        if not (result or {}).get("ok"):
            raise RuntimeError("selected file download did not complete")
        job.update({
            "status": "completed",
            "bytes_transferred": job["bytes_total"],
            "completed_at": time.time(),
        })

    async def _run_download(self, job: dict[str, Any]) -> None:
        event = asyncio.Event()
        self._cancel_events[job["id"]] = event
        # The file-scoped download endpoint has no cancel admission, so a
        # selected-file job is resumable but never cancelable mid-flight.
        job.update({
            "status": "running", "started_at": time.time(),
            "download_cancelable": not bool(job.get("selected_files")),
            "phase": "preparing", "phase_started_at": time.time(),
            "completed_at": None, "error": None,
        })
        self._save()
        token = str(self._token_provider() or "").strip()
        try:
            if job.get("selected_files"):
                await self._download_selected_files(job, token)
                return
            target_drive = validate_drive_id(job.get("target_drive_id"))
            storage = self._select_drive_storage(
                await self._node_storage(job["target_node_id"]), target_drive,
            )
            already_complete = next((
                item for item in storage["models"]
                if item.get("model_id") == job["model_id"]
                and self._has_revision(
                    item, job.get("revision") or "main",
                    job.get("requested_revision") or job.get("revision") or "main",
                )
            ), None)
            immutable_complete = next((
                item for item in storage["models"]
                if item.get("model_id") == job["model_id"]
                and self._has_revision(
                    item, job.get("revision") or "main",
                    job.get("revision") or "main",
                )
            ), None)
            cached_model = next((
                item for item in storage["models"]
                if item.get("model_id") == job["model_id"]
            ), None)
            if job.get("require_partial_cache") and not (
                immutable_complete is not None
                or (
                    cached_model
                    and (cached_model.get("partial") or cached_model.get("has_partial_download"))
                )
            ):
                raise LookupError("partial model cache no longer exists")
            if already_complete is None:
                current_size = await self.estimate_download_size(
                    job["model_id"], job.get("revision") or "main", token,
                    force_refresh=True,
                )
                job["bytes_total"] = current_size
                self._save()
                # Re-read the authoritative cache filesystem after the Hub
                # metadata call so both operands of the capacity gate are
                # current when the download actually begins.
                storage = self._select_drive_storage(
                    await self._node_storage(job["target_node_id"]), target_drive,
                )
                cached_model = next((
                    item for item in storage["models"]
                    if item.get("model_id") == job["model_id"]
                ), None)
                already_complete = next((
                    item for item in storage["models"]
                    if item.get("model_id") == job["model_id"]
                    and self._has_revision(
                        item, job.get("revision") or "main",
                        job.get("requested_revision") or job.get("revision") or "main",
                    )
                ), None)
                immutable_complete = next((
                    item for item in storage["models"]
                    if item.get("model_id") == job["model_id"]
                    and self._has_revision(
                        item, job.get("revision") or "main",
                        job.get("revision") or "main",
                    )
                ), None)
                if already_complete is None and immutable_complete is None:
                    if job.get("require_partial_cache") and not (
                        cached_model and (
                            cached_model.get("partial")
                            or cached_model.get("has_partial_download")
                        )
                    ):
                        raise LookupError("partial model cache no longer exists")
                    free_bytes = _optional_nonnegative_int(storage.get("free_size"))
                    required = download_required_free_bytes(
                        current_size, cached_download_bytes(
                        cached_model, job.get("download_cache_baseline_bytes"),
                        job.get("revision") or "main",
                        ),
                    )
                    if free_bytes is None:
                        raise RuntimeError("download node did not report free cache capacity")
                    if free_bytes < required:
                        raise RuntimeError(
                            f"download node has insufficient free cache space "
                            f"({free_bytes} bytes available; {required} bytes required)"
                        )
            if already_complete is not None:
                completed_size = _nonnegative_int(job.get("bytes_total"))
                job.update({
                    "status": "completed",
                    "bytes_transferred": completed_size,
                    "completed_at": time.time(), "error": None,
                })
                self._save()
                return
            if event.is_set():
                raise TransferCanceled()
            bandwidth_mbps = self._download_bandwidth_mbps()
            if job["target_node_id"] == LOCAL_NODE_ID:
                operation = self._download_model_process(
                    job["model_id"],
                    job.get("revision") or "main", token,
                    job.get("requested_revision") or job.get("revision") or "main",
                    operation_id=job["id"],
                    drive_id=target_drive,
                )
                cancel_writer = lambda: self.cancel_download_operation(job["id"])
            else:
                download_status = await self._validate_download_node(job["target_node_id"])
                download_body = {
                    "revision": job.get("revision") or "main",
                    "requested_revision": (
                        job.get("requested_revision")
                        or job.get("revision") or "main"
                    ),
                    "hf_token": token,
                }
                if target_drive != DEFAULT_DRIVE_ID:
                    if VIRTUAL_NAS_MULTI_DRIVE_CAPABILITY not in (
                        download_status.get("capabilities") or []
                    ):
                        raise RuntimeError(
                            f"node '{download_status.get('name', job['target_node_id'])}' "
                            "must be updated before downloading to a secondary drive"
                        )
                    download_body["drive_id"] = target_drive
                if VIRTUAL_NAS_DOWNLOAD_BANDWIDTH_CAPABILITY in (
                    download_status.get("capabilities") or []
                ):
                    # Explicit 0 overrides a stale node-local cap; old agents
                    # reject the field, so only they keep it omitted.
                    download_body["max_download_bandwidth_mbps"] = bandwidth_mbps
                    # Re-rate denominator: the controller's cap, not the
                    # agent's stale local value.
                    download_body["cluster_bandwidth_mbps"] = bandwidth_mbps
                elif bandwidth_mbps > 0:
                    # An older agent would apply its node-local (usually
                    # unlimited) setting and silently bypass the cluster cap.
                    raise RuntimeError(
                        "cluster node cannot enforce the download bandwidth "
                        f"limit; upgrade the agent on node "
                        f"{job['target_node_id']} or set the limit to 0"
                    )
                job["download_cancelable"] = VIRTUAL_NAS_DOWNLOAD_CANCEL_CAPABILITY in (
                    download_status.get("capabilities") or []
                )
                if job["download_cancelable"]:
                    download_body["operation_id"] = job["id"]

                async def cancel_writer():
                    confirmation = await self.node_registry.request(
                        job["target_node_id"], "POST",
                        f"/api/agent/virtual-nas/downloads/{job['id']}/cancel",
                        json_body={}, timeout=30,
                    )
                    if (confirmation or {}).get("status") != "canceled":
                        raise RuntimeError("download node did not confirm writer cancellation")
                if VIRTUAL_NAS_DOWNLOAD_BASELINE_CAPABILITY in (
                    download_status.get("capabilities") or []
                ):
                    download_body["download_cache_baseline_bytes"] = job.get(
                        "download_cache_baseline_bytes"
                    )
                operation = self.node_registry.request(
                    job["target_node_id"], "POST",
                    self._model_agent_path(job["model_id"], "download"),
                    json_body=download_body,
                    timeout=capped_transfer_timeout_seconds(
                        bandwidth_mbps, job.get("bytes_total"),
                        default=24 * 60 * 60, floor=24 * 60 * 60,
                    ),
                )
            job["download_attempt_start_bytes"] = (
                _nonnegative_int(immutable_complete.get("size_bytes"))
                if immutable_complete is not None
                else min(
                    _nonnegative_int(job.get("bytes_total")),
                    cached_download_bytes(
                        cached_model,
                        job.get("download_cache_baseline_bytes"),
                        job.get("revision") or "main",
                    ),
                )
            )
            job["download_attempted_at"] = time.time()
            self._save()
            if event.is_set() and not job["download_cancelable"]:
                raise TransferCanceled()
            # Every dispatched download carries the full node-wide cap, so
            # only one may run cluster-wide at a time (see the constructor
            # lock note). Unlimited dispatches take no slot. A cancelable
            # job also races the slot wait against its cancel event: the
            # worker has not been dispatched yet, so Stop during the wait
            # ends the job instead of parking it in canceling beside a
            # holder's multi-day transfer.
            if job["download_cancelable"]:
                async with self._cancellable_dispatch_slot(
                    bandwidth_mbps > 0, event,
                ):
                    result = await self._await_download_with_cancel(
                        operation, event, cancel_writer, job,
                    )
            else:
                async with self.dispatched_download_slot(bandwidth_mbps > 0):
                    result = await self._await_uncancelable(operation)
            if event.is_set() or job["status"] == "canceled":
                raise TransferCanceled()
            if (result or {}).get("status") == "canceled":
                # A retained agent tombstone can reject a replay after
                # controller shutdown. That is not a completed snapshot.
                raise TransferCanceled()
            size_bytes = _nonnegative_int((result or {}).get("size_bytes"))
            job["status"] = "completed"
            job["bytes_transferred"] = size_bytes or job["bytes_total"]
            job["bytes_total"] = size_bytes or job["bytes_total"]
            job["completed_at"] = time.time()
            for dependent in self.jobs:
                if dependent.get("depends_on_job_id") == job["id"]:
                    dependent["bytes_total"] = job["bytes_total"]
        except TransferCanceled:
            job["status"] = "canceled"
            job["completed_at"] = time.time()
            job["error"] = None
            self._cancel_download_dependents(job["id"])
        except asyncio.CancelledError:
            if job["status"] != "canceled":
                job["status"] = "queued"
                job["started_at"] = None
                job["error"] = None
            raise
        except Exception as exc:
            message = str(exc)
            if token:
                message = message.replace(token, "[REDACTED]")
            job["status"] = "failed"
            job["completed_at"] = time.time()
            job["error"] = message[:500]
        finally:
            self._cancel_events.pop(job["id"], None)
            self._save()
            self._wake.set()

    async def _run_transfer(self, job: dict[str, Any]) -> None:
        event = asyncio.Event()
        self._cancel_events[job["id"]] = event
        job.update({
            "status": "running", "started_at": time.time(),
            # File-stream copies are not resumable. A requeued attempt streams
            # every file again, so its progress and rate restart at byte zero.
            "bytes_transferred": 0,
            "completed_at": None, "error": None,
        })
        self._save()
        source_response = None
        target_response = None
        source = None
        tracked_stream = None
        peer_operation: asyncio.Task | None = None
        local_remote_operation: asyncio.Task | None = None
        source_drive = validate_drive_id(job.get("source_drive_id"))
        target_drive = validate_drive_id(job.get("target_drive_id"))
        transfer_mode = "move" if job.get("transfer_mode") == "move" else "copy"
        same_node = job["source_node_id"] == job["target_node_id"]
        try:
            source_storage = self._select_drive_storage(
                await self._node_storage(job["source_node_id"]), source_drive,
            )
            source_model = next((
                item for item in source_storage["models"]
                if item.get("model_id") == job["model_id"]
                and (not job.get("revision") or holds_requested_revision(
                    item, job["revision"],
                    job.get("requested_revision") or job["revision"],
                ))
            ), None)
            if source_model is None:
                raise RuntimeError("source node does not have the complete requested revision")
            if source_model.get("partial"):
                raise RuntimeError("source node no longer has a complete requested revision")
            if source_model.get("transferable") is False:
                raise RuntimeError(
                    "model weights cannot be transferred from their current storage location"
                )
            actual_size = _nonnegative_int(
                source_model.get("transfer_size_bytes")
                or source_model.get("size_bytes")
            )
            if actual_size <= 0:
                raise RuntimeError("source node did not report a usable cached model size")
            job["bytes_total"] = actual_size
            target_storage = self._select_drive_storage(
                await self._node_storage(job["target_node_id"]), target_drive,
            )
            if any(
                item.get("model_id") == job["model_id"]
                for item in target_storage["models"]
            ):
                raise FileExistsError("cached model already exists on target node")
            free_bytes = _optional_nonnegative_int(target_storage.get("free_size"))
            required = transfer_required_free_bytes(actual_size)
            if free_bytes is None:
                raise RuntimeError("target node did not report free cache capacity")
            if free_bytes < required:
                raise RuntimeError(
                    f"target node has insufficient free cache space "
                    f"({free_bytes} bytes available; {required} bytes required)"
                )

            if same_node:
                if source_drive == target_drive:
                    raise ValueError("source and target drives must be different")
                if job["target_node_id"] == LOCAL_NODE_ID:
                    def on_local_progress(copied: int) -> None:
                        job["bytes_transferred"] = min(actual_size, copied)
                        self._save_progress(job)

                    def on_local_phase(phase_name: str) -> None:
                        if phase_name != job.get("phase"):
                            job["phase"] = phase_name
                            job["phase_started_at"] = time.time()
                            self._save()

                    result = await self.copy_model_between_drives(
                        job["model_id"],
                        source_drive,
                        target_drive,
                        mode=transfer_mode,
                        revision=job.get("revision"),
                        requested_revision=job.get("requested_revision") or job.get("revision"),
                        progress=on_local_progress,
                        phase=on_local_phase,
                        cancel=event,
                    )
                    job["bytes_transferred"] = max(
                        actual_size,
                        _nonnegative_int((result or {}).get("bytes_transferred")),
                    )
                else:
                    local_remote_operation = asyncio.create_task(
                        self.node_registry.request(
                            job["target_node_id"], "POST",
                            self._model_agent_path(job["model_id"], "local-transfer"),
                            json_body={
                                "source_drive_id": source_drive,
                                "target_drive_id": target_drive,
                                "mode": transfer_mode,
                                "revision": job.get("revision"),
                                "requested_revision": (
                                    job.get("requested_revision") or job.get("revision")
                                ),
                                "transfer_id": job["id"],
                            },
                            timeout=3600,
                        )
                    )
                    while not local_remote_operation.done():
                        try:
                            await asyncio.wait_for(event.wait(), timeout=0.25)
                        except TimeoutError:
                            pass
                        if event.is_set():
                            raise TransferCanceled()
                        try:
                            status = await self.node_registry.request(
                                job["target_node_id"], "GET",
                                self._model_agent_path(
                                    job["model_id"], f"local-transfers/{job['id']}",
                                ),
                                timeout=5,
                            )
                            job["bytes_transferred"] = min(
                                actual_size,
                                _nonnegative_int((status or {}).get("bytes_transferred")),
                            )
                            phase = str((status or {}).get("phase") or "")
                            if phase and phase != job.get("phase"):
                                job["phase"] = phase
                                job["phase_started_at"] = (
                                    (status or {}).get("phase_started_at") or time.time()
                                )
                            self._save_progress(job)
                        except Exception:
                            pass
                    result = await local_remote_operation
                    if event.is_set():
                        # If a remote Move already completed (source deleted),
                        # treat it as committed so we never roll back the only
                        # remaining copy.
                        if not (
                            transfer_mode == "move"
                            and (result or {}).get("ok") is True
                        ):
                            raise TransferCanceled()
                    job["bytes_transferred"] = max(
                        actual_size,
                        _nonnegative_int((result or {}).get("bytes_transferred")),
                    )
                source = None
            elif job["source_node_id"] == LOCAL_NODE_ID:
                source = self.export_model(job["model_id"], drive_id=source_drive)
            else:
                direct_source = None
                direct_target = None
                if job["target_node_id"] != LOCAL_NODE_ID:
                    resolver = getattr(
                        self.node_registry, "resolve_direct_transfer_source", None,
                    )
                    if resolver is not None:
                        direct_source = await resolver(job["source_node_id"])
                        direct_target = await resolver(job["target_node_id"])
                    else:
                        direct_source = getattr(
                            self.node_registry, "direct_transfer_source", lambda _node_id: None,
                        )(
                            job["source_node_id"]
                        )
                        direct_target = getattr(
                            self.node_registry, "direct_transfer_source", lambda _node_id: None,
                        )(
                            job["target_node_id"]
                        )
                target_status = (
                    await self._validate_online_node(job["target_node_id"])
                    if direct_source is not None else None
                )
                source_status = (
                    await self._validate_online_node(job["source_node_id"])
                    if direct_source is not None else None
                )
                if (
                    direct_source is not None
                    and direct_target is not None
                    and VIRTUAL_NAS_DIRECT_TRANSFER_CAPABILITY
                    in (target_status.get("capabilities") or [])
                    and VIRTUAL_NAS_DIRECT_TRANSFER_CAPABILITY
                    in (source_status.get("capabilities") or [])
                ):
                    cap_body: dict[str, Any] = {"revision": job.get("revision")}
                    if source_drive != DEFAULT_DRIVE_ID:
                        cap_body["drive_id"] = source_drive
                    capability_result = await self.node_registry.request(
                        job["source_node_id"], "POST",
                        self._model_agent_path(job["model_id"], "export-capability"),
                        json_body=cap_body, timeout=30,
                    )
                    source_capability = str((capability_result or {}).get("capability") or "")
                    if not source_capability:
                        raise RuntimeError("source did not issue a direct transfer capability")
                    peer_body: dict[str, Any] = {
                        "source_agent_url": direct_source,
                        "source_capability": source_capability,
                        "model_bytes": actual_size,
                        "transfer_id": job["id"],
                    }
                    if target_drive != DEFAULT_DRIVE_ID:
                        peer_body["target_drive_id"] = target_drive
                    peer_operation = asyncio.create_task(self.node_registry.request(
                        job["target_node_id"], "POST",
                        self._model_agent_path(job["model_id"], "import-from-peer"),
                        json_body=peer_body,
                        timeout=3600,
                    ))
                    while not peer_operation.done():
                        try:
                            await asyncio.wait_for(event.wait(), timeout=0.5)
                        except TimeoutError:
                            pass
                        if event.is_set():
                            raise TransferCanceled()
                        try:
                            status = await self.node_registry.request(job["target_node_id"], "GET", self._model_agent_path(job["model_id"], f"peer-imports/{job['id']}"), timeout=5)
                            job["bytes_transferred"] = min(actual_size, _nonnegative_int((status or {}).get("bytes_transferred")))
                            phase = str((status or {}).get("phase") or "")
                            if phase and phase != job.get("phase"):
                                job["phase"] = phase
                                job["phase_started_at"] = (status or {}).get("phase_started_at") or time.time()
                            self._save_progress(job)
                        except Exception:
                            pass
                    result = await peer_operation
                    if event.is_set():
                        raise TransferCanceled()
                    received = _nonnegative_int((result or {}).get("bytes_received"))
                    # File framing and synthetic cache metadata make the wire
                    # stream slightly larger than the logical model size. The
                    # inventory verification below establishes completion.
                    if received <= 0:
                        raise RuntimeError("target did not receive model files")
                    job["bytes_transferred"] = actual_size
                    job["phase"] = "verifying"
                    job["phase_started_at"] = time.time()
                    source = None
                else:
                    export_path = self._model_agent_path(job["model_id"], "export")
                    if source_drive != DEFAULT_DRIVE_ID:
                        export_path = f"{export_path}?{urlencode({'drive_id': source_drive})}"
                    source_response = await self.node_registry.open_stream(
                        job["source_node_id"], "GET",
                        export_path,
                        timeout=3600, use_fabric=True,
                    )
                    await _raise_remote_status(source_response, "source")
                    source = source_response.aiter_bytes(
                        chunk_size=FILE_STREAM_CHUNK_BYTES,
                    )

            async def tracked() -> AsyncIterator[bytes]:
                async for chunk in source:
                    if event.is_set():
                        raise TransferCanceled()
                    job["bytes_transferred"] += len(chunk)
                    job["phase"] = "transferring"
                    self._save_progress(job)
                    yield chunk
                # The receiver still has to fsync, validate, and register the
                # staged files before its HTTP response can complete.
                job["phase"] = "finalizing"
                job["phase_started_at"] = time.time()
                self._save_progress(job)

            if source is None:
                tracked_stream = None
            else:
                tracked_stream = tracked()
            if source is None:
                pass
            elif job["target_node_id"] == LOCAL_NODE_ID:
                await self.import_model(
                    job["model_id"], tracked_stream,
                    required_model_bytes=actual_size,
                    drive_id=target_drive,
                )
            else:
                import_path = self._model_agent_path(job["model_id"], "import")
                if target_drive != DEFAULT_DRIVE_ID:
                    import_path = f"{import_path}?{urlencode({'drive_id': target_drive})}"
                target_response = await self.node_registry.open_stream(
                    job["target_node_id"], "PUT",
                    import_path,
                    content=tracked_stream,
                    headers={
                        "Content-Type": FILE_STREAM_CONTENT_TYPE,
                        "X-SparkDeck-Model-Bytes": str(actual_size),
                    },
                    timeout=3600, use_fabric=True,
                )
                await _raise_remote_status(target_response, "target")
                await target_response.aread()
            job["phase"] = "verifying"
            job["phase_started_at"] = time.time()
            self._save()
            imported_storage = self._select_drive_storage(
                await self._node_storage(job["target_node_id"]), target_drive,
            )
            imported_model = next((
                item for item in imported_storage["models"]
                if item.get("model_id") == job["model_id"]
                and (not job.get("revision") or holds_requested_revision(
                    item, job["revision"],
                    job.get("requested_revision") or job["revision"],
                ))
            ), None)
            if imported_model is None:
                raise RuntimeError("target did not report the complete requested revision")
            if not (same_node and transfer_mode == "move") and (
                event.is_set() or job["status"] == "canceled"
            ):
                raise TransferCanceled()
            if transfer_mode == "move" and not same_node:
                if (
                    job["source_node_id"] == LOCAL_NODE_ID
                    and self._model_in_use_checker is not None
                    and await self._model_in_use_checker(job["model_id"], source_drive)
                ):
                    raise RuntimeError(
                        "model is in use by a local deployment and cannot be moved"
                    )
                job["phase"] = "cleaning_source"
                job["phase_started_at"] = time.time()
                self._save()
                if job["source_node_id"] == LOCAL_NODE_ID:
                    source_hub = self._hub(source_drive)
                    source_repo = self._model_path(job["model_id"], drive_id=source_drive)
                    await self._await_uncancelable(
                        asyncio.to_thread(
                            self._delete_cached_repository, source_repo, source_hub,
                        )
                    )
                else:
                    delete_path = f"/api/agent/virtual-nas/models/{quote(job['model_id'], safe='')}"
                    if source_drive != DEFAULT_DRIVE_ID:
                        delete_path = f"{delete_path}?{urlencode({'drive_id': source_drive})}"
                    await self.node_registry.request(
                        job["source_node_id"], "DELETE", delete_path, timeout=60,
                    )
            job["status"] = "completed"
            job["phase"] = "completed"
            job["phase_started_at"] = time.time()
            job["bytes_total"] = job["bytes_transferred"]
            job["completed_at"] = time.time()
        except TransferCanceled:
            rollback_error = None
            committed_remote_move: dict[str, Any] | None = None
            if local_remote_operation is not None:
                try:
                    confirmation = await self.node_registry.request(
                        job["target_node_id"], "DELETE",
                        self._model_agent_path(
                            job["model_id"], f"local-transfers/{job['id']}",
                        ),
                        timeout=60,
                    )
                    if (
                        (confirmation or {}).get("status") == "completed"
                        and (confirmation or {}).get("committed") is True
                    ):
                        committed_remote_move = confirmation
                    elif not (
                        (confirmation or {}).get("status") == "canceled"
                        and (confirmation or {}).get("rollback_confirmed") is True
                    ):
                        raise RuntimeError(
                            "target did not confirm local drive transfer rollback"
                        )
                except Exception as exc:
                    rollback_error = exc
                finally:
                    if not local_remote_operation.done():
                        local_remote_operation.cancel()
                    await asyncio.gather(local_remote_operation, return_exceptions=True)
            if committed_remote_move is not None:
                job["status"] = "completed"
                job["phase"] = "completed"
                job["phase_started_at"] = time.time()
                job["bytes_transferred"] = max(
                    actual_size,
                    _nonnegative_int(committed_remote_move.get("bytes_transferred")),
                )
                job["bytes_total"] = job["bytes_transferred"]
                job["completed_at"] = time.time()
                job["error"] = None
                return
            if peer_operation is not None:
                try:
                    cancel_peer_path = self._model_agent_path(
                        job["model_id"], f"peer-imports/{job['id']}",
                    )
                    if target_drive != DEFAULT_DRIVE_ID:
                        cancel_peer_path = (
                            f"{cancel_peer_path}?{urlencode({'drive_id': target_drive})}"
                        )
                    confirmation = await self.node_registry.request(
                        job["target_node_id"], "DELETE",
                        cancel_peer_path,
                        timeout=60,
                    )
                    if not (
                        (confirmation or {}).get("status") == "canceled"
                        and (confirmation or {}).get("rollback_confirmed") is True
                    ):
                        raise RuntimeError(
                            "target did not confirm peer-import rollback"
                        )
                except Exception as exc:
                    rollback_error = exc
                finally:
                    if not peer_operation.done():
                        peer_operation.cancel()
                    await asyncio.gather(peer_operation, return_exceptions=True)
            if rollback_error is None:
                job["status"] = "canceled"
                job["completed_at"] = time.time()
                job["error"] = None
            else:
                job["status"] = "failed"
                job["completed_at"] = time.time()
                job["error"] = (
                    "cancellation requested but target rollback could not be "
                    f"confirmed: {rollback_error}"
                )[:500]
        except asyncio.CancelledError:
            if job["status"] != "canceled":
                job["status"] = "queued"
                job["started_at"] = None
                job["error"] = None
                job.pop("phase", None)
                job.pop("phase_started_at", None)
            raise
        except Exception as exc:
            job["status"] = "failed"
            job["completed_at"] = time.time()
            job["error"] = str(exc)[:500]
        finally:
            if tracked_stream is not None:
                await tracked_stream.aclose()
            if source is not None and hasattr(source, "aclose"):
                await source.aclose()
            if target_response is not None:
                await target_response.aclose()
            if source_response is not None:
                await source_response.aclose()
            self._cancel_events.pop(job["id"], None)
            self._last_progress_save.pop(job["id"], None)
            self._save()
            self._wake.set()

    def _save_progress(self, job: dict[str, Any]) -> None:
        now = time.monotonic()
        if now - self._last_progress_save.get(job["id"], 0.0) >= 0.25:
            self._last_progress_save[job["id"]] = now
            self._save()

    @staticmethod
    def _model_agent_path(model_id: str, action: str) -> str:
        return f"/api/agent/virtual-nas/models/{quote(model_id, safe='')}/{action}"


def _copy_file_fast(
    source: Path,
    destination: Path,
    *,
    cancel_flag: threading.Event | None = None,
    on_bytes: Callable[[int], None] | None = None,
    chunk_size: int = FILE_STREAM_CHUNK_BYTES,
) -> int:
    """Copy one file directly on the local host with chunked progress.

    Uses ``os.copy_file_range`` on Linux when available (kernel-side copy
    without userspace buffer round-trips) and falls back cleanly to large-chunk
    buffered reads/writes across filesystems and platforms.
    """
    copy_file_range = getattr(os, "copy_file_range", None)
    total = 0
    with source.open("rb") as src, _open_file_stream_destination(destination) as dst:
        use_cfr = copy_file_range is not None
        src_fd = src.fileno()
        dst_fd = dst.fileno()
        while True:
            if cancel_flag is not None and cancel_flag.is_set():
                raise TransferCanceled()
            if use_cfr:
                try:
                    copied = copy_file_range(src_fd, dst_fd, chunk_size)
                except OSError:
                    use_cfr = False
                else:
                    if copied == 0:
                        break
                    total += copied
                    if on_bytes is not None:
                        on_bytes(copied)
                    continue
            chunk = src.read(chunk_size)
            if not chunk:
                break
            dst.write(chunk)
            total += len(chunk)
            if on_bytes is not None:
                on_bytes(len(chunk))
        dst.flush()
    return total


async def _raise_remote_status(response: Any, role: str) -> None:
    if 200 <= int(response.status_code) < 300:
        return
    payload = await response.aread()
    detail = payload.decode("utf-8", errors="replace")[:500]
    raise RuntimeError(f"virtual NAS {role} error ({response.status_code}): {detail}")


def _nonnegative_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _optional_nonnegative_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result >= 0 else None


def _disk_free_bytes(disk: Any) -> int | None:
    if not isinstance(disk, dict):
        return None
    value = disk.get("free")
    if value is None:
        value = disk.get("free_bytes")
    try:
        result = int(value)
    except (TypeError, ValueError):
        return None
    return result if result >= 0 else None


def _local_free_bytes(path: Path) -> int:
    candidate = path
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    try:
        return int(shutil.disk_usage(candidate).free)
    except OSError as exc:
        raise RuntimeError("local node free disk capacity is unavailable") from exc


def _validate_repo_relative_file(filename: str) -> str:
    value = str(filename or "")
    relative = PurePosixPath(value)
    if (
        len(value) > 1024
        or relative.is_absolute()
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
        or "\\" in value
    ):
        raise ValueError("repository file must be a safe relative path")
    return relative.as_posix()


def _ensure_safe_snapshot_directory(repository: Path, revision: str) -> Path:
    if repository.exists() and (not repository.is_dir() or repository.is_symlink()):
        raise RuntimeError("Hugging Face cache repository is not safe")
    repository.mkdir(parents=True, exist_ok=True)
    snapshots = repository / "snapshots"
    if snapshots.exists() and (not snapshots.is_dir() or snapshots.is_symlink()):
        raise RuntimeError("Hugging Face snapshots directory is not safe")
    snapshots.mkdir(exist_ok=True)
    snapshot = snapshots / revision
    if snapshot.exists() and (not snapshot.is_dir() or snapshot.is_symlink()):
        raise RuntimeError("Hugging Face snapshot directory is not safe")
    snapshot.mkdir(exist_ok=True)
    return snapshot


def _normalize_shared_hub_blobs(repository: Path) -> None:
    """Make Hub shared blobs compatible with repository-contained transfers.

    huggingface-hub 1.33 stores Xet payloads in ``hub/blobs/xx/<hash>`` and
    links repository blobs to that store. Replace only that exact, marked
    layout with hardlinks: no payload is copied and snapshot links stay valid.
    This idempotent repair also runs during inventory so existing downloads
    become usable without requiring another download or weakening containment.
    Read-only caches and unsupported filesystems retain the existing rejection.
    """
    with _SHARED_BLOB_NORMALIZATION_LOCK:
        _normalize_shared_hub_blobs_locked(repository)


def _normalize_shared_hub_blobs_locked(repository: Path) -> None:
    try:
        if repository.is_symlink() or not repository.is_dir():
            return
        local_blobs = repository / "blobs"
        shared_blobs = repository.parent / "blobs"
        marker = shared_blobs / ".huggingface-shared-blobs"
        if (
            local_blobs.is_symlink() or not local_blobs.is_dir()
            or shared_blobs.is_symlink() or not shared_blobs.is_dir()
            or marker.is_symlink() or not marker.is_file()
            or marker.stat().st_size != 2
            or marker.read_bytes() != b"1\n"
        ):
            return
        candidates = list(local_blobs.iterdir())
    except (OSError, RuntimeError):
        return
    for blob in candidates:
        staged: Path | None = None
        try:
            original = blob.lstat()
            if not stat.S_ISLNK(original.st_mode) or not _HUB_BLOB_KEY.fullmatch(blob.name):
                continue
            target = Path(os.readlink(blob))
            parts = target.parts
            if (
                len(parts) != 5 or parts[:3] != ("..", "..", "blobs")
                or re.fullmatch(r"[0-9a-f]{64}", parts[4]) is None
                or parts[3] != parts[4][:2]
            ):
                continue
            prefix = shared_blobs / parts[3]
            payload = prefix / parts[4]
            if prefix.is_symlink() or not prefix.is_dir():
                continue
            payload_stat = payload.lstat()
            if not stat.S_ISREG(payload_stat.st_mode) or payload_stat.st_size <= 0:
                continue
            staged = local_blobs / f".sparkdeck-shared-{uuid.uuid4().hex}"
            # Do not follow a payload swapped to a symlink during the repair.
            os.link(payload, staged, follow_symlinks=False)
            staged_stat = staged.lstat()
            if (
                not stat.S_ISREG(staged_stat.st_mode)
                or (staged_stat.st_dev, staged_stat.st_ino)
                != (payload_stat.st_dev, payload_stat.st_ino)
            ):
                continue
            current = blob.lstat()
            if (
                not stat.S_ISLNK(current.st_mode)
                or (current.st_dev, current.st_ino) != (original.st_dev, original.st_ino)
                or Path(os.readlink(blob)) != target
            ):
                continue
            os.replace(staged, blob)
        except (OSError, RuntimeError, ValueError):
            # Preserve the original pointer if it cannot be normalized safely.
            continue
        finally:
            if staged is not None:
                try:
                    staged.unlink(missing_ok=True)
                except OSError:
                    pass


def _safe_cached_snapshot_file(
    repository: Path, revision: str, filename: str,
) -> Path | None:
    try:
        relative = PurePosixPath(_validate_repo_relative_file(filename))
        snapshot = repository / "snapshots" / revision
        candidate = snapshot.joinpath(*relative.parts)
        resolved = candidate.resolve(strict=True)
        allowed = (
            (repository / "blobs").resolve(strict=True)
            if candidate.is_symlink()
            else snapshot.resolve(strict=True)
        )
        if (
            candidate.is_symlink() and not resolved.is_relative_to(allowed)
            and resolved.parent.parent == repository.parent / "blobs"
            and re.fullmatch(r"[0-9a-f]{64}", resolved.name) is not None
            and resolved.parent.name == resolved.name[:2]
        ):
            # Inventory normalizes once per repository. Direct file lookups
            # only need the repair when they encounter a new shared pointer;
            # ordinary snapshot links must not rescan every repository blob.
            _normalize_shared_hub_blobs(repository)
            resolved = candidate.resolve(strict=True)
        resolved.relative_to(allowed)
        if not candidate.is_file():
            return None
        return candidate
    except (OSError, RuntimeError, ValueError):
        return None


def _safe_incomplete_blob_bytes(
    repository: Path, cache_key: str | None, expected_bytes: int,
) -> int:
    """Return resumable bytes for one exact Hub sibling, failing closed."""
    if not isinstance(cache_key, str) or not _HUB_BLOB_KEY.fullmatch(cache_key):
        return 0
    try:
        if not repository.is_dir() or repository.is_symlink():
            return 0
        blobs = repository / "blobs"
        if not blobs.is_dir() or blobs.is_symlink():
            return 0
        blob_root = blobs.resolve(strict=True)
        candidate = blobs / f"{cache_key.lower()}.incomplete"
        if candidate.is_symlink() or not candidate.is_file():
            return 0
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(blob_root)
        return min(_nonnegative_int(expected_bytes), candidate.stat().st_size)
    except (OSError, RuntimeError, ValueError):
        return 0


def _is_complete_repository(repository: Path) -> bool:
    return bool(_complete_snapshot_revisions(repository))


# Safety valve for pathologies like a repository snapshot holding thousands
# of loose files: inventory stays a summary, not a full file dump.
_INVENTORY_FILE_LIMIT = 2000


def _count_distinct_file_bytes(
    info: os.stat_result, counted_file_keys: set[tuple[int, int]],
) -> int:
    """Return bytes to add for one regular file, counting hardlinks once.

    A filesystem that reports no inode identity (``st_ino`` of zero) cannot
    be deduplicated, so every file is counted in full there.
    """
    if not info.st_ino:
        return info.st_size
    key = (info.st_dev, info.st_ino)
    if key in counted_file_keys:
        return 0
    counted_file_keys.add(key)
    return info.st_size


# An escaping directory link can aim at an arbitrarily large tree (a mistyped
# broad path such as / included), so counting its payload is capped to keep one
# facade from outliving the manager's inventory request timeout.
_EXTERNAL_DIRECTORY_MAX_ENTRIES = 20_000


def _charge_mount_bytes(
    info: os.stat_result,
    added: int,
    hub_device: int | None,
    cache_mount_file_keys: set[tuple[int, int]],
) -> int:
    """Return the portion of ``added`` bytes that newly occupies the cache mount.

    Bytes on another device never occupy the mount, and bytes already charged
    by an earlier repository (two facades over one staging payload, cache-wide
    hardlinks) are not charged again. A filesystem that reports no inode
    identity cannot be deduplicated, so every file is charged in full there.
    """
    if not added:
        return 0
    if hub_device is not None and info.st_dev != hub_device:
        return 0
    if info.st_ino:
        key = (info.st_dev, info.st_ino)
        if key in cache_mount_file_keys:
            return 0
        cache_mount_file_keys.add(key)
    return added


def _external_directory_payload(
    target: Path,
    hub_device: int | None,
    counted_file_keys: set[tuple[int, int]],
    cache_mount_file_keys: set[tuple[int, int]],
) -> tuple[int, int, bool]:
    """Return (bytes, cache-mount bytes, truncated) for files below a link.

    Nested directory links are followed because their files are part of the
    payload reachable through the cache facade; a visited (device, inode) set
    for directories keeps cycles finite, and the entry cap bounds the cost of
    a link aimed at an enormous tree. Files dedup through the repository's
    shared (device, inode) set. ``truncated`` is true when the cap stopped the
    traversal, meaning both totals are lower bounds, not exact sizes.
    """
    total = 0
    mounted = 0
    visited_directories: set[tuple[int, int]] = set()
    stack = [target]
    entries_seen = 0
    while stack:
        current = stack.pop()
        try:
            current_stat = os.stat(current)
        except OSError:
            continue
        if current_stat.st_ino:
            directory_key = (current_stat.st_dev, current_stat.st_ino)
            if directory_key in visited_directories:
                continue
            visited_directories.add(directory_key)
        try:
            entries = list(os.scandir(current))
        except OSError:
            continue
        for entry in entries:
            entries_seen += 1
            if entries_seen > _EXTERNAL_DIRECTORY_MAX_ENTRIES:
                return total, mounted, True
            try:
                if entry.is_dir():
                    stack.append(Path(entry.path))
                    continue
                # os.stat, not entry.stat: on Windows a cached scandir entry
                # reports st_dev/st_ino of zero, which would defeat the
                # (device, inode) dedup below.
                info = os.stat(entry.path)
            except OSError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            added = _count_distinct_file_bytes(info, counted_file_keys)
            if not added:
                continue
            total += added
            mounted += _charge_mount_bytes(
                info, added, hub_device, cache_mount_file_keys,
            )
    return total, mounted, False


def _snapshot_files_by_revision(repository: Path) -> dict[str, list[str]]:
    """Map each cached snapshot revision to its repository-relative files.

    Inventory responses stay path-free: these are the same repo-relative
    artifact names the Hub API publishes, so the UI can compare a resolved
    revision's files and mark which quantizations are already on disk.
    Download residue (``.incomplete`` blobs and ``.lock`` files, including
    the selective-snapshot marker) is excluded; files from selective
    snapshots still count because a downloaded GGUF artifact is usable
    as-is.
    """
    files_by_revision: dict[str, list[str]] = {}
    total_names = 0
    try:
        snapshots = repository / "snapshots"
        if not snapshots.is_dir() or snapshots.is_symlink():
            return {}
        for revision in sorted(snapshots.iterdir()):
            if not revision.is_dir() or revision.is_symlink():
                continue
            names: list[str] = []
            for item in revision.rglob("*"):
                if item.is_dir() or not item.is_file():
                    continue
                if item.name.endswith((".incomplete", ".lock")):
                    continue
                # Mirror the launch path's containment validation so a name
                # reported as cached is exactly a file the launcher will
                # accept: symlinked snapshot entries must resolve inside the
                # repository's blobs directory, never outside the cache.
                relative = item.relative_to(revision).as_posix()
                if _safe_cached_snapshot_file(repository, revision.name, relative) is None:
                    continue
                names.append(relative)
                total_names += 1
                # Enforce the cap inside the walk so a single huge snapshot
                # cannot make traversal collect an unbounded name list.
                if total_names >= _INVENTORY_FILE_LIMIT:
                    break
            if names:
                files_by_revision[revision.name] = names
            if total_names >= _INVENTORY_FILE_LIMIT:
                break
    except OSError:
        return files_by_revision
    return files_by_revision


def _selective_files_by_revision(
    repository: Path, snapshot_files: dict[str, list[str]],
) -> dict[str, list[str]]:
    """Return exact selected files for partial snapshots without exposing paths.

    New selective pulls persist their chosen files in the marker. Older caches
    used a text-only marker, so fall back to their safely cached snapshot files
    instead of treating every quantization in the repository as required.
    """
    result: dict[str, list[str]] = {}
    try:
        snapshots = repository / "snapshots"
        if not snapshots.is_dir() or snapshots.is_symlink():
            return result
        for snapshot in snapshots.iterdir():
            if not snapshot.is_dir() or snapshot.is_symlink():
                continue
            marker = snapshot / _SELECTIVE_SNAPSHOT_MARKER
            if not marker.is_file() or marker.is_symlink():
                continue
            selected: list[str] = []
            try:
                if marker.stat().st_size <= 1024 * 1024:
                    value = json.loads(marker.read_text(encoding="utf-8"))
                    raw_files = value.get("files") if isinstance(value, dict) else None
                    if isinstance(raw_files, list):
                        selected = list(dict.fromkeys(
                            _validate_repo_relative_file(filename)
                            for filename in raw_files
                            if isinstance(filename, str)
                        ))
            except (OSError, UnicodeError, ValueError, json.JSONDecodeError):
                selected = []
            # Text markers from previous SparkDeck versions have no manifest.
            # The cache inventory is still a strictly better denominator than
            # the full multi-quantization Hub repository.
            if not selected:
                selected = list(snapshot_files.get(snapshot.name) or [])
            if selected:
                result[snapshot.name] = selected
    except OSError:
        pass
    return result


def _complete_snapshot_revisions(repository: Path) -> set[str]:
    """Return only revisions containing a usable, fully resolved model snapshot."""
    _normalize_shared_hub_blobs(repository)
    try:
        snapshots = repository / "snapshots"
        blobs = repository / "blobs"
        if not snapshots.is_dir() or snapshots.is_symlink():
            return set()
        blob_root = None
        if blobs.exists():
            if not blobs.is_dir() or blobs.is_symlink():
                return set()
            blob_root = blobs.resolve(strict=True)
        complete = set()
        for snapshot in snapshots.iterdir():
            if (
                snapshot.is_dir() and not snapshot.is_symlink()
                and _is_complete_snapshot(snapshot, blob_root)
            ):
                complete.add(snapshot.name)
        return complete
    except OSError:
        return set()


def _resolve_comfyui_bundle_files(
    root: Path,
    required_files: tuple[str, ...],
    alternative_groups: tuple[tuple[str, ...], ...],
    optional_files: tuple[str, ...],
) -> dict[str, Path] | None:
    """Resolve one bundle under an already-resolved ComfyUI models root.

    Returns each installed file as relative POSIX name -> resolved absolute
    path, or None when a required file or a whole alternative group is
    missing, symlinked, escaping the root, or empty.
    """
    files: dict[str, Path] = {}

    def installed(relative: str) -> Path | None:
        candidate = root.joinpath(*PurePosixPath(relative).parts)
        if candidate.is_symlink() or not candidate.is_file():
            return None
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(root) or resolved.stat().st_size <= 0:
            return None
        return resolved

    try:
        for relative in required_files:
            resolved = installed(relative)
            if resolved is None:
                return None
            files[relative] = resolved
        for alternatives in alternative_groups:
            installed_alternatives = []
            for relative in alternatives:
                try:
                    resolved = installed(relative)
                except (OSError, RuntimeError, ValueError):
                    resolved = None
                if resolved is not None:
                    installed_alternatives.append((relative, resolved))
            if not installed_alternatives:
                return None
            files.update(installed_alternatives)
        for relative in optional_files:
            try:
                resolved = installed(relative)
            except (OSError, RuntimeError, ValueError):
                continue
            if resolved is not None:
                files[relative] = resolved
    except (OSError, RuntimeError, ValueError):
        return None
    return files


def _external_comfyui_bundle_copies(
    roots: list[Path], model_id: str,
) -> list[dict[str, Path]]:
    """Resolve every complete installation of a known ComfyUI bundle.

    Returns one relative POSIX name -> resolved absolute path mapping per
    root holding a complete, safe installation; empty when the model is not
    a known bundle or no root has it fully installed. Never trust a stale
    inventory snapshot: callers re-resolve at operation time.
    """
    bundle = next(
        (entry for entry in _COMFYUI_MODEL_BUNDLES if entry[0] == model_id), None,
    )
    if bundle is None:
        return []
    _, required_files, alternative_groups, optional_files = bundle
    copies: list[dict[str, Path]] = []
    seen: set[str] = set()
    for raw_root in roots:
        try:
            if raw_root.is_symlink() or not raw_root.is_dir():
                continue
            root = raw_root.resolve(strict=True)
        except OSError:
            continue
        key = os.path.normcase(str(root))
        if key in seen:
            continue
        seen.add(key)
        files = _resolve_comfyui_bundle_files(
            root, required_files, alternative_groups, optional_files,
        )
        if files is not None:
            copies.append(files)
    return copies


def _external_comfyui_bundle_files(
    roots: list[Path], model_id: str,
) -> dict[str, Path] | None:
    """Resolve the copy of a known bundle that inventory would report.

    Inventory keeps the largest complete installation across roots, so
    export and transfer read from the largest copy too; otherwise the
    streamed bytes could differ from the reported inventory entry.
    """
    best: dict[str, Path] | None = None
    best_size = 0
    for files in _external_comfyui_bundle_copies(roots, model_id):
        try:
            size = sum(path.stat().st_size for path in files.values())
        except OSError:
            continue
        if best is None or size > best_size:
            best = files
            best_size = size
    return best


def _external_file_stream_entry_count(files: dict[str, Path]) -> int:
    directories: set[str] = set()
    for relative in files:
        parts = PurePosixPath(relative).parts
        directories.update(
            "/".join(parts[:depth]) for depth in range(1, len(parts))
        )
    # Synthetic root, snapshots, snapshot, marker, refs, and refs/main.
    return 6 + len(directories) + len(files)


def _external_comfyui_inventory(roots: list[Path]) -> list[dict[str, Any]]:
    """Report known complete ComfyUI bundles as installed node weights."""
    models: dict[str, dict[str, Any]] = {}
    for raw_root in roots:
        try:
            if raw_root.is_symlink() or not raw_root.is_dir():
                continue
            root = raw_root.resolve(strict=True)
        except OSError:
            continue
        claimed: set[Path] = set()
        for model_id, required_files, alternative_groups, optional_files in _COMFYUI_MODEL_BUNDLES:
            files = _resolve_comfyui_bundle_files(
                root, required_files, alternative_groups, optional_files,
            )
            if files is None:
                continue
            try:
                stats = [path.stat() for path in files.values()]
            except OSError:
                continue
            size_bytes = sum(stat.st_size for stat in stats)
            last_modified = max(stat.st_mtime for stat in stats)
            candidate = {
                "model_id": model_id,
                "size_bytes": size_bytes,
                # The transferable payload is the external bundle alone, even
                # when inventory merges in partial Hugging Face cache residue.
                "transfer_size_bytes": size_bytes,
                "file_count": len(files),
                "transfer_entry_count": _external_file_stream_entry_count(files),
                "partial": False,
                "has_partial_download": False,
                "partial_size_bytes": 0,
                "partial_revision_size_bytes": {},
                "partial_revisions": [],
                "partial_revision_refs": {},
                "revision": "ComfyUI",
                "revisions": [],
                "revision_refs": {},
                "last_modified": datetime.fromtimestamp(
                    last_modified, timezone.utc,
                ).isoformat(),
                "source": "ComfyUI",
                "externally_managed": True,
            }
            if candidate["transfer_entry_count"] > _FILE_STREAM_MAX_ENTRIES:
                candidate["transferable"] = False
            current = models.get(model_id)
            if current is None or candidate["size_bytes"] > current["size_bytes"]:
                models[model_id] = candidate
            claimed.update(files.values())
        for entry in _comfyui_fallback_entries(root, claimed):
            entry_id = entry["model_id"]
            current = models.get(entry_id)
            if current is None or entry["size_bytes"] > current["size_bytes"]:
                models[entry_id] = entry
    return sorted(models.values(), key=lambda item: str(item["model_id"]))


def _comfyui_fallback_groups(root: Path, claimed: set[Path]) -> dict[str, list[Path]]:
    """Resolve unrecognized ComfyUI weights by their inventory identity.

    Weight files inside a dedicated subdirectory of a conventional section
    (e.g. ``checkpoints/Minimax Video/``) collapse into one entry named by
    that directory; loose files at a section root become one entry per file
    stem. Files already claimed by a known bundle are never duplicated.
    """
    grouped: dict[str, list[Path]] = {}
    for section in _COMFYUI_SECTION_DIRS:
        try:
            section_dir = root / section
            if section_dir.is_symlink() or not section_dir.is_dir():
                continue
            resolved_section = section_dir.resolve(strict=True)
            if not resolved_section.is_relative_to(root):
                continue
        except OSError:
            continue
        groups: dict[str, list[Path]] = {}
        try:
            for item in resolved_section.rglob("*"):
                try:
                    if item.is_symlink() or not item.is_file():
                        continue
                    resolved = item.resolve(strict=True)
                    if not resolved.is_relative_to(root) or resolved in claimed:
                        continue
                    relative = resolved.relative_to(resolved_section)
                    if (
                        any(part.startswith(".") for part in relative.parts)
                        or not _is_weight_file(relative.as_posix().casefold())
                        or f"{section}/{relative.as_posix()}" in _COMFYUI_BUNDLE_PATHS
                        or resolved.stat().st_size <= 0
                    ):
                        continue
                except (OSError, RuntimeError, ValueError):
                    continue
                parent = relative.parent
                group = parent.parts[0] if str(parent) != "." else relative.stem
                groups.setdefault(group, []).append(resolved)
        except (OSError, RuntimeError, ValueError):
            continue
        for name, files in groups.items():
            grouped[f"{section}/{name}"] = files
    return grouped


def _comfyui_fallback_entries(root: Path, claimed: set[Path]) -> list[dict[str, Any]]:
    """Report safe generic ComfyUI groups that can also be deleted."""
    entries: list[dict[str, Any]] = []
    for model_id, files in _comfyui_fallback_groups(root, claimed).items():
        try:
            stats = [path.stat() for path in files]
        except OSError:
            continue
        last_modified = max(stat.st_mtime for stat in stats)
        entries.append({
            "model_id": model_id,
            "size_bytes": sum(stat.st_size for stat in stats),
            "file_count": len(files),
            "partial": False,
            "has_partial_download": False,
            "partial_size_bytes": 0,
            "partial_revision_size_bytes": {},
            "partial_revisions": [],
            "partial_revision_refs": {},
            "revision": "ComfyUI",
            "revisions": [],
            "revision_refs": {},
            "last_modified": datetime.fromtimestamp(
                last_modified, timezone.utc,
            ).isoformat(),
            "source": "ComfyUI",
            "externally_managed": True,
            "transferable": False,
        })
    return entries


def _external_comfyui_fallback_copies(
    roots: list[Path], model_id: str,
) -> list[dict[str, Path]]:
    """Re-resolve every safe copy of a generic ComfyUI inventory entry."""
    try:
        model_id = validate_storage_model_id(model_id)
    except ValueError:
        return []
    section = model_id.split("/", 1)[0]
    if section not in _COMFYUI_SECTION_DIRS:
        return []
    copies: list[dict[str, Path]] = []
    seen: set[str] = set()
    for raw_root in roots:
        try:
            if raw_root.is_symlink() or not raw_root.is_dir():
                continue
            root = raw_root.resolve(strict=True)
        except OSError:
            continue
        key = os.path.normcase(str(root))
        if key in seen:
            continue
        seen.add(key)
        # Mirror inventory's claimed-file set before resolving the requested
        # generic group. A caller must not be able to guess a fallback-style
        # identity for one component of a recognized bundle that inventory
        # never exposed as a standalone row.
        claimed: set[Path] = set()
        for _, required, alternative_groups, optional in _COMFYUI_MODEL_BUNDLES:
            bundle_files = _resolve_comfyui_bundle_files(
                root, required, alternative_groups, optional,
            )
            if bundle_files is not None:
                claimed.update(bundle_files.values())
        files = _comfyui_fallback_groups(root, claimed).get(model_id)
        if files:
            copies.append({
                path.relative_to(root).as_posix(): path for path in files
            })
    return copies


def _safe_incomplete_snapshot_revisions(
    repository: Path, complete_revisions: set[str],
) -> set[str]:
    """Return incomplete snapshot directories whose contents stay cache-local."""
    try:
        snapshots = repository / "snapshots"
        blobs = repository / "blobs"
        if (
            not snapshots.is_dir() or snapshots.is_symlink()
            or not blobs.is_dir() or blobs.is_symlink()
        ):
            return set()
        blob_root = blobs.resolve(strict=True)
        incomplete = set()
        for snapshot in snapshots.iterdir():
            if (
                snapshot.name in complete_revisions
                or not _is_commit_sha(snapshot.name)
                or not snapshot.is_dir() or snapshot.is_symlink()
            ):
                continue
            try:
                safe = True
                has_evidence = False
                for item in snapshot.rglob("*"):
                    if item.is_symlink():
                        if item.name == _SELECTIVE_SNAPSHOT_MARKER or not item.is_file():
                            safe = False
                            break
                        resolved = item.resolve(strict=True)
                        if not resolved.is_relative_to(blob_root) or not resolved.is_file():
                            safe = False
                            break
                        has_evidence = True
                    elif item.is_dir():
                        continue
                    elif not item.is_file():
                        safe = False
                        break
                    elif item.name == _SELECTIVE_SNAPSHOT_MARKER:
                        has_evidence = True
                    elif not item.name.endswith((".incomplete", ".lock")):
                        has_evidence = True
                if safe and has_evidence:
                    incomplete.add(snapshot.name)
            except (OSError, RuntimeError, ValueError):
                continue
        return incomplete
    except OSError:
        return set()


def _incomplete_snapshot_reusable_bytes(
    repository: Path, complete_revisions: set[str],
    incomplete_revisions: set[str],
) -> dict[str, int]:
    """Count unique completed blobs referenced only by incomplete snapshots."""
    try:
        snapshots = repository / "snapshots"
        blobs = repository / "blobs"
        if not snapshots.is_dir() or snapshots.is_symlink():
            return {}
        blob_root = None
        if blobs.exists():
            if not blobs.is_dir() or blobs.is_symlink():
                return {}
            blob_root = blobs.resolve(strict=True)
        complete_blobs: set[Path] = set()
        for revision in complete_revisions:
            snapshot = snapshots / revision
            if not snapshot.is_dir() or snapshot.is_symlink():
                continue
            for item in snapshot.rglob("*"):
                if not item.is_symlink() or not item.is_file():
                    continue
                if blob_root is None:
                    continue
                resolved = item.resolve(strict=True)
                if resolved.is_relative_to(blob_root) and resolved.is_file():
                    complete_blobs.add(resolved)
        reusable_by_revision: dict[str, set[Path]] = {}
        for revision in incomplete_revisions:
            snapshot = snapshots / revision
            reusable = reusable_by_revision.setdefault(snapshot.name, set())
            for item in snapshot.rglob("*"):
                if item.name.endswith((".incomplete", ".lock")):
                    continue
                if item.is_symlink():
                    if blob_root is None or not item.is_file():
                        continue
                    resolved = item.resolve(strict=True)
                    if (
                        resolved.is_relative_to(blob_root)
                        and resolved.is_file()
                        and resolved not in complete_blobs
                    ):
                        reusable.add(resolved)
                elif item.is_file():
                    reusable.add(item)
        reusable_sizes: dict[str, int] = {}
        for revision, reusable in reusable_by_revision.items():
            size_bytes = sum(item.stat().st_size for item in reusable)
            if size_bytes > 0:
                reusable_sizes[revision] = size_bytes
        return reusable_sizes
    except (OSError, RuntimeError, ValueError):
        return {}


def _is_complete_snapshot(snapshot: Path, blob_root: Path | None) -> bool:
    files: dict[str, Path] = {}
    try:
        for item in snapshot.rglob("*"):
            relative = item.relative_to(snapshot).as_posix()
            if item.is_symlink():
                if blob_root is None or not item.is_file():
                    return False
                resolved = item.resolve(strict=True)
                if not resolved.is_relative_to(blob_root) or not resolved.is_file():
                    return False
            elif item.is_dir():
                continue
            elif not item.is_file():
                return False
            files[relative] = item
    except (OSError, RuntimeError, ValueError):
        return False
    if not files or any(name.endswith((".incomplete", ".lock")) for name in files):
        return False

    lowered = {name.casefold(): path for name, path in files.items()}
    weights = {name: path for name, path in lowered.items() if _is_weight_file(name)}
    if not weights or not _required_files_are_nonempty(weights.values()):
        return False
    if not _weight_shards_are_complete(weights):
        return False
    if not _weight_indexes_are_complete(lowered):
        return False

    if _EXTERNAL_SNAPSHOT_MARKER in files:
        # Snapshots exported from an externally managed ComfyUI install are
        # bare weight files: no config, tokenizer, or Diffusers metadata, so
        # the weight checks above are the whole completeness contract.
        return True

    if _is_complete_diffusers_snapshot(lowered):
        return True

    # GGUF contains its own tensor metadata and tokenizer vocabulary. Other
    # Transformers runtimes need both configuration and tokenizer assets.
    if any(name.endswith(".gguf") for name in weights):
        return True
    if "model_index.json" in lowered:
        # A declared Diffusers pipeline that failed validation is an
        # incomplete pipeline, not a raw weights-only repository.
        return False
    config = lowered.get("config.json")
    if config is None:
        # A raw weights-only repository is complete only when the cache has
        # no unfinished Hub blobs. Those blobs live outside the snapshot, so
        # checking the snapshot alone would misclassify an interrupted pull.
        if blob_root is None:
            # Minimal test/portable caches may not materialize a blobs mount;
            # there is then no external unfinished-blob evidence to reject.
            return True
        try:
            if any(blob.is_file() for blob in blob_root.rglob("*.incomplete")):
                return False
        except (OSError, RuntimeError):
            return False
        return True
    if not _required_files_are_nonempty([config]):
        return False
    if _is_tokenizer_free_dflash2_config(config):
        # This draft is loaded inside the target model's speculative decoder
        # and uses its tokenizer. Its Hub repository has no tokenizer assets.
        return True
    tokenizer = [
        path for name, path in lowered.items()
        if Path(name).name in _TOKENIZER_FILES
    ]
    if not tokenizer:
        by_filename = {Path(name).name: path for name, path in lowered.items()}
        if not {"vocab.json", "merges.txt"} <= by_filename.keys():
            return False
        tokenizer = [by_filename["vocab.json"], by_filename["merges.txt"]]
    if not _required_files_are_nonempty(tokenizer):
        return False
    return True


def _is_tokenizer_free_dflash2_config(config: Path) -> bool:
    """Recognize the explicit DFlash 2 draft architecture, not a model name."""
    try:
        # Cache metadata is untrusted; never parse an unbounded config file.
        with config.open("rb") as stream:
            raw = stream.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            return False
        value = json.loads(raw)
    except (OSError, UnicodeError, ValueError, RecursionError):
        return False
    return (
        isinstance(value, dict)
        and value.get("architectures") == ["DFlash2DraftModel"]
        and isinstance(value.get("dflash_config"), dict)
    )


def _is_complete_diffusers_snapshot(files: dict[str, Path]) -> bool:
    """Recognize a self-contained Diffusers pipeline rooted by model_index.json."""
    index = files.get("model_index.json")
    if index is None or not _required_files_are_nonempty([index]):
        return False
    try:
        manifest = json.loads(index.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return False
    if (
        not isinstance(manifest, dict)
        or not isinstance(manifest.get("_class_name"), str)
        or not manifest["_class_name"].strip()
    ):
        return False
    components = [
        (str(name).casefold(), descriptor)
        for name, descriptor in manifest.items()
        if not str(name).startswith("_")
        and isinstance(descriptor, list)
        and len(descriptor) >= 2
        and any(value is not None for value in descriptor[:2])
    ]
    if not components:
        return False
    for component, descriptor in components:
        component_files = {
            name: path for name, path in files.items()
            if name.startswith(f"{component}/")
        }
        if not component_files or not _required_files_are_nonempty(component_files.values()):
            return False
        filenames = {PurePosixPath(name).name for name in component_files}
        descriptor_name = " ".join(str(value or "") for value in descriptor[:2]).casefold()
        if "scheduler" in component or "scheduler" in descriptor_name:
            if "scheduler_config.json" not in filenames:
                return False
            continue
        if "tokenizer" in component or "tokenizer" in descriptor_name:
            if not (
                filenames & _TOKENIZER_FILES
                or {"vocab.json", "merges.txt"} <= filenames
            ):
                return False
            continue
        if any(
            marker in component or marker in descriptor_name
            for marker in ("feature_extractor", "image_processor", "processor")
        ):
            if not filenames & {
                "preprocessor_config.json", "feature_extractor_config.json",
                "processor_config.json", "image_processor_config.json",
            }:
                return False
            continue
        component_weights = {
            name: path for name, path in component_files.items()
            if _is_weight_file(name)
        }
        if (
            not component_weights
            or not _weight_shards_are_complete(component_weights)
            or not _weight_indexes_are_complete(component_files)
        ):
            return False
    return True


def _is_weight_file(name: str) -> bool:
    return (
        name.endswith((".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".onnx"))
        or (
            name.endswith(".bin")
            and Path(name).name.startswith(("pytorch_model", "model", "adapter_model"))
        )
    )


def _required_files_are_nonempty(paths: Any) -> bool:
    try:
        return all(path.stat().st_size > 0 for path in paths)
    except OSError:
        return False


def _weight_shards_are_complete(weights: dict[str, Path]) -> bool:
    groups: dict[tuple[str, str, int], set[int]] = {}
    for name in weights:
        match = _WEIGHT_SHARD.match(name)
        if not match:
            continue
        total = int(match.group("total"))
        part = int(match.group("part"))
        key = (match.group("prefix"), match.group("suffix").casefold(), total)
        groups.setdefault(key, set()).add(part)
    return all(parts == set(range(1, total + 1)) for (*_, total), parts in groups.items())


def _weight_indexes_are_complete(files: dict[str, Path]) -> bool:
    indexes = {
        name: path for name, path in files.items()
        if name.endswith((".safetensors.index.json", ".bin.index.json"))
    }
    families: dict[str, set[str]] = {}
    for name in files:
        match = _WEIGHT_SHARD.match(name)
        if match and match.group("suffix").casefold() != ".gguf":
            index_name = f"{match.group('prefix')}{match.group('suffix')}.index.json".casefold()
            families.setdefault(index_name, set()).add(name)
    coverage: dict[str, set[str]] = {}
    for index_name, path in indexes.items():
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
            weight_map = value.get("weight_map") if isinstance(value, dict) else None
            if not isinstance(weight_map, dict) or not weight_map:
                return False
            index_directory = PurePosixPath(index_name).parent
            covered: set[str] = set()
            for raw in weight_map.values():
                candidate = PurePosixPath(str(raw or ""))
                if (
                    not str(raw or "") or candidate.is_absolute()
                    or ".." in candidate.parts
                ):
                    return False
                # Hub indexes resolve filenames relative to their directory.
                # Retain support for snapshot-relative paths used by older
                # component indexes, but prefer the local file if both exist.
                relative = (index_directory / candidate).as_posix().casefold()
                rooted = candidate.as_posix().casefold()
                resolved = relative if relative in files else rooted
                if resolved not in files:
                    return False
                covered.add(resolved)
            coverage[index_name] = covered
        except (OSError, UnicodeError, json.JSONDecodeError):
            return False
    # A shared index must itself be the canonical index of a fully covered
    # shard family. An unrelated index cannot validate an otherwise indexless
    # checkpoint just by mentioning its files.
    canonical = {
        name: covered for name, covered in coverage.items()
        if name in families and families[name] <= covered
    }
    for expected_index, shards in families.items():
        if expected_index in coverage:
            if not shards <= coverage[expected_index]:
                return False
            continue
        if not any(
            PurePosixPath(name).parent == PurePosixPath(expected_index).parent
            and name.endswith(".safetensors.index.json") == expected_index.endswith(".safetensors.index.json")
            and shards <= covered
            for name, covered in canonical.items()
        ):
            return False
    return True
