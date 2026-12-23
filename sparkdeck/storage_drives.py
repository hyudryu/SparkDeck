"""Per-node multi-drive storage configuration and mounted disk discovery.

Each SparkDeck node always has a primary Hugging Face cache drive
(``drive_id == "default"``) backed by ``settings["hf_cache"]``. Additional
mounted disks can be registered in ``settings["storage_drives"]`` as
``{"id", "label", "path"}`` entries, each holding its own standard Hugging
Face ``hub/`` cache directory.

Host filesystem paths stay agent-private in public Virtual NAS inventory
responses (which expose only opaque drive IDs, labels, and capacities);
paths are returned only by the explicit drive-management and disk-discovery
endpoints.
"""

from __future__ import annotations

import ctypes
import os
import re
import shutil
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_DRIVE_ID = "default"
DEFAULT_DRIVE_LABEL = "Primary"

_DRIVE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")

# Virtual / pseudo filesystems excluded from Linux mounted disk discovery.
_LINUX_IGNORED_FSTYPES = frozenset({
    "autofs", "binfmt_misc", "bpf", "cgroup", "cgroup2", "configfs",
    "debugfs", "devpts", "devtmpfs", "efivarfs", "fuse.gvfsd-fuse",
    "fuse.lxcfs", "fuse.portal", "fuse.snapfuse", "fusectl", "hugetlbfs",
    "mqueue", "nsfs", "overlay", "proc", "pstore", "ramfs", "rpc_pipefs",
    "securityfs", "selinuxfs", "squashfs", "sysfs", "tmpfs", "tracefs",
})

_LINUX_IGNORED_MOUNT_PREFIXES = (
    "/proc", "/sys", "/dev", "/run", "/boot", "/snap",
    "/var/lib/docker", "/var/lib/containerd", "/var/snap",
)


@dataclass(frozen=True)
class StorageDriveConfig:
    """Resolved configuration for one Hugging Face cache drive on a node."""

    id: str
    label: str
    path: Path
    is_primary: bool = False
    mountpoint: str | None = None

    @property
    def hub_path(self) -> Path:
        return self.path / "hub"

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "is_primary": self.is_primary,
        }

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "path": str(self.path),
            "is_primary": self.is_primary,
        }


def find_mountpoint(path: Path) -> str | None:
    """Return the hosting filesystem mountpoint for *path*, or None."""
    try:
        probe = Path(path).expanduser().resolve(strict=False)
    except OSError:
        probe = Path(path).expanduser()
    while True:
        try:
            if os.path.ismount(probe):
                return str(probe)
        except OSError:
            return None
        parent = probe.parent
        if parent == probe:
            return str(probe)
        probe = parent


def is_drive_available(drive: StorageDriveConfig) -> bool:
    """Return True if a configured drive is currently mounted and ready.

    Primary drives keep legacy lazy-creation behavior. Secondary drives fail
    closed whenever their cache directory, ``hub/`` subdirectory, or recorded
    mountpoint is missing/unmounted so downloads never spill onto the parent
    system disk.
    """
    if drive.is_primary:
        return True
    try:
        if not drive.path.is_dir() or not drive.hub_path.is_dir():
            return False
        if drive.mountpoint:
            mp = Path(drive.mountpoint)
            if not mp.exists() or not os.path.ismount(mp):
                return False
        return True
    except OSError:
        return False


def drive_fs_group_map(drives: list[StorageDriveConfig]) -> dict[str, int]:
    """Assign an opaque filesystem-group integer to each configured drive.

    Drives residing on the same underlying filesystem (identical ``st_dev``)
    receive the same group ID so the transfer scheduler serializes jobs sharing
    one disk's capacity instead of double-booking free space concurrently.
    Raw device IDs are never exposed.
    """
    dev_to_group: dict[int, int] = {}
    groups: dict[str, int] = {}
    next_group = 0
    for drive in drives:
        probe: Path | None = None
        if drive.hub_path.is_dir():
            probe = drive.hub_path
        elif drive.path.is_dir():
            probe = drive.path
        elif drive.is_primary:
            cur = drive.path.expanduser()
            while not cur.exists() and cur.parent != cur:
                cur = cur.parent
            if cur.exists():
                probe = cur
        st_dev: int | None = None
        if probe is not None:
            try:
                dev = os.stat(probe).st_dev
                if dev:
                    st_dev = int(dev)
            except OSError:
                st_dev = None
        if st_dev is not None and st_dev in dev_to_group:
            groups[drive.id] = dev_to_group[st_dev]
        else:
            groups[drive.id] = next_group
            if st_dev is not None:
                dev_to_group[st_dev] = next_group
            next_group += 1
    return groups


def validate_drive_id(drive_id: str | None) -> str:
    """Validate and normalize an optional drive ID (defaulting to primary)."""
    if drive_id is None:
        return DEFAULT_DRIVE_ID
    value = str(drive_id).strip()
    if not value:
        return DEFAULT_DRIVE_ID
    if not _DRIVE_ID_RE.fullmatch(value) or value in {".", ".."}:
        raise ValueError(
            "drive_id must be 1-64 alphanumeric, dot, underscore, or dash characters"
        )
    return value


def validate_drive_label(label: Any) -> str:
    """Validate a human-readable drive display label."""
    if not isinstance(label, str):
        raise ValueError("drive label must be a string")
    cleaned = " ".join(label.strip().split())
    if not cleaned:
        raise ValueError("drive label must not be empty")
    if len(cleaned) > 80:
        raise ValueError("drive label must be at most 80 characters")
    return cleaned


def _resolve_candidate_path(raw_path: Any) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("drive path must be a non-empty absolute path")
    candidate = Path(raw_path.strip()).expanduser()
    if not candidate.is_absolute():
        raise ValueError("drive path must be an absolute path")
    # Resolve existing prefix without requiring the final directory to exist yet.
    try:
        return candidate.resolve(strict=False)
    except OSError:
        return Path(os.path.abspath(candidate))


def _paths_overlap(first: Path, second: Path) -> bool:
    """Return True if two paths are identical or one is nested inside the other."""
    first_norm = Path(os.path.normcase(str(first)))
    second_norm = Path(os.path.normcase(str(second)))
    return (
        first_norm == second_norm
        or first_norm in second_norm.parents
        or second_norm in first_norm.parents
    )


def _generate_drive_id(label: str, existing_ids: set[str]) -> str:
    slug = _SLUG_RE.sub("-", label.lower()).strip("-")[:32]
    if not slug or not slug[0].isalnum():
        slug = "drive"
    candidate = slug
    suffix = 2
    while candidate in existing_ids or candidate == DEFAULT_DRIVE_ID:
        candidate = f"{slug}-{suffix}"
        suffix += 1
        if len(candidate) > 64:
            candidate = f"drive-{uuid.uuid4().hex[:8]}"
    return candidate


def normalize_storage_drives(
    raw: Any, primary_hf_cache: str,
) -> list[dict[str, str]]:
    """Sanitize a persisted ``storage_drives`` setting list."""
    if not isinstance(raw, list):
        return []
    try:
        primary_path = _resolve_candidate_path(primary_hf_cache)
    except ValueError:
        primary_path = None
    seen_ids: set[str] = {DEFAULT_DRIVE_ID}
    seen_paths: list[Path] = [primary_path] if primary_path is not None else []
    cleaned: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        try:
            drive_id = validate_drive_id(item.get("id"))
            if drive_id in seen_ids:
                continue
            label = validate_drive_label(item.get("label") or drive_id)
            path = _resolve_candidate_path(item.get("path"))
        except ValueError:
            continue
        if any(_paths_overlap(path, existing) for existing in seen_paths):
            continue
        seen_ids.add(drive_id)
        seen_paths.append(path)
        entry: dict[str, str] = {
            "id": drive_id,
            "label": label,
            "path": str(path),
        }
        raw_mountpoint = item.get("mountpoint")
        if isinstance(raw_mountpoint, str) and raw_mountpoint.strip():
            entry["mountpoint"] = raw_mountpoint.strip()
        cleaned.append(entry)
    return cleaned


def configured_drives(
    primary_hf_cache: str,
    storage_drives: list[dict[str, Any]] | None = None,
    *,
    primary_label: str = DEFAULT_DRIVE_LABEL,
) -> list[StorageDriveConfig]:
    """Return the ordered drive list: primary drive first, then extras."""
    primary_path = Path(primary_hf_cache or "").expanduser()
    try:
        primary_resolved = primary_path.resolve(strict=False)
    except OSError:
        primary_resolved = primary_path
    drives = [
        StorageDriveConfig(
            id=DEFAULT_DRIVE_ID,
            label=primary_label,
            path=primary_resolved,
            is_primary=True,
        )
    ]
    for item in normalize_storage_drives(storage_drives, str(primary_resolved)):
        drives.append(
            StorageDriveConfig(
                id=item["id"],
                label=item["label"],
                path=Path(item["path"]),
                is_primary=False,
                mountpoint=item.get("mountpoint"),
            )
        )
    return drives


def find_drive(
    drives: list[StorageDriveConfig], drive_id: str | None = None,
) -> StorageDriveConfig:
    """Look up a drive by ID, defaulting to the primary drive."""
    target = validate_drive_id(drive_id)
    for drive in drives:
        if drive.id == target:
            return drive
    raise LookupError(f"storage drive not found: {target}")


def add_storage_drive(
    existing: list[dict[str, Any]] | None,
    primary_hf_cache: str,
    *,
    label: str,
    path: str,
    drive_id: str | None = None,
    create_dir: bool = True,
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Validate and append a new secondary storage drive."""
    cleaned_label = validate_drive_label(label)
    resolved_path = _resolve_candidate_path(path)
    normalized = normalize_storage_drives(existing, primary_hf_cache)
    primary_path = _resolve_candidate_path(primary_hf_cache)

    if _paths_overlap(resolved_path, primary_path):
        raise ValueError(
            "drive path overlaps with the primary Hugging Face cache directory"
        )
    for item in normalized:
        if _paths_overlap(resolved_path, Path(item["path"])):
            raise ValueError(
                f"drive path overlaps with existing drive '{item['label']}'"
            )

    existing_ids = {DEFAULT_DRIVE_ID, *(item["id"] for item in normalized)}
    if drive_id is not None and str(drive_id).strip():
        candidate_id = validate_drive_id(drive_id)
        if candidate_id == DEFAULT_DRIVE_ID:
            raise ValueError("cannot use reserved drive id 'default'")
        if candidate_id in existing_ids:
            raise FileExistsError(f"storage drive '{candidate_id}' already exists")
    else:
        candidate_id = _generate_drive_id(cleaned_label, existing_ids)

    if resolved_path.exists() and not resolved_path.is_dir():
        raise ValueError("drive path exists and is not a directory")
    if create_dir:
        try:
            resolved_path.mkdir(parents=True, exist_ok=True)
            (resolved_path / "hub").mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"could not create storage drive directory: {exc.strerror or exc}"
            ) from exc
    if resolved_path.exists() and not os.access(resolved_path, os.W_OK | os.X_OK):
        raise RuntimeError("storage drive directory is not writable")

    entry: dict[str, str] = {
        "id": candidate_id,
        "label": cleaned_label,
        "path": str(resolved_path),
    }
    if resolved_path.exists():
        mountpoint = find_mountpoint(resolved_path)
        if mountpoint:
            entry["mountpoint"] = mountpoint
    return [*normalized, entry], entry


def update_storage_drive(
    existing: list[dict[str, Any]] | None,
    primary_hf_cache: str,
    drive_id: str,
    *,
    label: str,
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Rename an existing secondary storage drive."""
    target_id = validate_drive_id(drive_id)
    if target_id == DEFAULT_DRIVE_ID:
        raise ValueError("primary drive cannot be modified here")
    cleaned_label = validate_drive_label(label)
    normalized = normalize_storage_drives(existing, primary_hf_cache)
    updated: list[dict[str, str]] = []
    matched: dict[str, str] | None = None
    for item in normalized:
        if item["id"] == target_id:
            matched = {**item, "label": cleaned_label}
            updated.append(matched)
        else:
            updated.append(item)
    if matched is None:
        raise LookupError(f"storage drive not found: {target_id}")
    return updated, matched


def remove_storage_drive(
    existing: list[dict[str, Any]] | None,
    primary_hf_cache: str,
    drive_id: str,
) -> list[dict[str, str]]:
    """Unregister a secondary storage drive (does not delete files on disk)."""
    target_id = validate_drive_id(drive_id)
    if target_id == DEFAULT_DRIVE_ID:
        raise ValueError("primary drive cannot be removed")
    normalized = normalize_storage_drives(existing, primary_hf_cache)
    remaining = [item for item in normalized if item["id"] != target_id]
    if len(remaining) == len(normalized):
        raise LookupError(f"storage drive not found: {target_id}")
    return remaining


def drive_usage(
    path: Path, *, allow_parent_fallback: bool = True,
) -> tuple[int | None, int | None]:
    """Return ``(free_bytes, total_bytes)`` for the filesystem hosting *path*.

    When ``allow_parent_fallback`` is False, missing directories fail closed
    instead of walking up to a parent mount (preventing unmounted secondary
    drives from reporting the root/system disk's capacity).
    """
    probe = Path(path).expanduser()
    if not allow_parent_fallback:
        if not probe.is_dir():
            return None, None
    else:
        while not probe.exists():
            parent = probe.parent
            if parent == probe:
                return None, None
            probe = parent
    try:
        usage = shutil.disk_usage(probe)
        return max(0, int(usage.free)), max(0, int(usage.total))
    except OSError:
        return None, None


def _mount_device_id(path: Path) -> int | None:
    probe = Path(path).expanduser()
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            return None
        probe = parent
    try:
        return probe.stat().st_dev
    except OSError:
        return None


def _unescape_proc_mount_field(raw: str) -> str:
    return (
        raw.replace("\\040", " ")
        .replace("\\011", "\t")
        .replace("\\012", "\n")
        .replace("\\134", "\\")
    )


def _suggested_cache_path(mountpoint: str) -> str:
    base = Path(mountpoint)
    # Reuse an existing huggingface cache folder on the mount if present.
    for candidate_name in ("sparkdeck-hf-cache", "huggingface", ".cache/huggingface"):
        candidate = base / candidate_name
        try:
            if candidate.is_dir():
                return str(candidate)
        except OSError:
            continue
    return str(base / "sparkdeck-hf-cache")


def _default_mount_label(mountpoint: str, device: str) -> str:
    if mountpoint == "/":
        return "System disk (/)"
    stripped = mountpoint.rstrip("/\\")
    if sys.platform == "win32" and len(stripped) == 2 and stripped[1] == ":":
        return f"Drive {stripped.upper()}"
    name = Path(stripped).name
    if name:
        return name
    return device or mountpoint


def _matching_configured_drives(
    mountpoint: Path,
    configured: list[StorageDriveConfig],
) -> list[str]:
    mount_dev = _mount_device_id(mountpoint)
    mount_norm = os.path.normcase(str(mountpoint.resolve(strict=False)))
    matched: list[str] = []
    for drive in configured:
        drive_dev = _mount_device_id(drive.path)
        if mount_dev is not None and drive_dev is not None and mount_dev == drive_dev:
            matched.append(drive.id)
            continue
        drive_norm = os.path.normcase(str(drive.path.resolve(strict=False)))
        if drive_norm == mount_norm or drive_norm.startswith(mount_norm.rstrip("/\\") + os.sep):
            matched.append(drive.id)
    return matched


def _discover_linux_mounts() -> list[tuple[str, str, str]]:
    mounts_file = Path("/proc/mounts")
    if not mounts_file.is_file():
        return []
    entries: list[tuple[str, str, str]] = []
    try:
        lines = mounts_file.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    seen_devs: set[int] = set()
    for line in lines:
        parts = line.split()
        if len(parts) < 3:
            continue
        device = _unescape_proc_mount_field(parts[0])
        mountpoint = _unescape_proc_mount_field(parts[1])
        fstype = parts[2]
        if fstype in _LINUX_IGNORED_FSTYPES:
            continue
        if any(
            mountpoint == prefix or mountpoint.startswith(prefix + "/")
            for prefix in _LINUX_IGNORED_MOUNT_PREFIXES
        ):
            continue
        if not (
            device.startswith("/dev/")
            or fstype in {"nfs", "nfs4", "cifs", "smb3", "zfs", "btrfs", "xfs", "ext4", "ext3", "exfat", "ntfs", "ntfs3", "fuseblk", "virtiofs"}
        ):
            continue
        dev_id = _mount_device_id(Path(mountpoint))
        if dev_id is not None:
            if dev_id in seen_devs:
                continue
            seen_devs.add(dev_id)
        entries.append((mountpoint, device, fstype))
    return entries


def _discover_windows_mounts() -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = []
    try:
        kernel32 = ctypes.windll.kernel32
        bitmask = kernel32.GetLogicalDrives()
    except Exception:
        bitmask = 0
    # 2=REMOVABLE, 3=FIXED, 4=REMOTE
    accepted_types = {2, 3, 4}
    for index in range(26):
        if not (bitmask & (1 << index)):
            continue
        letter = chr(ord("A") + index)
        root = f"{letter}:\\"
        try:
            drive_type = ctypes.windll.kernel32.GetDriveTypeW(root)
        except Exception:
            drive_type = 3
        if drive_type not in accepted_types:
            continue
        entries.append((root, f"{letter}:", "windows"))
    return entries


def _discover_macos_mounts() -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = [("/", "root", "apfs")]
    volumes = Path("/Volumes")
    try:
        if volumes.is_dir():
            for child in sorted(volumes.iterdir()):
                if child.is_dir() and not child.is_symlink():
                    entries.append((str(child), child.name, "volume"))
    except OSError:
        pass
    return entries


def discover_mounted_disks(
    configured: list[StorageDriveConfig],
) -> list[dict[str, Any]]:
    """Discover mounted real disks/filesystems available for HF model storage."""
    if sys.platform.startswith("linux"):
        raw_mounts = _discover_linux_mounts()
    elif sys.platform == "win32":
        raw_mounts = _discover_windows_mounts()
    elif sys.platform == "darwin":
        raw_mounts = _discover_macos_mounts()
    else:
        raw_mounts = [("/", "root", "unknown")]

    disks: list[dict[str, Any]] = []
    seen_mounts: set[str] = set()
    for mountpoint, device, fstype in raw_mounts:
        norm = os.path.normcase(mountpoint)
        if norm in seen_mounts:
            continue
        seen_mounts.add(norm)
        free_bytes, total_bytes = drive_usage(Path(mountpoint))
        if total_bytes is None or total_bytes <= 0:
            continue
        used_bytes = max(0, total_bytes - (free_bytes or 0))
        configured_ids = _matching_configured_drives(Path(mountpoint), configured)
        disks.append({
            "mountpoint": mountpoint,
            "device": device,
            "fstype": fstype,
            "label": _default_mount_label(mountpoint, device),
            "total_bytes": total_bytes,
            "free_bytes": free_bytes or 0,
            "used_bytes": used_bytes,
            "suggested_cache_path": _suggested_cache_path(mountpoint),
            "configured_drive_ids": configured_ids,
        })
    disks.sort(key=lambda item: (item["mountpoint"] != "/", item["mountpoint"].casefold()))
    return disks
