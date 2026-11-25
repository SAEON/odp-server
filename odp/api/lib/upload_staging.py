import hashlib
from pathlib import Path, PurePosixPath

from odp.config import config

_CHUNK_SIZE = 1024 * 1024


def staging_root() -> Path:
    return Path(config.NEXTCLOUD.STAGING_DIR).resolve()


def resolve_staged_file(relative_path: str) -> Path:
    """Resolve a path relative to the staging directory, refusing anything
    that would escape it (absolute paths, `..` segments, symlinks).

    :raises ValueError: if the path is outside the staging directory
    """
    root = staging_root()
    candidate = (root / relative_path.lstrip('/')).resolve()
    if root != candidate and root not in candidate.parents:
        raise ValueError('file_path is outside the staging directory')
    return candidate


def normalize_destination(path: str) -> str:
    """Normalize a destination folder to a relative POSIX path with no
    leading/trailing slashes and no `.` or `..` segments.

    :raises ValueError: if the path contains `..` segments or is empty
    """
    parts = [p for p in PurePosixPath(path.replace('\\', '/')).parts if p not in ('/', '.')]
    if not parts or '..' in parts:
        raise ValueError('destination_path is invalid')
    return '/'.join(parts)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()
