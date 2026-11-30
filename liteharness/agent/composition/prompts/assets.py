"""Load policy assets by relative path and record their current content digest."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PolicyAsset:
    """One asset as a loader read it."""

    relative: str
    path: Path
    data: bytes
    sha256: str

    def record(self) -> dict[str, str]:
        """The ``{path, sha256}`` binding a RunPlan carries."""
        return {"path": self.relative, "sha256": self.sha256}


def load_policy_asset(
    root: Path, reference: object, *, label: str,
    error: type[Exception] = ValueError, base: Path | None = None,
) -> PolicyAsset:
    """Read the asset ``reference`` names and hash its bytes.

    ``reference`` is relative to ``base`` (default ``root``); flat ToolSurface
    files are relative to the catalog root, every other reference to the
    source-tree root. ``error`` is the caller's error type.
    """
    if isinstance(reference, dict):
        raise error(
            f"{label} must be a path string: inline sha256 pins are not accepted; "
            f"use a relative path: {reference!r}"
        )
    if not isinstance(reference, str) or not reference.strip():
        raise error(f"{label} must be a non-empty path string")
    tree = Path(root).resolve()
    path = (Path(base) if base is not None else tree).joinpath(reference).resolve()
    if Path(reference).is_absolute() or not path.is_relative_to(tree / "liteharness/policy"):
        raise error(f"{label} must be a relative path inside liteharness/policy: {reference}")
    relative = path.relative_to(tree).as_posix()
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise error(f"{label} is unavailable: {relative}") from exc
    return PolicyAsset(relative=relative, path=path, data=data, sha256=hashlib.sha256(data).hexdigest())


__all__ = ["PolicyAsset", "load_policy_asset"]
