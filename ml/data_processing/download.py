"""Download and extract the ESA Kelvins Collision Avoidance Challenge dataset (Zenodo record 4463683).

Guarantees
----------
* The archive is verified against the MD5 checksum published by Zenodo before it is used.
* The original archive is never modified; extraction goes to ``data/raw/esa_kelvins/extracted``.
* Extraction rejects absolute paths and ``..`` components (zip path-traversal protection).
* Every step is idempotent: re-running skips work that is already done and verified.

Usage::

    python -m ml.data_processing.download          # download (if needed) + verify + extract
    python -m ml.data_processing.download --force  # re-download and re-extract
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import requests

from ml.config import DataConfig, load_config
from ml.utils.logging import get_logger

log = get_logger(__name__)
_CHUNK = 1 << 20


class ChecksumError(RuntimeError):
    pass


class UnsafeArchiveError(RuntimeError):
    pass


def file_hash(path: Path, algorithm: str = "md5") -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_md5: str, timeout: float = 60.0) -> Path:
    """Stream ``url`` to ``dest`` via a ``.part`` file; only rename after the checksum matches."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    log.info("downloading %s -> %s", url, dest)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=_CHUNK):
                fh.write(chunk)
    actual = file_hash(tmp)
    if actual != expected_md5:
        tmp.unlink(missing_ok=True)
        raise ChecksumError(f"MD5 mismatch for {dest.name}: expected {expected_md5}, got {actual}")
    tmp.replace(dest)
    return dest


def _check_member(name: str) -> None:
    p = PurePosixPath(name.replace("\\", "/"))
    if p.is_absolute() or ".." in p.parts or (p.parts and ":" in p.parts[0]):
        raise UnsafeArchiveError(f"refusing to extract unsafe member path: {name!r}")


def safe_extract(zip_path: Path, out_dir: Path) -> list[Path]:
    """Extract ``zip_path`` into ``out_dir``; skip members that already exist with the same size."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    with zipfile.ZipFile(zip_path) as zf:
        members = zf.infolist()
        for m in members:  # validate everything before writing anything
            _check_member(m.filename)
        for m in members:
            target = out_dir / m.filename
            if m.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if target.exists() and target.stat().st_size == m.file_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(target, "wb") as dst:
                for chunk in iter(lambda: src.read(_CHUNK), b""):
                    dst.write(chunk)
            written.append(target)
    return written


def fetch_esa_dataset(cfg: DataConfig | None = None, force: bool = False) -> Path:
    """Ensure the ESA archive is present, verified and extracted. Returns the extracted dataset root."""
    cfg = cfg or load_config()
    esa = cfg.esa_kelvins
    raw_dir = cfg.esa_raw_dir
    archive = raw_dir / esa.archive_name

    if force or not archive.exists():
        download_file(esa.url, archive, esa.archive_md5)
    else:
        actual = file_hash(archive)
        if actual != esa.archive_md5:
            raise ChecksumError(
                f"existing archive {archive} has MD5 {actual}, expected {esa.archive_md5}; re-run with --force")
        log.info("archive present and verified (md5 %s)", actual)

    extract_dir = raw_dir / "extracted"
    if force:
        log.info("--force: re-extracting all members")
    n = len(safe_extract(archive, extract_dir))
    root = cfg.esa_extracted_root
    for nested in esa.nested_zips:
        n += len(safe_extract(root / nested, (root / nested).parent))
    log.info("extraction complete (%d files written, others already up to date)", n)

    missing = [name for name in esa.files if not cfg.esa_file(name).exists()]
    if missing:
        raise FileNotFoundError(f"expected dataset files missing after extraction: {missing}")

    provenance = {
        "source": f"https://zenodo.org/records/{esa.zenodo_record}",
        "doi": esa.doi,
        "license": esa.license,
        "archive": esa.archive_name,
        "archive_md5": esa.archive_md5,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {name: str(cfg.esa_file(name).relative_to(raw_dir)).replace("\\", "/") for name in esa.files},
    }
    (raw_dir / "SOURCE.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    return root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="re-download and re-extract")
    args = parser.parse_args()
    root = fetch_esa_dataset(force=args.force)
    print(f"ESA dataset ready at: {root}")


if __name__ == "__main__":
    main()
