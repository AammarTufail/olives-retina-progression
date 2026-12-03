"""Step 1 – download OLIVES from Zenodo (resumable, md5-verified).

Uses the public Zenodo REST API, so file names, sizes and checksums are read from
the record itself rather than hard-coded.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import time
from pathlib import Path

import requests

from ..utils import Ctx, log

API = "https://zenodo.org/api/records/{rid}"
CHUNK = 1 << 20  # 1 MiB


def list_files(record_id: str) -> list[dict]:
    r = requests.get(API.format(rid=record_id), timeout=60, headers={"Accept": "application/json"})
    r.raise_for_status()
    js = r.json()
    files = js.get("files") or js.get("entries") or []
    if isinstance(files, dict):  # some API versions return {"entries": [...]}
        files = files.get("entries", [])
    out = []
    for f in files:
        key = f.get("key") or f.get("filename")
        links = f.get("links", {})
        url = links.get("self") or links.get("content") or links.get("download")
        if not url:
            url = f"https://zenodo.org/records/{record_id}/files/{key}?download=1"
        if url.endswith(f"/files/{key}"):
            url += "/content"
        checksum = f.get("checksum", "")
        out.append({"key": key, "size": int(f.get("size") or f.get("filesize") or 0),
                    "md5": checksum.split(":", 1)[-1] if checksum else None, "url": url})
    return out


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK * 8), b""):
            h.update(block)
    return h.hexdigest()


def _fmt(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def download(url: str, dest: Path, size: int, md5: str | None, retries: int = 5) -> Path:
    """Resumable download with HTTP Range requests and md5 verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and (not size or dest.stat().st_size == size):
        if md5 and md5sum(dest) != md5:
            log.warning("Checksum mismatch for existing %s – downloading again", dest.name)
            dest.unlink()
        else:
            log.info("Already downloaded: %s", dest.name)
            return dest
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, stream=True, timeout=120, headers=headers) as r:
                if r.status_code == 416:  # already complete
                    break
                r.raise_for_status()
                mode = "ab" if (have and r.status_code == 206) else "wb"
                if mode == "wb":
                    have = 0
                total = size or (have + int(r.headers.get("Content-Length", 0)))
                t0, done = time.time(), have
                with open(part, mode) as fh:
                    for chunk in r.iter_content(CHUNK):
                        fh.write(chunk)
                        done += len(chunk)
                        if total:
                            rate = (done - have) / max(time.time() - t0, 1e-6)
                            sys.stdout.write(f"\r  {dest.name}: {_fmt(done)} / {_fmt(total)} "
                                             f"({done / total:5.1%}) at {_fmt(rate)}/s   ")
                            sys.stdout.flush()
                sys.stdout.write("\n")
            break
        except (requests.RequestException, OSError) as exc:
            wait = min(60, 5 * attempt)
            log.warning("Download interrupted (%s). Retry %d/%d in %ds – progress is kept.", exc, attempt, retries, wait)
            time.sleep(wait)
    else:
        raise SystemExit(f"Could not download {dest.name} after {retries} attempts. Re-run to resume.")
    if md5:
        log.info("Verifying md5 of %s …", dest.name)
        got = md5sum(part)
        if got != md5:
            raise SystemExit(f"md5 mismatch for {dest.name}: expected {md5}, got {got}. Delete {part} and retry.")
    part.replace(dest)
    log.info("Saved %s", dest)
    return dest


def run(ctx: Ctx, images: bool = False, yes: bool = False) -> dict:
    zcfg = ctx.cfg["zenodo"]
    log.info("Querying Zenodo record %s …", zcfg["record_id"])
    files = list_files(zcfg["record_id"])
    for f in files:
        log.info("  found %-28s %10s", f["key"], _fmt(f["size"]))
    wanted = [zcfg["labels_file"]] + ([zcfg["images_file"]] if images else [])
    out = {}
    for name in wanted:
        meta = next((f for f in files if f["key"] == name), None)
        if meta is None:
            raise SystemExit(f"'{name}' is not in the Zenodo record. Available: {[f['key'] for f in files]}")
        dest = ctx.raw / name
        if meta["size"] > 1 << 30 and not dest.exists():
            free = shutil.disk_usage(ctx.raw).free
            need = meta["size"] * 1.1
            log.info("%s is %s; free disk space: %s", name, _fmt(meta["size"]), _fmt(free))
            if free < need:
                raise SystemExit(f"Not enough disk space for {name}: need ~{_fmt(need)}, have {_fmt(free)}.")
            if not yes:
                ans = input(f"Download {name} ({_fmt(meta['size'])})? This can take hours. [y/N] ").strip().lower()
                if ans not in ("y", "yes"):
                    raise SystemExit("Image download skipped. Use --mode labels to analyse clinical data only.")
        out[name] = str(download(meta["url"], dest, meta["size"], meta["md5"]))
    return out
