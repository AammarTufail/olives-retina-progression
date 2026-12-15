"""Make the committed DINOv3 outputs portable: replace this checkout's absolute path with relative paths.

Run reports and logs record absolute paths of the machine they ran on (e.g. /Users/<name>/.../olives-retina-progression/
dinov3/features/x.npz). This rewrites them to project-relative paths (dinov3/features/x.npz) in every text file under
dinov3/results/ and dinov3/logs/. Binary files are left alone. Safe to run repeatedly.

    python dinov3/scrub_paths.py            # rewrite in place
    python dinov3/scrub_paths.py --check    # only report files that still contain the absolute path (exit 1 if any)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGETS = [ROOT / "dinov3" / "results", ROOT / "dinov3" / "logs"]
TEXT = {".csv", ".json", ".md", ".html", ".log", ".out", ".txt", ".yaml", ".yml"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    root = str(ROOT)
    home = str(Path.home())
    changed, dirty = 0, []
    for base in TARGETS:
        for f in sorted(base.rglob("*")) if base.exists() else []:
            if not f.is_file() or f.suffix.lower() not in TEXT:
                continue
            s = f.read_text(encoding="utf-8", errors="surrogateescape")
            if root not in s and home not in s:
                continue
            if a.check:
                dirty.append(f)
                continue
            new = s.replace(root + "/", "").replace(root, ".").replace(home, "~")
            f.write_text(new, encoding="utf-8", errors="surrogateescape")
            changed += 1
    if a.check:
        for f in dirty:
            print("absolute path in", f.relative_to(ROOT))
        print(f"{len(dirty)} file(s) with absolute paths")
        return 1 if dirty else 0
    print(f"rewrote {changed} file(s) to project-relative paths")
    return 0


if __name__ == "__main__":
    sys.exit(main())
