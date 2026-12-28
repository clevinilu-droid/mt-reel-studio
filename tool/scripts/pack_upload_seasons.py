"""Đóng gói từng phần phim gốc thành .tar không nén (ASCII sạch) và đẩy cuốn chiếu lên Google Drive."""
from __future__ import annotations

import argparse
import re
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _num_key(name: str) -> tuple[int, str]:
    m = re.search(r"\d+", name)
    return (int(m.group()) if m else 10**9, name)


def _drive_tar_exists(gd_tar: str) -> bool:
    r = subprocess.run(["rclone", "lsjson", gd_tar], capture_output=True, text=True, timeout=30, creationflags=_NO_WIN)
    if r.returncode != 0 or not r.stdout.strip():
        return False
    return '"Size":' in r.stdout and '"Size": 0' not in r.stdout


def main() -> int:
    ap = argparse.ArgumentParser(description="Đóng gói từng season thành P<k>.tar và upload lên Drive")
    ap.add_argument("--download-dir", type=Path, required=True)
    ap.add_argument("--series", required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=12)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    dl_dir = args.download_dir
    if not dl_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn: {dl_dir}")

    seasons = sorted([p for p in dl_dir.iterdir() if p.is_dir()], key=lambda p: _num_key(p.name))
    tmp_dir = ROOT / "_tmp_tar"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for s_dir in seasons:
        idx, _ = _num_key(s_dir.name)
        if idx < args.start or idx > args.end:
            continue
        part = f"P{idx}"
        gd_tar = f"gdrive:MT-Video/Download/{args.series}/{part}.tar"
        if args.skip_existing and _drive_tar_exists(gd_tar):
            print(f"[SKIP-EXISTS] {gd_tar}", flush=True)
            continue

        eps = sorted(
            [f for f in s_dir.iterdir() if f.is_file() and f.suffix.lower() in (".mp4", ".mkv", ".mov", ".ts")],
            key=lambda p: _num_key(p.name),
        )
        if not eps:
            print(f"[WARN-EMPTY] {s_dir}", flush=True)
            continue

        tar_path = tmp_dir / f"{part}.tar"
        tar_tmp = tmp_dir / f"_{part}.tar.part"
        try:
            with tarfile.open(tar_tmp, mode="w") as tf:
                for ep_idx, ep_path in enumerate(eps, 1):
                    ext = ep_path.suffix.lower() or ".mp4"
                    tf.add(ep_path, arcname=f"ep_{ep_idx:04d}{ext}", recursive=False)
            tar_tmp.replace(tar_path)
            sz_mb = tar_path.stat().st_size / (1024.0 * 1024.0)
            print(f"[TAR-PACKED] {part} ({len(eps)} eps, {sz_mb:.1f} MB) -> uploading {gd_tar} ...", flush=True)
            subprocess.run(
                [
                    "rclone", "copyto", str(tar_path), gd_tar,
                    "--transfers", "4", "--drive-chunk-size", "64M", "--retries", "5",
                ],
                check=True,
                timeout=1800,
                creationflags=_NO_WIN,
            )
            print(f"[TAR-UPLOADED] {part} ({sz_mb:.1f} MB)", flush=True)
        finally:
            tar_tmp.unlink(missing_ok=True)
            tar_path.unlink(missing_ok=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
