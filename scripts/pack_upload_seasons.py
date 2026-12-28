"""Đóng gói từng phần phim gốc thành .tar không nén (ASCII sạch) và đẩy gối đầu (Producer–Consumer) lên Google Drive."""
from __future__ import annotations

import argparse
import queue
import re
import subprocess
import tarfile
import threading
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


def _upload_tar(tar_path: Path, gd_tar: str) -> None:
    subprocess.run(
        [
            "rclone", "copyto", str(tar_path), gd_tar,
            "--drive-chunk-size", "128M", "--buffer-size", "64M", "--retries", "5",
        ],
        check=True,
        timeout=1800,
        creationflags=_NO_WIN,
    )


def pack_and_upload_seasons(
    dl_dir: Path,
    series: str,
    start: int = 1,
    end: int = 12,
    skip_existing: bool = False,
    upload_fn=_upload_tar,
    exists_fn=_drive_tar_exists,
    tmp_dir: Path | None = None,
) -> list[str]:
    """Đóng gói P_k.tar trên luồng đĩa song song với upload P_{k-1}.tar trên luồng mạng (tối đa 1 file đệm)."""
    if not dl_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn: {dl_dir}")

    seasons = sorted([p for p in dl_dir.iterdir() if p.is_dir()], key=lambda p: _num_key(p.name))
    eff_tmp = tmp_dir if tmp_dir is not None else (ROOT / "_tmp_tar")
    eff_tmp.mkdir(parents=True, exist_ok=True)

    q: queue.Queue[tuple[str, Path, str, float] | None] = queue.Queue(maxsize=1)
    upload_err: list[BaseException] = []
    uploaded_parts: list[str] = []

    def _consumer() -> None:
        while True:
            item = q.get()
            if item is None:
                q.task_done()
                return
            part, tar_path, gd_tar, sz_mb = item
            try:
                if upload_err:
                    continue
                print(f"[TAR-UPLOADING] {part} ({sz_mb:.1f} MB) -> {gd_tar} ...", flush=True)
                upload_fn(tar_path, gd_tar)
                uploaded_parts.append(part)
                print(f"[TAR-UPLOADED] {part} ({sz_mb:.1f} MB)", flush=True)
            except BaseException as exc:
                upload_err.append(exc)
            finally:
                tar_path.unlink(missing_ok=True)
                q.task_done()

    worker = threading.Thread(target=_consumer, daemon=True)
    worker.start()

    try:
        for s_dir in seasons:
            if upload_err:
                raise RuntimeError(f"Upload nền thất bại: {upload_err[0]}") from upload_err[0]
            idx, _ = _num_key(s_dir.name)
            if idx < start or idx > end:
                continue
            part = f"P{idx}"
            gd_tar = f"gdrive:MT-Video/Download/{series}/{part}.tar"
            if skip_existing and exists_fn(gd_tar):
                print(f"[SKIP-EXISTS] {gd_tar}", flush=True)
                continue

            eps = sorted(
                [f for f in s_dir.iterdir() if f.is_file() and f.suffix.lower() in (".mp4", ".mkv", ".mov", ".ts")],
                key=lambda p: _num_key(p.name),
            )
            if not eps:
                print(f"[WARN-EMPTY] {s_dir}", flush=True)
                continue

            tar_path = eff_tmp / f"{part}.tar"
            tar_tmp = eff_tmp / f"_{part}.tar.part"
            try:
                with tarfile.open(tar_tmp, mode="w") as tf:
                    for ep_idx, ep_path in enumerate(eps, 1):
                        ext = ep_path.suffix.lower() or ".mp4"
                        tf.add(ep_path, arcname=f"ep_{ep_idx:04d}{ext}", recursive=False)
                tar_tmp.replace(tar_path)
                sz_mb = tar_path.stat().st_size / (1024.0 * 1024.0)
                print(f"[TAR-PACKED] {part} ({len(eps)} eps, {sz_mb:.1f} MB) -> queued for upload", flush=True)
                q.put((part, tar_path, gd_tar, sz_mb))
            except BaseException:
                tar_tmp.unlink(missing_ok=True)
                tar_path.unlink(missing_ok=True)
                raise
    finally:
        q.put(None)
        worker.join()

    if upload_err:
        raise RuntimeError(f"Upload nền thất bại: {upload_err[0]}") from upload_err[0]
    return uploaded_parts


def main() -> int:
    ap = argparse.ArgumentParser(description="Đóng gói từng season thành P<k>.tar và upload gối đầu lên Drive")
    ap.add_argument("--download-dir", type=Path, required=True)
    ap.add_argument("--series", required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=12)
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    pack_and_upload_seasons(
        args.download_dir,
        args.series,
        start=args.start,
        end=args.end,
        skip_existing=args.skip_existing,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
