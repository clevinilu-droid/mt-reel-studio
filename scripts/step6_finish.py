"""
Bước 6: Đồng bộ 1:1 toàn bộ dự án, branding, scripts và QUY_TRINH_CHUAN.md lên Google Drive:
  gdrive:MT-Video/
    ├── projects/<TenPhim>/<Phan>/{00..04}
    ├── branding/
    ├── scripts/
    └── QUY_TRINH_CHUAN.md

Mặc định kiểm tra đầy đủ thành phẩm của mỗi phần (`vi,en` audio + 4 `.srt` + `youtube_seo/`),
đồng bộ sạch 1:1 (loại trừ file tạm), tự hủy GPU Vast.ai nếu còn, và tùy chọn Windows Sleep.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

try:
    from vast_guard import destroy_instance, list_instances
except ImportError:
    from scripts.vast_guard import destroy_instance, list_instances

ROOT = Path(__file__).resolve().parent.parent


def verify_part_outputs(
    part_dir: Path,
    part_name: str,
    slug: str | None = None,
    audio_langs: tuple[str, ...] = ("vi", "en"),
) -> None:
    if slug:
        stem = f"{slug}_{part_name}"
    else:
        mp4s = sorted(part_dir.glob("*.mp4"))
        if not mp4s:
            raise FileNotFoundError(f"Khong tim thay file .mp4 trong {part_dir}")
        stem = mp4s[0].stem

    req = [part_dir / f"{stem}.mp4"]
    for lang in audio_langs:
        req.append(part_dir / f"{stem}.{lang}.m4a")
    for lang in ("vi", "en", "ja", "ko"):
        req.append(part_dir / "subtitles" / f"{stem}.{lang}.srt")
    es_sub = part_dir / "subtitles" / f"{stem}.es.srt"
    if (part_dir / "03_buoc4_ban_dich_da_ngon_ngu" / "es.srt").is_file():
        req.append(es_sub)
    req.extend([
        part_dir / "youtube_seo" / "thumb_1280x720.jpg",
        part_dir / "youtube_seo" / "metadata_4langs.json",
    ])
    missing = [str(p) for p in req if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise FileNotFoundError(f"Thieu file thanh pham {part_name}: {missing}")


def rclone_sync_dir(local_dir: Path, drive_dest: str, sync: bool = True, extra_excludes: list[str] | None = None) -> None:
    verb = "sync" if sync else "copy"
    print(f"[DRIVE] {verb.upper()} {local_dir} -> {drive_dest}", flush=True)
    cmd = [
        "rclone", verb, str(local_dir), drive_dest,
        "--transfers", "6",
        "--checkers", "6",
        "--retries", "5",
        "--low-level-retries", "10",
        "--drive-chunk-size", "128M",
        "--exclude", "*.tmp*",
        "--exclude", "_tmp_*",
        "--exclude", "*_parts/**",
        "--exclude", "_en_work/**",
        "--exclude", "*_preview*",
        "--exclude", "test_10m/**",
        "--exclude", "thumb_poster.jpg",
        "--exclude", "__pycache__/**",
        "--exclude", "*.pyc",
    ]
    for ex in (extra_excludes or []):
        cmd.extend(["--exclude", ex])
    cmd.append("-P")
    subprocess.run(cmd, check=True)


def sync_mirror_1to1(
    series_dir: Path,
    drive_root: str,
    sync: bool = True,
    include_voice_tests: bool = False,
) -> None:
    root_dest = drive_root.rstrip("/")
    series_dest = f"{root_dest}/projects/{series_dir.name}"
    rclone_sync_dir(series_dir, series_dest, sync=sync)

    branding_ex = [] if include_voice_tests else ["voice_test_*/**"]
    rclone_sync_dir(ROOT / "branding", f"{root_dest}/branding", sync=sync, extra_excludes=branding_ex)
    rclone_sync_dir(ROOT / "scripts", f"{root_dest}/scripts", sync=sync)

    quy_trinh = ROOT / "QUY_TRINH_CHUAN.md"
    if quy_trinh.is_file():
        subprocess.run(["rclone", "copyto", str(quy_trinh), f"{root_dest}/QUY_TRINH_CHUAN.md"], check=True)
    print(f"[DRIVE] Mirror 1:1 completed -> {root_dest}", flush=True)


def windows_sleep(delay_sec: int = 5) -> None:
    print(f"[SLEEP] Windows will enter Standby in {delay_sec}s...", flush=True)
    ps_cmd = (
        f"Start-Sleep -Seconds {delay_sec}; "
        "Add-Type -AssemblyName System.Windows.Forms; "
        "[System.Windows.Forms.Application]::SetSuspendState([System.Windows.Forms.PowerState]::Suspend, $false, $false)"
    )
    subprocess.Popen(
        ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_cmd],
        creationflags=getattr(subprocess, "DETACHED_PROCESS", 0),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Bước 6: Kiểm tra thành phẩm & đồng bộ 1:1 lên gdrive:MT-Video/")
    ap.add_argument("--series-dir", type=Path, required=True, help="projects/<TenPhim>")
    ap.add_argument("--parts", nargs="+", required=True, help="Ví dụ: P1 P2")
    ap.add_argument("--slug", default="", help="Tiền tố tên phim không dấu (tự dò theo .mp4 nếu bỏ trống)")
    ap.add_argument("--langs", default="vi,en", help="Các track audio bắt buộc kiểm tra (mặc định: vi,en)")
    ap.add_argument("--drive-root", default="gdrive:MT-Video", help="Gốc Google Drive (mặc định gdrive:MT-Video)")
    ap.add_argument("--no-sync", action="store_true", help="Dùng rclone copy thay vì rclone sync")
    ap.add_argument("--include-voice-tests", action="store_true", help="Gồm cả thư mục branding/voice_test_* khi sync")
    ap.add_argument("--skip-verify", action="store_true", help="Bỏ qua kiểm tra thiếu file trước khi đồng bộ")
    ap.add_argument("--instance", type=int, default=0, help="Vast.ai instance ID cần tự hủy")
    ap.add_argument("--sleep", action="store_true", help="Đưa Windows về chế độ Sleep sau khi xong")
    ap.add_argument("--sleep-delay", type=int, default=6)
    args = ap.parse_args()

    series_dir = args.series_dir if args.series_dir.is_absolute() else (ROOT / "projects" / args.series_dir)
    slug = args.slug.strip() or None
    audio_langs = tuple(x.strip() for x in args.langs.split(",") if x.strip())

    try:
        if not args.skip_verify:
            for p in args.parts:
                p_out = series_dir / p / "04_buoc5_thanh_pham_youtube"
                verify_part_outputs(p_out, p, slug=slug, audio_langs=audio_langs)

        sync_mirror_1to1(
            series_dir,
            args.drive_root,
            sync=not args.no_sync,
            include_voice_tests=args.include_voice_tests,
        )
    finally:
        if args.instance:
            alive = [x["id"] for x in list_instances() if int(x["id"]) == int(args.instance)]
            if alive:
                destroy_instance(args.instance)

    if args.sleep:
        windows_sleep(args.sleep_delay)
    print("[OK] Step 6 completed cleanly!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
