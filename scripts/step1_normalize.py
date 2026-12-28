"""
Bước 1.2: Chuẩn hóa video gốc (thường ghép từ hàng chục/trăm tập có thể lệch 1–4px và trôi FPS)
về 1 file master duy nhất khóa cứng:
  - Độ phân giải: 1080x1920 (SAR 1:1) — giữ nguyên phần 1080x1920, cắt gọn đều mép nếu lệch vài pixel
  - Tốc độ khung hình: 30 fps chuẩn (CFR) — chống trôi timeline trên phim dài 2–3 tiếng
  - Âm thanh: 48kHz Stereo AAC + aresample=async=1:first_pts=0 — chống lệch tiếng ở mối ghép tập

File gốc trong Download/ được giữ nguyên 100%, chỉ đọc; file chuẩn xuất vào:
  projects/<Series>/<Part>/00_buoc1_chuan_hoa/source_norm.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def probe_summary(video: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration,size,bit_rate:stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,sample_rate,channels",
        "-of", "json", str(video),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True, creationflags=_NO_WIN)
    return json.loads(res.stdout)


def detect_best_encoder(preferred: str = "auto") -> tuple[str, list[str]]:
    if preferred != "auto":
        return preferred, _encoder_flags(preferred)

    # 1. Check NVIDIA NVENC
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, timeout=4, creationflags=_NO_WIN)
        if r.returncode == 0 and _test_encoder("h264_nvenc", ["-cq", "23", "-preset", "p4"]):
            return "h264_nvenc", _encoder_flags("h264_nvenc")
    except Exception:
        pass

    # 2. Check Intel Quick Sync (QSV)
    if _test_encoder("h264_qsv", ["-global_quality", "26", "-preset", "faster"]):
        return "h264_qsv", _encoder_flags("h264_qsv")

    # 3. CPU fallback
    return "libx264", _encoder_flags("libx264")


def _encoder_flags(enc: str) -> list[str]:
    if enc == "h264_nvenc":
        return ["-c:v", "h264_nvenc", "-rc", "vbr", "-cq", "24", "-b:v", "2000k", "-maxrate", "3200k", "-bufsize", "6400k", "-preset", "p4", "-pix_fmt", "yuv420p"]
    if enc == "hevc_nvenc":
        return ["-c:v", "hevc_nvenc", "-rc", "vbr", "-cq", "25", "-b:v", "1800k", "-maxrate", "2800k", "-bufsize", "5600k", "-preset", "p4", "-pix_fmt", "yuv420p"]
    if enc == "h264_qsv":
        return ["-c:v", "h264_qsv", "-global_quality", "26", "-preset", "faster"]
    if enc == "hevc_qsv":
        return ["-c:v", "hevc_qsv", "-global_quality", "25", "-preset", "faster"]
    return ["-c:v", "libx264", "-crf", "21", "-preset", "veryfast", "-pix_fmt", "yuv420p"]


def _test_encoder(enc: str, extra: list[str]) -> bool:
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "color=c=black:s=640x640:d=0.2",
        "-vf", "format=nv12",
        "-c:v", enc, *extra, "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, timeout=10, creationflags=_NO_WIN)
    return res.returncode == 0


_DUAL_NVENC_TOKENS = (
    "4070 TI", "4070S TI", "4070TI", "4080", "4090",
    "4000 ADA", "4500 ADA", "5000 ADA", "6000 ADA", "PRO 4500", "PRO 5000", "PRO 6000", "L40",
)


def _is_dual_nvenc_gpu() -> bool:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True, timeout=4, stderr=subprocess.DEVNULL, creationflags=_NO_WIN,
        ).upper()
        if "LAPTOP" in out:
            return False
        return any(tok in out for tok in _DUAL_NVENC_TOKENS)
    except Exception:
        return False


def _has_scale_cuda() -> bool:
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-filters"],
            text=True, timeout=6, stderr=subprocess.DEVNULL, creationflags=_NO_WIN,
        )
        return " scale_cuda " in out
    except Exception:
        return False


def _normalize_single(
    src: Path,
    dst: Path,
    vf: str,
    enc_flags: list[str],
    fps_flag: str,
    lock_av_len: bool = False,
    use_cuda_decode: bool = False,
    zero_copy_vf: str = "",
    faststart: bool = False,
):
    """Chuẩn hóa 1 file video nội bộ; ưu tiên Zero-Copy scale_cuda, mặc định bỏ +faststart để giảm ghi SSD."""
    af = "aresample=async=1:first_pts=0,apad" if lock_av_len else "aresample=async=1:first_pts=0"

    def _build_cmd(use_zc: bool) -> list[str]:
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "warning", "-stats"]
        if use_cuda_decode:
            cmd.extend(["-hwaccel", "cuda"])
            if use_zc:
                cmd.extend(["-hwaccel_output_format", "cuda"])
        cmd.extend([
            "-i", str(src),
            "-vf", (zero_copy_vf if use_zc else vf),
            *enc_flags,
            fps_flag, "cfr",
            "-video_track_timescale", "30000",
            "-avoid_negative_ts", "make_zero",
            "-af", af,
            "-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2",
        ])
        if lock_av_len:
            cmd.append("-shortest")
        if faststart:
            cmd.extend(["-movflags", "+faststart"])
        cmd.append(str(dst))
        return cmd

    if use_cuda_decode and zero_copy_vf:
        res = subprocess.run(_build_cmd(True), creationflags=_NO_WIN)
        if res.returncode == 0:
            return
        print(f"[1.2-WARN] Zero-Copy fallback sang CPU filter cho {src.name}", flush=True)
    subprocess.run(_build_cmd(False), check=True, creationflags=_NO_WIN)


def _check_av_sync(probe: dict, max_diff_s: float = 0.20) -> tuple[float, float, float]:
    streams = probe.get("streams", [])
    v_dur = next((float(s.get("duration", 0.0)) for s in streams if s.get("codec_type") == "video"), 0.0)
    a_dur = next((float(s.get("duration", 0.0)) for s in streams if s.get("codec_type") == "audio"), 0.0)
    diff = abs(v_dur - a_dur)
    if v_dur > 0 and a_dur > 0 and diff > max_diff_s:
        raise RuntimeError(f"A/V duration mismatch in normalized output: video={v_dur:.3f}s, audio={a_dur:.3f}s (diff={diff:.3f}s)")
    return v_dur, a_dur, diff


def main():
    ap = argparse.ArgumentParser(description="Normalize single video or episode folder to rock-solid 1080x1920 30fps CFR + 48kHz audio.")
    ap.add_argument("input_video", type=Path, help="Original source .mp4 OR folder of episode .mp4 files in Download/")
    ap.add_argument("out_dir", type=Path, help="Target 00_buoc1_chuan_hoa directory")
    ap.add_argument("--width", type=int, default=0, help="0 = auto (1920 for landscape, 1080 for portrait)")
    ap.add_argument("--height", type=int, default=0, help="0 = auto (1080 for landscape, 1920 for portrait)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--encoder", default="auto", choices=["auto", "h264_nvenc", "hevc_nvenc", "h264_qsv", "hevc_qsv", "libx264"])
    ap.add_argument("--force", action="store_true", help="Re-encode even if source_norm.mp4 already exists")
    args = ap.parse_args()

    if not args.input_video.exists():
        raise FileNotFoundError(f"Missing input path: {args.input_video}")

    is_folder = args.input_video.is_dir()
    episode_files = sorted(args.input_video.glob("*.mp4")) if is_folder else []
    if is_folder and not episode_files:
        raise FileNotFoundError(f"No .mp4 files found in folder: {args.input_video}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = args.out_dir / "source_norm.mp4"
    tmp_mp4 = args.out_dir / "source_norm.tmp.mp4"
    report_json = args.out_dir / "norm_report.json"

    if out_mp4.exists() and not args.force:
        print(f"[SKIP] Already exists: {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB). Use --force to overwrite.")
        return

    probe_target = episode_files[0] if is_folder else args.input_video
    before_probe = probe_summary(probe_target)
    if args.width <= 0 or args.height <= 0:
        vstream = next((s for s in before_probe.get("streams", []) if s.get("codec_type") == "video"), {})
        in_w, in_h = int(vstream.get("width", 1080)), int(vstream.get("height", 1920))
        if in_w > in_h:
            args.width, args.height = 1920, 1080
        else:
            args.width, args.height = 1080, 1920
    enc_name, enc_flags = detect_best_encoder(args.encoder)
    if is_folder:
        print(f"[1.2] Input folder: {args.input_video.name} ({len(episode_files)} episodes)", flush=True)
    else:
        print(f"[1.2] Input: {args.input_video.name} ({args.input_video.stat().st_size / 1e6:.1f} MB)", flush=True)
    print(f"[1.2] Encoder: {enc_name} | Target: {args.width}x{args.height} @ {args.fps}fps CFR | Audio: 48kHz Stereo", flush=True)

    vf = (
        f"scale={args.width}:{args.height}:force_original_aspect_ratio=increase,"
        f"crop={args.width}:{args.height},setsar=1,fps={args.fps},format=nv12"
    )
    if enc_name in ("h264_nvenc", "hevc_nvenc", "libx264"):
        vf = (
            f"scale={args.width}:{args.height}:force_original_aspect_ratio=increase,"
            f"crop={args.width}:{args.height},setsar=1,fps={args.fps}"
        )

    fps_flag = "-fps_mode" if b"fps_mode" in subprocess.run(["ffmpeg", "-hide_banner", "-h", "full"], capture_output=True, creationflags=_NO_WIN).stdout else "-vsync"

    t0 = time.time()
    use_cuda_decode = enc_name in ("h264_nvenc", "hevc_nvenc")
    dual_nvenc = use_cuda_decode and _is_dual_nvenc_gpu()
    has_sc = use_cuda_decode and _has_scale_cuda()
    vstream0 = next((s for s in before_probe.get("streams", []) if s.get("codec_type") == "video"), {})
    in_w0, in_h0 = int(vstream0.get("width", 0)), int(vstream0.get("height", 0))
    same_aspect = (
        in_w0 > 0 and in_h0 > 0
        and abs((in_w0 / in_h0) - (args.width / args.height)) < 0.02
    )
    zero_copy_vf = (
        f"scale_cuda={args.width}:{args.height}:format=nv12"
        if (has_sc and same_aspect)
        else ""
    )
    if is_folder:
        import shutil
        ep_tmp_dir = args.out_dir / "_tmp_ep_norm"
        ep_tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            from concurrent.futures import ThreadPoolExecutor

            norm_eps: list[Path] = [ep_tmp_dir / f"ep_{idx:04d}.mp4" for idx in range(1, len(episode_files) + 1)]
            todo_eps = [
                (idx, ep, ep_out)
                for idx, (ep, ep_out) in enumerate(zip(episode_files, norm_eps), 1)
                if not (ep_out.exists() and ep_out.stat().st_size > 0)
            ]
            if todo_eps:
                workers = 6 if dual_nvenc else (3 if use_cuda_decode else 2)
                print(
                    f"[1.2] Normalizing {len(todo_eps)}/{len(episode_files)} episodes "
                    f"(workers={workers}, dual_nvenc={dual_nvenc}, zero_copy={bool(zero_copy_vf)})...",
                    flush=True,
                )

                def _run_ep(task: tuple[int, Path, Path]) -> None:
                    idx, ep, ep_out = task
                    print(f"[1.2] Normalizing episode {idx}/{len(episode_files)}: {ep.name}", flush=True)
                    _normalize_single(
                        ep, ep_out, vf, enc_flags, fps_flag,
                        lock_av_len=True, use_cuda_decode=use_cuda_decode, zero_copy_vf=zero_copy_vf,
                    )

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(_run_ep, todo_eps))

            concat_txt = ep_tmp_dir / "concat_list.txt"
            concat_txt.write_text(
                "\n".join(f"file '{p.resolve().as_posix()}'" for p in norm_eps),
                encoding="utf-8",
            )
            print(f"[1.2] Concatenating {len(norm_eps)} A/V-locked episodes -> {out_mp4.name}...", flush=True)
            subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
                "-f", "concat", "-safe", "0", "-i", str(concat_txt),
                "-c", "copy", str(tmp_mp4),
            ], check=True, creationflags=_NO_WIN)
        finally:
            shutil.rmtree(ep_tmp_dir, ignore_errors=True)
    else:
        _normalize_single(
            args.input_video, tmp_mp4, vf, enc_flags, fps_flag,
            lock_av_len=False, use_cuda_decode=use_cuda_decode, zero_copy_vf=zero_copy_vf,
        )

    if out_mp4.exists():
        out_mp4.unlink()
    tmp_mp4.rename(out_mp4)
    dt = time.time() - t0

    after_probe = probe_summary(out_mp4)
    v_dur, a_dur, av_diff = _check_av_sync(after_probe)
    report = {
        "source": str(args.input_video),
        "episodes": len(episode_files) if is_folder else 1,
        "normalized": str(out_mp4),
        "encoder": enc_name,
        "target": {"width": args.width, "height": args.height, "fps": args.fps},
        "elapsed_seconds": round(dt, 1),
        "size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
        "video_duration_s": round(v_dur, 3),
        "audio_duration_s": round(a_dur, 3),
        "av_diff_s": round(av_diff, 3),
        "before": before_probe,
        "after": after_probe,
    }
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Normalized in {dt/60:.1f}m -> {out_mp4} ({report['size_mb']} MB, A/V diff={av_diff:.3f}s)", flush=True)


if __name__ == "__main__":
    main()
