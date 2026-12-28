"""
run_indextts_5m_vast.py — Chuẩn 15/12/2026 cho Kênh Tiếng Anh (US/AU/Global):
Chạy trọn gói Lồng Tiếng Anh 3 tầng (IndexTTS-2 + Bandit v2 3-stem 192k -14 LUFS)
+ Zero-Copy GPU Render (CUDA 13.2 + PyNvVideoCodec 3.0.0 + Glyph-Mask Delogo + blur_box + Hardsub EN #FFEB50)
cho cả bản Test mẫu 3 phút (--max-sec 180) lẫn bản Full 60-95 phút (--max-sec 0) của bất kỳ dự án nào.

Cách dùng:
  1) Chạy mẫu 3 phút để duyệt giọng & khung blur_box + hardsub EN:
     .venv\\Scripts\\python.exe scripts\\run_indextts_5m_vast.py --part-dir "G:\\projects\\018_...\\P1" --name "MyDrama_P1_3m" --max-sec 180
  2) Chạy Full bộ phim (tự động đồng bộ Google Drive nếu truyền --drive-out):
     .venv\\Scripts\\python.exe scripts\\run_indextts_5m_vast.py --part-dir "G:\\projects\\018_...\\P1" --name "MyDrama_P1" --max-sec 0 --drive-out "gdrive:MT-Video/projects/018_.../P1/04_buoc5_thanh_pham_youtube_en"
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from run_p1_p2_gpu import launch_remote, pull_scp, push_scp, ssh_run, wait_remote
from vast_guard import destroy_instance, find_gpu_offers, get_vast_key

VAST_EXE = str(ROOT / ".venv" / "Scripts" / "vastai.exe")
BLACKLIST_HOST_IDS = {115630, 95374, 154485}
BLACKLIST_MACH_IDS = {156991, 16245, 154538}


def rent_safe_gpu(max_dph: float = 0.22, min_vram: int = 16, min_disk: int = 65) -> tuple[int, list[tuple[str, int]]]:
    """Thuê GPU Vast.ai chuẩn #8 & #10: chặn RTX 50xx Blackwell, lọc host lỗi NVENC/SSH, CUDA >= 13.2."""
    key = get_vast_key()
    offers = find_gpu_offers(
        max_dph=max_dph,
        min_disk=min_disk,
        min_vram=min_vram,
        min_cuda=13.2,
        limit=12,
    )
    clean_offers = [
        o for o in offers
        if int(o.get("host_id") or 0) not in BLACKLIST_HOST_IDS
        and int(o.get("machine_id") or 0) not in BLACKLIST_MACH_IDS
    ]
    if not clean_offers:
        raise RuntimeError("Không tìm thấy GPU Vast.ai (>=16GB VRAM, CUDA >=13.2, ngoài blacklist) trong ngưỡng giá.")

    # Ưu tiên host_id=20937 đã kiểm chứng ổn định nếu có, ngược lại lấy điểm P/P cao nhất
    pick = next((o for o in clean_offers if int(o.get("host_id") or 0) == 20937), clean_offers[0])
    offer_id = int(pick["id"])
    print(
        f"[RENT] Creating instance from offer #{offer_id}: {pick.get('gpu_name')} "
        f"(host={pick.get('host_id')}, ${float(pick.get('dph_total', 0)):.3f}/hr, {float(pick.get('inet_down', 0)):.0f}Mbps)",
        flush=True,
    )
    res = subprocess.check_output(
        [
            VAST_EXE, "--raw", "create", "instance", str(offer_id),
            "--image", "nvidia/cuda:13.2.1-cudnn-devel-ubuntu24.04",
            "--disk", str(min_disk), "--ssh", "--direct", "--api-key", key,
        ],
        text=True, timeout=60,
    )
    inst_id = int(json.loads(res)["new_contract"])
    print(f"[RENT] Created instance #{inst_id}, waiting for SSH...", flush=True)

    try:
        t0 = time.time()
        while time.time() - t0 < 240:
            info = json.loads(
                subprocess.check_output([VAST_EXE, "--raw", "show", "instance", str(inst_id), "--api-key", key], text=True, timeout=30)
            )
            if info.get("actual_status") == "running":
                eps: list[tuple[str, int]] = []
                ports = info.get("ports", {}).get("22/tcp") or []
                if info.get("public_ipaddr") and ports:
                    eps.append((info["public_ipaddr"], int(ports[0]["HostPort"])))
                if info.get("ssh_host") and info.get("ssh_port"):
                    eps.append((info["ssh_host"], int(info["ssh_port"])))
                if eps:
                    try:
                        out_s = ssh_run(eps, "echo READY", timeout=15, tries=2)
                        if "READY" in out_s:
                            print(f"[RENT] Instance #{inst_id} SSH ready: {eps}", flush=True)
                            return inst_id, eps
                    except Exception:
                        pass
            time.sleep(8)
        raise RuntimeError(f"Timeout waiting for SSH on instance #{inst_id}")
    except Exception:
        destroy_instance(inst_id)
        raise


def ensure_ref_wav_24k(src_audio: Path, dst_wav: Path) -> Path:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(src_audio), "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(dst_wav)],
        check=True,
    )
    return dst_wav


def probe_duration_sec(video_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=duration", "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        text=True,
    ).strip()
    return float(out)


def main() -> int:
    ap = argparse.ArgumentParser(description="Chạy Lồng Tiếng Anh IndexTTS-2 + Zero-Copy GPU Hardsub EN trên Vast.ai (Chuẩn 15/12/2026).")
    ap.add_argument("--part-dir", type=Path, required=True, help="Thư mục P1 của dự án (chứa 00_buoc1..03_buoc4)")
    ap.add_argument("--name", default="", help="Tên file thành phẩm (mặc định tự lấy theo thư mục dự án)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Thư mục lưu thành phẩm local (mặc định <part-dir>/04_buoc5_thanh_pham_youtube_en)")
    ap.add_argument("--drive-out", default="", help="Tùy chọn đường dẫn rclone gdrive:MT-Video/... để đồng bộ thành phẩm")
    ap.add_argument("--max-sec", type=float, default=180.0, help="Giới hạn giây (180 = test 3 phút chuẩn 4.3; <=0 = chạy Full phim)")
    ap.add_argument("--two-voices", action="store_true", help="Bật 2 giọng Nữ (af_heart) + Nam (am_echo); mặc định dùng 1 giọng Nữ af_heart chuẩn 4.3")
    ap.add_argument("--workers", type=int, default=2, help="Số worker IndexTTS song song trên GPU (mặc định: 2)")
    ap.add_argument("--bgm-duck", type=float, default=0.55, help="Tỷ lệ dìm nhạc nền khi có thoại (mặc định: 0.55)")
    ap.add_argument("--no-blur", action="store_true", help="Tắt làm mờ blur_box (mặc định BẬT blur_box + đốt Hardsub EN đè lên)")
    ap.add_argument("--max-dph", type=float, default=0.22, help="Giá thuê GPU tối đa $/giờ")
    ap.add_argument("--existing-instance", type=int, default=0, help="Tùy chọn dùng lại instance đang mở (không tự hủy nếu --keep-instance)")
    ap.add_argument("--keep-instance", action="store_true", help="Giữ lại instance sau khi chạy xong để chạy tiếp phần sau")
    args = ap.parse_args()

    part_dir = args.part_dir.resolve()
    stem = args.name.strip() or f"{part_dir.parent.name}_{part_dir.name}_EN"
    if args.max_sec > 0 and not stem.endswith(f"_{int(args.max_sec)}s"):
        stem = f"{stem}_{int(args.max_sec)}s"
    out_dir = (args.out_dir or (part_dir / "04_buoc5_thanh_pham_youtube_en")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "subtitles").mkdir(exist_ok=True)

    src_video = part_dir / "00_buoc1_chuan_hoa" / "source_norm.mp4"
    blur_cfg = part_dir / "01_buoc2_nhan_vat_va_khung_blur" / "blur_config.json"
    vocals_flac = part_dir / "02_buoc3_hardsub_va_am_thanh" / "vocals_48k_mono.flac"
    instr_flac = part_dir / "02_buoc3_hardsub_va_am_thanh" / "instrumental_48k.flac"
    effects_flac = part_dir / "02_buoc3_hardsub_va_am_thanh" / "effects_48k.flac"
    zh_srt = part_dir / "02_buoc3_hardsub_va_am_thanh" / "zh_hardsub_raw.srt"
    hb_events = part_dir / "02_buoc3_hardsub_va_am_thanh" / "hardsub_events.json"
    role_json = part_dir / "03_buoc4_ban_dich_da_ngon_ngu" / "role_lines.json"
    wm_png = ROOT / "branding" / "MT_Reel_Strip_Watermark.png"

    for req in (src_video, blur_cfg, vocals_flac, instr_flac, role_json, wm_png):
        if not req.is_file():
            raise FileNotFoundError(f"Thiếu file đầu vào bắt buộc: {req}")

    # Kiểm tra chất lượng dịch Tiếng Anh trước khi tốn tiền thuê GPU (chỉ audit phạm vi --max-sec nếu đang chạy test mẫu)
    audit_target = role_json
    tmp_audit_file: Path | None = None
    if args.max_sec > 0:
        all_lines = json.loads(role_json.read_text(encoding="utf-8"))
        def _ts_s(val) -> float:
            if isinstance(val, (int, float)):
                return float(val)
            s_raw = str(val).strip()
            if ":" not in s_raw:
                return float(s_raw)
            h, m, rest = s_raw.split(":")
            sec, ms = rest.split(",")
            return int(h) * 3600 + int(m) * 60 + int(sec) + int(ms) / 1000.0
        sub_lines = [x for x in all_lines if _ts_s(x["start"]) < args.max_sec]
        tmp_audit_file = out_dir / "_audit_slice_en.json"
        tmp_audit_file.write_text(json.dumps(sub_lines, ensure_ascii=False, indent=2), encoding="utf-8")
        audit_target = tmp_audit_file

    try:
        audit_s4 = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "audit_step4.py"), str(audit_target), "--langs", "en", "--strict"],
            check=False,
        )
        if audit_s4.returncode != 0:
            raise RuntimeError("audit_step4.py --langs en --strict báo lỗi! Hãy sửa role_lines.json trước khi thuê GPU.")
    finally:
        if tmp_audit_file is not None:
            tmp_audit_file.unlink(missing_ok=True)

    full_vid_dur = probe_duration_sec(src_video)
    target_dur = min(full_vid_dur, args.max_sec) if args.max_sec > 0 else full_vid_dur

    ref_f_src = ROOT / "branding" / "voice_test_3langs" / "EN_Kokoro_af_heart.m4a"
    ref_m_src = ROOT / "branding" / "voice_test_3langs" / "EN_Kokoro_am_echo.m4a"

    inst_id = args.existing_instance
    created_new = inst_id == 0
    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ref_heart = ensure_ref_wav_24k(ref_f_src, td_p / "ref_heart.wav")
            ref_echo = ensure_ref_wav_24k(ref_m_src, td_p / "ref_echo.wav")

            if created_new:
                inst_id, eps = rent_safe_gpu(max_dph=args.max_dph)
            else:
                key = get_vast_key()
                info = json.loads(subprocess.check_output([VAST_EXE, "--raw", "show", "instance", str(inst_id), "--api-key", key], text=True))
                eps = []
                ports = info.get("ports", {}).get("22/tcp") or []
                if info.get("public_ipaddr") and ports:
                    eps.append((info["public_ipaddr"], int(ports[0]["HostPort"])))
                if info.get("ssh_host") and info.get("ssh_port"):
                    eps.append((info["ssh_host"], int(info["ssh_port"])))

            print("[SETUP] Installing IndexTTS-2 + PyTorch CUDA + PyNvVideoCodec 3.0.0...", flush=True)
            setup_cmd = (
                "set -e && "
                "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
                "git git-lfs ffmpeg curl python3 python3-venv python3-pip fonts-liberation fonts-dejavu-core && "
                "curl -LsSf https://astral.sh/uv/install.sh | sh && "
                "export PATH=\"$HOME/.local/bin:$PATH\" && "
                "mkdir -p /workspace/en_in /workspace/en_out /workspace/scripts && "
                "if [ ! -d /opt/index-tts/checkpoints ]; then "
                "  rm -rf /opt/index-tts && git clone --depth 1 https://github.com/index-tts/index-tts.git /opt/index-tts && "
                "  cd /opt/index-tts && git lfs pull && uv sync && "
                "  uv pip install --python /opt/index-tts/.venv/bin/python -q librosa soundfile scipy pillow huggingface_hub PyNvVideoCodec==3.0.0 && "
                "  /opt/index-tts/.venv/bin/python -c 'from huggingface_hub import snapshot_download; "
                "snapshot_download(\"IndexTeam/IndexTTS-2\", local_dir=\"checkpoints\")'; "
                "fi"
            )
            launch_remote(eps, "en_setup", setup_cmd)
            wait_remote(eps, "en_setup", poll_sec=15)

            uploads = [
                (src_video, "/workspace/en_in/source_norm.mp4"),
                (blur_cfg, "/workspace/en_in/blur_config.json"),
                (vocals_flac, "/workspace/en_in/vocals_48k_mono.flac"),
                (instr_flac, "/workspace/en_in/instrumental_48k.flac"),
                (role_json, "/workspace/en_in/role_lines.json"),
                (wm_png, "/workspace/en_in/MT_Reel_Strip_Watermark.png"),
                (ref_heart, "/workspace/en_in/ref_heart.wav"),
                (ref_echo, "/workspace/en_in/ref_echo.wav"),
                (ROOT / "scripts" / "en_dub_3tier_indextts.py", "/workspace/scripts/en_dub_3tier_indextts.py"),
                (ROOT / "scripts" / "gpu_sharpen_blur_render.py", "/workspace/scripts/gpu_sharpen_blur_render.py"),
            ]
            # Đồng bộ kèm mask xóa logo góc / overlay cards trong thư mục bước 2 nếu có
            for extra_png in (blur_cfg.parent).glob("*.png"):
                uploads.append((extra_png, f"/workspace/en_in/{extra_png.name}"))
            if effects_flac.is_file():
                uploads.append((effects_flac, "/workspace/en_in/effects_48k.flac"))
            if zh_srt.is_file():
                uploads.append((zh_srt, "/workspace/en_in/zh_hardsub_raw.srt"))
            if hb_events.is_file():
                uploads.append((hb_events, "/workspace/en_in/hardsub_events.json"))

            for lp, rp in uploads:
                push_scp(eps, lp, rp)

            dub_flags = [
                f"--stem '{stem}'",
                f"--max-sec {args.max_sec}",
                f"--workers {args.workers}",
                f"--bgm-duck {args.bgm_duck}",
                f"--video-dur {target_dur:.3f}",
            ]
            if not args.two_voices:
                dub_flags.append("--female-only")
            if effects_flac.is_file():
                dub_flags.append("--effects /workspace/en_in/effects_48k.flac")

            render_flags = [
                "--watermark /workspace/en_in/MT_Reel_Strip_Watermark.png",
                "--blur-config /workspace/en_in/blur_config.json",
                f"--hardsub-srt '/workspace/en_out/{stem}.en.srt'",
                f"--audio-file '/workspace/en_out/{stem}.en.m4a'",
                "--codec hevc_nvenc --cq 19 --bv 4500k --maxrate 7000k",
                "--cas-strength 0.45 --color-grade --wm-y-offset -160",
            ]
            if zh_srt.is_file():
                render_flags.append("--sub-srt /workspace/en_in/zh_hardsub_raw.srt")
            use_pill_feather = False
            try:
                use_pill_feather = bool(json.loads(blur_cfg.read_text(encoding="utf-8")).get("pill_feather", False))
            except Exception:
                pass
            if hb_events.is_file() and not use_pill_feather:
                render_flags.append("--hardsub-events /workspace/en_in/hardsub_events.json")
            if args.no_blur:
                render_flags.append("--no-blur")
            if args.max_sec > 0:
                render_flags.append(f"--seconds {args.max_sec}")

            run_cmd = (
                "set -e && cd /opt/index-tts && "
                "/opt/index-tts/.venv/bin/python -u /workspace/scripts/en_dub_3tier_indextts.py "
                "/workspace/en_in/role_lines.json "
                "/workspace/en_in/vocals_48k_mono.flac "
                "/workspace/en_in/instrumental_48k.flac "
                "/workspace/en_in/ref_heart.wav "
                "/workspace/en_in/ref_echo.wav "
                "/opt/index-tts/checkpoints "
                "/workspace/en_out "
                + " ".join(dub_flags)
                + " && "
                "/opt/index-tts/.venv/bin/python -u /workspace/scripts/gpu_sharpen_blur_render.py "
                "/workspace/en_in/source_norm.mp4 "
                f"'/workspace/en_out/{stem}.mp4' "
                + " ".join(render_flags)
            )
            launch_remote(eps, "en_dub_render", run_cmd)
            wait_remote(eps, "en_dub_render", poll_sec=15)

            pull_scp(eps, f"/workspace/en_out/{stem}.mp4", out_dir / f"{stem}.mp4")
            pull_scp(eps, f"/workspace/en_out/{stem}.en.m4a", out_dir / f"{stem}.en.m4a")
            pull_scp(eps, f"/workspace/en_out/{stem}.en.srt", out_dir / "subtitles" / f"{stem}.en.srt")
            pull_scp(eps, f"/workspace/en_out/{stem}_report.json", out_dir / f"{stem}_report.json")

        if args.drive_out.strip():
            print(f"[DRIVE] Syncing {out_dir} -> {args.drive_out.strip()} ...", flush=True)
            subprocess.run(
                ["rclone", "copy", str(out_dir), args.drive_out.strip(), "--transfers", "4", "--checkers", "8"],
                check=True,
            )
        print(f"[DONE] English Dub + Hardsub EN finished -> {out_dir / (stem + '.mp4')}", flush=True)
        return 0
    finally:
        if inst_id and not args.keep_instance:
            destroy_instance(inst_id)


if __name__ == "__main__":
    raise SystemExit(main())
