"""Điều phối thuê GPU Vast.ai chạy `render_review_video.py` trọn gói & tự hủy an toàn.

Quy trình:
1. Tìm GPU `>= 2x NVENC` tốt nhất trong trần `$0.20/h` (CUDA >= 13.2, lọc Blacklist).
2. Thuê máy image `nvidia/cuda:13.2.1-cudnn-runtime-ubuntu24.04` kèm `NVIDIA_DRIVER_CAPABILITIES=all`.
3. Cấu hình rclone tạm qua stdin (`chmod 600`), kéo model cache `VieNeu-TTS` + `source_norm.mp4` trực tiếp từ Google Drive.
4. Đẩy `render_review_video.py`, `review_script.json`, `arialbd.ttf`, BGM, Watermark -> chạy render trên GPU.
5. Đẩy toàn bộ thành phẩm lên Google Drive + kéo `.mp4`, `.vi.srt`, `review_report.json` về local.
6. Bọc toàn bộ trong `try ... finally` xóa sạch bí mật & hủy instance Vast.ai ngay khi xong hoặc khi lỗi.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from vast_guard import VAST_EXE, _is_dual_nvenc, _load_gpu_notes, blacklist_offer, destroy_instance, find_gpu_offers, get_vast_key, list_instances
from vast_ssh import (
    NO_WIN as _NO_WIN,
    VIENEU_FAST_SYNC_SH,
    cache_key_from_drive_path,
    find_rclone_conf,
    is_bad_nvenc_error,
    is_ssh_boot_error,
    mk_scp as _mk_scp,
    mk_ssh as _mk_ssh,
    push_bundle_if_changed,
    push_file_if_changed as _push_file_if_changed,
    push_file_stream as _push_file,
    remote_file_sizes as _remote_file_sizes,
    resolve_vast_docker_image,
    run_detached_with_live_log as _run_detached_with_live_log,
    ssh_pipe_secret as _ssh_pipe_secret,
    ssh_run as _ssh_run,
    wait_ssh_ready as _vast_wait_ssh_ready,
)

ROOT = Path(__file__).resolve().parent.parent


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x1000, False, int(pid))
            if not h:
                return False
            try:
                code = ctypes.c_ulong(0)
                if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return False
                return int(code.value) == 259
            finally:
                k32.CloseHandle(h)
        except Exception:
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _find_rclone_conf() -> Path:
    p = find_rclone_conf(required=True)
    assert p is not None
    return p


def _wait_ssh_ready(inst_id: int, max_wait_s: int = 260) -> list[tuple[str, int]]:
    return _vast_wait_ssh_ready(inst_id, list_instances, max_wait_s=max_wait_s)


def _finalize_local_sync(args: argparse.Namespace) -> None:
    """Đồng bộ thành phẩm về local (hoặc hoãn tải MP4 khi --keep-gpu --defer-pull)."""
    if args.keep_gpu and args.defer_pull:
        subprocess.run(
            ["rclone", "copy", str(args.local_out), args.drive_out, "--include", "*.txt", "--include", "*.json"],
            check=False,
            creationflags=_NO_WIN,
        )
        print(f"[DEFER-PULL] drive_out={args.drive_out} local_out={args.local_out} name={args.name}", flush=True)
        return
    _pull_from_drive(args.drive_out, args.local_out, args.name)
    subprocess.run(
        ["rclone", "copy", str(args.local_out), args.drive_out, "--include", "*.txt", "--include", "*.json"],
        check=False,
        creationflags=_NO_WIN,
    )


def _pull_from_drive(drive_out: str, local_out: Path, name: str) -> None:
    """Tải sản phẩm review (.mp4, .vi.srt, review_report.json) từ Google Drive về máy bằng rclone."""
    local_out.mkdir(parents=True, exist_ok=True)
    stem = Path(name).stem
    cmd = [
        "rclone", "copy", drive_out, str(local_out),
        "--include", name,
        "--include", f"{stem}.vi.srt",
        "--include", "review_report.json",
        "--multi-thread-streams=8",
        "--multi-thread-cutoff=64M",
        "--multi-thread-chunk-size=64M",
        "--buffer-size=64M",
        "--transfers", "4",
        "--drive-chunk-size", "64M",
        "--retries", "5",
    ]
    print(f"[DRIVE->LOCAL] Pulling {name}, {stem}.vi.srt, review_report.json ...", flush=True)
    subprocess.run(cmd, check=True, timeout=1800, creationflags=_NO_WIN)
    out_mp4 = local_out / name
    if not out_mp4.is_file() or out_mp4.stat().st_size == 0:
        raise RuntimeError(f"Drive pull failed: thiếu hoặc rỗng {out_mp4}")
    print(f"[PULL-OK] {out_mp4.name} ({out_mp4.stat().st_size / 1e6:.1f} MB)", flush=True)


def _find_offers_3tier(max_dph: float) -> list[dict]:
    """Tìm GPU Vast.ai <= max_dph ưu tiên tuyệt đối card 2x NVENC (>=12GB VRAM, mạng rẻ, rel>=0.98) rồi fallback 3 bậc."""
    offs_16 = find_gpu_offers(
        max_dph=max_dph, min_disk=60, min_vram=16, min_dlperf=25.0, min_cuda=13.2,
        max_net_cost=0.004, min_reliability=0.98, min_inet_down=300, min_inet_up=200, min_cpu_cores=6,
        limit=6, prefer_dual_nvenc=True,
    )
    offs_12 = find_gpu_offers(
        max_dph=max_dph, min_disk=60, min_vram=12, min_dlperf=20.0, min_cuda=13.2,
        max_net_cost=0.004, min_reliability=0.98, min_inet_down=300, min_inet_up=200, min_cpu_cores=6,
        limit=10, prefer_dual_nvenc=True,
    )
    by_id: dict[int, dict] = {}
    for o in offs_16 + offs_12:
        oid = int(o.get("id", 0))
        if oid and oid not in by_id:
            by_id[oid] = o
    merged = sorted(
        by_id.values(),
        key=lambda o: (1 if _is_dual_nvenc(str(o.get("gpu_name") or "")) else 0, float(o.get("_score") or 0)),
        reverse=True,
    )
    if merged:
        return merged[:5]

    offs_t2 = find_gpu_offers(
        max_dph=max_dph, min_disk=60, min_vram=12, min_dlperf=20.0, min_cuda=13.2,
        max_net_cost=0.005, min_reliability=0.96, min_inet_down=200, min_inet_up=100, min_cpu_cores=4,
        limit=10, prefer_dual_nvenc=True,
    )
    if offs_t2:
        offs_t2.sort(
            key=lambda o: (1 if _is_dual_nvenc(str(o.get("gpu_name") or "")) else 0, float(o.get("_score") or 0)),
            reverse=True,
        )
        return offs_t2[:5]

    exe = str(VAST_EXE) if VAST_EXE.exists() else "vastai"
    key = get_vast_key()
    whitelist, blacklist = _load_gpu_notes()
    query = (
        f"gpu_ram>=12 num_gpus=1 gpu_frac=1 compute_cap>=860 compute_cap<=900 "
        f"gpu_name notin [RTX_5070,RTX_5070_Ti,RTX_5080,RTX_5090] "
        f"dlperf>=18 dph<={max_dph} reliability>0.95 cuda_max_good>=12.4 "
        f"cpu_cores_effective>=4 cpu_ram>=16 "
        f"inet_down>=150 inet_up>=80 inet_down_cost<=0.006 inet_up_cost<=0.006 "
        f"disk_space>=60 direct_port_count>=1 geolocation notin [CN] rented=False"
    )
    out = subprocess.check_output([exe, "--raw", "search", "offers", query, "-o", "dlperf_per_dphtotal-", "--api-key", key], text=True, timeout=30, creationflags=_NO_WIN)
    raw = json.loads(out) if out.strip() else []
    res: list[dict] = []
    for o in raw:
        oid = int(o.get("id", 0))
        if oid in blacklist or o.get("verification") != "verified":
            continue
        dph = float(o.get("dph_total") or o.get("dph_base") or 999)
        if dph > max_dph or float(o.get("cuda_max_good") or 0) < 12.4:
            continue
        dl_cost = float(o.get("inet_down_cost") or 0)
        ul_cost = float(o.get("inet_up_cost") or 0)
        if dl_cost > 0.006 or ul_cost > 0.006:
            continue
        eff_dph = dph + (dl_cost * 14.0 + ul_cost * 6.0)
        is_dual = _is_dual_nvenc(str(o.get("gpu_name") or ""))
        cpu_bonus = 1.08 if int(o.get("cpu_cores_effective") or 0) >= 8 else 1.0
        score = (float(o.get("dlperf") or 0) / max(eff_dph, 0.01)) * (1.15 if oid in whitelist else 1.0) * (2.0 if is_dual else 1.0) * cpu_bonus
        o["_score"] = round(score, 2)
        o["_eff_dph"] = round(eff_dph, 4)
        o["_dual_nvenc"] = is_dual
        res.append(o)
    res.sort(key=lambda x: (1 if _is_dual_nvenc(str(x.get("gpu_name") or "")) else 0, float(x.get("_score") or 0)), reverse=True)
    return res[:5]


def _create_instance(offer_id: int, cuda_max_good: float = 13.2, disk_gb: int = 60, docker_image: str = "") -> int:
    exe = str(VAST_EXE) if VAST_EXE.exists() else "vastai"
    key = get_vast_key()
    image = resolve_vast_docker_image(docker_image, cuda_max_good=cuda_max_good)
    out = subprocess.check_output(
        [
            exe, "--raw", "create", "instance", str(offer_id),
            "--image", image,
            "--disk", str(disk_gb),
            "--ssh", "--direct",
            "--env", "-e NVIDIA_DRIVER_CAPABILITIES=all",
            "--api-key", key,
        ],
        text=True,
        timeout=45,
        creationflags=_NO_WIN,
    )
    res = json.loads(out)
    inst_id = int(res.get("new_contract") or res.get("id") or 0)
    if not inst_id:
        raise RuntimeError(f"Create instance failed: {out}")
    print(f"[GPU-CREATED] Offer #{offer_id} (image={image}) -> Instance #{inst_id}", flush=True)
    return inst_id


def _setup_sys_and_py(endpoints: list[tuple[str, int]], reuse_audio_mode: bool) -> None:
    sys_cmd = (
        "rm -rf /workspace/run/out && mkdir -p /workspace/scripts /workspace/branding/bgm /workspace/run/out && "
        "if ! command -v ffmpeg >/dev/null || ! command -v rclone >/dev/null || ! command -v espeak-ng >/dev/null || ! command -v pip3 >/dev/null; then "
        "  apt-get -o DPkg::Lock::Timeout=120 update -qq && DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 install -y -qq python3-pip python3-dev ffmpeg rclone espeak-ng libgl1 libglib2.0-0 curl; "
        "fi && "
        "if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh && ln -sf /root/.local/bin/uv /usr/local/bin/uv 2>/dev/null || pip3 install -q uv; fi && "
        "ffmpeg -y -v error -f lavfi -i color=c=black:s=640x360:d=0.2 -c:v h264_nvenc -f null -"
    )
    print("[SETUP-SYS] Checking ffmpeg + h264_nvenc + rclone ...", flush=True)
    _ssh_run(endpoints, sys_cmd, timeout=420, tries=3)

    if reuse_audio_mode:
        py_cmd = (
            "if python3 -c 'import torch, PIL, PyNvVideoCodec; "
            "v_nvc = tuple(int(x) for x in getattr(PyNvVideoCodec, \"__version__\", \"0.0\").split(\".\")[:2]); "
            "assert torch.cuda.is_available() and v_nvc >= (3, 0)' 2>/dev/null; then "
            "  echo PY_PKGS_OK_REUSE; "
            "else "
            "  PY_TAG=$(python3 -c 'import sys; print(f\"cp{sys.version_info.major}{sys.version_info.minor}\")') && "
            "  mkdir -p /tmp/wheels_cu124 && "
            "  (rclone copy gdrive:MT-Video/_models/wheels_cu124 /tmp/wheels_cu124 --include \"*${PY_TAG}*\" --include '*none-any*' --include '*abi3*' --include 'nvidia_*' --transfers 8 2>/dev/null || true) && "
            "  rm -f /tmp/wheels_cu124/pynvvideocodec-2.*.whl && "
            "  uv pip install --system --break-system-packages -q --find-links /tmp/wheels_cu124 'torch>=2.10.0' torchvision torchaudio && "
            "  (uv pip install --system --break-system-packages -q --no-index --find-links /tmp/wheels_cu124 'PyNvVideoCodec>=3.0.0' 2>/dev/null || true) && "
            "  uv pip install --system --break-system-packages -q --find-links /tmp/wheels_cu124 pillow 'PyNvVideoCodec>=3.0.0' && "
            "  rm -rf /tmp/wheels_cu124 && "
            "  python3 -c 'import torch, PIL, PyNvVideoCodec; assert torch.cuda.is_available(), \"CUDA_FALSE\"; print(\"PY_PKGS_VERIFIED_REUSE TORCH=\" + torch.__version__ + \" PyNvVideoCodec=\" + getattr(PyNvVideoCodec, \"__version__\", \"?\"))'; "
            "fi"
        )
    else:
        py_cmd = (
            "if python3 -c 'import torch, vieneu, librosa, soundfile, PIL, PyNvVideoCodec; "
            "v_nvc = tuple(int(x) for x in getattr(PyNvVideoCodec, \"__version__\", \"0.0\").split(\".\")[:2]); "
            "assert torch.cuda.is_available() and v_nvc >= (3, 0)' 2>/dev/null; then "
            "  echo PY_PKGS_OK; "
            "else "
            "  PY_TAG=$(python3 -c 'import sys; print(f\"cp{sys.version_info.major}{sys.version_info.minor}\")') && "
            "  mkdir -p /tmp/wheels_cu124 && "
            "  (rclone copy gdrive:MT-Video/_models/wheels_cu124 /tmp/wheels_cu124 --include \"*${PY_TAG}*\" --include '*none-any*' --include '*abi3*' --include 'nvidia_*' --transfers 8 2>/dev/null || true) && "
            "  rm -f /tmp/wheels_cu124/pynvvideocodec-2.*.whl && "
            "  uv pip install --system --break-system-packages -q --find-links /tmp/wheels_cu124 'torch>=2.10.0' torchvision torchaudio && "
            "  (uv pip install --system --break-system-packages -q --no-index --find-links /tmp/wheels_cu124 'PyNvVideoCodec>=3.0.0' 2>/dev/null || true) && "
            "  uv pip install --system --break-system-packages -q --find-links /tmp/wheels_cu124 vieneu librosa soundfile pillow transformers huggingface_hub 'PyNvVideoCodec>=3.0.0' && "
            "  rm -rf /tmp/wheels_cu124 && "
            "  python3 -c 'import torch, vieneu, librosa, PIL, PyNvVideoCodec; assert torch.cuda.is_available(), \"CUDA_FALSE\"; print(\"PY_PKGS_VERIFIED TORCH=\" + torch.__version__ + \" PyNvVideoCodec=\" + getattr(PyNvVideoCodec, \"__version__\", \"?\"))'; "
            "fi && " + VIENEU_FAST_SYNC_SH
        )
    print("[SETUP-PY]", _ssh_run(endpoints, py_cmd, timeout=480, tries=3).strip(), flush=True)


def _prewarm_vast_gpu(
    args: argparse.Namespace,
    expect_reuse_audio: bool,
    cancel_evt: threading.Event,
) -> tuple[int, list[tuple[str, int]], int, str]:
    """Thuê trước GPU Vast.ai + cài gói + tải sẵn source_norm.mp4 song song lúc local chạy Gemini TTS."""
    offers = _find_offers_3tier(args.max_dph)
    if not offers:
        return 0, [], 0, ""
    rc_conf = _find_rclone_conf()
    ckey = cache_key_from_drive_path(args.drive_source)
    cache_mp4 = f"/workspace/cache_norm/{ckey}/source_norm.mp4"

    for idx, off in enumerate(offers, 1):
        if cancel_evt.is_set():
            return 0, [], 0, ""
        oid = int(off["id"])
        gname = str(off.get("gpu_name") or "Unknown GPU")
        cmax = float(off.get("cuda_max_good") or 13.2)
        print(f"[PREWARM-GPU {idx}/{len(offers)}] #{oid} {gname} (CUDA {cmax}, ${float(off.get('dph_total') or off.get('dph_base') or 0):.3f}/h)", flush=True)
        inst_id = 0
        endpoints: list[tuple[str, int]] = []
        ok = False
        try:
            chosen_img = resolve_vast_docker_image(args.docker_image, cuda_max_good=cmax)
            boot_wait_s = 260 if chosen_img.startswith("nvidia/cuda:") else 480
            inst_id = _create_instance(oid, cuda_max_good=cmax, disk_gb=60, docker_image=args.docker_image)
            if cancel_evt.is_set():
                return 0, [], 0, ""
            endpoints = _wait_ssh_ready(inst_id, max_wait_s=boot_wait_s)
            if cancel_evt.is_set():
                return 0, [], 0, ""
            _ssh_pipe_secret(endpoints, rc_conf.read_text(encoding="utf-8"), "/root/.config/rclone/rclone.conf")
            _setup_sys_and_py(endpoints, reuse_audio_mode=expect_reuse_audio)
            if cancel_evt.is_set():
                return 0, [], 0, ""
            pre_dl_cmd = (
                f"mkdir -p /workspace/run '{Path(cache_mp4).parent.as_posix()}' && "
                f"rclone copyto '{args.drive_source}' /workspace/run/source_norm.mp4.part "
                f"--transfers 8 --drive-chunk-size 128M --buffer-size 64M --retries 5 && "
                f"test $(stat -c%s /workspace/run/source_norm.mp4.part) -gt 52428800 && "
                f"mv -f /workspace/run/source_norm.mp4.part /workspace/run/source_norm.mp4 && "
                f"printf '%s\\n' '{args.drive_source}' > /workspace/run/source_norm.src && "
                f"(ln -f /workspace/run/source_norm.mp4 '{cache_mp4}' 2>/dev/null || true) && "
                f"echo PREWARM_READY:$(stat -c%s /workspace/run/source_norm.mp4)"
            )
            print("[PREWARM-DL] Staging source_norm.mp4 on GPU NVMe while Gemini TTS runs locally...", flush=True)
            out_dl = _ssh_run(endpoints, pre_dl_cmd, timeout=600, tries=2).strip()
            print(f"[PREWARM-OK] GPU #{inst_id} ({gname}) ready! {out_dl.splitlines()[-1] if out_dl else ''}", flush=True)
            ok = True
            return inst_id, endpoints, oid, gname
        except Exception as exc:
            print(f"[PREWARM-WARN #{oid}] {exc}", flush=True)
            err_txt = str(exc)
            if is_bad_nvenc_error(err_txt):
                blacklist_offer(oid, gname, f"Fail NVENC (prewarm `{inst_id}`): {err_txt[:180]}")
            elif not endpoints and is_ssh_boot_error(exc):
                blacklist_offer(oid, gname, f"SSH boot timeout/error (prewarm `{inst_id}`): {err_txt[:180]}")
        finally:
            if not ok and inst_id:
                if endpoints:
                    try:
                        _ssh_run(endpoints, "rm -f /root/.config/rclone/rclone.conf", timeout=15, tries=1)
                    except Exception:
                        pass
                destroy_instance(inst_id)
    return 0, [], 0, ""


def _run_on_instance(
    endpoints: list[tuple[str, int]],
    args: argparse.Namespace,
    keep_gpu: bool = False,
) -> None:
    rc_conf = _find_rclone_conf()
    if not keep_gpu:
        _ssh_pipe_secret(endpoints, rc_conf.read_text(encoding="utf-8"), "/root/.config/rclone/rclone.conf")
    else:
        chk_rc = _ssh_run(endpoints, "test -s /root/.config/rclone/rclone.conf && echo OK || echo MISS", timeout=15, tries=2)
        if "OK" not in chk_rc:
            _ssh_pipe_secret(endpoints, rc_conf.read_text(encoding="utf-8"), "/root/.config/rclone/rclone.conf")

    _setup_sys_and_py(endpoints, reuse_audio_mode=bool(args.reuse_drive_audio))

    # Kiểm tra NVMe cache trên GPU; nếu chưa có thì để render_review_video.py tải nền song song lúc chạy VieNeu-TTS
    ckey = cache_key_from_drive_path(args.drive_source)
    cache_mp4 = f"/workspace/cache_norm/{ckey}/source_norm.mp4"
    cache_chk_sh = (
        f"PREV=$(cat /workspace/run/source_norm.src 2>/dev/null || true); "
        f"SZ=$(stat -c%s /workspace/run/source_norm.mp4 2>/dev/null || echo 0); "
        f"CSZ=$(stat -c%s '{cache_mp4}' 2>/dev/null || echo 0); "
        f"if [ \"$PREV\" = '{args.drive_source}' ] && [ \"$SZ\" -gt 52428800 ]; then "
        f"  echo HIT_RUN:$SZ; "
        f"elif [ \"$CSZ\" -gt 52428800 ]; then "
        f"  ln -f '{cache_mp4}' /workspace/run/source_norm.mp4 && printf '%s\\n' '{args.drive_source}' > /workspace/run/source_norm.src && echo HIT_NVME:$CSZ; "
        f"else "
        f"  rm -f /workspace/run/source_norm.mp4 /workspace/run/source_norm.src && echo MISS; "
        f"fi"
    )
    cache_status = _ssh_run(endpoints, cache_chk_sh, timeout=20, tries=2).strip().splitlines()[-1]
    parallel_dl_flags = ""
    if cache_status.startswith("HIT_RUN:"):
        sz_b = int(cache_status.split(":", 1)[1] or 0)
        print(f"[CACHE-HIT] Reusing existing /workspace/run/source_norm.mp4 ({sz_b / 1e9:.2f} GB)", flush=True)
    elif cache_status.startswith("HIT_NVME:"):
        sz_b = int(cache_status.split(":", 1)[1] or 0)
        print(f"[NVME-CACHE-HIT] Reusing {cache_mp4} ({sz_b / 1e9:.2f} GB, 0.0s download!)", flush=True)
    else:
        print(f"[PARALLEL-DL] Will download {args.drive_source} in background during VieNeu-TTS", flush=True)
        parallel_dl_flags = f" --drive-source '{args.drive_source}' --nvme-cache-path '{cache_mp4}'"

    # Gom toàn bộ scripts + assets tĩnh/riêng vào 1 luồng tar.gz qua 1 lệnh SSH duy nhất
    bgm_mp3s = [] if args.reuse_drive_audio else (sorted(args.bgm_dir.glob("*.mp3")) if (args.bgm_dir is not None and args.bgm_dir.is_dir()) else [])
    bundle_items: list[tuple[Path, str]] = [
        (ROOT / "scripts" / "render_review_video.py", "/workspace/scripts/render_review_video.py"),
        (args.script_json, "/workspace/run/review_script.json"),
        (args.bgm, "/workspace/branding/bgm.mp3"),
        *((mp3_p, f"/workspace/branding/bgm/{mp3_p.name}") for mp3_p in bgm_mp3s),
        (args.watermark, "/workspace/branding/watermark.png"),
        (args.font, "/workspace/branding/arialbd.ttf"),
    ]
    clone_flag = ""
    if args.clone_ref_wav is not None and args.clone_ref_wav.is_file():
        bundle_items.append((args.clone_ref_wav, "/workspace/run/clone_ref.wav"))
        clone_flag = " --clone-ref-wav /workspace/run/clone_ref.wav"

    bgm_plan_flag = ""
    if args.bgm_plan_json is not None and args.bgm_plan_json.is_file():
        bundle_items.append((args.bgm_plan_json, "/workspace/run/bgm_plan.json"))
        bgm_plan_flag = " --bgm-plan-json /workspace/run/bgm_plan.json"
    else:
        _ssh_run(endpoints, "rm -f /workspace/run/bgm_plan.json", timeout=15, tries=2)

    push_bundle_if_changed(endpoints, bundle_items)

    reuse_audio_flags = ""
    if args.reuse_drive_audio:
        stem = Path(args.name).stem
        ra_dir = "/workspace/run/reuse_audio"
        print(f"[REUSE-DRIVE-AUDIO] Pulling {stem}.vi.m4a / .vi.srt / .voice.m4a from {args.drive_out} ...", flush=True)
        ra_cmd = (
            f"rm -rf '{ra_dir}' && mkdir -p '{ra_dir}' && "
            f"rclone copy '{args.drive_out}' '{ra_dir}' "
            f"--include '{stem}.vi.m4a' --include '{stem}.vi.srt' --include '{stem}.voice.m4a' "
            f"--transfers 4 --drive-chunk-size 64M --retries 5 && "
            f"test -s '{ra_dir}/{stem}.vi.m4a' && test -s '{ra_dir}/{stem}.vi.srt' && echo REUSE_AUDIO_OK"
        )
        _ssh_run(endpoints, ra_cmd, timeout=300, tries=3)
        reuse_audio_flags = (
            f" --reuse-audio-m4a '{ra_dir}/{stem}.vi.m4a'"
            f" --reuse-srt '{ra_dir}/{stem}.vi.srt'"
            f" --reuse-voice-m4a '{ra_dir}/{stem}.voice.m4a'"
        )

    anti_cid_flags = f" --max-cut-s {float(args.max_cut_s):.2f}"
    if args.allow_legacy_shots:
        anti_cid_flags += " --allow-legacy-shots"
    if args.no_anti_cid:
        anti_cid_flags += " --no-anti-cid"
    run_cmd = (
        f"python3 -u /workspace/scripts/render_review_video.py "
        f"--source-video /workspace/run/source_norm.mp4 "
        f"--script-json /workspace/run/review_script.json "
        f"--bgm /workspace/branding/bgm.mp3 "
        f"--bgm-dir /workspace/branding/bgm "
        f"--bgm-mode '{args.bgm_mode}' "
        f"--font /workspace/branding/arialbd.ttf "
        f"--watermark /workspace/branding/watermark.png "
        f"--out-dir /workspace/run/out "
        f"--name '{args.name}' "
        f"--vi-voice '{args.vi_voice}' "
        f"--crop-y {int(args.crop_y)} "
        f"--crop-top-h {int(args.crop_top_h)} "
        f"--workers {int(args.workers)} "
        f"--render-backend '{args.render_backend}'{anti_cid_flags}{parallel_dl_flags}{clone_flag}{bgm_plan_flag}{reuse_audio_flags} && "
        f"printf '%s\\n' '{args.drive_source}' > /workspace/run/source_norm.src"
    )
    print("[RUN-REVIEW] Rendering on Vast GPU (detached anti-drop SSH) ...", flush=True)
    _run_detached_with_live_log(endpoints, "review_render", run_cmd, poll_sec=12, max_wall_sec=3600)

    # Đẩy lên Drive ngay trên GPU (việc kéo từ Drive về local thực hiện SAU khi đã hủy GPU để tránh tốn tiền thuê và tránh SCP timeout)
    print(f"[GPU->DRIVE] Pushing outputs to {args.drive_out} ...", flush=True)
    _ssh_run(
        endpoints,
        f"rclone copy '/workspace/run/out' '{args.drive_out}' --transfers 8 --drive-chunk-size 128M --buffer-size 64M --retries 5",
        timeout=900,
    )
    if keep_gpu:
        _ssh_run(endpoints, "rm -rf /workspace/run/out", timeout=30, tries=2)


def main() -> int:
    ap = argparse.ArgumentParser(description="Chay dung Video Review 16:9 tren Vast.ai GPU va tu huy an toan")
    ap.add_argument("--drive-source", required=True)
    ap.add_argument("--drive-out", required=True)
    ap.add_argument("--script-json", type=Path, required=True)
    ap.add_argument("--local-out", type=Path, required=True)
    ap.add_argument("--name", default="Review_Output.mp4")
    ap.add_argument("--vi-voice", default="Ngọc Huyền")
    ap.add_argument("--clone-ref-wav", type=Path, default=None)
    ap.add_argument("--bgm", type=Path, default=ROOT / "branding" / "bgm" / "Morning_KevinMacLeod.mp3")
    ap.add_argument("--bgm-dir", type=Path, default=ROOT / "branding" / "bgm")
    ap.add_argument("--bgm-mode", default="auto", help="auto | chill | tension | action | emotional | comedy | fun | epic | epic_modern | oriental | oriental_calm")
    ap.add_argument("--bgm-plan-json", type=Path, default=None, help="File JSON chi dinh ro cac truong doan mood/start_s/end_s")
    ap.add_argument("--watermark", type=Path, default=ROOT / "branding" / "MT_Review_Watermark.png")
    ap.add_argument("--font", type=Path, default=Path(r"C:\Windows\Fonts\arialbd.ttf"))
    ap.add_argument("--crop-y", type=int, default=0)
    ap.add_argument("--crop-top-h", type=int, default=1800)
    ap.add_argument("--workers", type=int, default=0, help="So worker render song song (0=tu dong toi uu theo GPU/CPU)")
    ap.add_argument("--render-backend", choices=["auto", "cuda_zerocopy", "ffmpeg"], default="auto")
    ap.add_argument("--docker-image", default="", help="Ghi de VAST_DOCKER_IMAGE (mac dinh doc env VAST_DOCKER_IMAGE hoac fallback CUDA base)")
    ap.add_argument("--max-dph", type=float, default=0.20)
    ap.add_argument("--keep-gpu", action="store_true", help="Giu lai instance GPU & rclone/source_norm sau khi xong de chay tiep")
    ap.add_argument("--defer-pull", action="store_true", help="Bo qua keo Drive->Local dong bo khi --keep-gpu de batch runner tai song song")
    ap.add_argument("--reuse-instance", type=int, default=0, help="Tai su dung instance GPU dang chay")
    ap.add_argument("--host", default="", help="IP/host SSH cua instance tai su dung")
    ap.add_argument("--port", type=int, default=0, help="Port SSH cua instance tai su dung")
    ap.add_argument("--alt-host", default="", help="Host du phong (Vast proxy) cua instance tai su dung")
    ap.add_argument("--alt-port", type=int, default=0, help="Port du phong cua instance tai su dung")
    ap.add_argument("--reuse-drive-audio", action="store_true", help="Keo lai .vi.m4a/.vi.srt/.voice.m4a tu --drive-out va bo qua TTS")
    ap.add_argument("--tts-engine", choices=["gemini", "vieneu"], default="gemini", help="gemini (mac dinh: 3.8-flash-tts local 0d GPU, khong gui key len Vast) | vieneu (GPU)")
    ap.add_argument("--gemini-voice", default="auto", help="auto (luan phien Sulafat/Despina/Aoede) hoac Sulafat|Despina|Aoede|Kore|1|2|3")
    ap.add_argument("--gemini-model", default="gemini-3.8-flash-tts")
    ap.add_argument("--gemini-batch-segs", type=int, default=15)
    ap.add_argument("--tts-fallback", choices=["vieneu", "error"], default="vieneu", help="vieneu (tu chuyen tron phan sang VieNeu Ngoc Huyen tren GPU khi het RPD Gemini) | error")
    ap.add_argument("--no-prewarm-gpu", action="store_true", help="Tat thue & tai san source_norm.mp4 tren GPU Vast song song luc chay Gemini TTS local")
    ap.add_argument("--force-tts", action="store_true", help="Tong hop lai audio Gemini TTS ngay ca khi local da co .vi.m4a")
    ap.add_argument("--force", action="store_true", help="Render lai ngay ca khi local da co file .mp4")
    ap.add_argument("--allow-legacy-shots", action="store_true", help="Cho phep kich ban cu co shot sat nhau khi render lai")
    ap.add_argument("--max-cut-s", type=float, default=2.10, help="Thoi luong toi da moi cu cat hinh (mac dinh 2.10s)")
    ap.add_argument("--no-anti-cid", action="store_true", help="Tat bien doi Ken Burns / toc do / dao pha chong Visual Content ID")
    args = ap.parse_args()

    args.local_out.mkdir(parents=True, exist_ok=True)
    out_mp4 = args.local_out / args.name
    if (not args.force) and out_mp4.is_file() and out_mp4.stat().st_size > 5_000_000:
        if args.reuse_instance and not args.keep_gpu:
            destroy_instance(int(args.reuse_instance))
        print(f"[SUCCESS] Output already exists, skipping render: {out_mp4}", flush=True)
        return 0

    # Pre-Flight Check local (0d GPU) truoc khi thue Vast.ai / goi TTS
    preflight_cmd = [
        sys.executable, "-u", str(ROOT / "scripts" / "render_review_video.py"),
        "--script-json", str(args.script_json),
        "--crop-y", str(int(args.crop_y)),
        "--crop-top-h", str(int(args.crop_top_h)),
        "--out-dir", str(args.local_out),
        "--max-cut-s", f"{float(args.max_cut_s):.2f}",
        "--dry-run-hud",
    ]
    if args.allow_legacy_shots:
        preflight_cmd.append("--allow-legacy-shots")
    if args.reuse_drive_audio:
        preflight_cmd.append("--allow-legacy-act-labels")
    if args.no_anti_cid:
        preflight_cmd.append("--no-anti-cid")
    if args.watermark and args.watermark.is_file():
        preflight_cmd += ["--watermark", str(args.watermark)]
    pf = subprocess.run(preflight_cmd, cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace", creationflags=_NO_WIN)
    if pf.returncode != 0:
        raise RuntimeError(f"PRE-FLIGHT CHECK FAILED (0d GPU saved!): {((pf.stdout or '') + (pf.stderr or '')).strip()[-1000:]}")
    print("[PRE-FLIGHT-OK] Kich ban pass toan bo cong kiem dinh & doi chieu SRT (0d GPU).", flush=True)

    lock_f = args.local_out / ".r3_render.lock"
    if lock_f.is_file():
        try:
            other_pid = int(lock_f.read_text(encoding="utf-8", errors="ignore").strip() or 0)
        except Exception:
            other_pid = 0
        if other_pid > 0 and other_pid != os.getpid() and _is_pid_alive(other_pid):
            print(f"[WAIT-ACTIVE-RENDER] PID {other_pid} is already rendering {args.name}; waiting without renting duplicate GPU...", flush=True)
            t_wait = time.time()
            while _is_pid_alive(other_pid) and (time.time() - t_wait < 3600):
                time.sleep(8)
            if out_mp4.is_file() and out_mp4.stat().st_size > 5_000_000:
                if args.reuse_instance and not args.keep_gpu:
                    destroy_instance(int(args.reuse_instance))
                print(f"[SUCCESS] Completed by parallel runner: {out_mp4}", flush=True)
                return 0

    lock_f.write_text(str(os.getpid()), encoding="utf-8")
    pw_box: dict[str, Any] = {"inst_id": 0, "endpoints": [], "oid": 0, "gname": ""}
    pw_cancel = threading.Event()
    pw_thread: threading.Thread | None = None
    try:
        # Neu dung Gemini TTS va chua bat --reuse-drive-audio -> tong hop local 0d GPU SONG SONG pre-warm Vast GPU & tai source_norm.mp4
        eff_tts_engine = "vieneu" if (args.clone_ref_wav is not None and args.clone_ref_wav.is_file() and args.tts_engine == "gemini") else args.tts_engine
        if (not args.reuse_drive_audio) and eff_tts_engine == "gemini":
            stem = Path(args.name).stem
            local_m4a = args.local_out / f"{stem}.vi.m4a"
            local_srt = args.local_out / f"{stem}.vi.srt"
            need_synth = args.force_tts or not (local_m4a.is_file() and local_m4a.stat().st_size > 100_000 and local_srt.is_file() and local_srt.stat().st_size > 500)
            need_upload_audio = True
            if need_synth:
                if (not args.no_prewarm_gpu) and (not args.reuse_instance):
                    def _pw_worker() -> None:
                        iid, eps, oid, gn = _prewarm_vast_gpu(args, expect_reuse_audio=True, cancel_evt=pw_cancel)
                        pw_box["inst_id"] = iid
                        pw_box["endpoints"] = eps
                        pw_box["oid"] = oid
                        pw_box["gname"] = gn
                    print("[PREWARM-GPU] Launching Vast GPU boot + source_norm.mp4 pre-stage in parallel with local Gemini TTS...", flush=True)
                    pw_thread = threading.Thread(target=_pw_worker, daemon=True)
                    pw_thread.start()
                tts_cmd = [
                    sys.executable, "-u", str(ROOT / "scripts" / "render_review_video.py"),
                    "--script-json", str(args.script_json),
                    "--out-dir", str(args.local_out),
                    "--name", args.name,
                    "--bgm-dir", str(args.bgm_dir),
                    "--bgm-mode", args.bgm_mode,
                    "--tts-engine", "gemini",
                    "--gemini-voice", args.gemini_voice,
                    "--gemini-model", args.gemini_model,
                    "--gemini-batch-segs", str(int(args.gemini_batch_segs)),
                    "--tts-only",
                ]
                if args.bgm and args.bgm.is_file():
                    tts_cmd += ["--bgm", str(args.bgm)]
                if args.bgm_plan_json and args.bgm_plan_json.is_file():
                    tts_cmd += ["--bgm-plan-json", str(args.bgm_plan_json)]
                print("[LOCAL-GEMINI-TTS] Synthesizing emotional voice locally (API keys stay on Windows)...", flush=True)
                res_tts = subprocess.run(tts_cmd, check=False, cwd=str(ROOT), creationflags=_NO_WIN)
                if res_tts.returncode == 42 and args.tts_fallback == "vieneu":
                    print("[TTS-FALLBACK] Gemini API het quota RPD -> chuyen tron 100% phan nay sang VieNeu-TTS (Ngoc Huyen) tren GPU Vast (dong nhat 1 giong, 0s dung day chuyen)!", flush=True)
                    need_upload_audio = False
                elif res_tts.returncode != 0:
                    pw_cancel.set()
                    if pw_thread is not None:
                        pw_thread.join(timeout=180)
                    if pw_box["inst_id"]:
                        destroy_instance(int(pw_box["inst_id"]))
                        pw_box["inst_id"] = 0
                    raise RuntimeError(f"Local Gemini TTS failed (rc={res_tts.returncode})")
            else:
                print(f"[LOCAL-GEMINI-TTS] Reusing existing local audio: {local_m4a.name}", flush=True)
            if need_upload_audio:
                print(f"[LOCAL->DRIVE-AUDIO] Uploading {stem}.vi.m4a / .vi.srt / .voice.m4a to {args.drive_out} ...", flush=True)
                subprocess.run(
                    [
                        "rclone", "copy", str(args.local_out), args.drive_out,
                        "--include", f"{stem}.vi.m4a", "--include", f"{stem}.vi.srt", "--include", f"{stem}.voice.m4a",
                        "--include", "tts_only_report.json",
                        "--transfers", "4", "--drive-chunk-size", "64M", "--retries", "5",
                    ],
                    check=True,
                    creationflags=_NO_WIN,
                )
                args.reuse_drive_audio = True
                tts_rep_p = args.local_out / "tts_only_report.json"
                if tts_rep_p.is_file():
                    try:
                        args.vi_voice = str(json.loads(tts_rep_p.read_text(encoding="utf-8")).get("voice") or args.vi_voice)
                    except Exception:
                        pass

        if pw_thread is not None:
            if pw_thread.is_alive():
                print("[PREWARM-GPU] Waiting for pre-warmed GPU + source_norm.mp4 to finish staging...", flush=True)
            pw_thread.join()
            pw_thread = None

        if pw_box["inst_id"] and pw_box["endpoints"]:
            inst_id = int(pw_box["inst_id"])
            endpoints = list(pw_box["endpoints"])
            pw_box["inst_id"] = 0
            drive_pushed = False
            try:
                _run_on_instance(endpoints, args, keep_gpu=args.keep_gpu)
                drive_pushed = True
            finally:
                if not (args.keep_gpu and drive_pushed):
                    try:
                        _ssh_run(endpoints, "rm -f /root/.config/rclone/rclone.conf", timeout=15, tries=1)
                    except Exception:
                        pass
                    destroy_instance(inst_id)
            if drive_pushed:
                if args.keep_gpu:
                    alt_str = f" alt_host={endpoints[1][0]} alt_port={endpoints[1][1]}" if len(endpoints) > 1 else ""
                    print(f"[KEEP-GPU-ENDPOINT] instance={inst_id} host={endpoints[0][0]} port={endpoints[0][1]}{alt_str}", flush=True)
                _finalize_local_sync(args)
                print(f"[SUCCESS] Pre-warmed instance #{inst_id} hoan tat!", flush=True)
                return 0

        if args.reuse_instance and args.host and args.port:
            inst_id = int(args.reuse_instance)
            endpoints = [(args.host, int(args.port))]
            if args.alt_host and args.alt_port:
                endpoints.append((args.alt_host, int(args.alt_port)))
            drive_pushed = False
            try:
                _run_on_instance(endpoints, args, keep_gpu=args.keep_gpu)
                drive_pushed = True
            finally:
                if not (args.keep_gpu and drive_pushed):
                    try:
                        _ssh_run(endpoints, "rm -f /root/.config/rclone/rclone.conf", timeout=15, tries=1)
                    except Exception:
                        pass
                    destroy_instance(inst_id)
            if drive_pushed:
                if args.keep_gpu:
                    alt_str = f" alt_host={endpoints[1][0]} alt_port={endpoints[1][1]}" if len(endpoints) > 1 else ""
                    print(f"[KEEP-GPU-ENDPOINT] instance={inst_id} host={endpoints[0][0]} port={endpoints[0][1]}{alt_str}", flush=True)
                _finalize_local_sync(args)
                print(f"[SUCCESS] Reuse instance #{inst_id} hoan tat!", flush=True)
                return 0

        offers = _find_offers_3tier(args.max_dph)
        if not offers:
            raise RuntimeError("Không tìm thấy GPU Vast.ai đạt chuẩn dưới trần giá.")

        last_exc: Exception | None = None
        drive_pushed = False
        for idx, off in enumerate(offers, 1):
            oid = int(off["id"])
            gname = str(off.get("gpu_name") or "Unknown GPU")
            cmax = float(off.get("cuda_max_good") or 13.2)
            print(f"[TRY-OFFER {idx}/{len(offers)}] #{oid} {gname} (CUDA {cmax}, ${float(off.get('dph_total') or off.get('dph_base') or 0):.3f}/h, {off.get('geolocation')})", flush=True)
            inst_id = 0
            endpoints = []
            succeeded = False
            try:
                chosen_img = resolve_vast_docker_image(args.docker_image, cuda_max_good=cmax)
                boot_wait_s = 260 if chosen_img.startswith("nvidia/cuda:") else 480
                inst_id = _create_instance(oid, cuda_max_good=cmax, disk_gb=60, docker_image=args.docker_image)
                endpoints = _wait_ssh_ready(inst_id, max_wait_s=boot_wait_s)
                _run_on_instance(endpoints, args, keep_gpu=args.keep_gpu)
                drive_pushed = True
                succeeded = True
            except Exception as exc:
                last_exc = exc
                print(f"[WARN-OFFER #{oid}] Failed: {exc}", flush=True)
                err_txt = str(exc)
                if is_bad_nvenc_error(err_txt):
                    blacklist_offer(oid, gname, f"Fail NVENC (instance `{inst_id}`): {err_txt[:180]}")
                elif not endpoints and is_ssh_boot_error(exc):
                    blacklist_offer(oid, gname, f"SSH boot timeout/error (instance `{inst_id}`): {err_txt[:180]}")
            finally:
                if not (args.keep_gpu and succeeded):
                    if endpoints:
                        try:
                            _ssh_run(endpoints, "rm -f /root/.config/rclone/rclone.conf", timeout=15, tries=1)
                        except Exception:
                            pass
                    if inst_id:
                        destroy_instance(inst_id)
                else:
                    alt_str = f" alt_host={endpoints[1][0]} alt_port={endpoints[1][1]}" if len(endpoints) > 1 else ""
                    print(f"[KEEP-GPU] Keeping instance #{inst_id} alive ({endpoints[0][0]}:{endpoints[0][1]}) as requested.", flush=True)
                    print(f"[KEEP-GPU-ENDPOINT] instance={inst_id} host={endpoints[0][0]} port={endpoints[0][1]}{alt_str}", flush=True)
            if drive_pushed:
                break

        if drive_pushed:
            _finalize_local_sync(args)
            print("[SUCCESS] Review video đã hoàn tất trên cả Drive lẫn Local!", flush=True)
            return 0

        raise RuntimeError(f"Tất cả {len(offers)} offer đều thất bại: {last_exc}")
    finally:
        pw_cancel.set()
        if pw_thread is not None and pw_thread.is_alive():
            pw_thread.join(timeout=60)
        if pw_box.get("inst_id"):
            try:
                destroy_instance(int(pw_box["inst_id"]))
            except Exception:
                pass
        try:
            if lock_f.is_file() and lock_f.read_text(encoding="utf-8", errors="ignore").strip() == str(os.getpid()):
                lock_f.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
