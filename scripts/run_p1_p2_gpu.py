"""
Điều phối tự động toàn bộ xử lý GPU Vast.ai tổng quát cho BẤT KỲ bộ phim nào (--series):
- Hỗ trợ 2 chế độ:
  1. `prep` (Bước 1 + Bước 2 + Bước 3 trên GPU): Chuẩn hóa 1080x1920 30fps -> dựng grids + blur_config.json ->
     tách lời/nhạc RoFormer -> quét hardsub + RapidOCR -> Audio-Snap `role_lines.json` (sẵn sàng cho AI dịch Bước 4).
  2. `step5` (Bước 5 trên GPU): Lồng tiếng `Ngọc Huyền` + `NeuTTS-2E emily` (Cách A + batch=64) ->
     mix ducking -> render `hevc_nvenc` sắc nét + watermark `MT REEL` 15% + `.srt`/`.vi.vtt`.
- Cầu nối Google Drive (`rclone`): tự cấu hình an toàn qua SSH stdin (`chmod 600`) để GPU kéo/đẩy file `2 GB`
  ở tốc độ datacenter (~10–30 giây) thay vì đẩy `scp` chậm từ máy cá nhân; tự xóa token/config khi thoát.
- Tự động kiểm tra/cài đặt `/opt/neutts_venv` (`espeak-ng`, `neutts`, `torchao==0.10.0`) nếu container cũ chưa có.
- Bọc toàn bộ trong `try ... finally` theo `--destroy-mode` để chống rò phí GPU.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from vast_guard import blacklist_offer, destroy_instance, list_instances
from vast_ssh import (
    NO_WIN as _NO_WIN,
    VIENEU_FAST_SYNC_SH,
    cache_key_from_drive_path,
    find_rclone_conf as _find_rclone_conf,
    is_bad_nvenc_error,
    launch_remote as _shared_launch_remote,
    mk_scp,
    mk_ssh as _shared_mk_ssh,
    push_bundle_if_changed,
    ssh_pipe_secret as _ssh_pipe_secret,
    ssh_run as _shared_ssh_run,
    wait_remote as _shared_wait_remote,
)

ROOT = Path(__file__).resolve().parent.parent
CHUNK_BYTES = 128 * 1024 * 1024  # 128 MB fallback scp


def mk_ssh(ep: tuple[str, int]) -> list[str]:
    return _shared_mk_ssh(ep, alive_interval=15, alive_count_max=4)


def ssh_run(endpoints: list[tuple[str, int]], remote_cmd: str, timeout: int = 90, tries: int = 8) -> str:
    return _shared_ssh_run(endpoints, remote_cmd, timeout=timeout, tries=tries, verbose=True)


def launch_remote(endpoints: list[tuple[str, int]], job_name: str, remote_cmd: str) -> None:
    _shared_launch_remote(endpoints, job_name, remote_cmd)


def wait_remote(endpoints: list[tuple[str, int]], job_name: str, poll_sec: int = 20) -> None:
    _shared_wait_remote(endpoints, job_name, poll_sec=poll_sec)


def _read_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if tok.strip():
        return tok.strip()
    env_p = ROOT / ".env"
    if env_p.is_file():
        for ln in env_p.read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip() in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
                return v.strip().strip('"').strip("'")
    return ""


def push_scp(endpoints: list[tuple[str, int]], local_p: Path, remote_p: str) -> None:
    sz = local_p.stat().st_size
    if sz <= CHUNK_BYTES:
        for a in range(8):
            ep = endpoints[a % len(endpoints)]
            try:
                r = subprocess.run([*mk_scp(ep), str(local_p), f"root@{ep[0]}:{remote_p}"], timeout=240, creationflags=_NO_WIN)
                if r.returncode == 0:
                    print(f"[PUSH-OK] {local_p.name} ({sz/1e6:.1f} MB)", flush=True)
                    return
            except subprocess.TimeoutExpired:
                pass
            time.sleep(2)
        raise RuntimeError(f"Failed push {local_p}")

    rdir = f"{remote_p}._parts"
    ssh_run(endpoints, f"mkdir -p {rdir}")
    existing = set(x.strip() for x in ssh_run(endpoints, f"ls -1 {rdir} 2>/dev/null || true").splitlines() if x.strip())
    n_parts = (sz + CHUNK_BYTES - 1) // CHUNK_BYTES
    print(f"[PUSH-CHUNK] {local_p.name} ({sz/1e6:.1f} MB) -> {n_parts} parts", flush=True)
    with tempfile.TemporaryDirectory() as td:
        with open(local_p, "rb") as f:
            for idx in range(n_parts):
                pname = f"part_{idx:03d}"
                data = f.read(CHUNK_BYTES)
                if pname in existing:
                    rsz = ssh_run(endpoints, f"stat -c%s {rdir}/{pname} 2>/dev/null || echo 0").strip()
                    if rsz.isdigit() and int(rsz) == len(data):
                        continue
                lp = Path(td) / pname
                lp.write_bytes(data)
                for a in range(8):
                    ep = endpoints[a % len(endpoints)]
                    try:
                        r = subprocess.run([*mk_scp(ep), str(lp), f"root@{ep[0]}:{rdir}/{pname}"], timeout=240, creationflags=_NO_WIN)
                        if r.returncode == 0:
                            break
                    except subprocess.TimeoutExpired:
                        pass
                    time.sleep(3)
                else:
                    raise RuntimeError(f"Failed chunk {pname} of {local_p.name}")
                lp.unlink(missing_ok=True)
                print(f"[PUSH-CHUNK] {local_p.name}: {idx+1}/{n_parts}", flush=True)
    ssh_run(endpoints, f"for f in $(ls -1 {rdir}/part_* | sort); do cat \"$f\" >> {remote_p}; rm -f \"$f\"; done && rmdir {rdir}", timeout=240)
    print(f"[PUSH-OK] Assembled {remote_p}", flush=True)


def pull_scp(endpoints: list[tuple[str, int]], remote_p: str, local_p: Path) -> None:
    local_p.parent.mkdir(parents=True, exist_ok=True)
    rsz = int(ssh_run(endpoints, f"stat -c%s {remote_p}").strip())
    tmp_local = local_p.with_name("_tmp_" + local_p.name)
    if rsz <= CHUNK_BYTES:
        for a in range(8):
            ep = endpoints[a % len(endpoints)]
            try:
                r = subprocess.run([*mk_scp(ep), f"root@{ep[0]}:{remote_p}", str(tmp_local)], timeout=240, creationflags=_NO_WIN)
                if r.returncode == 0 and tmp_local.exists() and tmp_local.stat().st_size == rsz:
                    tmp_local.replace(local_p)
                    print(f"[PULL-OK] {local_p.name} ({rsz/1e6:.1f} MB)", flush=True)
                    return
            except subprocess.TimeoutExpired:
                pass
            time.sleep(2)
        raise RuntimeError(f"Failed pull {remote_p}")

    rdir = f"{remote_p}._dlparts"
    ssh_run(endpoints, f"mkdir -p {rdir} && split -b {CHUNK_BYTES} -d {remote_p} {rdir}/part_", timeout=240)
    parts = sorted(x.strip() for x in ssh_run(endpoints, f"ls -1 {rdir}").splitlines() if x.strip())
    cdir = local_p.parent / f"_{local_p.stem}_parts"
    cdir.mkdir(exist_ok=True)
    try:
        for idx, pname in enumerate(parts):
            lp = cdir / pname
            er = int(ssh_run(endpoints, f"stat -c%s {rdir}/{pname}").strip())
            if lp.exists() and lp.stat().st_size == er:
                continue
            for a in range(8):
                ep = endpoints[a % len(endpoints)]
                try:
                    r = subprocess.run([*mk_scp(ep), f"root@{ep[0]}:{rdir}/{pname}", str(lp)], timeout=240, creationflags=_NO_WIN)
                    if r.returncode == 0 and lp.exists() and lp.stat().st_size == er:
                        break
                except subprocess.TimeoutExpired:
                    pass
                time.sleep(3)
            else:
                raise RuntimeError(f"Failed pulling {pname}")
            print(f"[PULL-CHUNK] {local_p.name}: {idx+1}/{len(parts)}", flush=True)
        with open(tmp_local, "wb") as out_f:
            for pname in parts:
                out_f.write((cdir / pname).read_bytes())
        tmp_local.replace(local_p)
    finally:
        for p in cdir.glob("*"):
            p.unlink(missing_ok=True)
        cdir.rmdir()
        ssh_run(endpoints, f"rm -rf {rdir}")
    print(f"[PULL-OK] Assembled {local_p.name} ({local_p.stat().st_size/1e6:.1f} MB)", flush=True)


def push_smart(
    endpoints: list[tuple[str, int]],
    local_p: Path,
    remote_p: str,
    bridge_root: str | None,
    bridge_rel: str,
) -> None:
    """File nhỏ (<=40 MB) đi scp 1s; file lớn dùng cầu nối Google Drive tốc độ datacenter."""
    sz = local_p.stat().st_size
    if not bridge_root or sz <= 40 * 1024 * 1024:
        push_scp(endpoints, local_p, remote_p)
        return
    gd_path = f"{bridge_root}/{bridge_rel}"
    print(f"[BRIDGE-UP] {local_p.name} ({sz/1e6:.1f} MB) -> {gd_path}", flush=True)
    subprocess.run([
        "rclone", "copyto", str(local_p), gd_path,
        "--transfers", "4", "--drive-chunk-size", "32M", "--retries", "5", "-P",
    ], check=True, creationflags=_NO_WIN)
    r_parent = str(Path(remote_p).parent).replace("\\", "/")
    ssh_run(
        endpoints,
        f"mkdir -p {r_parent} && rclone copyto '{gd_path}' '{remote_p}' --transfers 8 --drive-chunk-size 128M --retries 5",
        timeout=600,
    )
    print(f"[BRIDGE-GPU-GOT] {remote_p}", flush=True)


def pull_smart(
    endpoints: list[tuple[str, int]],
    remote_p: str,
    local_p: Path,
    bridge_root: str | None,
    bridge_rel: str,
) -> None:
    local_p.parent.mkdir(parents=True, exist_ok=True)
    rsz = int(ssh_run(endpoints, f"stat -c%s {remote_p}").strip())
    if not bridge_root or rsz <= 40 * 1024 * 1024:
        pull_scp(endpoints, remote_p, local_p)
        return
    gd_path = f"{bridge_root}/{bridge_rel}"
    print(f"[BRIDGE-GPU-PUT] {remote_p} ({rsz/1e6:.1f} MB) -> {gd_path}", flush=True)
    ssh_run(
        endpoints,
        f"rclone copyto '{remote_p}' '{gd_path}' --transfers 8 --drive-chunk-size 128M --retries 5",
        timeout=600,
    )
    tmp_local = local_p.with_name("_tmp_" + local_p.name)
    subprocess.run([
        "rclone", "copyto", gd_path, str(tmp_local),
        "--transfers", "8", "--drive-chunk-size", "128M", "--retries", "5", "-P",
    ], check=True, creationflags=_NO_WIN)
    tmp_local.replace(local_p)
    print(f"[BRIDGE-DOWN-OK] {local_p.name} ({local_p.stat().st_size/1e6:.1f} MB)", flush=True)


def _derive_slug(series_dir: Path, explicit_slug: str) -> str:
    if explicit_slug.strip():
        return explicit_slug.strip()
    clean = re.sub(r"^(?:K\d+_)?\d+_", "", series_dir.name, flags=re.IGNORECASE)
    for tok in re.split(r"[_\-\s]+", clean):
        if tok.isascii() and tok.isalnum() and len(tok) >= 3:
            return tok
    ascii_only = re.sub(r"[^A-Za-z0-9]+", "", clean)
    return ascii_only or series_dir.name


def setup_remote_env(endpoints: list[tuple[str, int]], mode: str = "step5", need_neutts: bool = False, review_prep: bool = False) -> None:
    # 1. Cài đặt gọn hệ thống (python3-pip, ffmpeg, rclone, espeak-ng, uv) trên Base Image nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04
    sys_prep = (
        "mkdir -p /workspace/scripts /workspace/branding && "
        "if ! command -v ffmpeg >/dev/null || ! command -v rclone >/dev/null || ! command -v espeak-ng >/dev/null || ! command -v gcc >/dev/null || ! command -v pip3 >/dev/null; then "
        "  apt-get -o DPkg::Lock::Timeout=120 update -qq && DEBIAN_FRONTEND=noninteractive apt-get -o DPkg::Lock::Timeout=120 install -y -qq python3-pip python3-dev ffmpeg rclone espeak-ng libgl1 libglib2.0-0 curl unzip build-essential; "
        "fi && "
        "if ! command -v uv >/dev/null; then curl -LsSf https://astral.sh/uv/install.sh | sh && ln -sf /root/.local/bin/uv /usr/local/bin/uv 2>/dev/null || pip3 install -q uv; fi && "
        "nvidia-smi --query-gpu=name,memory.free --format=csv,noheader && "
        "ffmpeg -y -v error -f lavfi -i color=c=black:s=640x640:d=0.2 -c:v hevc_nvenc -f null -"
    )
    print("[SETUP]", ssh_run(endpoints, sys_prep, timeout=480).strip(), flush=True)

    # 2. Cài đúng thư viện Python theo từng chặng (prep hoặc step5) chuẩn CUDA 13.2
    if mode == "prep":
        pkg_cmd = (
            "python3 -c 'import glob, torch, os; sp=os.path.dirname(os.path.dirname(torch.__file__)); libs=[p for p in sorted(glob.glob(sp+\"/nvidia/*/lib\")) if \"/conda/\" not in p]; open(\"/etc/ld.so.conf.d/nvidia_pip.conf\",\"w\").write(\"\\n\".join(libs)+\"\\n\") if libs else None' 2>/dev/null && ldconfig || true; "
            "if python3 -c 'import torch, yaml, rapidocr, cv2, librosa, soundfile, PyNvVideoCodec, onnxruntime as ort; "
            "hasattr(ort, \"preload_dlls\") and ort.preload_dlls(); "
            "from rapidocr import OCRVersion; "
            "v_nvc = tuple(int(x) for x in getattr(PyNvVideoCodec, \"__version__\", \"0.0\").split(\".\")[:2]); "
            "v_ort = tuple(int(x) for x in ort.__version__.split(\".\")[:2]); "
            "assert torch.cuda.is_available() and v_nvc >= (3, 0) and v_ort >= (1, 30) and hasattr(OCRVersion, \"PPOCRV5\") and \"CUDAExecutionProvider\" in ort.get_available_providers()' 2>/dev/null; then "
            "  echo PREP_PKGS_OK; "
            "else "
            "  echo INSTALLING_PREP_PKGS_CUDA13 && "
            "  PY_TAG=$(python3 -c 'import sys; print(f\"cp{sys.version_info.major}{sys.version_info.minor}\")') && "
            "  (rclone copy gdrive:MT-Video/_models/wheels_cu124 /tmp/wheels_cu124 --include \"*${PY_TAG}*\" --include '*none-any*' --include '*abi3*' --include 'nvidia_*' --transfers 8 2>/dev/null || true) && "
            "  rm -f /tmp/wheels_cu124/onnxruntime-1.*.whl /tmp/wheels_cu124/pynvvideocodec-2.*.whl /tmp/wheels_cu124/rapidocr_onnxruntime-*.whl && "
            "  (python3 -c 'import torch; assert torch.cuda.is_available()' 2>/dev/null || uv pip install --system --break-system-packages -q --find-links /tmp/wheels_cu124 'torch>=2.10.0' torchaudio) && "
            "  (uv pip install --system --break-system-packages -q --no-index --find-links /tmp/wheels_cu124 'PyNvVideoCodec>=3.0.0' 2>/dev/null || true) && "
            "  uv pip install --system --break-system-packages -q --find-links /tmp/wheels_cu124 'rapidocr>=3.10.0' opencv-python-headless librosa soundfile pillow pyyaml 'PyNvVideoCodec>=3.0.0' && "
            "  (uv pip uninstall --system --break-system-packages -q onnxruntime 2>/dev/null || true) && "
            "  uv pip install --system --break-system-packages -q --find-links /tmp/wheels_cu124 --force-reinstall 'onnxruntime-gpu[cuda,cudnn]>=1.30' && "
            "  rm -rf /tmp/wheels_cu124 && "
            "  python3 -c 'import glob, torch, os; sp=os.path.dirname(os.path.dirname(torch.__file__)); libs=[p for p in sorted(glob.glob(sp+\"/nvidia/*/lib\")) if \"/conda/\" not in p]; open(\"/etc/ld.so.conf.d/nvidia_pip.conf\",\"w\").write(\"\\n\".join(libs)+\"\\n\") if libs else None' && ldconfig && "
            "  ROCR_MODELS=$(python3 -c 'import inspect, rapidocr, pathlib; print(pathlib.Path(inspect.getfile(rapidocr)).parent / \"models\")') && "
            "  mkdir -p \"$ROCR_MODELS\" && (rclone copy gdrive:MT-Video/_models/PP-OCRv5 \"$ROCR_MODELS\" --transfers 4 2>/dev/null || true) && "
            "  python3 -c 'import torch, yaml, rapidocr, cv2, librosa, soundfile, PyNvVideoCodec, onnxruntime as ort; "
            "hasattr(ort, \"preload_dlls\") and ort.preload_dlls(); "
            "from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR; "
            "ocr = RapidOCR(params={\"Global.use_cls\": False, \"Det.engine_type\": EngineType.ONNXRUNTIME, \"Det.ocr_version\": OCRVersion.PPOCRV5, \"Det.model_type\": ModelType.SERVER, \"Det.lang_type\": LangDet.CH, \"Rec.engine_type\": EngineType.ONNXRUNTIME, \"Rec.ocr_version\": OCRVersion.PPOCRV5, \"Rec.model_type\": ModelType.SERVER, \"Rec.lang_type\": LangRec.CH, \"EngineConfig.onnxruntime.use_cuda\": True}); "
            "dp = ocr._load_det_model().session.session.get_providers(); rp = ocr._load_rec_model().session.session.get_providers(); "
            "assert torch.cuda.is_available() and \"CUDAExecutionProvider\" in dp and \"CUDAExecutionProvider\" in rp, f\"CUDA_EP_MISSING det={dp} rec={rp}\"; "
            "print(\"PREP_PKGS_VERIFIED PyNvVideoCodec=\" + getattr(PyNvVideoCodec, \"__version__\", \"3.0\") + \" ORT=\" + ort.__version__ + \" TORCH=\" + torch.__version__)'; "
            "fi && "
            "ROCR_MODELS=$(python3 -c 'import inspect, rapidocr, pathlib; print(pathlib.Path(inspect.getfile(rapidocr)).parent / \"models\")') && "
            "mkdir -p \"$ROCR_MODELS\" && "
            "(if ls \"$ROCR_MODELS\"/*PP-OCRv5*det* >/dev/null 2>&1; then echo PPOCRV5_CACHE_HIT; else rclone copy gdrive:MT-Video/_models/PP-OCRv5 \"$ROCR_MODELS\" --transfers 4 2>/dev/null || true; fi)"
            + (
                ""
                if review_prep
                else (
                    " && mkdir -p /opt/bandit-v2-models && "
                    "(if test -s /opt/bandit-v2-models/checkpoint-multi_fixed.ckpt; then echo BANDIT_CACHE_HIT; else rclone copy gdrive:MT-Video/_models/BandIt_v2 /opt/bandit-v2-models --transfers 4 2>/dev/null || true; fi) && "
                    "mkdir -p /workspace/branding && "
                    "(if test -s /workspace/branding/silero_vad.onnx -o -s /opt/silero-vad/silero_vad.onnx; then echo SILERO_CACHE_HIT; else rclone copy gdrive:MT-Video/_models/silero_vad /workspace/branding --transfers 2 2>/dev/null || true; fi)"
                )
            )
        )
        print("[PREP-ENV]", ssh_run(endpoints, pkg_cmd, timeout=480).strip(), flush=True)
    else:
        pkg_cmd = (
            "if python3 -c 'import torch, torchvision, vieneu, transformers, huggingface_hub, soundfile, librosa, PIL, PyNvVideoCodec; "
            "v_nvc = tuple(int(x) for x in getattr(PyNvVideoCodec, \"__version__\", \"0.0\").split(\".\")[:2]); "
            "assert torch.cuda.is_available() and v_nvc >= (3, 0) and tuple(int(x) for x in torch.__version__.split(\"+\")[0].split(\".\")[:2]) >= (2, 10)' 2>/dev/null; then "
            "  echo STEP5_PKGS_OK; "
            "else "
            "  echo INSTALLING_STEP5_PKGS_CUDA13 && "
            "  PY_TAG=$(python3 -c 'import sys; print(f\"cp{sys.version_info.major}{sys.version_info.minor}\")') && "
            "  (rclone copy gdrive:MT-Video/_models/wheels_cu124 /tmp/wheels_cu124 --include \"*${PY_TAG}*\" --include '*none-any*' --include '*abi3*' --include 'nvidia_*' --transfers 8 2>/dev/null || true) && "
            "  rm -f /tmp/wheels_cu124/pynvvideocodec-2.*.whl && "
            "  (uv pip install --system --break-system-packages -q --no-index --find-links /tmp/wheels_cu124 'PyNvVideoCodec>=3.0.0' 2>/dev/null || true) && "
            "  uv pip install --system --break-system-packages -q -U --find-links /tmp/wheels_cu124 'torch>=2.10.0' torchvision torchaudio && "
            "  uv pip install --system --break-system-packages -q --find-links /tmp/wheels_cu124 vieneu transformers huggingface_hub soundfile librosa pillow 'PyNvVideoCodec>=3.0.0' && "
            "  rm -rf /tmp/wheels_cu124 && "
            "  python3 -c 'import torch, PyNvVideoCodec; assert torch.cuda.is_available(), \"CUDA_FALSE\"; print(\"STEP5_PKGS_VERIFIED PyNvVideoCodec=\" + getattr(PyNvVideoCodec, \"__version__\", \"3.0\") + \" TORCH=\" + torch.__version__)'; "
            "fi && "
            + VIENEU_FAST_SYNC_SH
        )
        print("[STEP5-ENV]", ssh_run(endpoints, pkg_cmd, timeout=480).strip(), flush=True)

    if need_neutts:
        neutts_check = ssh_run(
            endpoints,
            "if /opt/neutts_venv/bin/python -c 'from neutts import NeuTTS2E' 2>/dev/null; then "
            "  echo NEUTTS_PREINSTALLED; "
            "else "
            "  echo INSTALLING_NEUTTS; "
            "  uv venv --system-site-packages --python 3.10 /opt/neutts_venv && "
            "  uv pip install --python /opt/neutts_venv/bin/python -q neutts soundfile 'torchao==0.10.0' && "
            "  /opt/neutts_venv/bin/python -c 'from neutts import NeuTTS2E; print(\"NEUTTS_READY\")'; "
            "fi",
            timeout=300,
        )
        print("[NEUTTS-ENV]", neutts_check.strip(), flush=True)


def _gpu_rclone_exists(endpoints: list[tuple[str, int]], gd_path: str) -> bool:
    out = ssh_run(
        endpoints,
        f"rclone lsf '{gd_path}' >/dev/null 2>&1 && echo YES || echo NO",
        timeout=30,
        tries=3,
    ).strip()
    return "YES" in out


def _gpu_pull_from_drive_or_push(
    endpoints: list[tuple[str, int]],
    gd_project_file: str | None,
    local_p: Path,
    remote_p: str,
    bridge_root: str | None,
    bridge_rel: str,
) -> None:
    """Ưu tiên GPU kéo thẳng từ Drive dự án (tốc độ datacenter); chỉ fallback đẩy từ local nếu Drive chưa có."""
    r_parent = str(Path(remote_p).parent).replace("\\", "/")
    if gd_project_file and _gpu_rclone_exists(endpoints, gd_project_file):
        print(f"[DRIVE->GPU] {gd_project_file} -> {remote_p}", flush=True)
        ssh_run(
            endpoints,
            f"mkdir -p {r_parent} && rclone copyto '{gd_project_file}' '{remote_p}' --transfers 8 --drive-chunk-size 128M --retries 5",
            timeout=600,
        )
        return
    if not local_p.is_file():
        raise FileNotFoundError(f"Không có file trên Drive ({gd_project_file}) lẫn local ({local_p})")
    push_smart(endpoints, local_p, remote_p, bridge_root, bridge_rel)


def run_prep_mode(
    endpoints: list[tuple[str, int]],
    series_dir: Path,
    parts: list[str],
    bridge_root: str | None,
    drive_first: bool = True,
    skip_ocr: bool = False,
    ocr_engine: str = "vsf",
    reuse_drive_media: bool = False,
    review_prep: bool = False,
    wait_drive_tar: int = 0,
) -> None:
    """Bước 1 + Bước 2 + Bước 3 trên GPU cho từng phần (P1, P2...)."""
    if review_prep:
        scripts_to_push = [
            "step1_normalize.py",
            "step2_prepare_blur_and_grids.py",
            "step3_vsf_ocr.py",
        ]
    else:
        scripts_to_push = [
            "step1_normalize.py",
            "step2_prepare_blur_and_grids.py",
            "bandit_v2_dnr.py",
            "silero_vad_onnx.py",
            "vast_step3_separate.py",
            "step3_sync_and_gender.py",
            "prepare_step45_batches.py",
        ]
        if not skip_ocr:
            scripts_to_push.append("step3_vsf_ocr.py")
    bundle_items: list[tuple[Path, str]] = [
        (ROOT / "scripts" / script_name, f"/workspace/scripts/{script_name}")
        for script_name in scripts_to_push
    ]
    if not review_prep:
        silero_local = ROOT / "branding" / "silero_vad.onnx"
        if silero_local.is_file():
            bundle_items.append((silero_local, "/workspace/branding/silero_vad.onnx"))
    push_bundle_if_changed(endpoints, bundle_items)

    for idx_p, part in enumerate(parts):
        pl = part.lower()
        p_dir = series_dir / part
        src_candidates = (
            list((ROOT / "Download" / series_dir.name / part).glob("*.mp4"))
            + list((ROOT / "Download" / series_dir.name).glob(f"*{part}*.mp4"))
            + list((p_dir / "00_buoc1_chuan_hoa").glob("source*.mp4"))
        )
        ssh_run(endpoints, f"mkdir -p /workspace/run/{pl}/00 /workspace/run/{pl}/01/grids /workspace/run/{pl}/02/hardsub_grids")

        gd_part_existing = f"gdrive:MT-Video/projects/{series_dir.name}/{part}" if bridge_root else None
        reused_norm = False
        if reuse_drive_media and gd_part_existing and _gpu_rclone_exists(endpoints, f"{gd_part_existing}/00_buoc1_chuan_hoa/source_norm.mp4"):
            print(f"[REUSE-DRIVE] Pulling existing source_norm.mp4 & BandIt FLACs from {gd_part_existing}...", flush=True)
            ssh_run(
                endpoints,
                (
                    f"rclone copy '{gd_part_existing}/00_buoc1_chuan_hoa' '/workspace/run/{pl}/00' --transfers 8 --drive-chunk-size 128M --retries 5 && "
                    f"(rclone copy '{gd_part_existing}/01_buoc2_nhan_vat_va_khung_blur' '/workspace/run/{pl}/01' --transfers 8 2>/dev/null || true) && "
                    f"(rclone copy '{gd_part_existing}/02_buoc3_hardsub_va_am_thanh' '/workspace/run/{pl}/02' --include '*.flac' --transfers 8 --drive-chunk-size 128M 2>/dev/null || true)"
                ),
                timeout=600,
            )
            reused_norm = ssh_run(endpoints, f"test -s /workspace/run/{pl}/00/source_norm.mp4 && echo OK || true", timeout=20, tries=2).strip() == "OK"

        gd_dl_dir = f"gdrive:MT-Video/Download/{series_dir.name}/{part}" if bridge_root else None
        gd_tar = f"gdrive:MT-Video/Download/{series_dir.name}/{part}.tar" if bridge_root else None
        has_raw = reused_norm or (ssh_run(endpoints, f"test -s /workspace/run/{pl}/raw_input.mp4 && echo OK || true", timeout=20, tries=2).strip() == "OK")
        has_raw_dir = ssh_run(endpoints, f"test -d /workspace/run/{pl}/raw_dir && ls -A /workspace/run/{pl}/raw_dir/*.mp4 >/dev/null 2>&1 && echo OK || true", timeout=20, tries=2).strip() == "OK"
        got_from_drive = has_raw or has_raw_dir
        raw_input_arg = f"/workspace/run/{pl}/raw_dir" if has_raw_dir else f"/workspace/run/{pl}/raw_input.mp4"

        if not got_from_drive and gd_tar:
            has_tar = _gpu_rclone_exists(endpoints, gd_tar)
            if not has_tar and wait_drive_tar > 0:
                t_wait0 = time.time()
                print(f"[WAIT-TAR] Chờ cuốn chiếu {gd_tar} (tối đa {wait_drive_tar}s)...", flush=True)
                while time.time() - t_wait0 < wait_drive_tar:
                    time.sleep(15)
                    if _gpu_rclone_exists(endpoints, gd_tar):
                        has_tar = True
                        break
            if has_tar:
                print(f"[DRIVE-TAR->GPU] {gd_tar} -> /workspace/run/{pl}/raw_dir", flush=True)
                ssh_run(
                    endpoints,
                    (
                        f"rclone copyto '{gd_tar}' '/workspace/run/{pl}/raw.tar' --transfers 8 --drive-chunk-size 128M --retries 5 && "
                        f"mkdir -p /workspace/run/{pl}/raw_dir && "
                        f"tar -xf /workspace/run/{pl}/raw.tar -C /workspace/run/{pl}/raw_dir && "
                        f"rm -f /workspace/run/{pl}/raw.tar"
                    ),
                    timeout=900,
                )
                raw_input_arg = f"/workspace/run/{pl}/raw_dir"
                got_from_drive = True

        if not got_from_drive and gd_dl_dir:
            ls_out = ssh_run(
                endpoints,
                f"rclone lsf '{gd_dl_dir}' --include '*.mp4' 2>/dev/null | sort || true",
                timeout=30,
                tries=2,
            ).strip()
            mp4_list = [x.strip() for x in ls_out.splitlines() if x.strip()]
            if len(mp4_list) > 1:
                print(f"[DRIVE->GPU] {gd_dl_dir} ({len(mp4_list)} tập) -> /workspace/run/{pl}/raw_dir", flush=True)
                ssh_run(
                    endpoints,
                    f"mkdir -p /workspace/run/{pl}/raw_dir && rclone copy '{gd_dl_dir}' '/workspace/run/{pl}/raw_dir' --include '*.mp4' --transfers 12 --drive-chunk-size 128M --retries 5",
                    timeout=900,
                )
                raw_input_arg = f"/workspace/run/{pl}/raw_dir"
                got_from_drive = True
            elif len(mp4_list) == 1:
                print(f"[DRIVE->GPU] {gd_dl_dir}/{mp4_list[0]} -> /workspace/run/{pl}/raw_input.mp4", flush=True)
                ssh_run(
                    endpoints,
                    f"rclone copyto '{gd_dl_dir}/{mp4_list[0]}' '/workspace/run/{pl}/raw_input.mp4' --transfers 8 --drive-chunk-size 128M --retries 5",
                    timeout=600,
                )
                raw_input_arg = f"/workspace/run/{pl}/raw_input.mp4"
                got_from_drive = True

        if not got_from_drive:
            local_part_eps = sorted((ROOT / "Download" / series_dir.name / part).glob("*.mp4"))
            if len(local_part_eps) > 1:
                print(f"[LOCAL->GPU] {len(local_part_eps)} tập trong Download/{series_dir.name}/{part} -> /workspace/run/{pl}/raw_dir", flush=True)
                ssh_run(endpoints, f"mkdir -p /workspace/run/{pl}/raw_dir", timeout=20, tries=2)
                if bridge_root:
                    subprocess.run(
                        ["rclone", "copy", str(ROOT / "Download" / series_dir.name / part), f"{bridge_root}/{series_dir.name}/{pl}/raw_dir", "--include", "*.mp4", "--transfers", "12", "--drive-chunk-size", "128M"],
                        check=True,
                        creationflags=_NO_WIN,
                    )
                    ssh_run(
                        endpoints,
                        f"rclone copy '{bridge_root}/{series_dir.name}/{pl}/raw_dir' '/workspace/run/{pl}/raw_dir' --include '*.mp4' --transfers 12 --drive-chunk-size 128M --retries 5",
                        timeout=900,
                    )
                else:
                    for ep in local_part_eps:
                        push_scp(endpoints, ep, f"/workspace/run/{pl}/raw_dir/{ep.name}")
                raw_input_arg = f"/workspace/run/{pl}/raw_dir"
            else:
                if not src_candidates:
                    raise FileNotFoundError(f"Khong tim thay file video nguon cho {part} trong Download/{series_dir.name} hoac Drive!")
                src_video = src_candidates[0]
                push_smart(endpoints, src_video, f"/workspace/run/{pl}/raw_input.mp4", bridge_root, f"{series_dir.name}/{pl}/raw_input.mp4")
                raw_input_arg = f"/workspace/run/{pl}/raw_input.mp4"

        if review_prep:
            prep_cmd = (
                f"(test -s /workspace/run/{pl}/00/source_norm.mp4 || python3 -u /workspace/scripts/step1_normalize.py {raw_input_arg} /workspace/run/{pl}/00 --encoder hevc_nvenc) && "
                f"(test -s /workspace/run/{pl}/01/blur_config.json || python3 -u /workspace/scripts/step2_prepare_blur_and_grids.py /workspace/run/{pl}/00/source_norm.mp4 /workspace/run/{pl}/01) && "
                f"python3 -u /workspace/scripts/step3_vsf_ocr.py /workspace/run/{pl}/00/source_norm.mp4 /workspace/run/{pl}/02 --blur-config /workspace/run/{pl}/01/blur_config.json --sample-fps 5.0"
            )
        elif skip_ocr:
            cand = p_dir / "02_buoc3_hardsub_va_am_thanh" / "zh_hardsub_raw.srt"
            if not cand.is_file():
                raise FileNotFoundError(
                    f"Đã bật --skip-ocr nhưng không tìm thấy zh_hardsub_raw.srt (từ OCR thật) trong {cand.parent}. "
                    "TUYỆT ĐỐI không dùng zh_bilibili_raw.srt thay thế — hãy bỏ --skip-ocr để chạy OCR thật trên khung hình!"
                )
            local_srt = cand
            push_scp(endpoints, local_srt, f"/workspace/run/{pl}/02/zh_hardsub_raw.srt")
            prep_cmd = (
                f"(test -s /workspace/run/{pl}/00/source_norm.mp4 || python3 -u /workspace/scripts/step1_normalize.py {raw_input_arg} /workspace/run/{pl}/00 --encoder hevc_nvenc) && "
                f"(test -s /workspace/run/{pl}/01/blur_config.json || python3 -u /workspace/scripts/step2_prepare_blur_and_grids.py /workspace/run/{pl}/00/source_norm.mp4 /workspace/run/{pl}/01) && "
                f"(test -s /workspace/run/{pl}/02/vocals_48k_mono.flac -a -s /workspace/run/{pl}/02/instrumental_48k.flac || python3 -u /workspace/scripts/vast_step3_separate.py /workspace/run/{pl}/00/source_norm.mp4 /workspace/run/{pl}/02) && "
                f"python3 -u /workspace/scripts/step3_sync_and_gender.py /workspace/run/{pl}/02/zh_hardsub_raw.srt /workspace/run/{pl}/02/vocals_48k_mono.flac /workspace/run/{pl}/02 --video /workspace/run/{pl}/00/source_norm.mp4 && "
                f"python3 -u /workspace/scripts/prepare_step45_batches.py /workspace/run/{pl}/02/zh_master_synced.srt --video /workspace/run/{pl}/00/source_norm.mp4 --out-dir /workspace/run/{pl}/01/overlap_grids_meta --grid-dir /workspace/run/{pl}/01/overlap_grids"
            )
        else:
            ocr_step = (
                f"python3 -u /workspace/scripts/step3_vsf_ocr.py /workspace/run/{pl}/00/source_norm.mp4 /workspace/run/{pl}/02 --blur-config /workspace/run/{pl}/01/blur_config.json --vocals /workspace/run/{pl}/02/vocals_48k_mono.flac"
            )
            prep_cmd = (
                f"(test -s /workspace/run/{pl}/00/source_norm.mp4 || python3 -u /workspace/scripts/step1_normalize.py {raw_input_arg} /workspace/run/{pl}/00 --encoder hevc_nvenc) && "
                f"(test -s /workspace/run/{pl}/01/blur_config.json || python3 -u /workspace/scripts/step2_prepare_blur_and_grids.py /workspace/run/{pl}/00/source_norm.mp4 /workspace/run/{pl}/01) && "
                f"(test -s /workspace/run/{pl}/02/vocals_48k_mono.flac -a -s /workspace/run/{pl}/02/instrumental_48k.flac || python3 -u /workspace/scripts/vast_step3_separate.py /workspace/run/{pl}/00/source_norm.mp4 /workspace/run/{pl}/02) && "
                f"{ocr_step} && "
                f"python3 -u /workspace/scripts/step3_sync_and_gender.py /workspace/run/{pl}/02/zh_hardsub_raw.srt /workspace/run/{pl}/02/vocals_48k_mono.flac /workspace/run/{pl}/02 --video /workspace/run/{pl}/00/source_norm.mp4 && "
                f"python3 -u /workspace/scripts/prepare_step45_batches.py /workspace/run/{pl}/02/zh_master_synced.srt --video /workspace/run/{pl}/00/source_norm.mp4 --out-dir /workspace/run/{pl}/01/overlap_grids_meta --grid-dir /workspace/run/{pl}/01/overlap_grids"
            )
        launch_remote(endpoints, f"{pl}_prep", prep_cmd)

        # Prefetch nền P_{k+1}.tar trong lúc GPU đang xử lý P_k (tiết kiệm thời gian chờ tải giữa các phần)
        if idx_p + 1 < len(parts) and bridge_root:
            next_part = parts[idx_p + 1]
            next_pl = next_part.lower()
            next_gd_tar = f"gdrive:MT-Video/Download/{series_dir.name}/{next_part}.tar"
            prefetch_sh = (
                f"if [ ! -d /workspace/run/{next_pl}/raw_dir ]; then "
                f"  FREE_GB=$(df -BG /workspace | awk 'NR==2{{gsub(/G/,\"\",$4); print $4}}'); "
                f"  if [ \"${{FREE_GB:-0}}\" -ge 20 ] && rclone lsf '{next_gd_tar}' >/dev/null 2>&1; then "
                f"    mkdir -p /workspace/run/{next_pl} && "
                f"    rm -rf /workspace/run/{next_pl}/raw_dir._tmp /workspace/run/{next_pl}/raw.tar.part && "
                f"    setsid -f bash -c \""
                f"      rclone copyto '{next_gd_tar}' '/workspace/run/{next_pl}/raw.tar.part' --transfers 8 --drive-chunk-size 128M --retries 5 && "
                f"      mkdir -p /workspace/run/{next_pl}/raw_dir._tmp && "
                f"      tar -xf /workspace/run/{next_pl}/raw.tar.part -C /workspace/run/{next_pl}/raw_dir._tmp && "
                f"      mv /workspace/run/{next_pl}/raw_dir._tmp /workspace/run/{next_pl}/raw_dir && "
                f"      rm -f /workspace/run/{next_pl}/raw.tar.part"
                f"    \" </dev/null >/workspace/run/{next_pl}_prefetch.log 2>&1; "
                f"  fi; "
                f"fi"
            )
            try:
                ssh_run(endpoints, prefetch_sh, timeout=30, tries=2)
                print(f"[PREFETCH-NEXT] Checking/starting background prefetch for {next_part}.tar", flush=True)
            except Exception:
                pass

        wait_remote(endpoints, f"{pl}_prep", poll_sec=20)

        # Đẩy thẳng toàn bộ Bước 1-2-3 từ GPU lên thư mục dự án trên Google Drive (tốc độ datacenter)
        if bridge_root:
            gd_part = f"gdrive:MT-Video/projects/{series_dir.name}/{part}"
            print(f"[GPU->DRIVE] Đang đồng bộ {part} Bước 1-3 thẳng lên {gd_part} ...", flush=True)
            ssh_run(
                endpoints,
                (
                    f"rclone copy '/workspace/run/{pl}/00' '{gd_part}/00_buoc1_chuan_hoa' --transfers 8 --drive-chunk-size 128M --retries 5 && "
                    f"rclone copy '/workspace/run/{pl}/01' '{gd_part}/01_buoc2_nhan_vat_va_khung_blur' --transfers 8 --drive-chunk-size 128M --retries 5 && "
                    f"rclone copy '/workspace/run/{pl}/02' '{gd_part}/02_buoc3_hardsub_va_am_thanh' --exclude 'hardsub_grids/**' --transfers 8 --drive-chunk-size 128M --retries 5"
                ),
                timeout=900,
            )
            print(f"[GPU->DRIVE-OK] Đã lưu xong Bước 1-3 {part} lên Drive.", flush=True)

        # Chỉ tải file nặng về local nếu tắt chế độ Drive-First (--keep-local-heavy)
        if not drive_first:
            pull_smart(endpoints, f"/workspace/run/{pl}/00/source_norm.mp4", p_dir / "00_buoc1_chuan_hoa" / "source_norm.mp4", bridge_root, f"{series_dir.name}/{pl}/source_norm.mp4")
            pull_smart(endpoints, f"/workspace/run/{pl}/02/vocals_48k_mono.flac", p_dir / "02_buoc3_hardsub_va_am_thanh" / "vocals_48k_mono.flac", bridge_root, f"{series_dir.name}/{pl}/vocals_48k_mono.flac")
            pull_smart(endpoints, f"/workspace/run/{pl}/02/instrumental_48k.flac", p_dir / "02_buoc3_hardsub_va_am_thanh" / "instrumental_48k.flac", bridge_root, f"{series_dir.name}/{pl}/instrumental_48k.flac")
        else:
            print(f"[DRIVE-FIRST] Bỏ qua tải 3 file nặng (~2.8 GB) về máy nhà; chỉ kéo ~15 MB cho Bước 4.", flush=True)

        for rp, lp in [
            (f"/workspace/run/{pl}/00/norm_report.json", p_dir / "00_buoc1_chuan_hoa" / "norm_report.json"),
            (f"/workspace/run/{pl}/01/blur_config.json", p_dir / "01_buoc2_nhan_vat_va_khung_blur" / "blur_config.json"),
            (f"/workspace/run/{pl}/02/zh_hardsub_raw.srt", p_dir / "02_buoc3_hardsub_va_am_thanh" / "zh_hardsub_raw.srt"),
            (f"/workspace/run/{pl}/02/zh_master_synced.srt", p_dir / "02_buoc3_hardsub_va_am_thanh" / "zh_master_synced.srt"),
            (f"/workspace/run/{pl}/02/voice_profile.json", p_dir / "02_buoc3_hardsub_va_am_thanh" / "voice_profile.json"),
            (f"/workspace/run/{pl}/02/missing_speech_gaps.json", p_dir / "02_buoc3_hardsub_va_am_thanh" / "missing_speech_gaps.json"),
            (f"/workspace/run/{pl}/02/vocal_sync_audit.json", p_dir / "02_buoc3_hardsub_va_am_thanh" / "vocal_sync_audit.json"),
        ]:
            if (not review_prep) or ssh_run(endpoints, f"test -s {rp} && echo OK || true", timeout=20, tries=2).strip() == "OK":
                pull_scp(endpoints, rp, lp)
        for rp, lp in [
            (f"/workspace/run/{pl}/01/blur_truoc_sau.jpg", p_dir / "01_buoc2_nhan_vat_va_khung_blur" / "blur_truoc_sau.jpg"),
            (f"/workspace/run/{pl}/01/blur_lowest_sub.jpg", p_dir / "01_buoc2_nhan_vat_va_khung_blur" / "blur_lowest_sub.jpg"),
            (f"/workspace/run/{pl}/02/ocr_audit.json", p_dir / "02_buoc3_hardsub_va_am_thanh" / "ocr_audit.json"),
            (f"/workspace/run/{pl}/02/hardsub_events.json", p_dir / "02_buoc3_hardsub_va_am_thanh" / "hardsub_events.json"),
        ]:
            if ssh_run(endpoints, f"test -s {rp} && echo OK || true", timeout=20, tries=2).strip() == "OK":
                pull_scp(endpoints, rp, lp)
        if ssh_run(endpoints, f"test -s /workspace/run/{pl}/02/blur_extremes_check.jpg && echo OK || true", timeout=20, tries=2).strip() == "OK":
            pull_scp(endpoints, f"/workspace/run/{pl}/02/blur_extremes_check.jpg", p_dir / "02_buoc3_hardsub_va_am_thanh" / "blur_extremes_check.jpg")
        # Tar & pull contact grids để tiết kiệm số lần mở ssh (giải nén bằng tarfile Python để an toàn mọi ký tự UTF-8 trên Windows)
        ssh_run(endpoints, f"tar -cf /workspace/run/{pl}/grids.tar -C /workspace/run/{pl}/01 grids")
        tar_local = p_dir / "01_buoc2_nhan_vat_va_khung_blur" / "grids.tar"
        pull_scp(endpoints, f"/workspace/run/{pl}/grids.tar", tar_local)
        with tarfile.open(tar_local, "r") as tf:
            tf.extractall(p_dir / "01_buoc2_nhan_vat_va_khung_blur")
        tar_local.unlink(missing_ok=True)
        has_og = ssh_run(endpoints, f"test -d /workspace/run/{pl}/01/overlap_grids && ls -A /workspace/run/{pl}/01/overlap_grids | head -n 1 || true", timeout=20, tries=2).strip()
        if has_og:
            ssh_run(endpoints, f"tar -cf /workspace/run/{pl}/overlap_grids.tar -C /workspace/run/{pl}/01 overlap_grids")
            og_tar = p_dir / "01_buoc2_nhan_vat_va_khung_blur" / "overlap_grids.tar"
            pull_scp(endpoints, f"/workspace/run/{pl}/overlap_grids.tar", og_tar)
            with tarfile.open(og_tar, "r") as tf:
                tf.extractall(p_dir / "01_buoc2_nhan_vat_va_khung_blur")
            og_tar.unlink(missing_ok=True)
        has_lc = ssh_run(endpoints, f"test -d /workspace/run/{pl}/02/low_conf_strips && ls -A /workspace/run/{pl}/02/low_conf_strips | head -n 1 || true", timeout=20, tries=2).strip()
        if has_lc:
            lc_local_dir = p_dir / "02_buoc3_hardsub_va_am_thanh" / "low_conf_strips"
            if lc_local_dir.exists():
                import shutil as _shutil
                _shutil.rmtree(lc_local_dir, ignore_errors=True)
            ssh_run(endpoints, f"tar -cf /workspace/run/{pl}/low_conf_strips.tar -C /workspace/run/{pl}/02 low_conf_strips")
            lc_tar = p_dir / "02_buoc3_hardsub_va_am_thanh" / "low_conf_strips.tar"
            pull_scp(endpoints, f"/workspace/run/{pl}/low_conf_strips.tar", lc_tar)
            with tarfile.open(lc_tar, "r") as tf:
                tf.extractall(p_dir / "02_buoc3_hardsub_va_am_thanh")
            lc_tar.unlink(missing_ok=True)
        # Giữ LRU cache NVMe /workspace/cache_norm/{ckey}/ để chuyển sang R3/C3 trên cùng máy ấm không phải tải lại
        ckey = cache_key_from_drive_path(f"projects/{series_dir.name}/{part}/")
        cache_save_sh = (
            "mkdir -p /workspace/cache_norm && "
            "while [ \"$(df -BG /workspace | awk 'NR==2{gsub(/G/,\"\",$4); print $4}')\" -lt 15 ]; do "
            "  OLD=$(ls -1tr /workspace/cache_norm 2>/dev/null | head -n 1); "
            "  [ -z \"$OLD\" ] && break; "
            "  rm -rf \"/workspace/cache_norm/$OLD\"; "
            "done; "
            "FREE_GB=$(df -BG /workspace | awk 'NR==2{gsub(/G/,\"\",$4); print $4}'); "
            f"if [ \"${{FREE_GB:-0}}\" -ge 12 ]; then "
            f"  mkdir -p /workspace/cache_norm/{ckey} && "
            f"  ([ -s /workspace/run/{pl}/00/source_norm.mp4 ] && mv -f /workspace/run/{pl}/00/source_norm.mp4 /workspace/cache_norm/{ckey}/source_norm.mp4 || true) && "
            f"  ([ -s /workspace/run/{pl}/02/vocals_48k_mono.flac ] && mv -f /workspace/run/{pl}/02/vocals_48k_mono.flac /workspace/cache_norm/{ckey}/vocals_48k_mono.flac || true) && "
            f"  ([ -s /workspace/run/{pl}/02/instrumental_48k.flac ] && mv -f /workspace/run/{pl}/02/instrumental_48k.flac /workspace/cache_norm/{ckey}/instrumental_48k.flac || true) && "
            f"  echo CACHED_{ckey}; "
            "fi; "
            f"rm -rf /workspace/run/{pl}"
        )
        c_out = ssh_run(endpoints, cache_save_sh, timeout=60, tries=2).strip()
        if f"CACHED_{ckey}" in c_out:
            print(f"[NVME-CACHE-SAVED] /workspace/cache_norm/{ckey}/", flush=True)
        print(f"[PART-PREP-READY] {part} -> {p_dir}", flush=True)


def run_step5_mode(
    endpoints: list[tuple[str, int]],
    series_dir: Path,
    parts: list[str],
    slug: str,
    langs: str,
    vi_voice: str,
    en_voice: str,
    bridge_root: str | None,
    pull_final_video: bool = False,
    no_rotate_copy: bool = True,
    no_drive_mp4: bool = False,
) -> None:
    """Bước 5 trên GPU: VieNeu Ngọc Huyền + NeuTTS-2E emily Cách A + hevc_nvenc + watermark 15% + Drive-First."""
    step5_bundle: list[tuple[Path, str]] = [
        (ROOT / "scripts" / "vast_step5_dub_and_render.py", "/workspace/scripts/vast_step5_dub_and_render.py"),
        (ROOT / "scripts" / "neutts2e_batch.py", "/workspace/scripts/neutts2e_batch.py"),
        (ROOT / "scripts" / "gpu_sharpen_blur_render.py", "/workspace/scripts/gpu_sharpen_blur_render.py"),
        (ROOT / "branding" / "MT_Reel_Strip_Watermark.png", "/workspace/branding/MT_Reel_Strip_Watermark.png"),
    ]
    push_bundle_if_changed(endpoints, step5_bundle)

    lang_list = [x.strip() for x in langs.split(",") if x.strip()]
    for part in parts:
        pl = part.lower()
        p_dir = series_dir / part
        clean_slug = re.sub(rf"_{re.escape(part)}$", "", slug, flags=re.IGNORECASE)
        stem = f"{clean_slug}_{part}"
        ssh_run(endpoints, f"mkdir -p /workspace/run/{pl}/out /workspace/run/{pl}/step3")

        part_bundle: list[tuple[Path, str]] = []
        blur_cfg_local = p_dir / "01_buoc2_nhan_vat_va_khung_blur" / "blur_config.json"
        part_bundle.append((blur_cfg_local, f"/workspace/run/{pl}/blur_config.json"))
        try:
            import json as _json
            _bcfg = _json.loads(blur_cfg_local.read_text(encoding="utf-8"))
            for _oc in (_bcfg.get("overlay_cards") or []) + (_bcfg.get("delogo_masks") or []):
                _cp = Path(_oc["path"])
                if not _cp.is_absolute():
                    _cp = blur_cfg_local.parent / _cp
                if _cp.is_file():
                    part_bundle.append((_cp, f"/workspace/run/{pl}/{_cp.name}"))
        except Exception:
            pass
        part_bundle.append((p_dir / "03_buoc4_ban_dich_da_ngon_ngu" / "role_lines.json", f"/workspace/run/{pl}/role_lines.json"))
        hb_events_local = p_dir / "02_buoc3_hardsub_va_am_thanh" / "hardsub_events.json"
        zh_raw_local = p_dir / "02_buoc3_hardsub_va_am_thanh" / "zh_hardsub_raw.srt"
        hb_flags = ""
        if hb_events_local.is_file():
            part_bundle.append((hb_events_local, f"/workspace/run/{pl}/step3/hardsub_events.json"))
            hb_flags += f" --hardsub-events /workspace/run/{pl}/step3/hardsub_events.json"
        if zh_raw_local.is_file():
            part_bundle.append((zh_raw_local, f"/workspace/run/{pl}/step3/zh_hardsub_raw.srt"))
            hb_flags += f" --hardsub-gate-srt /workspace/run/{pl}/step3/zh_hardsub_raw.srt"
        push_bundle_if_changed(endpoints, part_bundle)

        ckey = cache_key_from_drive_path(f"projects/{series_dir.name}/{part}/")
        gd_part = f"gdrive:MT-Video/projects/{series_dir.name}/{part}" if bridge_root else None
        for fname, gd_sub, local_sub, remote_dst, br_sub in [
            (
                "vocals_48k_mono.flac",
                f"{gd_part}/02_buoc3_hardsub_va_am_thanh/vocals_48k_mono.flac" if gd_part else None,
                p_dir / "02_buoc3_hardsub_va_am_thanh" / "vocals_48k_mono.flac",
                f"/workspace/run/{pl}/step3/vocals_48k_mono.flac",
                f"{series_dir.name}/{pl}/vocals_48k_mono.flac",
            ),
            (
                "instrumental_48k.flac",
                f"{gd_part}/02_buoc3_hardsub_va_am_thanh/instrumental_48k.flac" if gd_part else None,
                p_dir / "02_buoc3_hardsub_va_am_thanh" / "instrumental_48k.flac",
                f"/workspace/run/{pl}/step3/instrumental_48k.flac",
                f"{series_dir.name}/{pl}/instrumental_48k.flac",
            ),
            (
                "source_norm.mp4",
                f"{gd_part}/00_buoc1_chuan_hoa/source_norm.mp4" if gd_part else None,
                p_dir / "00_buoc1_chuan_hoa" / "source_norm.mp4",
                f"/workspace/run/{pl}/source_norm.mp4",
                f"{series_dir.name}/{pl}/source_norm.mp4",
            ),
        ]:
            cached_p = f"/workspace/cache_norm/{ckey}/{fname}"
            hit = ssh_run(
                endpoints,
                f"test -s '{cached_p}' && ln -f '{cached_p}' '{remote_dst}' && echo HIT || echo MISS",
                timeout=20, tries=2,
            ).strip()
            if "HIT" in hit:
                print(f"[NVME-CACHE-HIT] {part}/{fname} (0.0s)", flush=True)
            else:
                _gpu_pull_from_drive_or_push(endpoints, gd_sub, local_sub, remote_dst, bridge_root, br_sub)

        rot_flag = "--no-rotate-copy" if no_rotate_copy else ""
        cmd = (
            f"python3 -u /workspace/scripts/vast_step5_dub_and_render.py "
            f"/workspace/run/{pl}/source_norm.mp4 "
            f"/workspace/run/{pl}/step3/vocals_48k_mono.flac "
            f"/workspace/run/{pl}/step3/instrumental_48k.flac "
            f"/workspace/run/{pl}/role_lines.json "
            f"/workspace/run/{pl}/blur_config.json "
            f"/workspace/run/{pl}/out "
            f"--name {stem}.mp4 --langs {langs} --vi-voice '{vi_voice}' --en-voice '{en_voice}' "
            f"--bgm-duck 0.0 --orig-keep 0.0 --orig-floor 0.0 --no-level-bgm --room-tone-db -90 --match-orig-voice --voice-mult 1.25 --master-gain 1.0 "
            f"--watermark /workspace/branding/MT_Reel_Strip_Watermark.png --no-blur --wm-y-offset -160 {rot_flag}{hb_flags}"
        ).strip()
        launch_remote(endpoints, f"{pl}_step5", cmd)
        wait_remote(endpoints, f"{pl}_step5", poll_sec=20)

        out_local = p_dir / "04_buoc5_thanh_pham_youtube"
        if bridge_root:
            gd_out = f"gdrive:MT-Video/projects/{series_dir.name}/{part}/04_buoc5_thanh_pham_youtube"
            excl = " --exclude '*.mp4'" if no_drive_mp4 else ""
            print(f"[GPU->DRIVE] Đang đẩy thành phẩm {part} lên {gd_out}{' (bỏ qua .mp4 lẻ)' if no_drive_mp4 else ''} ...", flush=True)
            ssh_run(
                endpoints,
                f"rclone copy '/workspace/run/{pl}/out' '{gd_out}'{excl} --transfers 8 --drive-chunk-size 128M --retries 5",
                timeout=900,
            )
            # Đồng bộ thêm bản dịch Bước 4 & YouTube SEO từ local lên Drive nếu có
            step4_local = p_dir / "03_buoc4_ban_dich_da_ngon_ngu"
            if step4_local.is_dir():
                subprocess.run(["rclone", "copy", str(step4_local), f"{gd_part}/03_buoc4_ban_dich_da_ngon_ngu", "--transfers", "8"], check=False, creationflags=_NO_WIN)
            seo_local = out_local / "youtube_seo"
            if seo_local.is_dir():
                subprocess.run(["rclone", "copy", str(seo_local), f"{gd_out}/youtube_seo", "--transfers", "8"], check=False, creationflags=_NO_WIN)
            print(f"[GPU->DRIVE-OK] Thành phẩm {part} đã sẵn sàng trên Google Drive!", flush=True)

        if pull_final_video:
            pull_smart(endpoints, f"/workspace/run/{pl}/out/{stem}.mp4", out_local / f"{stem}.mp4", bridge_root, f"{series_dir.name}/{pl}/{stem}.mp4")
            rot_check = ssh_run(endpoints, f"test -f /workspace/run/{pl}/out/{stem}_xoay_ngang.mp4 && echo YES || echo NO", timeout=20, tries=2).strip()
            if "YES" in rot_check:
                pull_smart(endpoints, f"/workspace/run/{pl}/out/{stem}_xoay_ngang.mp4", out_local / f"{stem}_xoay_ngang.mp4", bridge_root, f"{series_dir.name}/{pl}/{stem}_xoay_ngang.mp4")
            for lg in lang_list:
                pull_smart(endpoints, f"/workspace/run/{pl}/out/{stem}.{lg}.m4a", out_local / f"{stem}.{lg}.m4a", bridge_root, f"{series_dir.name}/{pl}/{stem}.{lg}.m4a")
        else:
            print(f"[DRIVE-FIRST] Thành phẩm video/audio lưu thẳng trên Drive, bỏ qua tải ~1.8 GB về máy nhà.", flush=True)

        for lg in ("vi", "en", "ja", "ko", "es"):
            rp_sub = f"/workspace/run/{pl}/out/subtitles/{stem}.{lg}.srt"
            if ssh_run(endpoints, f"test -s {rp_sub} && echo OK || true", timeout=20, tries=2).strip() == "OK":
                pull_scp(endpoints, rp_sub, out_local / "subtitles" / f"{stem}.{lg}.srt")
        # Giữ LRU cache NVMe /workspace/cache_norm/{ckey}/ để chuyển sang R3/C3 trên cùng máy ấm không phải tải lại
        ckey = cache_key_from_drive_path(f"projects/{series_dir.name}/{part}/")
        cache_save_sh = (
            "mkdir -p /workspace/cache_norm && "
            "while [ \"$(df -BG /workspace | awk 'NR==2{gsub(/G/,\"\",$4); print $4}')\" -lt 15 ]; do "
            "  OLD=$(ls -1tr /workspace/cache_norm 2>/dev/null | head -n 1); "
            "  [ -z \"$OLD\" ] && break; "
            "  rm -rf \"/workspace/cache_norm/$OLD\"; "
            "done; "
            "FREE_GB=$(df -BG /workspace | awk 'NR==2{gsub(/G/,\"\",$4); print $4}'); "
            f"if [ \"${{FREE_GB:-0}}\" -ge 12 ]; then "
            f"  mkdir -p /workspace/cache_norm/{ckey} && "
            f"  ([ -s /workspace/run/{pl}/00/source_norm.mp4 ] && mv -f /workspace/run/{pl}/00/source_norm.mp4 /workspace/cache_norm/{ckey}/source_norm.mp4 || true) && "
            f"  ([ -s /workspace/run/{pl}/02/vocals_48k_mono.flac ] && mv -f /workspace/run/{pl}/02/vocals_48k_mono.flac /workspace/cache_norm/{ckey}/vocals_48k_mono.flac || true) && "
            f"  ([ -s /workspace/run/{pl}/02/instrumental_48k.flac ] && mv -f /workspace/run/{pl}/02/instrumental_48k.flac /workspace/cache_norm/{ckey}/instrumental_48k.flac || true) && "
            f"  echo CACHED_{ckey}; "
            "fi; "
            f"rm -rf /workspace/run/{pl}"
        )
        c_out = ssh_run(endpoints, cache_save_sh, timeout=60, tries=2).strip()
        if f"CACHED_{ckey}" in c_out:
            print(f"[NVME-CACHE-SAVED] /workspace/cache_norm/{ckey}/", flush=True)
        print(f"[PART-PREP-READY] {part} -> {p_dir}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Điều phối GPU Vast.ai tổng quát (Bước 1–3 hoặc Bước 5) + Drive-First")
    ap.add_argument("--series", required=True, help="Tên thư mục trong projects/ (vd 002_...) hoặc đường dẫn đầy đủ")
    ap.add_argument("--parts", nargs="+", default=["P1", "P2"], help="Các phần cần chạy (mặc định P1 P2)")
    ap.add_argument("--slug", default="", help="Tiền tố file thành phẩm không dấu (tự lấy theo hậu tố --series nếu bỏ trống)")
    ap.add_argument("--mode", choices=["prep", "step5"], default="step5", help="'prep'=Bước 1-2-3 GPU; 'step5'=Lồng tiếng & Render GPU")
    ap.add_argument("--langs", default="vi", help="Các ngôn ngữ lồng tiếng (mặc định: vi)")
    ap.add_argument("--vi-voice", default="Ngọc Huyền")
    ap.add_argument("--en-voice", default="emily")
    ap.add_argument("--instance", type=int, required=True)
    ap.add_argument("--offer-id", type=int, default=0, help="Offer ID de tu dong ghi Blacklist neu fail NVENC")
    ap.add_argument("--gpu-name", default="", help="Ten GPU de ghi kem Blacklist neu fail NVENC")
    ap.add_argument("--host", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--alt-host", default="")
    ap.add_argument("--alt-port", type=int, default=0)
    ap.add_argument("--no-gdrive-bridge", action="store_true", help="Tắt cầu nối rclone Drive, chỉ dùng scp chunked")
    ap.add_argument("--keep-local-heavy", action="store_true", help="Tải cả file nặng Bước 1-3 về máy local (mặc định Drive-First chỉ tải ~15 MB)")
    ap.add_argument("--pull-final-video", action="store_true", help="Tải video/audio thành phẩm Bước 5 về máy local (mặc định chỉ lưu trên Drive)")
    ap.add_argument("--no-drive-mp4", action="store_true", help="Không đẩy file .mp4 từng phần lẻ lên Drive ở Bước 5 (chỉ đẩy .m4a/.srt, dùng khi sẽ ghép nhiều phần trước khi đẩy bản tổng)")
    ap.add_argument("--with-rotate-copy", action="store_true", help="Tạo thêm bản _xoay_ngang.mp4 ở Bước 5 (mặc định tắt)")
    ap.add_argument("--no-rotate-copy", action="store_true", help="Không tạo bản _xoay_ngang.mp4 ở Bước 5 (mặc định)")
    ap.add_argument("--skip-ocr", action="store_true", help="Chỉ bỏ qua OCR khi đã có sẵn zh_hardsub_raw.srt từ lần chạy OCR thật trước đó (không dùng zh_bilibili_raw.srt)")
    ap.add_argument("--reuse-drive-media", action="store_true", help="Tái sử dụng source_norm.mp4 + vocals/instrumental FLAC đã có sẵn trên Drive để chạy lại riêng OCR/VAD nhanh")
    ap.add_argument("--review-prep", action="store_true", help="Chế độ chuẩn bị cho Review Phim (chỉ Norm + Grids + OCR, bỏ qua tách âm BandIt/VAD để tiết kiệm GPU)")
    ap.add_argument("--wait-drive-tar", type=int, default=0, help="Số giây tối đa chờ file <part>.tar cuốn chiếu lên Drive trước khi xử lý")
    ap.add_argument("--ocr-engine", choices=["vsf"], default="vsf", help="Engine OCR hardsub: 'vsf' (100% GPU PyNvVideoCodec NVDEC + RapidOCR CUDA)")
    ap.add_argument("--destroy-mode", choices=["always", "on-error", "on-success", "never"], default="on-success")
    args = ap.parse_args()

    series_dir = Path(args.series) if Path(args.series).is_absolute() else (ROOT / "projects" / args.series)
    slug = _derive_slug(series_dir, args.slug)
    endpoints = [(args.host, args.port)]
    if args.alt_host and args.alt_port:
        endpoints.append((args.alt_host, args.alt_port))

    bridge_root: str | None = None
    succeeded = False
    try:
        need_neutts = (args.mode == "step5") and ("en" in [x.strip() for x in args.langs.split(",")])
        if need_neutts:
            hf_tok = _read_hf_token()
            if not hf_tok:
                raise RuntimeError("Thiếu HF_TOKEN trong .env để tải NeuTTS-2E!")
            _ssh_pipe_secret(endpoints, hf_tok + "\n", "/root/.cache/huggingface/token")

        if not args.no_gdrive_bridge:
            rc_conf = _find_rclone_conf()
            if rc_conf is not None:
                _ssh_pipe_secret(endpoints, rc_conf.read_text(encoding="utf-8"), "/root/.config/rclone/rclone.conf")
                bridge_root = "gdrive:MT-Video/_gpu_bridge"
                print("[BRIDGE-ON] Configured rclone Drive bridge on GPU cleanly", flush=True)

        setup_remote_env(endpoints, mode=args.mode, need_neutts=need_neutts, review_prep=args.review_prep)

        if args.mode == "prep":
            run_prep_mode(endpoints, series_dir, args.parts, bridge_root, drive_first=not args.keep_local_heavy, skip_ocr=args.skip_ocr, ocr_engine=args.ocr_engine, reuse_drive_media=args.reuse_drive_media, review_prep=args.review_prep, wait_drive_tar=int(args.wait_drive_tar or 0))
        else:
            run_step5_mode(endpoints, series_dir, args.parts, slug, args.langs, args.vi_voice, args.en_voice, bridge_root, pull_final_video=args.pull_final_video, no_rotate_copy=not args.with_rotate_copy, no_drive_mp4=args.no_drive_mp4)

        succeeded = True
        print("[ALL-GPU-WORK-DONE]", flush=True)
        return 0
    except Exception as exc:
        if is_bad_nvenc_error(str(exc)):
            bl_oid = int(args.offer_id or 0)
            bl_gpu = str(args.gpu_name or "")
            if not bl_oid or not bl_gpu:
                try:
                    info = next((x for x in list_instances() if int(x.get("id", 0)) == int(args.instance)), {})
                    bl_oid = bl_oid or int(info.get("ask_contract_id") or info.get("bundle_id") or 0)
                    bl_gpu = bl_gpu or str(info.get("gpu_name") or "Unknown GPU")
                except Exception:
                    pass
            if bl_oid:
                blacklist_offer(bl_oid, bl_gpu, f"Fail NVENC trong run_p1_p2_gpu (instance `{args.instance}`): {str(exc)[:180]}")
        raise
    finally:
        keep_warm = succeeded and (args.destroy_mode in ("on-error", "never"))
        if keep_warm:
            alt_str = f" alt_host={args.alt_host} alt_port={args.alt_port}" if (args.alt_host and args.alt_port) else ""
            print(f"[KEEP-GPU-ENDPOINT] instance={args.instance} host={args.host} port={args.port}{alt_str}", flush=True)
        else:
            # Dọn bí mật trên GPU & xóa cache bridge tạm trước khi hủy máy
            try:
                ssh_run(endpoints, "rm -f /root/.cache/huggingface/token /root/.config/rclone/rclone.conf", timeout=20, tries=2)
            except Exception:
                pass
        if bridge_root and succeeded and not keep_warm:
            try:
                subprocess.run(["rclone", "purge", f"{bridge_root}/{series_dir.name}"], capture_output=True, timeout=60, creationflags=_NO_WIN)
            except Exception:
                pass
        if (
            args.destroy_mode == "always"
            or (args.destroy_mode == "on-error" and not succeeded)
            or (args.destroy_mode == "on-success" and succeeded)
        ):
            try:
                alive = [x["id"] for x in list_instances() if int(x["id"]) == int(args.instance)]
                if alive:
                    destroy_instance(args.instance)
            except Exception as exc:
                print(f"[GPU-GUARD] Cleanup err: {exc}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
