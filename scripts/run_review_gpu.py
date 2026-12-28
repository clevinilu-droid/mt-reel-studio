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
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from vast_guard import VAST_EXE, _is_dual_nvenc, _load_gpu_notes, destroy_instance, find_gpu_offers, get_vast_key, list_instances

ROOT = Path(__file__).resolve().parent.parent
_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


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
    appdata = os.environ.get("APPDATA")
    if appdata:
        cand = Path(appdata) / "rclone" / "rclone.conf"
        if cand.is_file():
            return cand
    out = subprocess.check_output(["rclone", "config", "file"], text=True, timeout=10, creationflags=_NO_WIN)
    for ln in out.splitlines():
        p = Path(ln.strip())
        if p.is_file() and p.name.endswith(".conf"):
            return p
    raise FileNotFoundError("Không tìm thấy rclone.conf")


def _mk_ssh(ep: tuple[str, int]) -> list[str]:
    return [
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=20",
        "-p", str(ep[1]), f"root@{ep[0]}",
    ]


def _mk_scp(ep: tuple[str, int]) -> list[str]:
    return [
        "scp", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4",
        "-P", str(ep[1]),
    ]


def _ssh_run(endpoints: list[tuple[str, int]], cmd: str, timeout: int = 180, tries: int = 6) -> str:
    last_err = ""
    for a in range(tries):
        ep = endpoints[a % len(endpoints)]
        try:
            r = subprocess.run([*_mk_ssh(ep), cmd], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout, creationflags=_NO_WIN)
            if r.returncode == 0:
                return r.stdout
            last_err = (r.stderr or r.stdout or "").strip()[:240]
        except subprocess.TimeoutExpired:
            last_err = f"TimeoutExpired({timeout}s)"
        time.sleep(min(8, 2 * (a + 1)))
    raise RuntimeError(f"SSH failed: {last_err}")


def _ssh_pipe_secret(endpoints: list[tuple[str, int]], text: str, remote_path: str) -> None:
    parent = str(Path(remote_path).parent).replace("\\", "/")
    payload = text.replace("\r\n", "\n").encode("utf-8")
    for a in range(5):
        ep = endpoints[a % len(endpoints)]
        r = subprocess.run(
            [*_mk_ssh(ep), f"mkdir -p {parent} && cat > {remote_path} && chmod 600 {remote_path}"],
            input=payload,
            capture_output=True,
            timeout=30,
            creationflags=_NO_WIN,
        )
        if r.returncode == 0:
            return
        time.sleep(2)
    raise RuntimeError(f"Không thể ghi {remote_path}")


def _push_file(endpoints: list[tuple[str, int]], local_p: Path, remote_p: str) -> None:
    parent = shlex.quote(str(Path(remote_p).parent).replace("\\", "/"))
    dst = shlex.quote(remote_p)
    for a in range(5):
        ep = endpoints[a % len(endpoints)]
        with local_p.open("rb") as f:
            r = subprocess.run(
                [*_mk_ssh(ep), f"mkdir -p {parent} && cat > {dst}"],
                stdin=f,
                capture_output=True,
                timeout=180,
                creationflags=_NO_WIN,
            )
        if r.returncode == 0:
            print(f"[PUSH] {local_p.name} -> {remote_p}", flush=True)
            return
        time.sleep(2)
    raise RuntimeError(f"SSH push failed: {local_p}")


def _remote_file_sizes(endpoints: list[tuple[str, int]], remote_paths: list[str]) -> dict[str, int]:
    """Lấy kích thước các file tĩnh trên GPU trong 1 lệnh SSH để bỏ qua push trùng lặp."""
    if not remote_paths:
        return {}
    quoted = " ".join(shlex.quote(p) for p in remote_paths)
    try:
        out = _ssh_run(endpoints, f"stat -c '%s %n' {quoted} 2>/dev/null || true", timeout=20, tries=2)
    except Exception:
        return {}
    sizes: dict[str, int] = {}
    for ln in out.splitlines():
        parts = ln.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].isdigit():
            sizes[parts[1].strip()] = int(parts[0])
    return sizes


def _push_file_if_changed(
    endpoints: list[tuple[str, int]],
    local_p: Path,
    remote_p: str,
    remote_sizes: dict[str, int],
) -> None:
    """Chỉ đẩy file lên GPU nếu chưa có hoặc khác kích thước."""
    if remote_sizes.get(remote_p) == local_p.stat().st_size:
        print(f"[CACHE-HIT-ASSET] {local_p.name} -> {remote_p}", flush=True)
        return
    _push_file(endpoints, local_p, remote_p)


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


def _wait_ssh_ready(inst_id: int, max_wait_s: int = 260) -> list[tuple[str, int]]:
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        for inst in list_instances():
            if int(inst.get("id", 0)) != inst_id:
                continue
            status = str(inst.get("actual_status") or "")
            ssh_host = inst.get("ssh_host")
            ssh_port = inst.get("ssh_port")
            pub_ip = inst.get("public_ipaddr")
            ports = inst.get("ports") or {}
            direct_port = None
            if "22/tcp" in ports and ports["22/tcp"]:
                direct_port = int(ports["22/tcp"][0].get("HostPort") or 0) or None
            if status == "running" and ssh_host and ssh_port:
                eps: list[tuple[str, int]] = []
                if pub_ip and direct_port:
                    eps.append((str(pub_ip), int(direct_port)))
                eps.append((str(ssh_host), int(ssh_port)))
                for ep in eps:
                    try:
                        r = subprocess.run([*_mk_ssh(ep), "echo READY"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=12, creationflags=_NO_WIN)
                        if r.returncode == 0 and "READY" in r.stdout:
                            print(f"[SSH-READY] #{inst_id} via {ep}", flush=True)
                            return eps
                    except Exception:
                        pass
            print(f"[WAIT-GPU] #{inst_id} status={status} elapsed={int(time.time()-t0)}s", flush=True)
        time.sleep(10)
    raise TimeoutError(f"Instance #{inst_id} hung before SSH ready ({max_wait_s}s)")


def _run_detached_with_live_log(
    endpoints: list[tuple[str, int]],
    job_name: str,
    remote_cmd: str,
    poll_sec: int = 12,
    max_wall_sec: int = 3600,
) -> None:
    """Chạy lệnh nền setsid trên GPU (chống rớt SSH) và stream log live về local."""
    sh_f = f"/workspace/run/{job_name}.sh"
    log_f = f"/workspace/run/{job_name}.log"
    done_f = f"/workspace/run/{job_name}.exit"

    _ssh_pipe_secret(endpoints, f"#!/usr/bin/env bash\nset -o pipefail\n{remote_cmd}\n", sh_f)
    _ssh_run(
        endpoints,
        f"rm -f {done_f} {log_f} && chmod +x {sh_f} && setsid -f bash -c 'bash {sh_f} > {log_f} 2>&1; echo $? > {done_f}' </dev/null >/dev/null 2>&1",
        timeout=30,
        tries=4,
    )

    t0 = time.time()
    sent_bytes = 0
    net_errs = 0
    ep_idx = 0
    while True:
        if time.time() - t0 > max_wall_sec:
            raise TimeoutError(f"Remote job {job_name} exceeded {max_wall_sec}s")
        time.sleep(poll_sec)
        ep = endpoints[ep_idx % len(endpoints)]
        py_poll = (
            "python3 -c \""
            "import os; "
            f"lp, dp, off = '{log_f}', '{done_f}', {sent_bytes}; "
            "b = b''; "
            "if os.path.isfile(lp):\n"
            "    with open(lp, 'rb') as f:\n"
            "        f.seek(off); b = f.read(524288)\n"
            "print(f'__MT_OFF__={off + len(b)}'); "
            "b and print(b.decode('utf-8', 'replace'), end='' if b.endswith(b'\\n') else '\\n'); "
            "os.path.isfile(dp) and len(b) < 524288 and print('__MT_EXIT__=' + open(dp).read().strip())"
            "\""
        )
        try:
            chk = subprocess.run(
                [*_mk_ssh(ep), py_poll],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                creationflags=_NO_WIN,
            )
        except subprocess.TimeoutExpired:
            chk = None

        if chk is None or chk.returncode != 0:
            net_errs += 1
            ep_idx += 1
            print(f"[SSH-POLL-RETRY {net_errs}/20] switching endpoint...", flush=True)
            if net_errs >= 20:
                raise RuntimeError(f"Mất kết nối SSH tới GPU qua 20 lần poll liên tiếp ({job_name})")
            continue

        net_errs = 0
        exit_rc: int | None = None
        for ln in chk.stdout.splitlines():
            if ln.startswith("__MT_OFF__="):
                val = ln.split("=", 1)[1].strip()
                if val.isdigit():
                    sent_bytes = int(val)
                continue
            if ln.startswith("__MT_EXIT__="):
                val = ln.split("=", 1)[1].strip()
                exit_rc = int(val) if val.lstrip("-").isdigit() else 1
                continue
            print("  ", ln, flush=True)

        if exit_rc is not None:
            if exit_rc != 0:
                try:
                    tail = _ssh_run(endpoints, f"tail -n 40 {log_f} 2>/dev/null || true", timeout=20, tries=2)
                except Exception:
                    tail = ""
                raise RuntimeError(f"Remote job {job_name} exited rc={exit_rc}:\n{tail}")
            return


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


def _create_instance(offer_id: int, cuda_max_good: float = 13.2, disk_gb: int = 60) -> int:
    exe = str(VAST_EXE) if VAST_EXE.exists() else "vastai"
    key = get_vast_key()
    image = "nvidia/cuda:13.2.1-cudnn-runtime-ubuntu24.04" if float(cuda_max_good or 0) >= 13.2 else "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04"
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

    py_cmd = (
        "if python3 -c 'import torch, vieneu, librosa, soundfile, PIL; assert torch.cuda.is_available()' 2>/dev/null; then "
        "  echo PY_PKGS_OK; "
        "else "
        "  PY_TAG=$(python3 -c 'import sys; print(f\"cp{sys.version_info.major}{sys.version_info.minor}\")') && "
        "  mkdir -p /tmp/wheels_cu124 && "
        "  (rclone copy gdrive:MT-Video/_models/wheels_cu124 /tmp/wheels_cu124 --include \"*${PY_TAG}*\" --include '*none-any*' --include '*abi3*' --include 'nvidia_*' --transfers 8 2>/dev/null || true) && "
        "  uv pip install --system --break-system-packages -q --find-links /tmp/wheels_cu124 'torch>=2.10.0' torchvision torchaudio && "
        "  uv pip install --system --break-system-packages -q --find-links /tmp/wheels_cu124 vieneu librosa soundfile pillow transformers huggingface_hub && "
        "  rm -rf /tmp/wheels_cu124 && "
        "  python3 -c 'import torch, vieneu, librosa, PIL; assert torch.cuda.is_available(), \"CUDA_FALSE\"; print(\"PY_PKGS_VERIFIED TORCH=\" + torch.__version__)'; "
        "fi && "
        "mkdir -p /root/.cache/huggingface/hub && "
        "(if [ -z \"$(ls -A /root/.cache/huggingface/hub 2>/dev/null)\" ]; then rclone copy gdrive:MT-Video/_models/VieNeu-TTS /root/.cache/huggingface/hub --transfers 8 2>/dev/null || true; fi)"
    )
    print("[SETUP-PY]", _ssh_run(endpoints, py_cmd, timeout=480, tries=3).strip(), flush=True)

    # Kéo source_norm.mp4 trực tiếp từ Drive nếu trên GPU chưa có hoặc là của phần khác
    prev_src = _ssh_run(endpoints, "cat /workspace/run/source_norm.src 2>/dev/null || true", timeout=15, tries=2).strip()
    src_chk = _ssh_run(endpoints, "stat -c%s /workspace/run/source_norm.mp4 2>/dev/null || echo 0", timeout=20, tries=2).strip()
    if prev_src == args.drive_source and src_chk.isdigit() and int(src_chk) > 50 * 1024 * 1024:
        print(f"[CACHE-HIT] Reusing existing /workspace/run/source_norm.mp4 ({int(src_chk)/1e9:.2f} GB)", flush=True)
    else:
        _ssh_run(endpoints, "rm -f /workspace/run/source_norm.mp4 /workspace/run/source_norm.src", timeout=15, tries=2)
        print(f"[DRIVE->GPU] Pulling {args.drive_source} ...", flush=True)
        _ssh_run(
            endpoints,
            f"rclone copyto '{args.drive_source}' '/workspace/run/source_norm.mp4' --transfers 8 --drive-chunk-size 128M --buffer-size 64M --retries 5",
            timeout=600,
        )
        _ssh_pipe_secret(endpoints, args.drive_source + "\n", "/workspace/run/source_norm.src")

    _push_file(endpoints, ROOT / "scripts" / "render_review_video.py", "/workspace/scripts/render_review_video.py")
    _push_file(endpoints, args.script_json, "/workspace/run/review_script.json")

    bgm_mp3s = sorted(args.bgm_dir.glob("*.mp3")) if (args.bgm_dir is not None and args.bgm_dir.is_dir()) else []
    static_remote_paths = [
        "/workspace/branding/bgm.mp3",
        "/workspace/branding/watermark.png",
        "/workspace/branding/arialbd.ttf",
        *(f"/workspace/branding/bgm/{mp3_p.name}" for mp3_p in bgm_mp3s),
    ]
    remote_sizes = _remote_file_sizes(endpoints, static_remote_paths)

    _push_file_if_changed(endpoints, args.bgm, "/workspace/branding/bgm.mp3", remote_sizes)
    if bgm_mp3s:
        _ssh_run(endpoints, "mkdir -p /workspace/branding/bgm", timeout=15, tries=2)
        for mp3_p in bgm_mp3s:
            _push_file_if_changed(endpoints, mp3_p, f"/workspace/branding/bgm/{mp3_p.name}", remote_sizes)
    _push_file_if_changed(endpoints, args.watermark, "/workspace/branding/watermark.png", remote_sizes)
    _push_file_if_changed(endpoints, args.font, "/workspace/branding/arialbd.ttf", remote_sizes)

    clone_flag = ""
    if args.clone_ref_wav is not None and args.clone_ref_wav.is_file():
        _push_file(endpoints, args.clone_ref_wav, "/workspace/run/clone_ref.wav")
        clone_flag = " --clone-ref-wav /workspace/run/clone_ref.wav"

    bgm_plan_flag = ""
    if args.bgm_plan_json is not None and args.bgm_plan_json.is_file():
        _push_file(endpoints, args.bgm_plan_json, "/workspace/run/bgm_plan.json")
        bgm_plan_flag = " --bgm-plan-json /workspace/run/bgm_plan.json"
    else:
        _ssh_run(endpoints, "rm -f /workspace/run/bgm_plan.json", timeout=15, tries=2)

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
        f"--workers {int(args.workers)}{clone_flag}{bgm_plan_flag}"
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
    ap.add_argument("--max-dph", type=float, default=0.20)
    ap.add_argument("--keep-gpu", action="store_true", help="Giu lai instance GPU & rclone/source_norm sau khi xong de chay tiep")
    ap.add_argument("--defer-pull", action="store_true", help="Bo qua keo Drive->Local dong bo khi --keep-gpu de batch runner tai song song")
    ap.add_argument("--reuse-instance", type=int, default=0, help="Tai su dung instance GPU dang chay")
    ap.add_argument("--host", default="", help="IP/host SSH cua instance tai su dung")
    ap.add_argument("--port", type=int, default=0, help="Port SSH cua instance tai su dung")
    ap.add_argument("--alt-host", default="", help="Host du phong (Vast proxy) cua instance tai su dung")
    ap.add_argument("--alt-port", type=int, default=0, help="Port du phong cua instance tai su dung")
    args = ap.parse_args()

    args.local_out.mkdir(parents=True, exist_ok=True)
    out_mp4 = args.local_out / args.name
    if out_mp4.is_file() and out_mp4.stat().st_size > 5_000_000:
        if args.reuse_instance and not args.keep_gpu:
            destroy_instance(int(args.reuse_instance))
        print(f"[SUCCESS] Output already exists, skipping render: {out_mp4}", flush=True)
        return 0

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
    try:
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
            cmax = float(off.get("cuda_max_good") or 13.2)
            print(f"[TRY-OFFER {idx}/{len(offers)}] #{oid} {off.get('gpu_name')} (CUDA {cmax}, ${float(off.get('dph_total') or off.get('dph_base') or 0):.3f}/h, {off.get('geolocation')})", flush=True)
            inst_id = 0
            endpoints = []
            succeeded = False
            try:
                inst_id = _create_instance(oid, cuda_max_good=cmax, disk_gb=60)
                endpoints = _wait_ssh_ready(inst_id, max_wait_s=260)
                _run_on_instance(endpoints, args, keep_gpu=args.keep_gpu)
                drive_pushed = True
                succeeded = True
            except Exception as exc:
                last_exc = exc
                print(f"[WARN-OFFER #{oid}] Failed: {exc}", flush=True)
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
        try:
            if lock_f.is_file() and lock_f.read_text(encoding="utf-8", errors="ignore").strip() == str(os.getpid()):
                lock_f.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
