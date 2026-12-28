"""Các tiện ích SSH / SCP / rclone / detached live-log dùng chung cho các script điều phối Vast.ai.

Tất cả lệnh subprocess trên Windows đều gắn `CREATE_NO_WINDOW` để không bật cửa sổ terminal.
"""
from __future__ import annotations

import hashlib
import io
import os
import re
import shlex
import shutil
import subprocess
import tarfile
import time
from pathlib import Path
from typing import Callable

NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

VIENEU_FAST_SYNC_SH = (
    "if [ -d /root/.cache/huggingface/hub/models--pnnbao-ump--VieNeu-TTS-v3-Turbo ]; then "
    "  echo VIENEU_CACHE_HIT; "
    "else "
    "  mkdir -p /root/.cache/huggingface/hub && "
    "  (rclone cat gdrive:MT-Video/_models/VieNeu-TTS-v3.tar 2>/dev/null | tar -xf - -C /root/.cache/huggingface/hub 2>/dev/null || true); "
    "  if [ -d /root/.cache/huggingface/hub/models--pnnbao-ump--VieNeu-TTS-v3-Turbo ]; then "
    "    echo VIENEU_TAR_OK; "
    "  else "
    "    (rclone copy gdrive:MT-Video/_models/VieNeu-TTS /root/.cache/huggingface/hub --transfers 16 2>/dev/null || true); "
    "    if [ -d /root/.cache/huggingface/hub/models--pnnbao-ump--VieNeu-TTS-v3-Turbo ]; then "
    "      (tar -cf - -C /root/.cache/huggingface/hub . | rclone rcat gdrive:MT-Video/_models/VieNeu-TTS-v3.tar 2>/dev/null && echo VIENEU_TAR_CREATED || true); "
    "    fi; "
    "  fi; "
    "fi"
)

_BAD_NVENC_PATTERNS = (
    "cannot load libnvidia-encode.so.1",
    "libnvidia-encode.so.1",
    "unsupported device",
    "openencodesessionex failed",
    "nvencopenencodesessionex returned error",
    "cuda_error_no_device",
    "no nvenc capable devices found",
)

_SSH_BOOT_FAIL_PATTERNS = (
    "hung before ssh ready",
    "timeoutexpired",
    "connection refused",
    "banner exchange",
    "unknown port -1",
    "connection reset by peer",
    "ssh failed",
)


def is_bad_nvenc_error(text: str) -> bool:
    """Phát hiện lỗi driver/host thiếu hoặc khóa NVENC/NVDEC để tự động đưa offer vào Blacklist."""
    low = str(text or "").lower()
    return any(p in low for p in _BAD_NVENC_PATTERNS)


def is_ssh_boot_error(exc_or_text: object) -> bool:
    """Phát hiện lỗi timeout / từ chối SSH khi khởi động instance mới."""
    low = str(exc_or_text or "").lower()
    return isinstance(exc_or_text, TimeoutError) or any(p in low for p in _SSH_BOOT_FAIL_PATTERNS)


def find_rclone_conf(required: bool = True) -> Path | None:
    """Tìm đường dẫn file rclone.conf trên máy cục bộ."""
    appdata = os.environ.get("APPDATA")
    if appdata:
        cand = Path(appdata) / "rclone" / "rclone.conf"
        if cand.is_file():
            return cand
    if shutil.which("rclone"):
        try:
            out = subprocess.check_output(
                ["rclone", "config", "file"],
                text=True,
                timeout=10,
                creationflags=NO_WIN,
            )
            for ln in out.splitlines():
                p = Path(ln.strip())
                if p.is_file() and p.name.endswith(".conf"):
                    return p
        except Exception:
            pass
    if required:
        raise FileNotFoundError("Không tìm thấy rclone.conf")
    return None


def mk_ssh(ep: tuple[str, int], alive_interval: int = 15, alive_count_max: int = 20) -> list[str]:
    return [
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15",
        "-o", f"ServerAliveInterval={alive_interval}",
        "-o", f"ServerAliveCountMax={alive_count_max}",
        "-p", str(ep[1]), f"root@{ep[0]}",
    ]


def mk_scp(ep: tuple[str, int], alive_interval: int = 15, alive_count_max: int = 4) -> list[str]:
    return [
        "scp", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15",
        "-o", f"ServerAliveInterval={alive_interval}",
        "-o", f"ServerAliveCountMax={alive_count_max}",
        "-P", str(ep[1]),
    ]


def ssh_run(
    endpoints: list[tuple[str, int]],
    cmd: str,
    timeout: int = 180,
    tries: int = 6,
    verbose: bool = False,
) -> str:
    last_err = ""
    for a in range(tries):
        ep = endpoints[a % len(endpoints)]
        try:
            r = subprocess.run(
                [*mk_ssh(ep), cmd],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                creationflags=NO_WIN,
            )
            if r.returncode == 0:
                return r.stdout
            last_err = (r.stderr or r.stdout or "").strip()[:240]
        except subprocess.TimeoutExpired:
            last_err = f"TimeoutExpired({timeout}s)"
        if verbose:
            print(f"[SSH] retry {a + 1}/{tries} via {ep}: {last_err[:200]}", flush=True)
        time.sleep(min(10, 2 * (a + 1)))
    raise RuntimeError(f"SSH failed: {last_err}")


def ssh_pipe_secret(
    endpoints: list[tuple[str, int]],
    text: str,
    remote_path: str,
    tries: int = 6,
    timeout: int = 30,
) -> None:
    """Truyền bí mật / script qua stdin dạng UTF-8 LF thuần (chmod 600), không ghi vào argv hay log."""
    parent = shlex.quote(str(Path(remote_path).parent).replace("\\", "/"))
    dst = shlex.quote(remote_path)
    payload = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    last_err = ""
    for a in range(tries):
        ep = endpoints[a % len(endpoints)]
        try:
            r = subprocess.run(
                [*mk_ssh(ep), f"mkdir -p {parent} && cat > {dst} && chmod 600 {dst}"],
                input=payload,
                capture_output=True,
                timeout=timeout,
                creationflags=NO_WIN,
            )
            if r.returncode == 0:
                return
            err_txt = (r.stderr or r.stdout or b"").decode("utf-8", errors="replace").strip()[:150]
            last_err = f"rc={r.returncode} {err_txt}"
        except subprocess.TimeoutExpired:
            last_err = f"TimeoutExpired({timeout}s)"
        time.sleep(min(6, a + 1))
    raise RuntimeError(f"Không thể ghi {remote_path}: {last_err}")


def push_file_stream(
    endpoints: list[tuple[str, int]],
    local_p: Path,
    remote_p: str,
    tries: int = 5,
    timeout: int = 180,
) -> None:
    """Đẩy 1 file nhỏ/vừa qua stdin SSH an toàn ký tự đường dẫn."""
    parent = shlex.quote(str(Path(remote_p).parent).replace("\\", "/"))
    dst = shlex.quote(remote_p)
    for a in range(tries):
        ep = endpoints[a % len(endpoints)]
        with local_p.open("rb") as f:
            r = subprocess.run(
                [*mk_ssh(ep), f"mkdir -p {parent} && cat > {dst}"],
                stdin=f,
                capture_output=True,
                timeout=timeout,
                creationflags=NO_WIN,
            )
        if r.returncode == 0:
            print(f"[PUSH] {local_p.name} -> {remote_p}", flush=True)
            return
        time.sleep(2)
    raise RuntimeError(f"SSH push failed: {local_p}")


def remote_file_sizes(endpoints: list[tuple[str, int]], remote_paths: list[str]) -> dict[str, int]:
    """Lấy kích thước các file tĩnh trên GPU trong 1 lệnh SSH để bỏ qua push trùng lặp."""
    if not remote_paths:
        return {}
    quoted = " ".join(shlex.quote(p) for p in remote_paths)
    try:
        out = ssh_run(endpoints, f"stat -c '%s %n' {quoted} 2>/dev/null || true", timeout=20, tries=2)
    except Exception:
        return {}
    sizes: dict[str, int] = {}
    for ln in out.splitlines():
        parts = ln.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].isdigit():
            sizes[parts[1].strip()] = int(parts[0])
    return sizes


def push_file_if_changed(
    endpoints: list[tuple[str, int]],
    local_p: Path,
    remote_p: str,
    remote_sizes: dict[str, int],
) -> None:
    if remote_sizes.get(remote_p) == local_p.stat().st_size:
        print(f"[CACHE-HIT-ASSET] {local_p.name} -> {remote_p}", flush=True)
        return
    push_file_stream(endpoints, local_p, remote_p)


def wait_ssh_ready(
    inst_id: int,
    list_instances_fn: Callable[[], list[dict]],
    max_wait_s: int = 260,
) -> list[tuple[str, int]]:
    """Chờ instance Vast.ai sẵn sàng SSH và ưu tiên trả direct endpoint trước proxy endpoint."""
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        for inst in list_instances_fn():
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
                        r = subprocess.run(
                            [*mk_ssh(ep), "echo READY"],
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            text=True,
                            timeout=12,
                            creationflags=NO_WIN,
                        )
                        if r.returncode == 0 and "READY" in r.stdout:
                            print(f"[SSH-READY] #{inst_id} via {ep}", flush=True)
                            return eps
                    except Exception:
                        pass
            print(f"[WAIT-GPU] #{inst_id} status={status} elapsed={int(time.time() - t0)}s", flush=True)
        time.sleep(10)
    raise TimeoutError(f"Instance #{inst_id} hung before SSH ready ({max_wait_s}s)")


def run_detached_with_live_log(
    endpoints: list[tuple[str, int]],
    job_name: str,
    remote_cmd: str,
    poll_sec: int = 12,
    max_wall_sec: int = 3600,
    run_dir: str = "/workspace/run",
) -> None:
    """Chạy lệnh nền setsid trên GPU (chống rớt SSH) và stream log live về local."""
    safe_dir = run_dir.rstrip("/")
    sh_f = f"{safe_dir}/{job_name}.sh"
    log_f = f"{safe_dir}/{job_name}.log"
    done_f = f"{safe_dir}/{job_name}.exit"

    ssh_pipe_secret(endpoints, f"#!/usr/bin/env bash\nset -o pipefail\n{remote_cmd}\n", sh_f)
    ssh_run(
        endpoints,
        (
            f"rm -f {shlex.quote(done_f)} {shlex.quote(log_f)} && chmod +x {shlex.quote(sh_f)} && "
            f"setsid -f bash -c 'bash {shlex.quote(sh_f)} > {shlex.quote(log_f)} 2>&1; echo $? > {shlex.quote(done_f)}' "
            "</dev/null >/dev/null 2>&1"
        ),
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
        py_poll_src = (
            "import os\n"
            f"lp, dp, off = {log_f!r}, {done_f!r}, {sent_bytes}\n"
            "b = b''\n"
            "if os.path.isfile(lp):\n"
            "    with open(lp, 'rb') as f:\n"
            "        f.seek(off)\n"
            "        b = f.read(524288)\n"
            "print(f'__MT_OFF__={off + len(b)}')\n"
            "if b:\n"
            "    print(b.decode('utf-8', 'replace'), end='' if b.endswith(b'\\n') else '\\n')\n"
            "if os.path.isfile(dp) and len(b) < 524288:\n"
            "    print('__MT_EXIT__=' + open(dp).read().strip())\n"
        )
        remote_poll_cmd = f"python3 - <<'__MT_EOF__'\n{py_poll_src}__MT_EOF__"
        try:
            chk = subprocess.run(
                [*mk_ssh(ep), remote_poll_cmd],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                creationflags=NO_WIN,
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
                    tail = ssh_run(endpoints, f"tail -n 40 {shlex.quote(log_f)} 2>/dev/null || true", timeout=20, tries=2)
                except Exception:
                    tail = ""
                raise RuntimeError(f"Remote job {job_name} exited rc={exit_rc}:\n{tail}")
            return


def launch_remote(endpoints: list[tuple[str, int]], job_name: str, remote_cmd: str) -> None:
    log_f = f"/workspace/{job_name}.log"
    done_f = f"/workspace/{job_name}.exit"
    sh_f = f"/workspace/{job_name}.sh"
    script_body = f"#!/usr/bin/env bash\n{remote_cmd}\n"
    ssh_pipe_secret(endpoints, script_body, sh_f)
    cmd = f"rm -f {done_f} {log_f} && chmod +x {sh_f} && setsid -f bash -c 'bash {sh_f} > {log_f} 2>&1; echo $? > {done_f}' </dev/null >/dev/null 2>&1"
    ssh_run(endpoints, cmd, timeout=30, verbose=True)
    print(f"[GPU-START] {job_name}", flush=True)


def wait_remote(endpoints: list[tuple[str, int]], job_name: str, poll_sec: int = 20) -> None:
    log_f = f"/workspace/{job_name}.log"
    done_f = f"/workspace/{job_name}.exit"
    while True:
        time.sleep(poll_sec)
        out = ssh_run(
            endpoints,
            f"if [ -f {done_f} ]; then echo EXIT=$(cat {done_f}); fi; tail -n 3 {log_f} 2>/dev/null || true",
            timeout=35,
            tries=12,
            verbose=True,
        )
        lines = [x for x in out.splitlines() if x.strip()]
        if lines:
            print(f"[GPU:{job_name}] {lines[-1]}", flush=True)
        for line in lines:
            if line.startswith("EXIT="):
                rc = int(line.split("=", 1)[1].strip())
                if rc != 0:
                    tail = ssh_run(endpoints, f"tail -n 40 {log_f}", timeout=30, verbose=True)
                    raise RuntimeError(f"Remote job {job_name} failed rc={rc}:\n{tail}")
                print(f"[GPU-DONE] {job_name} rc=0", flush=True)
                return


def resolve_vast_docker_image(requested: str = "", cuda_max_good: float = 13.2) -> str:
    """Ưu tiên --docker-image -> env VAST_DOCKER_IMAGE -> image CUDA base mặc định an toàn."""
    cand = (requested or os.environ.get("VAST_DOCKER_IMAGE") or "").strip()
    if cand:
        return cand
    if float(cuda_max_good or 0) >= 13.2:
        return "nvidia/cuda:13.2.1-cudnn-runtime-ubuntu24.04"
    return "nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04"


def sanitize_md_cell(text: str) -> str:
    """Làm sạch chuỗi trước khi chèn vào ô bảng Markdown."""
    s = re.sub(r"[\r\n]+", " ", str(text or "")).replace("|", "/")
    return re.sub(r"\s+", " ", s).strip()


def cache_key_from_drive_path(drive_path: str) -> str:
    """Sinh khóa cache NVMe nhất quán giữa R1/C1 và R3/C3 từ đường dẫn projects/<series>/<part>/."""
    raw = str(drive_path or "").replace("\\", "/")
    m = re.search(r"projects/([^/]+)/([^/]+)/", raw)
    if m:
        series, part = m.group(1), m.group(2).upper()
        return re.sub(r"[^A-Za-z0-9._-]+", "_", f"{series}__{part}")
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def remote_sha256_map(endpoints: list[tuple[str, int]], remote_paths: list[str]) -> dict[str, str]:
    """Lấy bảng {remote_path: sha256} của nhiều file tĩnh trên GPU trong 1 lệnh SSH duy nhất."""
    if not remote_paths:
        return {}
    quoted = " ".join(shlex.quote(p) for p in remote_paths)
    try:
        out = ssh_run(endpoints, f"sha256sum {quoted} 2>/dev/null || true", timeout=30, tries=2)
    except Exception:
        return {}
    hashes: dict[str, str] = {}
    for ln in out.splitlines():
        parts = ln.strip().split(None, 1)
        if len(parts) == 2 and len(parts[0]) == 64:
            rpath = parts[1].strip()
            if rpath.startswith("*"):
                rpath = rpath[1:]
            hashes[rpath] = parts[0].lower()
    return hashes


def push_bundle_if_changed(endpoints: list[tuple[str, int]], items: list[tuple[Path, str]]) -> int:
    """Đẩy toàn bộ scripts/assets thay đổi trong 1 luồng tar.gz qua 1 lệnh SSH duy nhất."""
    valid_items: list[tuple[Path, str]] = [
        (lp, rp.replace("\\", "/"))
        for lp, rp in items
        if lp is not None and lp.is_file() and str(rp or "").strip()
    ]
    if not valid_items:
        return 0

    local_hashes: dict[str, str] = {}
    for lp, rp in valid_items:
        h = hashlib.sha256()
        with lp.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                h.update(chunk)
        local_hashes[rp] = h.hexdigest().lower()

    remote_hashes = remote_sha256_map(endpoints, [rp for _, rp in valid_items])
    to_push = [(lp, rp) for lp, rp in valid_items if remote_hashes.get(rp) != local_hashes.get(rp)]

    if not to_push:
        print(f"[BUNDLE-CACHE-HIT] All {len(valid_items)} assets up-to-date", flush=True)
        return 0

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=1) as tf:
        for lp, rp in to_push:
            arcname = rp.lstrip("/")
            tf.add(str(lp), arcname=arcname, recursive=False)
    payload = buf.getvalue()
    mb = len(payload) / (1024.0 * 1024.0)

    last_err = ""
    for a in range(4):
        ep = endpoints[a % len(endpoints)]
        try:
            r = subprocess.run(
                [*mk_ssh(ep), "tar -xzf - -C /"],
                input=payload,
                capture_output=True,
                timeout=180,
                creationflags=NO_WIN,
            )
            if r.returncode == 0:
                print(f"[BUNDLE-PUSH] Pushed {len(to_push)}/{len(valid_items)} files ({mb:.2f} MB) in 1 SSH stream", flush=True)
                return len(to_push)
            err_txt = (r.stderr or r.stdout or b"").decode("utf-8", errors="replace").strip()[:200]
            last_err = f"rc={r.returncode} {err_txt}"
        except subprocess.TimeoutExpired:
            last_err = "TimeoutExpired(180s)"
        time.sleep(min(6, 2 * (a + 1)))
    raise RuntimeError(f"Bundle SSH push failed ({len(to_push)} files): {last_err}")
