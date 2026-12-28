#!/usr/bin/env python3
"""
vast_autonomous_finish.py — Chạy độc lập bằng nohup trên GPU Vast.ai.
Chờ vast_step5_dub_and_render.py xong -> audit_final_video.py --strict ->
rclone đẩy lên Google Drive -> vast_upload_youtube.py -> xóa token -> tự hủy GPU.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def is_step5_running() -> bool:
    res = subprocess.run(["pgrep", "-f", "vast_step5_dub_and_render.py"], capture_output=True)
    return res.returncode == 0


def destroy_self(instance_id: str, api_key: str) -> None:
    if not instance_id or not api_key:
        print("[WARN] Missing instance_id or api_key; cannot self-destroy.", flush=True)
        return
    url = f"https://console.vast.ai/api/v0/instances/{instance_id}/?api_key={api_key}"
    req = urllib.request.Request(url, method="DELETE")
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            print(f"[SELF-DESTROY] HTTP {resp.status}: {resp.read().decode('utf-8', 'replace')}", flush=True)
    except Exception as exc:
        print(f"[SELF-DESTROY-ERR] {exc}", flush=True)


def main() -> int:
    instance_id = os.environ.get("VAST_INSTANCE_ID", "").strip()
    api_key = os.environ.get("VAST_API_KEY", "").strip()
    drive_dest = os.environ.get(
        "DRIVE_OUT_DIR",
        "gdrive:MT-Video/projects/011_佣兵之王隐市井当个保安藏锋芒_VuaLinhDanhThueLamBaoVe/P1/04_buoc5_thanh_pham_youtube",
    )
    out_dir = Path(os.environ.get("OUT_DIR", "/workspace/run/p1/out"))
    yt_privacy = os.environ.get("YT_PRIVACY", "unlisted").strip()
    prefer_rotated = os.environ.get("PREFER_ROTATED", "1").strip() == "1"
    token_path = Path("/workspace/youtube_token.json")
    rclone_conf = Path("/root/.config/rclone/rclone.conf")

    print(f"[WATCHDOG] Started for instance={instance_id}, waiting for Step 5...", flush=True)
    while is_step5_running():
        time.sleep(20)
    time.sleep(5)
    print("[WATCHDOG] Step 5 process exited.", flush=True)

    try:
        # 1. Final Audit
        audit_cmd = [sys.executable, "-u", "/workspace/scripts/audit_final_video.py", str(out_dir), "--strict"]
        print("[WATCHDOG] Running audit_final_video.py --strict ...", flush=True)
        ar = subprocess.run(audit_cmd, check=False)
        audit_ok = ar.returncode == 0
        print(f"[WATCHDOG] Audit rc={ar.returncode} (passed={audit_ok})", flush=True)

        # 2. Push to Google Drive
        print(f"[WATCHDOG] Syncing {out_dir} -> {drive_dest} ...", flush=True)
        subprocess.run(
            ["rclone", "copy", str(out_dir), drive_dest, "--transfers", "4", "--checkers", "8"],
            check=False,
        )
        print("[WATCHDOG] Drive sync finished.", flush=True)

        # 3. Upload to YouTube from Vast only when explicitly opted-in (default OFF per #15: upload via Web YouTube Studio)
        enable_yt_upload = os.environ.get("ENABLE_YT_UPLOAD", "0").strip() == "1"
        if enable_yt_upload and audit_ok and token_path.is_file():
            yt_cmd = [
                sys.executable, "-u", "/workspace/scripts/vast_upload_youtube.py",
                "--out-dir", str(out_dir),
                "--token", str(token_path),
                "--privacy", yt_privacy,
                "--skip-audit",
            ]
            if prefer_rotated:
                yt_cmd.append("--prefer-rotated")
            print("[WATCHDOG] Running vast_upload_youtube.py ...", flush=True)
            yr = subprocess.run(yt_cmd, check=False)
            print(f"[WATCHDOG] YouTube upload rc={yr.returncode}", flush=True)
        else:
            print(f"[WATCHDOG] Skipped YouTube upload (audit_ok={audit_ok}, token_exists={token_path.is_file()})", flush=True)
    finally:
        # Luu log ve Google Drive truoc khi huy GPU de khong bao gio mat dau vet neu co loi
        try:
            subprocess.run(
                ["bash", "-lc", f"mkdir -p /workspace/_logs && cp -f /workspace/run/*.log /workspace/watchdog*.log /workspace/_logs/ 2>/dev/null || true; rclone copy /workspace/_logs '{drive_dest}/_logs' --transfers 4"],
                check=False,
            )
        except Exception:
            pass
        for p in (token_path, rclone_conf):
            try:
                if p.is_file():
                    p.unlink()
            except Exception:
                pass
        print("[WATCHDOG] Cleaned up tokens; destroying Vast instance...", flush=True)
        destroy_self(instance_id, api_key)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
