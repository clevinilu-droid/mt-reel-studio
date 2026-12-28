"""Điều phối thuê 1 GPU Vast.ai chạy cuốn chiếu R1 (Norm + Grids + OCR, bỏ BandIt) cho nhiều phần."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from run_review_gpu import _create_instance, _find_offers_3tier, _wait_ssh_ready
from vast_guard import blacklist_offer, destroy_instance, list_instances
from vast_ssh import NO_WIN as _NO_WIN, is_bad_nvenc_error, is_ssh_boot_error, resolve_vast_docker_image

ROOT = Path(__file__).resolve().parent.parent


def _probe_nvenc(ep: tuple[str, int]) -> bool:
    cmd = [
        "ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15",
        "-p", str(ep[1]), f"root@{ep[0]}",
        "ffmpeg -y -v error -f lavfi -i color=c=black:s=640x640:d=0.2 -c:v hevc_nvenc -f null -",
    ]
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, creationflags=_NO_WIN)
    if r.returncode != 0:
        print(f"[NVENC-FAIL] {ep}: {(r.stderr or r.stdout).strip()[:200]}", flush=True)
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Chạy cuốn chiếu R1 (Prep Review) nhiều phần trên 1 GPU Vast.ai")
    ap.add_argument("--series", required=True)
    ap.add_argument("--parts", nargs="+", default=[f"P{i}" for i in range(1, 13)])
    ap.add_argument("--max-dph", type=float, default=0.20)
    ap.add_argument("--docker-image", default="", help="Ghi đè VAST_DOCKER_IMAGE (mặc định fallback CUDA base)")
    ap.add_argument("--wait-drive-tar", type=int, default=1200)
    ap.add_argument("--destroy-mode", choices=["always", "on-error", "on-success", "never"], default="always")
    args = ap.parse_args()

    offers = _find_offers_3tier(args.max_dph)
    if not offers:
        raise RuntimeError(f"Không tìm thấy GPU Vast.ai phù hợp <= ${args.max_dph:.2f}/h")

    inst_id = 0
    picked_oid = 0
    picked_gpu = ""
    endpoints: list[tuple[str, int]] = []
    for offer in offers[:3]:
        oid = int(offer["id"])
        gname = str(offer.get("gpu_name") or "Unknown GPU")
        cuda_max = float(offer.get("cuda_max_good") or 13.2)
        print(
            f"[TRY-OFFER] #{oid} {gname} dph=${float(offer.get('dph_total') or 0):.3f}/h cuda={cuda_max}",
            flush=True,
        )
        cand_id = 0
        eps: list[tuple[str, int]] = []
        try:
            chosen_img = resolve_vast_docker_image(args.docker_image, cuda_max_good=cuda_max)
            boot_wait_s = 260 if chosen_img.startswith("nvidia/cuda:") else 480
            cand_id = _create_instance(oid, cuda_max_good=cuda_max, disk_gb=60, docker_image=args.docker_image)
            eps = _wait_ssh_ready(cand_id, max_wait_s=boot_wait_s)
            # Lưu ý base CUDA image mới có thể chưa cài ffmpeg nên bỏ qua test ffmpeg nếu command chưa có, chỉ fail nếu ffmpeg có mà thiếu libnvidia-encode
            r = subprocess.run(
                [
                    "ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15",
                    "-p", str(eps[0][1]), f"root@{eps[0][0]}",
                    "if command -v ffmpeg >/dev/null; then ffmpeg -y -v error -f lavfi -i color=c=black:s=640x640:d=0.2 -c:v hevc_nvenc -f null -; else echo NO_FFMPEG_YET; fi",
                ],
                stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, creationflags=_NO_WIN,
            )
            if r.returncode != 0:
                err_msg = (r.stderr or r.stdout).strip()[:200]
                print(f"[OFFER-BAD-NVENC] #{cand_id}: {err_msg}", flush=True)
                blacklist_offer(oid, gname, f"Fail test hevc_nvenc (instance `{cand_id}`): {err_msg}")
                destroy_instance(cand_id)
                continue
            inst_id = cand_id
            picked_oid = oid
            picked_gpu = gname
            endpoints = eps
            break
        except Exception as exc:
            print(f"[OFFER-SKIP] #{oid} failed: {exc}", flush=True)
            if is_bad_nvenc_error(str(exc)):
                blacklist_offer(oid, gname, f"Fail NVENC (instance `{cand_id}`): {str(exc)[:180]}")
            elif not eps and is_ssh_boot_error(exc):
                blacklist_offer(oid, gname, f"SSH boot timeout/error (instance `{cand_id}`): {str(exc)[:180]}")
            if cand_id:
                try:
                    destroy_instance(cand_id)
                except Exception:
                    pass

    if not inst_id or not endpoints:
        raise RuntimeError("Không thuê/kết nối được GPU hợp lệ sau 3 offer thử liên tiếp")

    handed_to_runner = False
    try:
        h0, p0 = endpoints[0]
        cmd = [
            sys.executable, "-u", str(ROOT / "scripts" / "run_p1_p2_gpu.py"),
            "--mode", "prep",
            "--review-prep",
            "--series", args.series,
            "--parts", *args.parts,
            "--instance", str(inst_id),
            "--host", h0,
            "--port", str(p0),
            "--offer-id", str(picked_oid),
            "--gpu-name", picked_gpu,
            "--wait-drive-tar", str(int(args.wait_drive_tar)),
            "--destroy-mode", args.destroy_mode,
        ]
        if len(endpoints) > 1:
            cmd.extend(["--alt-host", endpoints[1][0], "--alt-port", str(endpoints[1][1])])
        print("[BATCH-R1-START]", " ".join(cmd), flush=True)
        handed_to_runner = True
        rc = subprocess.run(cmd, creationflags=_NO_WIN).returncode
        return int(rc)
    finally:
        if not handed_to_runner:
            try:
                alive = [x["id"] for x in list_instances() if int(x["id"]) == int(inst_id)]
                if alive:
                    destroy_instance(inst_id)
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
