"""
Cơ chế bảo vệ & tự hủy GPU Vast.ai (Auto-Destroy Failsafe):
- Bọc lệnh chạy GPU trong `try ... except ... finally`: bất kể thành công hay lỗi,
  nếu bật `--destroy-on-error` (hoặc `--always-destroy`), tự động gọi `vastai destroy instance`
  và xác nhận instance đã bị xóa hoàn toàn để không bao giờ rò rỉ tiền thuê GPU.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from dotenv import load_dotenv

_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

ROOT = Path(__file__).resolve().parent.parent
VAST_EXE = ROOT / ".venv" / "Scripts" / "vastai.exe"
NOTES_PATH = ROOT / "vast_gpu_notes.md"


def _load_gpu_notes() -> tuple[set[int], set[int]]:
    """Đọc Whitelist và Blacklist offer_id từ vast_gpu_notes.md."""
    whitelist: set[int] = set()
    blacklist: set[int] = set()
    if not NOTES_PATH.is_file():
        return whitelist, blacklist
    section = ""
    for line in NOTES_PATH.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("## 1."):
            section = "white"
        elif s.startswith("## 2."):
            section = "black"
        elif s.startswith("## "):
            section = ""
        elif section and s.startswith("|") and not s.startswith("| Offer") and not s.startswith("| ---"):
            m = re.search(r"\b(\d{7,9})\b", s.split("|")[1] if "|" in s else s)
            if m:
                oid = int(m.group(1))
                if section == "white":
                    whitelist.add(oid)
                elif section == "black":
                    blacklist.add(oid)
    return whitelist, blacklist


def blacklist_offer(offer_id: int, gpu_name: str, reason: str, sync_drive: bool = True) -> bool:
    """Tự động thêm offer_id lỗi vào mục `## 2. Danh Sách Đen` trong vast_gpu_notes.md và Dual-Sync Drive."""
    oid = int(offer_id or 0)
    if oid <= 0 or not NOTES_PATH.is_file():
        return False

    _, existing_black = _load_gpu_notes()
    if oid in existing_black:
        return False

    safe_gpu = re.sub(r"\s+", " ", re.sub(r"[\r\n]+", " ", str(gpu_name or "Unknown GPU")).replace("|", "/")).strip()
    safe_reason = re.sub(r"\s+", " ", re.sub(r"[\r\n]+", " ", str(reason or "Lỗi GPU không rõ")).replace("|", "/")).strip()[:260]
    today_iso = datetime.date.today().isoformat()
    new_row = f"| `{oid}` | {safe_gpu} | {safe_reason} ({today_iso}). |"

    lines = NOTES_PATH.read_text(encoding="utf-8").splitlines()
    sec2_idx = -1
    insert_idx = -1
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith("## 2."):
            sec2_idx = i
            continue
        if sec2_idx >= 0:
            if s.startswith("## "):
                insert_idx = i
                break
            if s.startswith("|"):
                insert_idx = i + 1

    if sec2_idx < 0:
        return False
    if insert_idx < 0:
        insert_idx = len(lines)

    if insert_idx < len(lines) and lines[insert_idx].strip().startswith("## "):
        lines.insert(insert_idx, new_row)
        lines.insert(insert_idx + 1, "")
    else:
        lines.insert(insert_idx, new_row)

    NOTES_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[BLACKLIST-ADDED] Offer #{oid} ({safe_gpu}): {safe_reason}", flush=True)

    if sync_drive:
        try:
            r = subprocess.run(
                ["rclone", "copyto", str(NOTES_PATH), "gdrive:MT-Video/vast_gpu_notes.md"],
                capture_output=True,
                text=True,
                timeout=30,
                creationflags=_NO_WIN,
            )
            if r.returncode == 0:
                print("[BLACKLIST-SYNC] Dual-synced vast_gpu_notes.md -> gdrive:MT-Video/", flush=True)
            else:
                print(f"[BLACKLIST-SYNC-WARN] rclone rc={r.returncode}: {(r.stderr or '').strip()[:120]}", flush=True)
        except Exception as exc:
            print(f"[BLACKLIST-SYNC-WARN] {exc}", flush=True)
    return True


def _is_dual_nvenc(gpu_name: str) -> bool:
    """Kiểm tra bất kỳ GPU desktop nào có >= 2 chip NVENC song song (loại GPU laptop)."""
    gn = str(gpu_name or "").upper().replace("_", " ")
    if "LAPTOP" in gn:
        return False
    return any(
        k in gn
        for k in (
            "4070 TI", "4070S TI", "4070TI",
            "4080", "4090",
            "4000 ADA", "4500 ADA", "5000 ADA", "6000 ADA",
            "PRO 4500", "PRO 5000", "PRO 6000",
            "L40",
        )
    )


def find_gpu_offers(
    max_dph: float = 0.20,
    min_disk: int = 60,
    min_vram: int = 16,
    min_dlperf: float = 25.0,
    min_cuda: float = 13.2,
    max_net_cost: float = 0.004,
    max_storage_cost: float = 0.25,
    limit: int = 5,
    prefer_dual_nvenc: bool = True,
    min_reliability: float = 0.98,
    min_inet_down: int = 300,
    min_inet_up: int = 200,
    min_cpu_cores: int = 6,
) -> list[dict]:
    """Tìm GPU Vast.ai ưu tiên tốc độ (2x NVENC, mạng/CPU khỏe) trước rồi tối ưu tổng chi phí hiệu dụng (GPU + net)."""
    exe = str(VAST_EXE) if VAST_EXE.exists() else "vastai"
    key = get_vast_key()
    whitelist, blacklist = _load_gpu_notes()
    query = (
        f"gpu_ram>={min_vram} num_gpus=1 gpu_frac=1 compute_cap>=890 compute_cap<=900 "
        f"gpu_name notin [A100_SXM4,A100_PCIE,H100_SXM,H100_PCIE,H200,RTX_5070,RTX_5070_Ti,RTX_5080,RTX_5090] "
        f"dlperf>={min_dlperf} dph<={max_dph} reliability>{min_reliability} cuda_max_good>={min_cuda} "
        f"cpu_cores_effective>={min_cpu_cores} cpu_ram>=16 pcie_bw>=5 "
        f"inet_down>={min_inet_down} inet_up>={min_inet_up} "
        f"inet_down_cost<={max_net_cost} inet_up_cost<={max_net_cost} "
        f"storage_cost<={max_storage_cost} disk_space>={min_disk} "
        f"direct_port_count>=1 geolocation notin [CN] rented=False"
    )
    out = subprocess.check_output(
        [exe, "--raw", "search", "offers", query, "-o", "dlperf_per_dphtotal-", "--api-key", key],
        text=True,
        timeout=30,
        creationflags=_NO_WIN,
    )
    offers = json.loads(out) if out.strip() else []
    asia_pref = ("VN", "SG", "HK", "JP", "KR", "TW")
    filtered: list[dict] = []
    for o in offers:
        oid = int(o.get("id", 0))
        if oid in blacklist:
            continue
        gname = str(o.get("gpu_name") or "").upper()
        if any(bw in gname for bw in ("5070", "5080", "5090", "B200", "GB200")) or float(o.get("compute_cap") or 0) >= 1000:
            continue
        if o.get("verification") != "verified":
            continue
        if float(o.get("cuda_max_good") or 0) < min_cuda:
            continue
        dph = float(o.get("dph_total") or o.get("dph_base") or 999)
        if dph > max_dph:
            continue
        dl_cost = float(o.get("inet_down_cost") or 0)
        ul_cost = float(o.get("inet_up_cost") or 0)
        if dl_cost > max_net_cost or ul_cost > max_net_cost:
            continue
        eff_dph = dph + (dl_cost * 14.0 + ul_cost * 6.0)
        geo = str(o.get("geolocation") or "")
        is_asia = any(geo.endswith(f", {c}") or geo == c for c in asia_pref)
        is_dual = _is_dual_nvenc(gname)
        inet_down = float(o.get("inet_down") or 0)
        inet_up = float(o.get("inet_up") or 0)
        net_bonus = 1.12 if (inet_down >= 800 and inet_up >= 500) else (1.06 if (inet_down >= 400 and inet_up >= 250) else 1.0)
        cpu_bonus = 1.08 if int(o.get("cpu_cores_effective") or 0) >= 8 else 1.0
        dlp_per_usd = float(o.get("dlperf") or 0) / max(eff_dph, 0.01)
        score = dlp_per_usd * (1.15 if oid in whitelist else 1.0) * (1.05 if is_asia else 1.0) * net_bonus * cpu_bonus
        if prefer_dual_nvenc and is_dual:
            score *= 2.00
        o["_score"] = round(score, 2)
        o["_eff_dph"] = round(eff_dph, 4)
        o["_whitelisted"] = oid in whitelist
        o["_dual_nvenc"] = is_dual
        filtered.append(o)
    filtered.sort(key=lambda x: x["_score"], reverse=True)
    return filtered[:limit]


def get_vast_key() -> str:
    load_dotenv(ROOT / ".env", override=True)
    key = (os.getenv("VAST_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("Thieu VAST_API_KEY trong file .env")
    return key


def list_instances() -> list[dict]:
    exe = str(VAST_EXE) if VAST_EXE.exists() else "vastai"
    key = get_vast_key()
    out = subprocess.check_output([exe, "--raw", "show", "instances", "--api-key", key], text=True, timeout=30, creationflags=_NO_WIN)
    return json.loads(out) if out.strip() else []


def _log_cost_event(job_name: str, status: str, instance_id: int | None = None, notes: str = "") -> None:
    """Ghi nhận lượt chạy Vast.ai (kể cả lỗi) vào sổ chi phí, không làm gián đoạn luồng chính."""
    try:
        from vast_cost_tracker import log_run_event
        log_run_event(job_name=job_name, status=status, instance_id=instance_id, notes=notes)
    except Exception as exc:
        print(f"[COST-TRACKER] Khong ghi duoc log chi phi: {exc}", flush=True)


def destroy_instance(instance_id: int) -> None:
    exe = str(VAST_EXE) if VAST_EXE.exists() else "vastai"
    key = get_vast_key()
    print(f"[GPU-GUARD] Destroying Vast.ai instance #{instance_id}...", flush=True)
    for attempt in range(3):
        try:
            res = subprocess.run(
                [exe, "destroy", "instance", str(instance_id), "-y", "--api-key", key],
                capture_output=True, text=True, timeout=60, creationflags=_NO_WIN,
            )
            print(f"[GPU-GUARD] destroy rc={res.returncode} out={(res.stdout or res.stderr).strip()}", flush=True)
            alive = [x["id"] for x in list_instances() if int(x["id"]) == int(instance_id)]
            if not alive:
                print(f"[GPU-GUARD] Verified destroyed #{instance_id} cleanly.", flush=True)
                return
        except Exception as e:
            print(f"[GPU-GUARD] Retry destroy #{instance_id} ({attempt+1}/3): {type(e).__name__}", flush=True)
    print(f"[GPU-GUARD] Finished destroy attempts for #{instance_id}.", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Vast.ai GPU Auto-Destroy Guard")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_dest = sub.add_parser("destroy", help="Huy ngay GPU instance va xac nhan")
    p_dest.add_argument("--instance", type=int, required=True)

    p_bl = sub.add_parser("blacklist", help="Them offer_id loi vao Danh Sach Den vast_gpu_notes.md va sync Drive")
    p_bl.add_argument("--offer-id", type=int, required=True)
    p_bl.add_argument("--gpu-name", default="Unknown GPU")
    p_bl.add_argument("--reason", required=True)
    p_bl.add_argument("--no-sync", action="store_true")

    p_find = sub.add_parser("find-gpu", help="Tim GPU Vast.ai toi uu P/P (<= $0.20/h, RTX 40xx, mang re, loc Blacklist)")
    p_find.add_argument("--max-dph", type=float, default=0.20)
    p_find.add_argument("--min-disk", type=int, default=60)
    p_find.add_argument("--min-vram", type=int, default=16)
    p_find.add_argument("--min-dlperf", type=float, default=25.0)
    p_find.add_argument("--min-cuda", type=float, default=13.2, help="Yêu cầu CUDA driver tối thiểu (mặc định 13.2 cho onnxruntime-gpu 1.32+ / PyTorch cu132 / PyNvVideoCodec 3.0)")
    p_find.add_argument("--max-net-cost", type=float, default=0.004)
    p_find.add_argument("--max-storage-cost", type=float, default=0.25)
    p_find.add_argument("--prefer-dual-nvenc", action="store_true", default=True, help="Mặc định ưu tiên card 2x NVENC (RTX 4070 Ti / 4070S Ti / 4080 / 4080S) cho cả Chặng 1 & Chặng 3")
    p_find.add_argument("--no-dual-nvenc", action="store_true", help="Tắt ưu tiên 2x NVENC (dùng xếp hạng P/P thuần)")
    p_find.add_argument("--limit", type=int, default=5)
    p_find.add_argument("--json", action="store_true")

    p_run = sub.add_parser("run", help="Chay lenh co che tu huy GPU khi xong hoac loi")
    p_run.add_argument("--instance", type=int, required=True)
    p_run.add_argument("--destroy-mode", choices=["always", "on-error", "never"], default="on-error")
    p_run.add_argument("command", nargs=argparse.REMAINDER)

    p_det = sub.add_parser("remote-watch", help="Chay lenh detached tren GPU (chong rot SSH) va tu huy GPU neu loi hoac xong")
    p_det.add_argument("--instance", type=int, required=True)
    p_det.add_argument("--host", required=True)
    p_det.add_argument("--port", type=int, required=True)
    p_det.add_argument("--alt-host", default="")
    p_det.add_argument("--alt-port", type=int, default=0)
    p_det.add_argument("--job-name", required=True)
    p_det.add_argument("--remote-cmd", default="")
    p_det.add_argument("--attach", action="store_true", help="Theo doi tiep job da chay truoc do")
    p_det.add_argument("--destroy-mode", choices=["always", "on-error", "never"], default="on-error")
    p_det.add_argument("--poll-sec", type=int, default=20)
    args = ap.parse_args()

    if args.cmd == "destroy":
        destroy_instance(args.instance)
        return 0

    if args.cmd == "blacklist":
        added = blacklist_offer(args.offer_id, args.gpu_name, args.reason, sync_drive=(not args.no_sync))
        print("ADDED" if added else "SKIPPED_EXISTS", flush=True)
        return 0

    if args.cmd == "find-gpu":
        offers = find_gpu_offers(
            max_dph=args.max_dph,
            min_disk=args.min_disk,
            min_vram=args.min_vram,
            min_dlperf=args.min_dlperf,
            min_cuda=args.min_cuda,
            max_net_cost=args.max_net_cost,
            max_storage_cost=args.max_storage_cost,
            limit=args.limit,
            prefer_dual_nvenc=(not args.no_dual_nvenc),
        )
        if args.json:
            print(json.dumps(offers, ensure_ascii=False, indent=2))
            return 0 if offers else 1
        if not offers:
            print("[FIND-GPU] Khong tim thay offer nao dat chuan!", flush=True)
            return 1
        print(f"[FIND-GPU] Top {len(offers)} verified RTX 40xx offers (CUDA>={args.min_cuda:.1f}, dph<=${args.max_dph:.2f}/h, net<=${args.max_net_cost:.3f}/GB, disk>={args.min_disk}GB):")
        for idx, o in enumerate(offers, 1):
            oid = o["id"]
            wl = " [WHITELIST]" if o.get("_whitelisted") else ""
            dn = " [2x NVENC]" if o.get("_dual_nvenc") else ""
            dph = float(o.get("dph_total") or o.get("dph_base") or 0)
            eff = float(o.get("_eff_dph") or dph)
            dlp = float(o.get("dlperf") or 0)
            cmax = o.get("cuda_max_good")
            print(
                f"  {idx}. #{oid}{wl}{dn} | {o.get('gpu_name')} ({o.get('geolocation')}) | CUDA {cmax} | "
                f"${dph:.3f}/h (eff=${eff:.3f}/h) | dlperf={dlp:.1f} ({dlp/max(eff,0.01):.0f}/$) | "
                f"net=${o.get('inet_down_cost',0):.4f}/${o.get('inet_up_cost',0):.4f}/GB | "
                f"sto=${o.get('storage_cost',0):.3f} | disk={o.get('disk_space',0):.0f}GB"
            )
        best = offers[0]["id"]
        print(
            f"\nCreate command (best #{best}):\n"
            f'  .venv\\Scripts\\vastai.exe create instance {best} --image "${{VAST_DOCKER_IMAGE:-nvidia/cuda:13.2.1-cudnn-runtime-ubuntu24.04}}" '
            f'--disk {args.min_disk} --ssh --direct --env "-e NVIDIA_DRIVER_CAPABILITIES=all"'
        )
        return 0

    if args.cmd == "remote-watch":
        import time
        endpoints = [(args.host, args.port)]
        if args.alt_host and args.alt_port:
            endpoints.append((args.alt_host, args.alt_port))

        def mk_ssh(ep: tuple[str, int]) -> list[str]:
            return [
                "ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15",
                "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
                "-p", str(ep[1]), f"root@{ep[0]}",
            ]

        log_f = f"/workspace/{args.job_name}.log"
        done_f = f"/workspace/{args.job_name}.exit"
        pid_f = f"/workspace/{args.job_name}.pid"
        failed = False
        ep_idx = 0
        try:
            if not args.attach:
                if not args.remote_cmd:
                    raise ValueError("Can --remote-cmd khi khong dung --attach")
                launch_sh = (
                    f"rm -f {done_f}; "
                    f"nohup bash -lc '({args.remote_cmd}); echo $? > {done_f}' > {log_f} 2>&1 < /dev/null & "
                    f"echo $! > {pid_f}; echo LAUNCHED_PID=$(cat {pid_f})"
                )
                for _i in range(len(endpoints)):
                    try:
                        subprocess.run([*mk_ssh(endpoints[ep_idx]), launch_sh], check=True, timeout=30)
                        break
                    except Exception:
                        ep_idx = (ep_idx + 1) % len(endpoints)
                else:
                    raise RuntimeError("Khong ket noi duoc GPU de khoi chay remote-watch")

            net_errs = 0
            while True:
                time.sleep(args.poll_sec)
                ssh_base = mk_ssh(endpoints[ep_idx])
                try:
                    chk = subprocess.run(
                        [*ssh_base, f"if [ -f {done_f} ]; then echo EXIT=$(cat {done_f}); fi; tail -n 3 {log_f} 2>/dev/null || true"],
                        capture_output=True, text=True, timeout=30,
                    )
                except subprocess.TimeoutExpired:
                    chk = None
                if chk is None or chk.returncode != 0:
                    net_errs += 1
                    ep_idx = (ep_idx + 1) % len(endpoints)
                    print(f"[GPU-GUARD] Transient SSH error ({net_errs}/15) -> switch {endpoints[ep_idx]}", flush=True)
                    if net_errs >= 15:
                        raise RuntimeError("Mat ket noi SSH toi GPU qua 15 lan lien tiep")
                    continue
                net_errs = 0
                out = chk.stdout.strip()
                last_line = out.splitlines()[-1] if out else ""
                print(f"[GPU-WATCH:{args.job_name}] {last_line}", flush=True)
                for line in out.splitlines():
                    if line.startswith("EXIT="):
                        rc = int(line.split("=", 1)[1].strip())
                        if rc != 0:
                            tail = subprocess.run([*ssh_base, f"tail -n 35 {log_f}"], capture_output=True, text=True, timeout=20)
                            raise RuntimeError(f"Remote job {args.job_name} exited rc={rc}:\n{tail.stdout}")
                        print(f"[OK] Remote job {args.job_name} completed rc=0", flush=True)
                        return 0
        except Exception as exc:
            failed = True
            print(f"[GPU-GUARD] Remote watch failed: {exc}", file=sys.stderr, flush=True)
            raise
        finally:
            _log_cost_event(
                job_name=args.job_name,
                status="failed" if failed else "success",
                instance_id=args.instance,
            )
            if (args.destroy_mode == "always") or (args.destroy_mode == "on-error" and failed):
                destroy_instance(args.instance)

    cmd = args.command
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("Thieu lenh can chay sau `--`")

    failed = False
    try:
        subprocess.run(cmd, check=True)
        return 0
    except Exception as exc:
        failed = True
        print(f"[GPU-GUARD] Command failed: {exc}", file=sys.stderr, flush=True)
        raise
    finally:
        _log_cost_event(
            job_name=" ".join(cmd[:3]),
            status="failed" if failed else "success",
            instance_id=args.instance,
        )
        should_destroy = (args.destroy_mode == "always") or (args.destroy_mode == "on-error" and failed)
        if should_destroy:
            try:
                destroy_instance(args.instance)
            except Exception as de:
                print(f"[GPU-GUARD] CRITICAL ERROR destroying #{args.instance}: {de}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    sys.exit(main())
