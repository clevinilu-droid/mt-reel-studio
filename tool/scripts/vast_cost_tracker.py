"""
Theo dõi chi phí Vast.ai thực tế theo mốc thời gian (Cost Ledger):
- Chốt mốc (baseline) từ thời điểm khởi tạo (hoặc reset), tính mọi khoản chi phát sinh
  trên tài khoản Vast.ai (bao gồm GPU, ổ đĩa, băng thông, kể cả các lần chạy lỗi phải làm lại).
- Công thức chi phí thực tế (real-time, không trễ theo chu kỳ chốt hóa đơn):
    spent = (current_deposited - baseline_deposited) + (baseline_credit - current_credit)
- Ghi nhận log từng lần chạy (vast_guard / thủ công) và thời lượng video hoàn thành
  để tính chính xác: Trung bình mỗi giờ video tốn bao nhiêu USD / VNĐ.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
VAST_EXE = ROOT / ".venv" / "Scripts" / "vastai.exe"
LEDGER_PATH = ROOT / "data" / "vast_cost_ledger.json"
DEFAULT_USD_VND = 25500


def _now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def get_vast_key() -> str:
    load_dotenv(ROOT / ".env", override=True)
    key = (os.getenv("VAST_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("Thiếu VAST_API_KEY trong file .env")
    return key


def _run_vast_json(args: list[str]) -> dict | list:
    exe = str(VAST_EXE) if VAST_EXE.exists() else "vastai"
    key = get_vast_key()
    out = subprocess.check_output([exe, *args, "--raw", "--api-key", key], text=True, timeout=30)
    return json.loads(out) if out.strip() else {}


def fetch_vast_account_snapshot() -> dict:
    """Lấy số dư credit hiện tại và tổng tiền đã nạp thành công từ Vast.ai."""
    user = _run_vast_json(["show", "user"])
    credit = float(user.get("credit") or 0.0)
    balance = float(user.get("balance") or 0.0)

    # Lấy toàn bộ lịch sử nạp tiền (invoices -i) từ 2026-10-01 đến ngày mai
    end_date = (datetime.date.today() + datetime.timedelta(days=1)).isoformat()
    inv = _run_vast_json([
        "show", "invoices-v1", "-i",
        "-s", "2026-10-01", "-e", end_date, "-l", "100",
    ])
    total_deposited = 0.0
    deposits: list[dict] = []
    for r in inv.get("results", []):
        desc = str(r.get("description") or "")
        amt = float(r.get("amount") or 0.0)
        if "Failed" in desc:
            continue
        # Trên Vast.ai, giao dịch nạp tiền (credit) mang dấu âm trong invoice
        dep = -amt
        total_deposited += dep
        deposits.append({
            "start": r.get("start"),
            "amount": round(dep, 4),
            "description": desc,
        })

    return {
        "timestamp": _now_iso(),
        "credit": credit,
        "balance": balance,
        "total_deposited": round(total_deposited, 4),
        "deposit_count": len(deposits),
    }


def fetch_charges_since(start_date: str) -> dict:
    """Lấy chi tiết các khoản charge (GPU, disk, bwd, bwu) từ start_date (YYYY-MM-DD)."""
    end_date = (datetime.date.today() + datetime.timedelta(days=1)).isoformat()
    all_results: list[dict] = []
    next_tok = None
    for _ in range(10):
        cmd = [
            "show", "invoices-v1", "-c",
            "-s", start_date, "-e", end_date, "-l", "100",
        ]
        if next_tok:
            cmd += ["-t", next_tok]
        data = _run_vast_json(cmd)
        all_results.extend(data.get("results", []))
        next_tok = data.get("next_token")
        if not next_tok:
            break

    by_cat = {"gpu": 0.0, "disk": 0.0, "bwd": 0.0, "bwu": 0.0, "other": 0.0}
    gpu_hours = 0.0
    instances: dict[str, float] = {}
    for r in all_results:
        src = str(r.get("source") or "unknown")
        amt = float(r.get("amount") or 0.0)
        instances[src] = round(instances.get(src, 0.0) + amt, 4)
        for it in r.get("items", []):
            t = str(it.get("type") or "other")
            val = float(it.get("amount") or 0.0)
            if t in by_cat:
                by_cat[t] += val
            else:
                by_cat["other"] += val
            if t == "gpu":
                desc = str(it.get("description") or "")
                if "hours" in desc:
                    try:
                        gpu_hours += float(desc.split(" hours")[0])
                    except Exception:
                        pass

    return {
        "count": len(all_results),
        "total": round(sum(by_cat.values()), 4),
        "by_category": {k: round(v, 4) for k, v in by_cat.items() if v > 0 or k in ("gpu", "disk", "bwd", "bwu")},
        "gpu_hours": round(gpu_hours, 3),
        "by_instance": instances,
    }


def load_ledger() -> dict:
    if LEDGER_PATH.is_file():
        return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    return {}


def save_ledger(data: dict) -> None:
    LEDGER_PATH.parent.mkdir(parents=True, exist_ok=True)
    LEDGER_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def init_baseline(force: bool = False) -> dict:
    if LEDGER_PATH.is_file() and not force:
        return load_ledger()
    snap = fetch_vast_account_snapshot()
    ledger = {
        "baseline": {
            "started_at": snap["timestamp"],
            "start_date": snap["timestamp"][:10],
            "credit": snap["credit"],
            "total_deposited": snap["total_deposited"],
        },
        "last_snapshot": snap,
        "runs": [],
        "videos": [],
    }
    save_ledger(ledger)
    return ledger


def log_run_event(
    job_name: str,
    status: str,
    instance_id: int | None = None,
    notes: str = "",
) -> None:
    """Ghi nhận 1 lần chạy Vast.ai (thành công hoặc lỗi) vào ledger."""
    ledger = init_baseline(force=False)
    prev_snap = ledger.get("last_snapshot") or ledger["baseline"]
    try:
        curr_snap = fetch_vast_account_snapshot()
        delta_spent = (curr_snap["total_deposited"] - prev_snap["total_deposited"]) + (
            prev_snap["credit"] - curr_snap["credit"]
        )
        ledger["last_snapshot"] = curr_snap
    except Exception:
        curr_snap = None
        delta_spent = None

    ledger.setdefault("runs", []).append({
        "timestamp": _now_iso(),
        "job_name": job_name,
        "instance_id": instance_id,
        "status": status,
        "delta_spent_usd": round(delta_spent, 4) if delta_spent is not None else None,
        "credit_after": round(curr_snap["credit"], 4) if curr_snap else None,
        "notes": notes,
    })
    save_ledger(ledger)


def add_video_record(
    project: str,
    episode: str,
    duration_min: float,
    status: str = "success",
    notes: str = "",
) -> dict:
    ledger = init_baseline(force=False)
    rec = {
        "timestamp": _now_iso(),
        "project": project,
        "episode": episode,
        "duration_min": round(float(duration_min), 2),
        "status": status,
        "notes": notes,
    }
    ledger.setdefault("videos", []).append(rec)
    save_ledger(ledger)
    return ledger


def build_report(usd_vnd: int = DEFAULT_USD_VND) -> dict:
    ledger = init_baseline(force=False)
    base = ledger["baseline"]
    curr = fetch_vast_account_snapshot()
    ledger["last_snapshot"] = curr
    save_ledger(ledger)

    # Chi phí thực tế từ mốc baseline (bao gồm mọi lần lỗi, chạy lại, lưu trữ, băng thông)
    spent_usd = (curr["total_deposited"] - base["total_deposited"]) + (base["credit"] - curr["credit"])
    spent_usd = max(0.0, spent_usd)
    new_deposits = curr["total_deposited"] - base["total_deposited"]

    charges = fetch_charges_since(base["start_date"])
    videos = ledger.get("videos", [])
    ok_videos = [v for v in videos if v.get("status", "success") == "success"]
    total_video_min = sum(float(v.get("duration_min") or 0) for v in ok_videos)
    total_video_hr = total_video_min / 60.0

    cost_per_hr = (spent_usd / total_video_hr) if total_video_hr > 0 else None
    runs = ledger.get("runs", [])
    failed_runs = [r for r in runs if r.get("status") != "success"]

    return {
        "baseline_started_at": base["started_at"],
        "report_at": curr["timestamp"],
        "baseline_credit": round(base["credit"], 4),
        "current_credit": round(curr["credit"], 4),
        "new_deposits_usd": round(new_deposits, 4),
        "total_spent_usd": round(spent_usd, 4),
        "total_spent_vnd": round(spent_usd * usd_vnd),
        "settled_charges_since_start_date": charges,
        "runs_total": len(runs),
        "runs_failed": len(failed_runs),
        "videos_completed_count": len(ok_videos),
        "total_video_min": round(total_video_min, 2),
        "total_video_hr": round(total_video_hr, 3),
        "cost_per_video_hr_usd": round(cost_per_hr, 4) if cost_per_hr is not None else None,
        "cost_per_video_hr_vnd": round(cost_per_hr * usd_vnd) if cost_per_hr is not None else None,
    }


def print_report(rep: dict, usd_vnd: int = DEFAULT_USD_VND) -> None:
    print(f"=== BÁO CÁO CHI PHÍ VAST.AI (TỪ MỐC {rep['baseline_started_at']}) ===")
    print(f"- Số dư lúc chốt mốc : ${rep['baseline_credit']:.4f}")
    print(f"- Nạp thêm từ mốc     : ${rep['new_deposits_usd']:.2f}")
    print(f"- Số dư hiện tại      : ${rep['current_credit']:.4f}")
    print(f"- TỔNG CHI PHÍ ĐÃ TIÊU: ${rep['total_spent_usd']:.4f} (~{rep['total_spent_vnd']:,}đ, tỷ giá {usd_vnd:,})")
    print(f"- Số lượt chạy ghi nhận: {rep['runs_total']} lượt (lỗi/hủy: {rep['runs_failed']} lượt)")
    if rep["total_video_hr"] > 0:
        print(
            f"- Video hoàn thành    : {rep['videos_completed_count']} video "
            f"({rep['total_video_min']:.1f} phút = {rep['total_video_hr']:.2f} giờ)"
        )
        print(
            f"- TRUNG BÌNH / GIỜ VIDEO: ${rep['cost_per_video_hr_usd']:.4f}/giờ "
            f"(~{rep['cost_per_video_hr_vnd']:,}đ/giờ)"
        )
    else:
        print("- Video hoàn thành    : 0 video (chưa có video hoàn thành sau mốc)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Theo dõi chi phí Vast.ai từ mốc mới")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("reset", help="Chốt lại mốc chi phí mới từ thời điểm hiện tại")
    p_init.add_argument("--yes", action="store_true", help="Xác nhận reset mốc")

    p_rep = sub.add_parser("report", help="Đồng bộ Vast.ai và in báo cáo chi phí từ mốc")
    p_rep.add_argument("--json", action="store_true")
    p_rep.add_argument("--usd-vnd", type=int, default=DEFAULT_USD_VND)

    p_run = sub.add_parser("log-run", help="Ghi nhận 1 lượt chạy Vast.ai (thành công/lỗi)")
    p_run.add_argument("--job", required=True)
    p_run.add_argument("--status", choices=["success", "failed", "destroyed"], required=True)
    p_run.add_argument("--instance", type=int, default=None)
    p_run.add_argument("--notes", default="")

    p_vid = sub.add_parser("add-video", help="Ghi nhận 1 video đã xử lý xong (hoặc lỗi) để tính $/giờ")
    p_vid.add_argument("--project", required=True)
    p_vid.add_argument("--episode", required=True)
    p_vid.add_argument("--duration-min", type=float, required=True)
    p_vid.add_argument("--status", choices=["success", "failed"], default="success")
    p_vid.add_argument("--notes", default="")

    args = ap.parse_args()
    if args.cmd == "reset":
        ledger = init_baseline(force=True)
        print(json.dumps(ledger["baseline"], ensure_ascii=False, indent=2))
        return 0
    if args.cmd == "report":
        rep = build_report(usd_vnd=args.usd_vnd)
        if args.json:
            print(json.dumps(rep, ensure_ascii=False, indent=2))
        else:
            print_report(rep, usd_vnd=args.usd_vnd)
        return 0
    if args.cmd == "log-run":
        log_run_event(args.job, args.status, instance_id=args.instance, notes=args.notes)
        print(f"[COST-TRACKER] Logged run: {args.job} ({args.status})")
        return 0
    if args.cmd == "add-video":
        add_video_record(args.project, args.episode, args.duration_min, status=args.status, notes=args.notes)
        print(f"[COST-TRACKER] Added video: {args.project}/{args.episode} ({args.duration_min:.1f}m, {args.status})")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
