"""Đăng Facebook Reels lên Fanpage MT Reel qua Meta Graph API.

Cách dùng:
    .venv\\Scripts\\python.exe scripts\\fb_upload_reels.py --video "duong_dan\\clip.mp4" --desc "Caption khong link..."
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fb_auth import GRAPH_VERSION, get_page_token


def _post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _parse_schedule_ts(schedule_str: str) -> int:
    """Chuyển chuỗi thời gian (YYYY-MM-DD HH:MM hoặc ISO 8601) sang Unix timestamp."""
    dt = datetime.fromisoformat(schedule_str.strip())
    if dt.tzinfo is None:
        dt = dt.astimezone()
    ts = int(dt.timestamp())
    if ts - int(time.time()) < 600:
        raise ValueError("Thời gian hẹn đăng (--schedule) phải cách hiện tại ít nhất 10 phút.")
    return ts


def upload_reel(
    video_path: Path,
    description: str,
    ai_generated: bool = False,
    schedule: str = "",
) -> dict:
    """Thực hiện 3 bước chuẩn của Meta Reels API: start -> rupload -> finish."""
    if not video_path.exists():
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

    page_id, page_name, page_token = get_page_token()
    size = video_path.stat().st_size

    # 1. Start upload session
    start_resp = _post_json(
        f"https://graph.facebook.com/{GRAPH_VERSION}/{page_id}/video_reels",
        {"upload_phase": "start", "access_token": page_token},
    )
    video_id = start_resp.get("video_id")
    upload_url = start_resp.get("upload_url")
    if not video_id or not upload_url:
        raise RuntimeError(f"Khởi tạo Reels thất bại: {start_resp}")

    # 2. Upload binary MP4 (stream trực tiếp từ đĩa tránh nạp cả file vào RAM, có retry)
    up_json: dict = {}
    for attempt in range(4):
        try:
            with video_path.open("rb") as f:
                up_req = urllib.request.Request(
                    upload_url,
                    data=f,
                    headers={
                        "Authorization": f"OAuth {page_token}",
                        "offset": "0",
                        "file_size": str(size),
                        "Content-Length": str(size),
                        "Content-Type": "application/octet-stream",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(up_req, timeout=300) as up_resp:
                    up_json = json.loads(up_resp.read().decode("utf-8"))
            break
        except Exception as exc:
            if attempt == 3:
                raise
            wait_s = 2 * (attempt + 1)
            print(f"[FB-REELS] Retry upload ({attempt + 1}/4) sau {wait_s}s: {exc}", flush=True)
            time.sleep(wait_s)
    if not up_json.get("success", True):
        raise RuntimeError(f"Upload file Reels thất bại: {up_json}")

    # 3. Finish & Publish / Schedule
    scheduled_ts = _parse_schedule_ts(schedule) if schedule.strip() else None
    finish_params = {
        "access_token": page_token,
        "video_id": video_id,
        "upload_phase": "finish",
        "video_state": "SCHEDULED" if scheduled_ts is not None else "PUBLISHED",
        "description": description,
    }
    if scheduled_ts is not None:
        finish_params["scheduled_publish_time"] = str(scheduled_ts)
    if ai_generated:
        finish_params["is_ai_generated"] = "true"
    finish_url = (
        f"https://graph.facebook.com/{GRAPH_VERSION}/{page_id}/video_reels?"
        + urllib.parse.urlencode(finish_params)
    )
    finish_req = urllib.request.Request(finish_url, data=b"", method="POST")
    with urllib.request.urlopen(finish_req, timeout=30) as fin_resp:
        fin_json = json.loads(fin_resp.read().decode("utf-8"))

    return {"page": page_name, "page_id": page_id, "video_id": video_id, "result": fin_json}


def main() -> int:
    parser = argparse.ArgumentParser(description="Đăng Facebook Reels lên Fanpage.")
    parser.add_argument("--video", required=True, help="Đường dẫn file .mp4 (9:16)")
    parser.add_argument("--desc", required=True, help="Caption cho Reels (không chèn link)")
    parser.add_argument("--ai", action="store_true", help="Gắn nhãn 'Được làm bởi AI' (is_ai_generated=true)")
    parser.add_argument("--schedule", default="", help="Hẹn giờ đăng (YYYY-MM-DD HH:MM hoặc ISO 8601)")
    args = parser.parse_args()

    res = upload_reel(Path(args.video), args.desc, ai_generated=args.ai, schedule=args.schedule)
    print("=== ĐĂNG FACEBOOK REELS THÀNH CÔNG ===")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
