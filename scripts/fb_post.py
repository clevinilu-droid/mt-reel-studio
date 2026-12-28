"""Đăng bài viết lên Bảng tin (Feed) Fanpage MT Reel qua Meta Graph API:
- Bài viết kèm video (Feed Video Post): /{page_id}/videos
- Bài viết kèm ảnh / thumbnail: /{page_id}/photos
- Bài viết chữ (Status): /{page_id}/feed

Cách dùng:
    .venv\\Scripts\\python.exe scripts\\fb_post.py --video "duong_dan\\clip.mp4" --title "Tiêu đề" --desc "Nội dung bài viết..."
    .venv\\Scripts\\python.exe scripts\\fb_post.py --photo "duong_dan\\anh.jpg" --desc "Nội dung bài viết..."
    .venv\\Scripts\\python.exe scripts\\fb_post.py --desc "Nội dung status..."
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fb_auth import GRAPH_VERSION, get_page_token


def _check_resp(resp: requests.Response, action: str) -> dict:
    try:
        data = resp.json()
    except Exception:
        data = {"raw": resp.text}
    if not resp.ok or "error" in data:
        raise RuntimeError(f"{action} thất bại (HTTP {resp.status_code}): {data}")
    return data


def _parse_schedule_ts(schedule_str: str) -> int:
    """Chuyển chuỗi thời gian (YYYY-MM-DD HH:MM hoặc ISO 8601) sang Unix timestamp."""
    s = schedule_str.strip()
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.astimezone()
    ts = int(dt.timestamp())
    if ts - int(time.time()) < 600:
        raise ValueError("Thời gian hẹn đăng (--schedule) phải cách hiện tại ít nhất 10 phút.")
    return ts


def post_video(
    video_path: Path,
    description: str,
    title: str = "",
    chunk_mb: int = 16,
    ai_generated: bool = False,
    schedule: str = "",
) -> dict:
    """Đăng bài viết kèm video lên Bảng tin Fanpage (tự dùng Resumable Upload cho file > 50MB)."""
    if not video_path.exists():
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")
    page_id, page_name, page_token = get_page_token()
    url = f"https://graph-video.facebook.com/{GRAPH_VERSION}/{page_id}/videos"
    file_size = video_path.stat().st_size

    scheduled_ts = _parse_schedule_ts(schedule) if schedule.strip() else None

    if file_size <= 50 * 1024 * 1024:
        payload = {"access_token": page_token, "description": description}
        if title.strip():
            payload["title"] = title.strip()
        if ai_generated:
            payload["is_ai_generated"] = "true"
        if scheduled_ts is not None:
            payload["published"] = "false"
            payload["scheduled_publish_time"] = str(scheduled_ts)
        with video_path.open("rb") as f:
            resp = requests.post(url, data=payload, files={"source": (video_path.name, f, "video/mp4")}, timeout=300)
        data = _check_resp(resp, "Đăng video Feed")
        return {"page": page_name, "page_id": page_id, "type": "video", "result": data}

    # Resumable upload cho video lớn (start -> transfer chunks -> finish)
    print(f"[FB-VIDEO] Bắt đầu Resumable Upload ({file_size / (1024 * 1024):.1f} MB)...", flush=True)
    start_resp = _check_resp(
        requests.post(url, data={"access_token": page_token, "upload_phase": "start", "file_size": str(file_size)}, timeout=60),
        "Khởi tạo upload video",
    )
    upload_session_id = start_resp["upload_session_id"]
    video_id = start_resp.get("video_id")
    start_offset = int(start_resp["start_offset"])
    end_offset = int(start_resp["end_offset"])
    chunk_bytes = chunk_mb * 1024 * 1024

    sess = requests.Session()
    with video_path.open("rb") as f:
        while start_offset < end_offset:
            read_len = min(end_offset - start_offset, chunk_bytes)
            f.seek(start_offset)
            chunk = f.read(read_len)
            tr_resp = None
            for attempt in range(6):
                try:
                    r = sess.post(
                        url,
                        data={
                            "access_token": page_token,
                            "upload_phase": "transfer",
                            "upload_session_id": upload_session_id,
                            "start_offset": str(start_offset),
                        },
                        files={"video_file_chunk": (video_path.name, chunk, "application/octet-stream")},
                        timeout=300,
                    )
                    tr_resp = _check_resp(r, f"Upload chunk {start_offset}")
                    break
                except (requests.RequestException, RuntimeError) as exc:
                    if attempt == 5:
                        raise
                    wait_s = min(20, 2 * (attempt + 1))
                    print(f"[FB-VIDEO] Retry chunk {start_offset} ({attempt+1}/6) sau {wait_s}s: {exc}", flush=True)
                    time.sleep(wait_s)
            start_offset = int(tr_resp["start_offset"])
            end_offset = int(tr_resp["end_offset"])
            pct = min(100.0, start_offset * 100.0 / file_size)
            print(f"[FB-VIDEO] Đã tải lên {pct:.1f}% ({start_offset / (1024 * 1024):.1f}/{file_size / (1024 * 1024):.1f} MB)", flush=True)

    fin_payload = {
        "access_token": page_token,
        "upload_phase": "finish",
        "upload_session_id": upload_session_id,
        "description": description,
    }
    if title.strip():
        fin_payload["title"] = title.strip()
    if ai_generated:
        fin_payload["is_ai_generated"] = "true"
    if scheduled_ts is not None:
        fin_payload["published"] = "false"
        fin_payload["scheduled_publish_time"] = str(scheduled_ts)
    fin_resp = _check_resp(requests.post(url, data=fin_payload, timeout=120), "Hoàn tất đăng video Feed")
    return {
        "page": page_name,
        "page_id": page_id,
        "type": "video",
        "video_id": video_id,
        "ai_generated": ai_generated,
        "scheduled_publish_time": scheduled_ts,
        "result": fin_resp,
    }


def post_photo(photo_path: Path, caption: str) -> dict:
    """Đăng bài viết kèm ảnh lên Bảng tin Fanpage."""
    if not photo_path.exists():
        raise FileNotFoundError(f"Không tìm thấy ảnh: {photo_path}")
    page_id, page_name, page_token = get_page_token()
    url = f"https://graph.facebook.com/{GRAPH_VERSION}/{page_id}/photos"
    payload = {"access_token": page_token, "caption": caption}
    with photo_path.open("rb") as f:
        resp = requests.post(url, data=payload, files={"source": (photo_path.name, f)}, timeout=120)
    data = _check_resp(resp, "Đăng ảnh Feed")
    return {"page": page_name, "page_id": page_id, "type": "photo", "result": data}


def post_status(message: str, link: str = "") -> dict:
    """Đăng bài viết chữ (tùy chọn kèm link) lên Bảng tin Fanpage."""
    page_id, page_name, page_token = get_page_token()
    url = f"https://graph.facebook.com/{GRAPH_VERSION}/{page_id}/feed"
    payload = {"access_token": page_token, "message": message}
    if link.strip():
        payload["link"] = link.strip()
    resp = requests.post(url, data=payload, timeout=30)
    data = _check_resp(resp, "Đăng status Feed")
    return {"page": page_name, "page_id": page_id, "type": "status", "result": data}


def main() -> int:
    parser = argparse.ArgumentParser(description="Đăng bài viết (Video / Ảnh / Status) lên Bảng tin Fanpage.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--video", help="Đường dẫn file video .mp4 để đăng kèm bài viết")
    group.add_argument("--photo", help="Đường dẫn file ảnh .jpg/.png để đăng kèm bài viết")
    parser.add_argument("--title", default="", help="Tiêu đề video (chỉ dùng khi --video)")
    parser.add_argument("--desc", required=True, help="Nội dung bài viết / caption")
    parser.add_argument("--link", default="", help="Link đính kèm (chỉ dùng khi đăng status, không khuyến khích cho Page mới)")
    parser.add_argument("--ai", action="store_true", help="Gắn nhãn 'Được làm bởi AI' (is_ai_generated=true)")
    parser.add_argument("--schedule", default="", help="Hẹn giờ đăng video (VD: '2026-12-07 10:00' theo giờ máy)")
    args = parser.parse_args()

    if args.video:
        res = post_video(Path(args.video), args.desc, args.title, ai_generated=args.ai, schedule=args.schedule)
    elif args.photo:
        res = post_photo(Path(args.photo), args.desc)
    else:
        res = post_status(args.desc, args.link)

    print("ĐĂNG BÀI FANPAGE THÀNH CÔNG:")
    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
