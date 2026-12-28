"""Lấy thông tin và danh sách video + số liệu thực tế từ TikTok API v2.

Cách dùng:
    .venv\\Scripts\\python.exe scripts\\tiktok_stats.py
"""
from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiktok_auth import get_access_token


def api_get(url: str, token: str) -> dict:
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {token}"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def api_post_json(url: str, token: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    token = get_access_token()

    user_resp = api_get(
        "https://open.tiktokapis.com/v2/user/info/?fields=open_id,union_id,avatar_url,display_name",
        token,
    )
    print("=== TIKTOK USER INFO ===")
    print(json.dumps(user_resp.get("data", {}).get("user", {}), ensure_ascii=False, indent=2))

    fields = "id,create_time,title,video_description,duration,height,width,share_url,like_count,comment_count,share_count,view_count"
    all_videos: list[dict] = []
    cursor = 0
    has_more = True
    while has_more:
        v_resp = api_post_json(
            f"https://open.tiktokapis.com/v2/video/list/?fields={fields}",
            token,
            {"max_count": 20, "cursor": cursor},
        )
        data = v_resp.get("data", {})
        for v in data.get("videos", []):
            ts = int(v.get("create_time", 0))
            v["created_at"] = (
                datetime.fromtimestamp(ts, tz=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")
                if ts
                else ""
            )
            all_videos.append(v)
        has_more = bool(data.get("has_more"))
        cursor = int(data.get("cursor", 0))
        if not data.get("videos"):
            break

    all_videos.sort(key=lambda x: int(x.get("view_count", 0)), reverse=True)
    total_views = sum(int(v.get("view_count", 0)) for v in all_videos)
    total_likes = sum(int(v.get("like_count", 0)) for v in all_videos)
    total_comments = sum(int(v.get("comment_count", 0)) for v in all_videos)
    total_shares = sum(int(v.get("share_count", 0)) for v in all_videos)

    print(f"\n=== TỔNG HỢP VIDEO ({len(all_videos)} video) ===")
    print(f"Tổng views: {total_views:,} | Likes: {total_likes:,} | Comments: {total_comments:,} | Shares: {total_shares:,}")
    print("\n=== CHI TIẾT TỪNG VIDEO ===")
    for idx, v in enumerate(all_videos, 1):
        print(
            f"{idx:2d}. [{v.get('view_count', 0):>6,} views | {v.get('like_count', 0):>3} likes | "
            f"{v.get('comment_count', 0):>2} cmt | {v.get('share_count', 0):>2} share | "
            f"{v.get('duration', 0):>3}s | {v.get('width', 0)}x{v.get('height', 0)} | {v.get('created_at', '')}] "
            f"{v.get('title') or v.get('video_description', '')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
