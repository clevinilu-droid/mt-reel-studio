"""Xem thông tin & danh sách Reels / Video trên Fanpage Facebook qua Graph API.

Cách dùng:
    .venv\\Scripts\\python.exe scripts\\fb_stats.py
"""
from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fb_auth import GRAPH_VERSION, get_page_token


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    page_id, page_name, page_token = get_page_token()

    page_info = _get_json(
        f"https://graph.facebook.com/{GRAPH_VERSION}/{page_id}?"
        + urllib.parse.urlencode(
            {
                "fields": "id,name,link,fan_count,followers_count",
                "access_token": page_token,
            }
        )
    )
    print("=== FANPAGE INFO ===")
    print(json.dumps(page_info, ensure_ascii=False, indent=2))

    reels = _get_json(
        f"https://graph.facebook.com/{GRAPH_VERSION}/{page_id}/video_reels?"
        + urllib.parse.urlencode(
            {
                "fields": "id,description,created_time,length,permalink_url,views",
                "limit": 20,
                "access_token": page_token,
            }
        )
    )
    items = reels.get("data", [])
    print(f"\n=== REELS ({len(items)}) ===")
    for idx, r in enumerate(items, 1):
        desc = (r.get("description") or "").replace("\n", " ")[:90]
        print(
            f"{idx:2d}. [{r.get('views', 0):>6} views | {r.get('length', 0)}s | "
            f"{str(r.get('created_time', ''))[:16]}] {desc} | {r.get('permalink_url', '')}"
        )

    posts = _get_json(
        f"https://graph.facebook.com/{GRAPH_VERSION}/{page_id}/posts?"
        + urllib.parse.urlencode(
            {
                "fields": "id,message,created_time,permalink_url",
                "limit": 10,
                "access_token": page_token,
            }
        )
    )
    p_items = posts.get("data", [])
    print(f"\n=== FEED POSTS ({len(p_items)}) ===")
    for idx, p in enumerate(p_items, 1):
        msg = (p.get("message") or "").replace("\n", " ")[:90]
        print(
            f"{idx:2d}. [{str(p.get('created_time', ''))[:16]}] "
            f"{msg or '(khong co caption)'} | {p.get('permalink_url', '')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
