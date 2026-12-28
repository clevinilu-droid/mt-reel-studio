"""Quét số liệu trend thực tế trên YouTube (30 ngày qua) + YouTube Autocomplete.

Cách dùng:
    .venv\\Scripts\\python.exe scripts\\youtube_trend_scan.py
    .venv\\Scripts\\python.exe scripts\\youtube_trend_scan.py --days 30 --region VN
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from googleapiclient.discovery import build

sys.path.insert(0, str(Path(__file__).resolve().parent))
from youtube_auth import get_credentials

PRESET_QUERIES = {
    "vi": [
        "phim ngắn trung quốc",
        "phim tổng tài",
        "phim xuyên không",
        "phim trọng sinh",
        "phim niên đại 80",
        "phim ngắn báo thù",
    ],
    "vi_review": [
        "review phim trung quốc",
        "tóm tắt phim trung quốc",
        "review phim khởi nghiệp",
        "review phim niên đại",
        "review phim hay",
        "tóm tắt phim hay",
    ],
    "en": [
        "short drama full movie",
        "billionaire CEO full movie",
        "revenge short drama full",
        "ai short film full movie",
        "alpha werewolf full movie",
        "english dubbed drama full movie",
    ],
}

PRESET_AUTOCOMPLETE = {
    "vi": [
        "phim ngắn trung quốc ",
        "phim tổng tài ",
        "phim xuyên không ",
        "phim trọng sinh ",
        "phim niên đại ",
    ],
    "vi_review": [
        "review phim ",
        "review phim trung quốc ",
        "tóm tắt phim ",
        "review phim khởi nghiệp ",
        "review phim niên đại ",
    ],
    "en": [
        "short drama ",
        "billionaire full movie ",
        "revenge drama ",
        "ai short film ",
        "english dubbed drama ",
    ],
}


def parse_iso_duration_minutes(dur: str) -> float:
    """Chuyển chuỗi ISO 8601 duration (PT1H20M5S) sang phút."""
    m = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", dur or "")
    if not m:
        return 0.0
    h = int(m.group(1) or 0)
    mins = int(m.group(2) or 0)
    s = int(m.group(3) or 0)
    return round(h * 60 + mins + s / 60.0, 1)


def fetch_autocomplete(prefix: str, hl: str = "vi", gl: str = "VN") -> list[str]:
    """Lấy danh sách gợi ý tìm kiếm thật từ YouTube Autocomplete."""
    url = (
        "https://suggestqueries.google.com/complete/search?"
        + urllib.parse.urlencode(
            {"client": "firefox", "ds": "yt", "hl": hl, "gl": gl, "q": prefix}
        )
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, list) and len(data) > 1 and isinstance(data[1], list):
                return [str(x) for x in data[1]]
    except Exception as exc:
        print(f"[WARN] Autocomplete '{prefix}' lỗi: {exc}", file=sys.stderr)
    return []


def scan_youtube_trends(
    queries: list[str],
    autocomplete_prefixes: list[str],
    days: int = 30,
    region: str = "VN",
    lang: str = "vi",
    max_per_query: int = 50,
) -> dict:
    """Quét top video mới trong N ngày qua theo từng từ khóa."""
    creds = get_credentials()
    yt = build("youtube", "v3", credentials=creds)

    now = datetime.now(timezone.utc)
    published_after = (now - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")

    video_queries: dict[str, list[str]] = {}
    for q in queries:
        resp = (
            yt.search()
            .list(
                part="snippet",
                q=q,
                type="video",
                order="viewCount",
                publishedAfter=published_after,
                regionCode=region,
                relevanceLanguage=lang,
                maxResults=max_per_query,
            )
            .execute()
        )
        for item in resp.get("items", []):
            vid = item.get("id", {}).get("videoId")
            if vid:
                video_queries.setdefault(vid, []).append(q)

    all_ids = list(video_queries.keys())
    videos: list[dict] = []
    for i in range(0, len(all_ids), 50):
        batch = all_ids[i : i + 50]
        v_resp = (
            yt.videos()
            .list(part="snippet,statistics,contentDetails", id=",".join(batch))
            .execute()
        )
        for v in v_resp.get("items", []):
            snip = v.get("snippet", {})
            stats = v.get("statistics", {})
            dur_min = parse_iso_duration_minutes(
                v.get("contentDetails", {}).get("duration", "")
            )
            pub_str = snip.get("publishedAt", "")
            pub_dt = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
            age_days = max((now - pub_dt).total_seconds() / 86400.0, 0.5)
            views = int(stats.get("viewCount", 0))
            likes = int(stats.get("likeCount", 0))
            comments = int(stats.get("commentCount", 0))
            videos.append(
                {
                    "id": v["id"],
                    "url": f"https://youtu.be/{v['id']}",
                    "title": snip.get("title", ""),
                    "channel": snip.get("channelTitle", ""),
                    "publishedAt": pub_str[:10],
                    "age_days": round(age_days, 1),
                    "duration_min": dur_min,
                    "views": views,
                    "views_per_day": round(views / max(age_days, 1.0), 1),
                    "likes": likes,
                    "comments": comments,
                    "matched_queries": video_queries.get(v["id"], []),
                }
            )

    videos.sort(key=lambda x: x["views_per_day"], reverse=True)

    autocomplete = {
        p.strip(): fetch_autocomplete(p, hl=lang, gl=region)
        for p in autocomplete_prefixes
    }

    return {
        "scanned_at": now.isoformat(),
        "days": days,
        "region": region,
        "total_unique_videos": len(videos),
        "long_form": [v for v in videos if v["duration_min"] >= 10.0],
        "shorts_or_short": [v for v in videos if v["duration_min"] < 10.0],
        "autocomplete": autocomplete,
    }


def scan_topic_keywords(
    topics: list[str],
    region: str = "VN",
    lang: str = "vi",
    top_n: int = 5,
) -> dict:
    """Quét nhanh YouTube Autocomplete + Top đối thủ Search cho từ khóa riêng của 1 bộ phim."""
    creds = get_credentials()
    yt = build("youtube", "v3", credentials=creds)

    results: dict[str, dict] = {}
    for raw in topics:
        kw = raw.strip()
        if not kw:
            continue
        suggestions = fetch_autocomplete(kw, hl=lang, gl=region)
        resp = (
            yt.search()
            .list(
                part="snippet",
                q=kw,
                type="video",
                maxResults=top_n,
                regionCode=region,
                relevanceLanguage=lang,
            )
            .execute()
        )
        competitors = [
            {
                "id": it["id"]["videoId"],
                "channel": it["snippet"].get("channelTitle", ""),
                "title": it["snippet"].get("title", ""),
                "publishedAt": it["snippet"].get("publishedAt", "")[:10],
            }
            for it in resp.get("items", [])
            if it.get("id", {}).get("videoId")
        ]
        results[kw] = {"autocomplete": suggestions, "top_search": competitors}
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Quét trend YouTube theo ngách phim ngắn.")
    parser.add_argument("--days", type=int, default=30, help="Số ngày gần nhất (mặc định: 30)")
    parser.add_argument("--region", default="VN", help="Mã quốc gia (mặc định: VN)")
    parser.add_argument("--lang", default="vi", help="Ngôn ngữ ưu tiên (mặc định: vi)")
    parser.add_argument("--preset", default="vi", choices=["vi", "vi_review", "en"], help="Bộ từ khóa (vi, vi_review hoặc en)")
    parser.add_argument("--mode", default="full", choices=["full", "review"], help="Chế độ quét (full hoặc review)")
    parser.add_argument(
        "--topic",
        default="",
        help="Từ khóa riêng của phim (cách nhau bởi dấu phẩy) để quét Suggest + đối thủ Search trực tiếp",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Đường dẫn lưu JSON kết quả (tùy chọn)",
    )
    args = parser.parse_args()

    if args.topic.strip():
        topics = [t.strip() for t in args.topic.split(",") if t.strip()]
        topic_res = scan_topic_keywords(topics, region=args.region, lang=args.lang)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(topic_res, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"=== QUÉT TỪ KHÓA RIÊNG PHIM ({args.region}) ===")
        for kw, data in topic_res.items():
            print(f"\n[TỪ KHÓA]: {kw}")
            print("  Suggest:", ", ".join(data["autocomplete"][:8]) if data["autocomplete"] else "(Không có gợi ý)")
            print("  Top đối thủ Search:")
            for idx, c in enumerate(data["top_search"], 1):
                print(f"    {idx}. [{c['publishedAt']}] {c['title']} — ({c['channel']}) | https://youtu.be/{c['id']}")
        return 0

    preset_key = "vi_review" if (args.mode == "review" and args.preset == "vi") else args.preset
    queries = PRESET_QUERIES[preset_key]
    ac_prefixes = PRESET_AUTOCOMPLETE[preset_key]
    result = scan_youtube_trends(
        queries, ac_prefixes, days=args.days, region=args.region, lang=args.lang
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== QUÉT TREND YOUTUBE ({args.region}, {args.days} ngày qua) ===")
    print(f"Tổng video quét được: {result['total_unique_videos']} (Long-form >=10p: {len(result['long_form'])})")

    print("\n--- TOP 20 LONG-FORM (>= 10 PHÚT) THEO VIEWS/NGÀY ---")
    for idx, v in enumerate(result["long_form"][:20], 1):
        print(
            f"{idx:2d}. [{v['views_per_day']:>9,.1f} v/ngày | {v['views']:>9,} views | {v['duration_min']:>5.1f}p | {v['publishedAt']}] "
            f"{v['title']} — ({v['channel']}) | {v['url']}"
        )

    print("\n--- TOP 10 SHORTS / VIDEO NGẮN (< 10 PHÚT) THEO VIEWS/NGÀY ---")
    for idx, v in enumerate(result["shorts_or_short"][:10], 1):
        print(
            f"{idx:2d}. [{v['views_per_day']:>9,.1f} v/ngày | {v['views']:>9,} views | {v['duration_min']:>5.1f}p | {v['publishedAt']}] "
            f"{v['title']} — ({v['channel']})"
        )

    print("\n--- YOUTUBE AUTOCOMPLETE (TỪ KHÓA ĐANG ĐƯỢC GÕ THẬT) ---")
    for prefix, items in result["autocomplete"].items():
        print(f"* {prefix}: {', '.join(items[:8])}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
