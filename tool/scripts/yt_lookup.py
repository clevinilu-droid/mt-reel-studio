"""Công cụ tra cứu YouTube Data API (CHỈ ĐỌC) dùng 1 tiền tố lệnh cố định để giảm hộp thoại xác nhận.

Ví dụ dùng:
  yt_lookup.py channel "Tên kênh 1" "Tên kênh 2"
  yt_lookup.py video "Tiêu đề video 1" "Tiêu đề video 2"
  yt_lookup.py check "Tên kênh" "Tiêu đề 1" "Tiêu đề 2"
  yt_lookup.py mine --profile en
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from googleapiclient.discovery import build

sys.path.insert(0, str(Path(__file__).resolve().parent))
from youtube_auth import get_credentials


def get_yt(profile: str = "vi"):
    return build("youtube", "v3", credentials=get_credentials(profile))


def cmd_channels(yt, queries: list[str], max_results: int = 8) -> None:
    ids: list[str] = []
    for q in queries:
        sr = yt.search().list(part="snippet", q=q, type="channel", maxResults=max_results).execute()
        for it in sr.get("items", []):
            cid = it["id"]["channelId"]
            if cid not in ids:
                ids.append(cid)
    print(f"=== CHANNELS ({len(ids)}) ===")
    if not ids:
        print("  (no matches)")
        return
    chs = []
    for i in range(0, len(ids), 50):
        chs.extend(
            yt.channels()
            .list(part="snippet,statistics,contentDetails", id=",".join(ids[i : i + 50]))
            .execute()
            .get("items", [])
        )
    chs.sort(key=lambda c: -int(c["statistics"].get("subscriberCount", 0)))
    for c in chs:
        sn, st = c["snippet"], c["statistics"]
        cid = c["id"]
        subs = int(st.get("subscriberCount", 0))
        views = int(st.get("viewCount", 0))
        vids = st.get("videoCount", "0")
        print(f"https://www.youtube.com/channel/{cid}")
        print(
            f"  {sn['title']} ({sn.get('customUrl', '-')}) | "
            f"created={sn['publishedAt'][:10]} | country={sn.get('country', '-')}"
        )
        print(f"  Subs: {subs:,} | Views: {views:,} | Videos: {vids}")
        print("-" * 70)


def cmd_videos(yt, queries: list[str], max_results: int = 5) -> None:
    seen: set[str] = set()
    for q in queries:
        print("=" * 70)
        print(f"VIDEO QUERY: {q}")
        sr = yt.search().list(part="snippet", q=q, type="video", maxResults=max_results).execute()
        vids = [it["id"]["videoId"] for it in sr.get("items", []) if it["id"]["videoId"] not in seen]
        if not vids:
            print("  (no matches)")
            continue
        seen.update(vids)
        items = (
            yt.videos()
            .list(part="snippet,statistics,contentDetails", id=",".join(vids))
            .execute()
            .get("items", [])
        )
        for v in items:
            sn, st = v["snippet"], v.get("statistics", {})
            dur = v["contentDetails"].get("duration", "")
            views = int(st.get("viewCount", 0))
            print(f"  - [{views:>9,} views | {dur:9s}] {sn['channelTitle']} ({sn['publishedAt'][:10]}) | https://youtu.be/{v['id']}")
            print(f"    {sn['title']}")


def cmd_mine(yt) -> None:
    ch = yt.channels().list(part="snippet,statistics,contentDetails,brandingSettings", mine=True).execute()["items"][0]
    sn, st = ch["snippet"], ch["statistics"]
    print(f"CHANNEL: {ch['id']} | {sn['title']} ({sn.get('customUrl', '-')}) | country={sn.get('country', '-')}")
    print(f"STATS  : subs={st.get('subscriberCount', '0')} | views={st.get('viewCount', '0')} | videos={st.get('videoCount', '0')}")
    pl = ch["contentDetails"]["relatedPlaylists"]["uploads"]
    items = yt.playlistItems().list(part="contentDetails", playlistId=pl, maxResults=25).execute().get("items", [])
    vids = [x["contentDetails"]["videoId"] for x in items]
    if vids:
        data = yt.videos().list(part="snippet,status,contentDetails,statistics", id=",".join(vids)).execute().get("items", [])
        for v in data:
            print(
                f"  {v['id']} | {v['status']['privacyStatus']:8s} | {v['contentDetails']['duration']:10s} | "
                f"views={v['statistics'].get('viewCount', '0'):>7s} | {v['snippet']['title']}"
            )


def main() -> int:
    ap = argparse.ArgumentParser(description="Read-only YouTube lookup helper.")
    ap.add_argument("mode", choices=["channel", "video", "check", "mine"])
    ap.add_argument("queries", nargs="*", help="Channel or video search queries")
    ap.add_argument("--profile", default="vi", help="OAuth token profile (vi or en)")
    ap.add_argument("--max", type=int, default=6, help="Max results per query")
    args = ap.parse_args()

    yt = get_yt(args.profile)
    if args.mode == "mine":
        cmd_mine(yt)
    elif args.mode == "channel":
        cmd_channels(yt, args.queries, args.max)
    elif args.mode == "video":
        cmd_videos(yt, args.queries, args.max)
    elif args.mode == "check":
        if args.queries:
            cmd_channels(yt, [args.queries[0]], args.max)
            if len(args.queries) > 1:
                cmd_videos(yt, args.queries[1:], args.max)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
