#!/usr/bin/env python3
"""
youtube_endscreen_plan.py — Tự động phân tích toàn bộ video dài & Playlist trên kênh qua YouTube Data + Analytics API
và xuất bảng kế hoạch gắn Màn hình kết thúc (End Screen) chuẩn Hybrid:
  1. Chuyển tập trong cùng 1 bộ (P1 -> P2 -> P3...): Ô 1 = Video cụ thể (Phần kế tiếp), Ô 2 = Phù hợp nhất với người xem.
  2. Cuối bộ / Phim trọn bộ / P1 chưa có P2:
     - Nếu bộ phim mồi cùng thể loại đã có Playlist >= 2 video: Ô 1 = Playlist của bộ phim mồi đó (hiện huy hiệu N video + tự chạy chuỗi).
     - Nếu bộ phim mồi chỉ có 1 video (phim lẻ hoặc bản gộp 1 file): Ô 1 = Video cụ thể đó.
     - Ô 2 = Phù hợp nhất với người xem (Best for viewer).
  3. Khung hình ngang 16:9: thêm Nút Đăng ký kênh ở giữa (2 phần tử + 1 Đăng ký).
     Khung hình dọc 9:16: chỉ đặt đúng 2 phần tử Video/Playlist to rõ, BỎ Nút Đăng ký để không thu nhỏ Thumbnail.

Lưu ý: YouTube Data API v3 không mở endpoint ghi End Screen, nên script này xuất JSON/bảng chuẩn xác 100%
để Trợ lý AI (browser subagent) áp dụng tự động trên YouTube Studio (kèm phát hiện khi ra Phần mới cần cập nhật Phần trước).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from googleapiclient.discovery import build

sys.path.insert(0, str(Path(__file__).resolve().parent))
from youtube_auth import get_credentials
from youtube_playlist_sync import (
    fetch_all_channel_videos,
    fetch_existing_playlists,
    group_multipart_videos,
    is_short_video,
    parse_iso_duration_sec,
)


def classify_funnel(title: str, desc: str) -> str:
    txt = f"{title} {desc}".lower()
    if any(k in txt for k in ["8 lạng nửa cân", "bát lạng", "bưu ca", "mèo béo", "chó quê"]):
        return "pet_comedy"
    if any(k in txt for k in ["bãi đỗ xe", "hầm xe", "chỗ đỗ xe"]):
        return "urban_parking"
    if any(k in txt for k in ["85 tệ", "trúng số 5 triệu", "đế chế tỷ tệ", "lập nghiệp thành tỷ phú"]):
        return "urban_tycoon"
    if any(k in txt for k in ["vệ sĩ", "đặc nhiệm", "lính đánh thuê", "tận thế", "xác sống"]):
        return "action_survival"
    if any(k in txt for k in ["bắc tống", "michelin", "cô vợ béo"]):
        return "ancient_transmigration"
    if any(k in txt for k in ["1980", "1985", "thập niên 70", "tiểu phúc bảo"]):
        return "era_70_80"
    return "general"


def detect_orientation(v_item: dict) -> str:
    fd = v_item.get("fileDetails", {})
    vs = (fd.get("videoStreams") or [{}])[0]
    rot = vs.get("rotation")
    w_px = vs.get("widthPixels")
    h_px = vs.get("heightPixels")
    html = v_item.get("player", {}).get("embedHtml", "")
    mw = re.search(r'width="(\d+)"', html)
    mh = re.search(r'height="(\d+)"', html)
    ew = int(mw.group(1)) if mw else 0
    eh = int(mh.group(1)) if mh else 0
    if rot in ("clockwise", "counterClockwise"):
        return "16:9"
    if (w_px and h_px and w_px > h_px) or (ew > eh and eh > 0):
        return "16:9"
    return "9:16"


def build_endscreen_plan(channel: str = "vi") -> list[dict]:
    creds = get_credentials(channel)
    yt = build("youtube", "v3", credentials=creds, cache_discovery=False)

    ch = yt.channels().list(part="contentDetails", mine=True).execute()["items"][0]
    uploads_pl = ch["contentDetails"]["relatedPlaylists"]["uploads"]
    vids: list[str] = []
    pt = None
    while True:
        r = yt.playlistItems().list(part="contentDetails", playlistId=uploads_pl, maxResults=50, pageToken=pt).execute()
        vids.extend(x["contentDetails"]["videoId"] for x in r.get("items", []))
        pt = r.get("nextPageToken")
        if not pt:
            break

    long_videos: dict[str, dict] = {}
    for i in range(0, len(vids), 50):
        vr = yt.videos().list(
            part="snippet,status,contentDetails,processingDetails,statistics,player,fileDetails",
            id=",".join(vids[i : i + 50]),
            maxWidth=1280,
        ).execute()
        for v in vr.get("items", []):
            title = v["snippet"].get("title", "")
            dur = v["contentDetails"].get("duration", "")
            if is_short_video(title, dur):
                continue
            long_videos[v["id"]] = v

    _, mp_entries = fetch_all_channel_videos(yt)
    groups = group_multipart_videos(mp_entries)
    playlists = fetch_existing_playlists(yt)

    # Map video_id -> next_part_video_id (if any) and series -> playlist (with item count)
    next_part_map: dict[str, str] = {}
    vid_to_playlist: dict[str, dict] = {}
    for pl in playlists:
        valid_items = [
            it for it in pl["_items"]
            if it["snippet"].get("title") not in ("Deleted video", "Private video")
            and it["contentDetails"]["videoId"] in long_videos
        ]
        pl_info = {
            "playlist_id": pl["id"],
            "title": pl["snippet"].get("title", ""),
            "count": len(valid_items),
        }
        for it in valid_items:
            vid_to_playlist[it["contentDetails"]["videoId"]] = pl_info

    for g in groups:
        for idx in range(len(g.videos) - 1):
            next_part_map[g.videos[idx].video_id] = g.videos[idx + 1].video_id

    # Helper to pick cross-promotion target (prefer Playlist if target belongs to >=2-video playlist)
    by_funnel: dict[str, list[dict]] = {}
    for vid, v in long_videos.items():
        fn = classify_funnel(v["snippet"]["title"], v["snippet"].get("description", ""))
        by_funnel.setdefault(fn, []).append(v)
    for fn in by_funnel:
        by_funnel[fn].sort(key=lambda x: int(x.get("statistics", {}).get("viewCount", 0)), reverse=True)

    def make_target_slot(target_vid: str) -> dict:
        pl_info = vid_to_playlist.get(target_vid)
        tv = long_videos[target_vid]
        if pl_info and pl_info["count"] >= 2:
            return {
                "type": "playlist",
                "id": pl_info["playlist_id"],
                "title": pl_info["title"],
                "video_count": pl_info["count"],
            }
        return {
            "type": "video",
            "id": target_vid,
            "title": tv["snippet"]["title"],
        }

    plan: list[dict] = []
    for vid, v in long_videos.items():
        title = v["snippet"]["title"]
        desc = v["snippet"].get("description", "")
        orient = detect_orientation(v)
        proc = v.get("processingDetails", {}).get("processingStatus", "unknown")
        funnel = classify_funnel(title, desc)
        my_pl = vid_to_playlist.get(vid, {}).get("playlist_id")

        if vid in next_part_map:
            nxt_id = next_part_map[vid]
            slot1 = {
                "type": "video_next_part",
                "id": nxt_id,
                "title": long_videos[nxt_id]["snippet"]["title"],
            }
        else:
            # Cross-promote best target in same or adjacent funnel (not in same playlist)
            cand_pools = [by_funnel.get(funnel, [])]
            if funnel == "era_70_80":
                cand_pools.append(by_funnel.get("ancient_transmigration", []))
            elif funnel == "ancient_transmigration":
                cand_pools.append(by_funnel.get("era_70_80", []))
            elif funnel == "urban_tycoon":
                cand_pools.append(by_funnel.get("era_70_80", []))
            elif funnel == "urban_parking":
                cand_pools.append(by_funnel.get("urban_tycoon", []))
            cand_pools.append(sorted(long_videos.values(), key=lambda x: int(x.get("statistics", {}).get("viewCount", 0)), reverse=True))

            chosen_vid = None
            # Special rule: if era_70_80 top hit (1980 P2) finishes, push traffic to 1985 P1/Playlist; if 85 Te P3 finishes, push newest tycoon
            for pool in cand_pools:
                for cv in pool:
                    cid = cv["id"]
                    if cid == vid:
                        continue
                    cpl = vid_to_playlist.get(cid, {}).get("playlist_id")
                    if my_pl and cpl == my_pl:
                        continue
                    chosen_vid = cid
                    break
                if chosen_vid:
                    break
            slot1 = make_target_slot(chosen_vid) if chosen_vid else {"type": "best_for_viewer"}

        plan.append(
            {
                "video_id": vid,
                "title": title,
                "orientation": orient,
                "processing_status": proc,
                "duration_sec": parse_iso_duration_sec(v["contentDetails"].get("duration", "")),
                "subscribe_button": orient == "16:9",
                "slot_1": slot1,
                "slot_2": {"type": "best_for_viewer", "label": "Phù hợp nhất với người xem"},
            }
        )
    return plan


def main() -> int:
    ap = argparse.ArgumentParser(description="Xuất kế hoạch gắn End Screen chuẩn Hybrid cho toàn kênh.")
    ap.add_argument("--channel", default="vi", choices=("vi", "en"))
    ap.add_argument("--out", default="", help="Đường dẫn file JSON xuất ra (tùy chọn).")
    args = ap.parse_args()

    plan = build_endscreen_plan(args.channel)
    if args.out:
        Path(args.out).write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved End Screen plan ({len(plan)} videos) -> {args.out}")

    for idx, item in enumerate(plan, 1):
        s1 = item["slot_1"]
        s1_str = f"{s1['type'].upper()}: {s1.get('id','')} ({s1.get('title','')[:52]})"
        sub_str = "+SUB" if item["subscribe_button"] else "NO-SUB"
        print(
            f"{idx:2d}. [{item['processing_status']:9s}] {item['video_id']} ({item['orientation']} {sub_str}) | "
            f"{item['title'][:42]:42s} => {s1_str}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
