"""Kiểm tra SEO & phát hiện trùng lặp tiền tố tiêu đề (mặc định CHỈ ĐỌC / --dry-run, cấm ghi đè hàng loạt qua API theo chuẩn #15)."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from googleapiclient.discovery import build

sys.path.insert(0, str(Path(__file__).resolve().parent))
from youtube_auth import get_credentials

AI_NOTE = "📌 Video được sáng tạo/dàn dựng bằng công nghệ AI phục vụ giải trí."


def dur_sec(d: str) -> int:
    m = re.match(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?", d or "")
    if not m:
        return 9999
    return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0)


def detect_genre(title: str, desc: str) -> str:
    txt = f"{title} {desc}".lower()
    if any(k in txt for k in ["bắc tống", "khanh bản hồng trần", "tuyên hòa"]):
        return "historical_ai"
    if any(k in txt for k in ["bãi đỗ xe", "từ hiểu lệ"]):
        return "urban_ai"
    if any(k in txt for k in ["8 lạng nửa cân", "bát lạng", "bưu ca", "mèo béo", "chó quê"]):
        return "comedy_ai"
    if any(k in txt for k in ["tận thế", "xác sống", "mạt thế"]):
        return "zombie_ai"
    if any(k in txt for k in ["xuất ngũ", "vệ sĩ", "lính đánh thuê", "đặc nhiệm", "tổng tài"]):
        return "urban_action"
    if any(k in txt for k in ["85 tệ", "1985", "1980", "vợ béo", "michelin", "sói nuôi", "tiểu phúc bảo", "niên đại"]):
        return "period_rebirth"
    return "general"


def build_tags(genre: str, is_short: bool) -> list[str]:
    core = [
        "phim ai",
        "phim ai trung quốc",
        "phim ai thuyết minh",
        "phim ngắn ai",
        "phim hoạt hình ai",
        "phim ngắn trung quốc",
        "phim hay",
        "MT Reel",
    ]
    if is_short:
        core = ["Shorts", "youtube shorts"] + core
    else:
        core.insert(6, "phim thuyết minh full")

    extra_map = {
        "urban_action": ["phim ai ngôn tình", "phim tổng tài", "phim ngôn tình trung quốc", "phim hành động đô thị"],
        "period_rebirth": ["phim trọng sinh", "trọng sinh làm giàu", "phim xuyên không", "xuyên không làm giàu", "phim ai xuyên không", "phim ai trọng sinh"],
        "historical_ai": ["phim xuyên không", "phim ai xuyên không", "phim cổ trang", "phim trọng sinh"],
        "urban_ai": ["phim ai ngôn tình", "phim trọng sinh", "phim ngôn tình"],
        "comedy_ai": ["phim ai hài hước thuyết minh", "phim hài hước"],
        "zombie_ai": ["phim ai mạt thế", "phim tận thế", "phim xuyên không"],
        "general": ["phim ai ngôn tình", "phim xuyên không", "phim trọng sinh"],
    }

    tags: list[str] = []
    seen = set()
    total_len = 0
    for t in core + extra_map.get(genre, []):
        tl = t.lower()
        if tl in seen:
            continue
        # YouTube tag limit ~500 chars across comma-joined tags (quote multi-word adds ~2)
        added = len(t) + 3
        if total_len + added > 470:
            break
        seen.add(tl)
        tags.append(t)
        total_len += added
    return tags


def rebuild_description(title: str, old_desc: str, genre: str, is_short: bool) -> str:
    """Làm sạch link URL trên Shorts và đảm bảo có ghi chú AI, KHÔNG chèn mẫu boilerplate lặp hàng loạt."""
    lines = []
    for raw in old_desc.splitlines():
        s = raw.strip()
        if s.startswith("Cảm ơn bạn đã ghé xem phim cùng MT Reel"):
            continue
        if s.startswith("📌 Video được sáng tạo/dàn dựng bằng công nghệ AI"):
            continue
        if is_short and re.search(r"https?://", s, re.IGNORECASE):
            continue
        lines.append(raw.rstrip())

    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    if not lines:
        clean_title = re.sub(r"\s*#Shorts\b", "", title, flags=re.IGNORECASE).strip()
        lines = [f"🎬 {clean_title}"]

    out = "\n".join(lines).strip()
    out = f"{out}\n\n{AI_NOTE}"
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Kiểm tra SEO & trùng lặp tiêu đề (mặc định dry-run an toàn).")
    ap.add_argument("--channel", default="vi", choices=["vi", "en"])
    ap.add_argument("--apply", action="store_true", help="Ghi sửa qua API (không khuyến khích — ưu tiên sửa tay trên YouTube Studio)")
    ap.add_argument("--i-understand-bulk-api-risk", action="store_true", help="Xác nhận bắt buộc khi dùng --apply")
    args = ap.parse_args()

    if args.apply and not args.i_understand_bulk_api_risk:
        print("[BLOCKED] Chuẩn #15 cấm sửa hàng loạt metadata qua OAuth API chưa xác minh.", file=sys.stderr)
        print("Hãy sửa thủ công từng video trên YouTube Studio, hoặc chạy không kèm --apply để kiểm tra.", file=sys.stderr)
        return 2

    yt = build("youtube", "v3", credentials=get_credentials(channel=args.channel))
    ch = yt.channels().list(part="contentDetails", mine=True).execute()["items"][0]
    up = ch["contentDetails"]["relatedPlaylists"]["uploads"]

    vids: list[str] = []
    pt = None
    while True:
        pl = yt.playlistItems().list(part="contentDetails", playlistId=up, maxResults=50, pageToken=pt).execute()
        vids.extend([x["contentDetails"]["videoId"] for x in pl["items"]])
        pt = pl.get("nextPageToken")
        if not pt:
            break

    print(f"Auditing SEO for {len(vids)} videos (apply={args.apply})...", flush=True)
    updated = 0
    prefixes: dict[str, list[str]] = {}
    for i in range(0, len(vids), 50):
        det = yt.videos().list(part="snippet,contentDetails", id=",".join(vids[i : i + 50])).execute().get("items", [])
        for v in det:
            vid = v["id"]
            sn = v["snippet"]
            title = sn.get("title", "")
            prefix = re.sub(r"\s+", " ", title.strip().lower())[:55]
            prefixes.setdefault(prefix, []).append(f"{vid}: {title}")

            if not args.apply:
                continue
            if vid == "7SGy7Y-9f2I":
                print(f"[SKIP] {vid} (đang giữ top Search)", flush=True)
                continue
            sec = dur_sec(v["contentDetails"]["duration"])
            is_short = (0 < sec <= 180) or ("#short" in title.lower())
            genre = detect_genre(title, sn.get("description", ""))
            new_tags = build_tags(genre, is_short)
            new_desc = rebuild_description(title, sn.get("description", ""), genre, is_short)

            upd = {
                "title": title,
                "description": new_desc,
                "tags": new_tags,
                "categoryId": sn.get("categoryId", "1"),
            }
            for k in ("defaultLanguage", "defaultAudioLanguage"):
                if sn.get(k):
                    upd[k] = sn[k]

            yt.videos().update(part="snippet", body={"id": vid, "snippet": upd}).execute()
            updated += 1
            print(f"[{updated:2d}/{len(vids)}] {vid} ({genre:14s}, tags={len(new_tags):2d})", flush=True)

    dups = {k: lst for k, lst in prefixes.items() if len(lst) > 1}
    if dups:
        print(f"\n[WARN] Phát hiện {len(dups)} nhóm bị trùng 55 ký tự đầu tiêu đề (cần sửa tay trên Studio):")
        for k, lst in dups.items():
            print(f"  Prefix '{k}...':")
            for item in lst:
                print(f"    - {item}")
    else:
        print("\n[OK] Không phát hiện trùng 55 ký tự đầu tiêu đề.")

    print(f"DONE: audited {len(vids)} videos, updated={updated}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
