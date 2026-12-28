"""Khảo sát Hot Search/từ khóa riêng & cập nhật an toàn Metadata + Phụ đề + Playlist YouTube qua API (dòng Review Phim).

Quy tắc bắt buộc:
1. KHÔNG BAO GIỜ upload video (`videos.insert`) — `[BLOCKED-UPLOAD-ONLY]`.
2. KHÔNG BAO GIỜ đụng tới Thumbnail (`thumbnails.set`) — chủ kênh tự làm & tải lên Studio.
3. KHÔNG BAO GIỜ truyền `part="status"` khi `videos.update` — bảo toàn 100% lịch hẹn giờ (`publishAt`) và `privacyStatus`.
4. BẮT BUỘC chạy subcommand `survey` tạo `seo_survey.json` trước khi chạy `apply` (`[BLOCKED-SURVEY-REQUIRED]`),
   chống đặt trùng tiêu đề video cũ trên kênh (`[BLOCKED-DUPLICATE-TITLE]`) và chống dùng bộ tags rập khuôn.

Ví dụ:
    .venv\\Scripts\\python.exe scripts\\youtube_apply_review_meta.py survey --queries "tên phim,vũ khí đặc trưng,ngách" --out "projects/.../seo_survey.json"
    .venv\\Scripts\\python.exe scripts\\youtube_apply_review_meta.py apply --video-id <ID> --seo-file "projects/.../youtube_review_vi.txt" --playlist-id <PL...>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

sys.path.insert(0, str(Path(__file__).resolve().parent))
from youtube_auth import get_credentials
from youtube_trend_scan import fetch_autocomplete, parse_iso_duration_minutes

GENERIC_TAGS = {
    "review phim",
    "tóm tắt phim",
    "review phim hay",
    "review phim cổ trang",
    "review phim xuyên không",
    "review phim trung quốc",
    "phim trung quốc",
    "phim cổ trang trung quốc",
    "phim xuyên không",
    "phim hay",
    "mt review",
    "mt reel",
}

PART_SUFFIX_RE = re.compile(
    r"\s*\|\s*(?:Phần|Phan|Tập|Tap|Part|EP|P)\s*0*\d+(?:\s*[~\-–—]\s*(?:Phần|Phan|Tập|Tap|Part|EP|P)?\s*0*\d+)?\s*$",
    flags=re.IGNORECASE,
)

NEXT_PART_RE = re.compile(r"đón\s+xem(?:\s+tiếp)?\s+phần\s+\d+", flags=re.IGNORECASE)
TRON_BO_RE = re.compile(r"\b(?:trọn\s+bộ|full\s+bộ)\b", flags=re.IGNORECASE)


def _strip_part_suffix(title: str) -> str:
    return re.sub(r"\s+", " ", PART_SUFFIX_RE.sub("", (title or "").strip())).strip()


def _norm_cmp(text: str) -> str:
    t = _strip_part_suffix(text).lower()
    t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    return re.sub(r"\s+", " ", t).strip()


def _fetch_channel_videos(yt) -> list[dict]:
    ch = yt.channels().list(part="contentDetails", mine=True).execute()
    items = ch.get("items") or []
    if not items:
        return []
    uploads_pl = items[0]["contentDetails"]["relatedPlaylists"]["uploads"]
    vids: list[str] = []
    pt = None
    while True:
        resp = yt.playlistItems().list(
            part="contentDetails", playlistId=uploads_pl, maxResults=50, pageToken=pt
        ).execute()
        for it in resp.get("items", []):
            vid = it.get("contentDetails", {}).get("videoId")
            if vid:
                vids.append(vid)
        pt = resp.get("nextPageToken")
        if not pt:
            break

    out: list[dict] = []
    for i in range(0, len(vids), 50):
        batch = vids[i : i + 50]
        vr = yt.videos().list(part="snippet,statistics,status", id=",".join(batch)).execute()
        for v in vr.get("items", []):
            sn = v.get("snippet", {})
            st = v.get("statistics", {})
            out.append({
                "id": v["id"],
                "title": sn.get("title", ""),
                "publishedAt": str(sn.get("publishedAt", ""))[:10],
                "privacyStatus": v.get("status", {}).get("privacyStatus", ""),
                "views": int(st.get("viewCount", 0)),
            })
    out.sort(key=lambda x: x["views"], reverse=True)
    return out


def parse_review_seo(seo_path: Path) -> tuple[str, str, list[str]]:
    raw = seo_path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")

    m_title = re.search(r"^(?:TIÊU ĐỀ ĐÃ ĐẶT|TIÊU ĐỀ YOUTUBE|TITLE(?:\s*\([^)]*\))?):\s*\n(.+)", raw, re.MULTILINE)
    if not m_title:
        raise ValueError(f"Không tìm thấy dòng tiêu đề trong {seo_path}")
    title = m_title.group(1).strip()

    m_desc = re.search(r"^(?:MÔ TẢ YOUTUBE|MÔ TẢ|DESCRIPTION):\s*\n([\s\S]*?)(?:\n---\s*\n\s*TAGS|\nTAGS[^\n]*:|\Z)", raw, re.MULTILINE)
    if not m_desc:
        raise ValueError(f"Không tìm thấy phần MÔ TẢ trong {seo_path}")
    description = m_desc.group(1).strip()

    m_tags = re.search(r"^TAGS[^\n]*:\s*\n(.+)", raw, re.MULTILINE)
    if not m_tags:
        raise ValueError(f"Không tìm thấy phần TAGS trong {seo_path}")
    tags = [t.strip() for t in m_tags.group(1).split(",") if t.strip()]
    return title, description, tags


def _quoted_tags_len(tags: list[str]) -> int:
    return sum(len(t) + (2 if " " in t else 0) for t in tags) + max(0, len(tags) - 1)


def cmd_survey(args: argparse.Namespace) -> int:
    queries = [q.strip() for q in args.queries.split(",") if q.strip()]
    if not queries:
        print("[ERROR] Cần truyền ít nhất 1 cụm từ khóa trong --queries", file=sys.stderr)
        return 2

    yt = build("youtube", "v3", credentials=get_credentials(channel=args.channel), cache_discovery=False)
    now = datetime.now(timezone.utc)

    autocomplete: dict[str, list[str]] = {}
    vid_queries: dict[str, list[str]] = {}
    for q in queries:
        autocomplete[q] = fetch_autocomplete(q, hl=args.lang, gl=args.region)
        sr = yt.search().list(
            part="id",
            q=q,
            type="video",
            regionCode=args.region,
            relevanceLanguage=args.lang,
            maxResults=args.max_results,
        ).execute()
        for it in sr.get("items", []):
            vid = it.get("id", {}).get("videoId")
            if vid:
                vid_queries.setdefault(vid, []).append(q)

    competitors: list[dict] = []
    all_ids = list(vid_queries.keys())
    for i in range(0, len(all_ids), 50):
        vr = yt.videos().list(
            part="snippet,statistics,contentDetails", id=",".join(all_ids[i : i + 50])
        ).execute()
        for v in vr.get("items", []):
            sn = v.get("snippet", {})
            st = v.get("statistics", {})
            pub_str = sn.get("publishedAt", "")
            pub_dt = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
            age_days = max((now - pub_dt).total_seconds() / 86400.0, 0.5)
            views = int(st.get("viewCount", 0))
            competitors.append({
                "id": v["id"],
                "title": sn.get("title", ""),
                "channel": sn.get("channelTitle", ""),
                "publishedAt": pub_str[:10],
                "age_days": round(age_days, 1),
                "duration_min": parse_iso_duration_minutes(v.get("contentDetails", {}).get("duration", "")),
                "views": views,
                "views_per_day": round(views / max(age_days, 1.0), 1),
                "matched_queries": vid_queries.get(v["id"], []),
            })
    competitors.sort(key=lambda x: x["views_per_day"], reverse=True)

    channel_videos = _fetch_channel_videos(yt)

    payload = {
        "surveyed_at": now.isoformat(),
        "region": args.region,
        "lang": args.lang,
        "channel": args.channel,
        "queries": queries,
        "autocomplete": autocomplete,
        "competitors": competitors,
        "channel_videos": channel_videos,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    print(f"=== SEO SURVEY SAVED: {out_path} ===")
    print("\n--- HOT SEARCH AUTOCOMPLETE ---")
    for q, sugg in autocomplete.items():
        print(f"  [{q}] -> {' | '.join(sugg[:8]) if sugg else '(không có)'}")

    print("\n--- TOP 12 ĐỐI THỦ THEO VIEWS/NGÀY ---")
    for idx, c in enumerate(competitors[:12], 1):
        print(f"  {idx:2d}. {c['views']:>9,} views ({c['views_per_day']:>7,.0f}/d, {c['age_days']:>4.0f}d) | {c['id']} | [{c['channel']}] {c['title']}")

    print(f"\n--- KÊNH HIỆN TẠI ({len(channel_videos)} videos đã lấy để chống trùng tiêu đề) ---")
    for cv in channel_videos[:8]:
        print(f"  {cv['views']:>7,} views | {cv['publishedAt']} | {cv['id']} | {cv['title']}")
    return 0


def cmd_apply(args: argparse.Namespace) -> int:
    seo_path = Path(args.seo_file)
    if not seo_path.is_file():
        print(f"[ERROR] Không tìm thấy file SEO: {seo_path}", file=sys.stderr)
        return 2

    survey_path = Path(args.survey_file) if args.survey_file else (seo_path.parent / "seo_survey.json")
    if not survey_path.is_file():
        print(
            f"[BLOCKED-SURVEY-REQUIRED] Chưa có file khảo sát từ khóa/hot search: {survey_path}\n"
            f"Hãy chạy bước khảo sát TRƯỚC khi đặt hoặc điền tiêu đề:\n"
            f"  .venv\\Scripts\\python.exe scripts\\youtube_apply_review_meta.py survey "
            f"--queries \"<tên phim>,<yếu tố đặc trưng>,<ngách>\" --out \"{survey_path}\"",
            file=sys.stderr,
        )
        return 3

    try:
        survey = json.loads(survey_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        print(f"[BLOCKED-SURVEY-REQUIRED] File khảo sát lỗi JSON: {exc}", file=sys.stderr)
        return 3

    if not survey.get("autocomplete") or not survey.get("competitors") or not isinstance(survey.get("channel_videos"), list):
        print(
            "[BLOCKED-SURVEY-REQUIRED] seo_survey.json thiếu dữ liệu bắt buộc "
            "(autocomplete / competitors / channel_videos). Hãy chạy lại subcommand `survey`!",
            file=sys.stderr,
        )
        return 3

    title, description, tags = parse_review_seo(seo_path)
    if not (1 <= len(title) <= 100):
        print(f"[ERROR] Độ dài tiêu đề không hợp lệ ({len(title)} ký tự, phải 1..100).", file=sys.stderr)
        return 4
    if "---" in description:
        print("[ERROR] Mô tả vẫn còn vạch phân cách '---'!", file=sys.stderr)
        return 4
    if NEXT_PART_RE.search(description) and (TRON_BO_RE.search(title) or TRON_BO_RE.search(description)):
        print(
            "[BLOCKED-CONTRADICTORY-TRON-BO] Mô tả có câu hẹn phần tiếp theo "
            "('đón xem (tiếp) phần N') nhưng tiêu đề hoặc mô tả lại ghi 'Trọn bộ' / 'Full bộ'. "
            "Hãy bỏ cụm 'Trọn bộ'/'Full bộ' (hoặc bỏ câu hẹn phần tiếp theo nếu thực sự hết phim)!",
            file=sys.stderr,
        )
        return 4
    qlen = _quoted_tags_len(tags)
    if qlen >= 500:
        print(f"[ERROR] Tổng độ dài Tags ({qlen}) vượt ngưỡng 500 ký tự YouTube!", file=sys.stderr)
        return 4
    if len(tags) < 8:
        print(f"[ERROR] Số lượng Tags quá ít ({len(tags)} < 8).", file=sys.stderr)
        return 4
    specific_tags = [t for t in tags if t.lower() not in GENERIC_TAGS]
    if len(specific_tags) < 3:
        print(
            f"[ERROR] Bộ Tags thiếu từ khóa riêng của phim (chỉ có {len(specific_tags)} < 3 tag riêng). "
            f"Hãy bám sát seo_survey.json!",
            file=sys.stderr,
        )
        return 4

    new_norm = _norm_cmp(title)
    new_prefix = new_norm[:45]
    dup_hits: list[str] = []
    for cv in survey.get("channel_videos", []):
        if cv.get("id") == args.video_id:
            continue
        old_title = str(cv.get("title") or "")
        old_norm = _norm_cmp(old_title)
        if not old_norm:
            continue
        sim = SequenceMatcher(None, new_norm, old_norm).ratio()
        if (len(new_prefix) >= 25 and old_norm.startswith(new_prefix)) or sim >= 0.82:
            dup_hits.append(f"{cv.get('id')} (sim={sim:.2f}): {old_title}")

    if dup_hits and not args.allow_same_series_prefix:
        print(
            "[BLOCKED-DUPLICATE-TITLE] Tiêu đề mới quá giống video đã có trên kênh:\n  - "
            + "\n  - ".join(dup_hits)
            + "\nHãy đổi cách giật tít dựa trên seo_survey.json (hoặc truyền --allow-same-series-prefix nếu cố ý).",
            file=sys.stderr,
        )
        return 5

    comp_warns: list[str] = []
    for comp in survey.get("competitors", [])[:25]:
        c_norm = _norm_cmp(str(comp.get("title") or ""))
        if not c_norm:
            continue
        sim = SequenceMatcher(None, new_norm, c_norm).ratio()
        if sim >= 0.78:
            comp_warns.append(f"{comp.get('id')} [{comp.get('channel')}] (sim={sim:.2f}): {comp.get('title')}")
    if comp_warns:
        print("[WARN-COMPETITOR-SIMILAR] Tiêu đề khá sát đối thủ, cân nhắc khác biệt hơn:")
        for w in comp_warns[:5]:
            print(f"  - {w}")

    srt_path: Path | None = None
    if not args.no_srt:
        if args.srt:
            srt_path = Path(args.srt)
            if not srt_path.is_file():
                print(f"[ERROR] Không tìm thấy file phụ đề: {srt_path}", file=sys.stderr)
                return 6
        else:
            cands = sorted(seo_path.parent.glob("*.vi.srt"))
            if len(cands) == 1:
                srt_path = cands[0]

    print(f"[CHECK-OK] Survey: {survey_path.name} ({survey.get('surveyed_at', '')[:19]})")
    print(f"[CHECK-OK] Video ID: {args.video_id}")
    print(f"[CHECK-OK] Title ({len(title)} chars): {title}")
    print(f"[CHECK-OK] Desc ({len(description)} chars) | Tags ({len(tags)} items, {qlen}/500 quoted, {len(specific_tags)} specific)")
    print(f"[CHECK-OK] SRT: {srt_path.name if srt_path else '(bỏ qua)'} | Playlist: {args.playlist_id or '(không đổi)'}")
    print("[SAFE-GUARD] CHỈ cập nhật part='snippet' (KHÔNG đụng status/publishAt, KHÔNG đụng Thumbnail người dùng tự làm).")

    if args.dry_run:
        print("[DRY-RUN] Không gọi ghi YouTube API.")
        return 0

    yt = build("youtube", "v3", credentials=get_credentials(channel=args.channel), cache_discovery=False)

    # 1. ONLY update part="snippet" (never status / never thumbnails.set)
    try:
        upd = yt.videos().update(
            part="snippet",
            body={
                "id": args.video_id,
                "snippet": {
                    "title": title,
                    "description": description,
                    "tags": tags,
                    "categoryId": "1",
                    "defaultLanguage": args.lang,
                    "defaultAudioLanguage": args.lang,
                },
            },
        ).execute()
        print(f"[OK SNIPPET] title={upd['snippet']['title']} | tags_saved={len(upd['snippet'].get('tags') or [])}", flush=True)
    except HttpError as exc:
        print(f"[ERROR SNIPPET] HttpError {exc.resp.status}: {exc.content.decode('utf-8', errors='replace')}", file=sys.stderr)
        return 7

    # 2. Captions insert/update (idempotent)
    if srt_path is not None:
        try:
            caps = yt.captions().list(part="snippet", videoId=args.video_id).execute().get("items", [])
            existing = next(
                (c for c in caps if c.get("snippet", {}).get("language") == args.lang and c.get("snippet", {}).get("trackKind") == "standard"),
                None,
            )
            media = MediaFileUpload(str(srt_path), mimetype="application/x-subrip", resumable=True)
            if existing:
                cap_out = yt.captions().update(
                    part="snippet",
                    body={"id": existing["id"], "snippet": {"isDraft": False}},
                    media_body=media,
                ).execute()
            else:
                cap_out = yt.captions().insert(
                    part="snippet",
                    body={
                        "snippet": {
                            "videoId": args.video_id,
                            "language": args.lang,
                            "name": "Tiếng Việt" if args.lang == "vi" else args.lang,
                            "isDraft": False,
                        }
                    },
                    media_body=media,
                ).execute()
            print(f"[OK CAPTION] id={cap_out['id']} | status={cap_out['snippet'].get('status')}", flush=True)
        except HttpError as exc:
            print(f"[ERROR CAPTION] HttpError {exc.resp.status}: {exc.content.decode('utf-8', errors='replace')}", file=sys.stderr)
            return 8

    # 3. Playlist cleanup + insert if requested
    if args.playlist_id:
        try:
            pli = yt.playlistItems().list(part="snippet,contentDetails", playlistId=args.playlist_id, maxResults=50).execute()
            found = False
            for it in pli.get("items", []):
                vid = it.get("contentDetails", {}).get("videoId", "")
                t_it = it.get("snippet", {}).get("title", "")
                if t_it == "Deleted video":
                    yt.playlistItems().delete(id=it["id"]).execute()
                    print(f"[PL-CLEAN] Removed Deleted video entry {it['id']}", flush=True)
                    continue
                if vid == args.video_id:
                    found = True
            if not found:
                pl_out = yt.playlistItems().insert(
                    part="snippet",
                    body={
                        "snippet": {
                            "playlistId": args.playlist_id,
                            "resourceId": {"kind": "youtube#video", "videoId": args.video_id},
                        }
                    },
                ).execute()
                print(f"[OK PLAYLIST] Added to {args.playlist_id} (pos={pl_out['snippet'].get('position')})", flush=True)
            else:
                print(f"[OK PLAYLIST] Already in {args.playlist_id}", flush=True)
        except HttpError as exc:
            print(f"[ERROR PLAYLIST] HttpError {exc.resp.status}: {exc.content.decode('utf-8', errors='replace')}", file=sys.stderr)
            return 9

    # 4. Read-back verification
    v_chk = yt.videos().list(part="snippet,status,contentDetails", id=args.video_id).execute()["items"][0]
    print("\n=== READ-BACK VERIFICATION ===")
    print("Title:", v_chk["snippet"].get("title"))
    print("publishAt:", v_chk["status"].get("publishAt"), "| privacyStatus:", v_chk["status"].get("privacyStatus"))
    print("hasCustomThumbnail:", v_chk["contentDetails"].get("hasCustomThumbnail"), "| caption:", v_chk["contentDetails"].get("caption"))
    print("[DONE] Cập nhật an toàn hoàn tất (chủ kênh tự kiểm tra Thumbnail & lịch đăng trên Studio).")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Khảo sát từ khóa bắt buộc & cập nhật Metadata Review Phim qua API (không chạm Thumbnail/Lịch đăng)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sv = sub.add_parser("survey", help="Quét Hot Search Autocomplete + Top đối thủ + toàn bộ video trên kênh")
    p_sv.add_argument("--queries", required=True, help="3-6 cụm từ khóa riêng của phim, cách nhau dấu phẩy")
    p_sv.add_argument("--out", required=True, help="Đường dẫn lưu seo_survey.json")
    p_sv.add_argument("--channel", default="vi", choices=["vi", "en"])
    p_sv.add_argument("--region", default="VN")
    p_sv.add_argument("--lang", default="vi")
    p_sv.add_argument("--max-results", type=int, default=12)

    p_ap = sub.add_parser("apply", help="Cập nhật title/description/tags (+ SRT/Playlist) — bắt buộc có seo_survey.json")
    p_ap.add_argument("--video-id", required=True)
    p_ap.add_argument("--seo-file", required=True)
    p_ap.add_argument("--survey-file", default="")
    p_ap.add_argument("--srt", default="")
    p_ap.add_argument("--no-srt", action="store_true")
    p_ap.add_argument("--playlist-id", default="")
    p_ap.add_argument("--channel", default="vi", choices=["vi", "en"])
    p_ap.add_argument("--lang", default="vi")
    p_ap.add_argument("--dry-run", action="store_true")
    p_ap.add_argument("--allow-same-series-prefix", action="store_true")

    args = ap.parse_args()
    if args.cmd == "survey":
        return cmd_survey(args)
    return cmd_apply(args)


if __name__ == "__main__":
    raise SystemExit(main())
