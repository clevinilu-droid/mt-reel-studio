"""Khảo sát Hot Search/từ khóa riêng & đóng gói kiểm định Metadata + Phụ đề cho YouTube Studio (dòng Review Phim).

Quy tắc bắt buộc (100% Human Studio Workflow — docs/cam_nang_van_hanh_youtube_studio_2026.md):
1. KHÔNG BAO GIỜ upload video (`videos.insert`) — `[BLOCKED-STUDIO-ONLY]`.
2. KHÔNG BAO GIỜ đụng tới Thumbnail (`thumbnails.set`) — chủ kênh tự làm & tải lên Studio.
3. KHÔNG BAO GIỜ truyền `part="status"` khi `videos.update` — bảo toàn 100% lịch hẹn giờ (`publishAt`) và `privacyStatus`.
4. Mặc định subcommand `apply` bị CHẶN (`[BLOCKED-STUDIO-ONLY]`) trừ khi truyền `--allow-api-write` khẩn cấp.
   Quy trình chuẩn R4: `survey` tạo `seo_survey.json` -> `package` kiểm định YPP/Studio 2026 & xuất `MANUAL_STUDIO_UPLOAD.txt`
   (chống trùng tiêu đề `[BLOCKED-DUPLICATE-TITLE]`, chặn từ khóa AI/Thuyết minh/MT Reel, chặn văn mẫu & hashtag rác).

Ví dụ:
    .venv\\Scripts\\python.exe scripts\\youtube_apply_review_meta.py survey --queries "tên phim,vũ khí đặc trưng,ngách" --out "projects/.../seo_survey.json"
    .venv\\Scripts\\python.exe scripts\\youtube_apply_review_meta.py package --seo-file "projects/.../youtube_review_vi.txt" --playlist-name "Tên Playlist"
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

BANNED_PHRASE_RES = [
    ("phim ai", re.compile(r"\bphim\s+ai\b", flags=re.IGNORECASE)),
    ("review phim ai", re.compile(r"\breview\s+phim\s+ai\b", flags=re.IGNORECASE)),
    ("công nghệ ai", re.compile(r"\bcông\s+nghệ\s+ai\b", flags=re.IGNORECASE)),
    ("dàn dựng bằng ai", re.compile(r"\bdàn\s+dựng\s+bằng(?:\s+công\s+nghệ)?\s+ai\b", flags=re.IGNORECASE)),
    ("hoạt hình ai", re.compile(r"\bhoạt\s+hình\s+ai\b", flags=re.IGNORECASE)),
    ("ngắn ai", re.compile(r"\bngắn\s+ai\b", flags=re.IGNORECASE)),
    ("thuyết minh", re.compile(r"\bthuyết\s+minh\b", flags=re.IGNORECASE)),
    ("mt reel", re.compile(r"\bmt\s*reel\b", flags=re.IGNORECASE)),
]
STANDALONE_UPPER_AI_RE = re.compile(r"(?:^|[\s|,(])AI(?:$|[\s|,.)])")
EMOJI_ICON_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
HASHTAG_RE = re.compile(r"(?:^|\s)#[A-Za-zÀ-ỹ0-9_]{2,}")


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

    m_desc = re.search(
        r"^(?:MÔ TẢ YOUTUBE|MÔ TẢ|DESCRIPTION):\s*\n([\s\S]*?)(?:\n---\s*\n\s*(?:TAGS|PINNED COMMENT|BÌNH LUẬN GHIM)|\nTAGS[^\n]*:|\n(?:PINNED COMMENT|BÌNH LUẬN GHIM)[^\n]*:|\Z)",
        raw,
        re.MULTILINE,
    )
    if not m_desc:
        raise ValueError(f"Không tìm thấy phần MÔ TẢ trong {seo_path}")
    description = m_desc.group(1).strip()

    m_tags = re.search(r"^TAGS[^\n]*:\s*\n(.+)", raw, re.MULTILINE)
    if not m_tags:
        raise ValueError(f"Không tìm thấy phần TAGS trong {seo_path}")
    tags = [t.strip() for t in m_tags.group(1).split(",") if t.strip()]
    return title, description, tags


def parse_pinned_comment(seo_path: Path) -> str:
    raw = seo_path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    m_pin = re.search(
        r"^(?:PINNED COMMENT|BÌNH LUẬN GHIM)[^\n]*:\s*\n([\s\S]*?)(?:\n---\s*\n|\nTAGS[^\n]*:|\Z)",
        raw,
        re.MULTILINE,
    )
    return m_pin.group(1).strip() if m_pin else ""


def validate_review_seo_safety(
    title: str,
    description: str,
    tags: list[str],
    pinned_comment: str = "",
    allow_legacy_hashtags: bool = False,
) -> list[str]:
    errors: list[str] = []
    if not (1 <= len(title) <= 100):
        errors.append(f"Độ dài tiêu đề không hợp lệ ({len(title)} ký tự, phải 1..100).")
    if "---" in description:
        errors.append("Mô tả vẫn còn vạch phân cách '---'.")
    if "—" in description:
        errors.append("Mô tả chứa dấu gạch ngang dài '—' (cấm theo Cẩm nang Studio 2026 §3.1).")
    if "•" in description:
        errors.append("Mô tả chứa ký tự bullet '•' (cấm theo Cẩm nang Studio 2026 §3.1).")
    if EMOJI_ICON_RE.search(description):
        errors.append("Mô tả chứa icon/emoji (bắt buộc 0 icon/emoji).")
    if (not allow_legacy_hashtags) and HASHTAG_RE.search(description):
        errors.append("Mô tả chứa chùm #Hashtag (cấm theo Cẩm nang Studio 2026 §3.1; chỉ dùng --allow-legacy-hashtags nếu cố ý).")
    if NEXT_PART_RE.search(description) and (TRON_BO_RE.search(title) or TRON_BO_RE.search(description)):
        errors.append(
            "[BLOCKED-CONTRADICTORY-TRON-BO] Mô tả có câu hẹn phần tiếp theo "
            "('đón xem (tiếp) phần N') nhưng tiêu đề hoặc mô tả lại ghi 'Trọn bộ' / 'Full bộ'."
        )

    for label, txt in (
        ("title", title),
        ("description", description),
        ("tags", ", ".join(tags)),
        ("pinned_comment", pinned_comment),
    ):
        if not txt:
            continue
        for phrase, rx in BANNED_PHRASE_RES:
            if rx.search(txt):
                errors.append(f"Phát hiện cụm từ cấm '{phrase}' trong {label} (dễ dính cờ YPP Reused Content / định vị cũ).")
    for label, txt in (("title", title), ("tags", " , ".join(tags))):
        if txt and STANDALONE_UPPER_AI_RE.search(txt):
            errors.append(f"Phát hiện chữ 'AI' đứng độc lập trong {label} (bỏ chữ AI để chuẩn hóa MT Review).")

    qlen = _quoted_tags_len(tags)
    if qlen >= 500:
        errors.append(f"Tổng độ dài Tags ({qlen}) vượt ngưỡng 500 ký tự YouTube.")
    if len(tags) < 8:
        errors.append(f"Số lượng Tags quá ít ({len(tags)} < 8).")
    specific_tags = [t for t in tags if t.lower() not in GENERIC_TAGS]
    if len(specific_tags) < 3:
        errors.append(
            f"Bộ Tags thiếu từ khóa riêng của phim (chỉ có {len(specific_tags)} < 3 tag riêng). Hãy bám sát seo_survey.json!"
        )
    return errors


def _check_srt_asr_triangle(title: str, srt_path: Path | None) -> str:
    if not srt_path or not srt_path.is_file():
        return "(không tìm thấy file .vi.srt để kiểm tra Tam Giác Vàng ASR)"
    raw = srt_path.read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\r?\n", raw.strip())
    first_25s_lines: list[str] = []
    for b in blocks:
        lines = b.strip().splitlines()
        if len(lines) < 3:
            continue
        m = re.match(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})\s*-->", lines[1].strip())
        if not m:
            continue
        t_s = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(m.group(4)) / 1000.0
        if t_s <= 25.0:
            first_25s_lines.extend(lines[2:])
    joined = re.sub(r"\s+", " ", " ".join(first_25s_lines)).lower()
    base_title = _strip_part_suffix(title).lower()
    stop_w = {"phần", "tập", "của", "và", "với", "trên", "cho", "về", "đến", "lại", "nào", "ngờ", "anh", "chị", "em", "cô", "tôi", "mình", "review", "mt"}
    title_words = [w for w in re.findall(r"[a-zà-ỹ0-9]+", base_title) if len(w) >= 3 and w not in stop_w]
    hits = sorted({w for w in title_words if w in joined})
    ratio = (len(hits) / max(1, len(set(title_words)))) if title_words else 0.0
    status = "OK" if len(hits) >= 3 else "CẦN LƯU Ý (bổ sung cụm từ khóa chính vào 20s đầu lời thoại từ phần sau)"
    return f"{status} | khớp {len(hits)}/{len(set(title_words))} từ khóa ({ratio:.0%}) trong 25s đầu: {', '.join(hits[:10]) or '(trống)'}"


def _load_and_validate_survey_and_seo(args: argparse.Namespace) -> tuple[int, dict | None]:
    seo_path = Path(args.seo_file)
    if not seo_path.is_file():
        print(f"[ERROR] Không tìm thấy file SEO: {seo_path}", file=sys.stderr)
        return 2, None

    survey_path = Path(args.survey_file) if args.survey_file else (seo_path.parent / "seo_survey.json")
    if not survey_path.is_file():
        print(
            f"[BLOCKED-SURVEY-REQUIRED] Chưa có file khảo sát từ khóa/hot search: {survey_path}\n"
            f"Hãy chạy bước khảo sát TRƯỚC khi đặt tiêu đề / đóng gói:\n"
            f"  .venv\\Scripts\\python.exe scripts\\youtube_apply_review_meta.py survey "
            f"--queries \"<tên phim>,<yếu tố đặc trưng>,<ngách>\" --out \"{survey_path}\"",
            file=sys.stderr,
        )
        return 3, None

    try:
        survey = json.loads(survey_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        print(f"[BLOCKED-SURVEY-REQUIRED] File khảo sát lỗi JSON: {exc}", file=sys.stderr)
        return 3, None

    if not survey.get("autocomplete") or not survey.get("competitors") or not isinstance(survey.get("channel_videos"), list):
        print(
            "[BLOCKED-SURVEY-REQUIRED] seo_survey.json thiếu dữ liệu bắt buộc "
            "(autocomplete / competitors / channel_videos). Hãy chạy lại subcommand `survey`!",
            file=sys.stderr,
        )
        return 3, None

    title, description, tags = parse_review_seo(seo_path)
    pinned_comment = parse_pinned_comment(seo_path)
    safety_errs = validate_review_seo_safety(
        title,
        description,
        tags,
        pinned_comment=pinned_comment,
        allow_legacy_hashtags=bool(getattr(args, "allow_legacy_hashtags", False)),
    )
    if safety_errs:
        print("[BLOCKED-SEO-SAFETY] File SEO vi phạm quy chuẩn YPP / Studio 2026:", file=sys.stderr)
        for err in safety_errs:
            print(f"  - {err}", file=sys.stderr)
        return 4, None

    new_norm = _norm_cmp(title)
    new_prefix = new_norm[:45]
    skip_vid = getattr(args, "video_id", "") or ""
    dup_hits: list[str] = []
    for cv in survey.get("channel_videos", []):
        if skip_vid and cv.get("id") == skip_vid:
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
        return 5, None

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
    if not getattr(args, "no_srt", False):
        if getattr(args, "srt", ""):
            srt_path = Path(args.srt)
            if not srt_path.is_file():
                print(f"[ERROR] Không tìm thấy file phụ đề: {srt_path}", file=sys.stderr)
                return 6, None
        else:
            cands = sorted(seo_path.parent.glob("*.vi.srt"))
            if len(cands) == 1:
                srt_path = cands[0]

    qlen = _quoted_tags_len(tags)
    specific_tags = [t for t in tags if t.lower() not in GENERIC_TAGS]
    return 0, {
        "seo_path": seo_path,
        "survey_path": survey_path,
        "survey": survey,
        "title": title,
        "description": description,
        "tags": tags,
        "pinned_comment": pinned_comment,
        "qlen": qlen,
        "specific_count": len(specific_tags),
        "srt_path": srt_path,
    }


def cmd_package(args: argparse.Namespace) -> int:
    rc, ctx = _load_and_validate_survey_and_seo(args)
    if rc != 0 or ctx is None:
        return rc

    seo_path: Path = ctx["seo_path"]
    survey_path: Path = ctx["survey_path"]
    survey: dict = ctx["survey"]
    title: str = ctx["title"]
    description: str = ctx["description"]
    tags: list[str] = ctx["tags"]
    pinned_comment: str = ctx["pinned_comment"]
    srt_path: Path | None = ctx["srt_path"]
    out_path = Path(args.out) if args.out else (seo_path.parent / "MANUAL_STUDIO_UPLOAD.txt")

    asr_status = _check_srt_asr_triangle(title, srt_path)
    mp4s = sorted(seo_path.parent.glob("*.mp4"))
    thumbs = sorted(seo_path.parent.glob("*.jpg")) + sorted(seo_path.parent.glob("*.png"))
    thumbs = [t for t in thumbs if "overlay_preview" not in t.name.lower()]

    lines = [
        "=== GÓI ĐĂNG TAY YOUTUBE STUDIO (100% HUMAN STUDIO WORKFLOW) ===",
        f"Ngày đóng gói : {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Survey nguồn  : {survey_path.name} ({survey.get('surveyed_at', '')[:19]})",
        f"Kiểm tra ASR  : {asr_status}",
        "",
        "CHECKLIST THAO TÁC TRÊN TRÌNH DUYỆT YOUTUBE STUDIO:",
        "1. Tải file video .mp4 lên ở chế độ RIÊNG TƯ (Private) — chờ xử lý xong HD/VP9 và Checks bản quyền xanh sạch.",
        "2. Copy-Paste nguyên văn TIÊU ĐỀ, MÔ TẢ và THẺ (TAGS) bên dưới.",
        "3. Tải lên phụ đề Tiếng Việt (.vi.srt) trong mục Phụ đề.",
        "4. Hình thu nhỏ: bật 'Thử nghiệm và so sánh' (Test & Compare) tối đa 3 Thumbnail nếu có sẵn.",
        f"5. Chọn Danh sách phát: {args.playlist_name or '(chọn đúng Playlist phim bộ của kênh)'} và gắn End Screen.",
        "6. Bấm Lên lịch (Schedule) khung 11:00 hoặc 18:00 giờ VN (giãn cách tối thiểu 24 giờ so với video trước).",
        "7. Ngay khi video lên sóng, tự thả & ghim BÌNH LUẬN GHIM (PINNED COMMENT) gài kèo bên dưới.",
        "",
        "================================================================",
        f"1. TIÊU ĐỀ ({len(title)}/100 ký tự):",
        title,
        "",
        "================================================================",
        f"2. MÔ TẢ ({len(description)} ký tự | 0 emoji, 0 gạch ngang dài, 0 hashtag rác):",
        description,
        "",
        "================================================================",
        f"3. THẺ / TAGS ({len(tags)} tags | {ctx['qlen']}/500 ký tự | {ctx['specific_count']} tag riêng):",
        ", ".join(tags),
        "",
        "================================================================",
        "4. BÌNH LUẬN GHIM (PINNED COMMENT):",
        pinned_comment or "(chưa ghi trong file SEO — nên tự viết 1 câu gài kèo tranh luận trước khi đăng)",
        "",
        "================================================================",
        "5. FILE ĐÍNH KÈM LOCAL:",
    ]
    if mp4s:
        for m in mp4s:
            lines.append(f"  - Video     : {m}")
    else:
        lines.append("  - Video     : (chưa thấy .mp4 trong thư mục này)")
    lines.append(f"  - Phụ đề    : {srt_path if srt_path else '(chưa có .vi.srt)'}")
    if thumbs:
        for th in thumbs[:6]:
            lines.append(f"  - Thumbnail : {th}")
    else:
        lines.append("  - Thumbnail : (chủ kênh tự thiết kế & tải lên)")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    print(f"[CHECK-OK] Survey: {survey_path.name} ({survey.get('surveyed_at', '')[:19]})")
    print(f"[CHECK-OK] Title ({len(title)} chars): {title}")
    print(f"[CHECK-OK] Desc ({len(description)} chars) | Tags ({len(tags)} items, {ctx['qlen']}/500 quoted, {ctx['specific_count']} specific)")
    print(f"[ASR-CHECK] {asr_status}")
    print(f"[PACKAGE-OK] Đã xuất gói đăng tay Studio: {out_path}")
    return 0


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
    if (not args.dry_run) and (not args.allow_api_write):
        print(
            "[BLOCKED-STUDIO-ONLY] Tuân thủ 100% Human Studio Workflow "
            "(docs/cam_nang_van_hanh_youtube_studio_2026.md): mặc định CHẶN gọi API ghi "
            "(videos.update / captions.insert / playlistItems.insert) lên kênh đang tăng trưởng / chờ duyệt YPP. "
            "Hãy dùng 'youtube_apply_review_meta.py package --seo-file ...' để xuất MANUAL_STUDIO_UPLOAD.txt "
            "và đăng tay trên YouTube Studio (chỉ truyền --allow-api-write khi chủ kênh yêu cầu mở khóa khẩn cấp).",
            file=sys.stderr,
        )
        return 2

    rc, ctx = _load_and_validate_survey_and_seo(args)
    if rc != 0 or ctx is None:
        return rc

    survey_path: Path = ctx["survey_path"]
    survey: dict = ctx["survey"]
    title: str = ctx["title"]
    description: str = ctx["description"]
    tags: list[str] = ctx["tags"]
    qlen: int = ctx["qlen"]
    specific_count: int = ctx["specific_count"]
    srt_path: Path | None = ctx["srt_path"]

    print(f"[CHECK-OK] Survey: {survey_path.name} ({survey.get('surveyed_at', '')[:19]})")
    print(f"[CHECK-OK] Video ID: {args.video_id}")
    print(f"[CHECK-OK] Title ({len(title)} chars): {title}")
    print(f"[CHECK-OK] Desc ({len(description)} chars) | Tags ({len(tags)} items, {qlen}/500 quoted, {specific_count} specific)")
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

    p_pkg = sub.add_parser("package", help="Kiểm định YPP/Studio 2026 & xuất MANUAL_STUDIO_UPLOAD.txt (0%% API ghi)")
    p_pkg.add_argument("--seo-file", required=True)
    p_pkg.add_argument("--survey-file", default="")
    p_pkg.add_argument("--srt", default="")
    p_pkg.add_argument("--out", default="")
    p_pkg.add_argument("--playlist-name", default="")
    p_pkg.add_argument("--allow-same-series-prefix", action="store_true")
    p_pkg.add_argument("--allow-legacy-hashtags", action="store_true")

    p_ap = sub.add_parser("apply", help="Cập nhật qua API (MẶC ĐỊNH BỊ CHẶN [BLOCKED-STUDIO-ONLY] trừ khi có --allow-api-write)")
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
    p_ap.add_argument("--allow-legacy-hashtags", action="store_true")
    p_ap.add_argument("--allow-api-write", action="store_true", help="Mở khóa khẩn cấp API ghi (mặc định bị chặn theo 100%% Human Studio Workflow)")

    args = ap.parse_args()
    if args.cmd == "survey":
        return cmd_survey(args)
    if args.cmd == "package":
        return cmd_package(args)
    return cmd_apply(args)


if __name__ == "__main__":
    raise SystemExit(main())
