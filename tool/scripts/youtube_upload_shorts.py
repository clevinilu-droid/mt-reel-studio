"""Upload video YouTube Shorts 9:16 chuẩn SEO AI (chặn URL, không bắn auto-comment giây 0 theo chuẩn #14).

Lưu ý chuẩn #14 (QUY_TRINH_CHUAN.md): Ưu tiên upload & gắn Video liên kết trực tiếp qua Web YouTube Studio.
Chỉ dùng script này khi cần fallback API (đã tắt mặc định tự động bình luận ở giây 0).

Cách dùng (CLI cho mọi phim):
    .venv\\Scripts\\python.exe scripts\\youtube_upload_shorts.py \\
        --video "G:\\projects\\016_...\\shorts\\Short_02.mp4" \\
        --title "Con Lên Cơn Hen Đi Cấp Cứu, Hàng Xóm Chắn Lối Hầm Xe | #Shorts" \\
        --summary "Hàng xóm tham lam ép giá rồi chặn lối hầm xe — mẹ đơn thân mua đứt 186 chỗ đỗ bắt cả khu trả giá đắt!" \\
        --niche-tags "hầm gửi xe,bãi đỗ xe,phim đô thị" \\
        --comment "👉 Bấm ngay vào Video liên kết phía dưới tiêu đề để xem trọn bộ Full nhé!" \\
        --schedule "2026-12-14T11:00:00+07:00"
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaFileUpload

sys.path.insert(0, str(Path(__file__).resolve().parent))
from youtube_auth import get_credentials

CORE_AI_SHORT_TAGS = [
    "MT Reel",
    "Shorts",
    "phim ai",
    "phim ai trung quốc",
    "phim ai thuyết minh",
    "phim ngắn ai",
    "phim hoạt hình ai",
    "phim ngắn trung quốc",
    "phim hay",
    "youtube shorts",
]

DEFAULT_PIN_COMMENT = (
    "👉 Bấm ngay vào Video liên kết phía dưới tiêu đề để xem trọn bộ Full lồng tiếng Việt nhé! "
    "Đừng quên bấm Đăng ký kênh MT Reel để đón xem phim hay mỗi ngày."
)

AI_NOTE = "📌 Video được sáng tạo/dàn dựng bằng công nghệ AI phục vụ giải trí."


def strip_urls(text: str) -> str:
    """Chặn tuyệt đối mọi đường link URL trong mô tả/bình luận Shorts để tránh bị bóp Shorts Feed."""
    cleaned = re.sub(r"https?://\S+", "", text or "", flags=re.IGNORECASE)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def normalize_title(title: str, short_name: str = "") -> str:
    """Chuẩn hóa tiêu đề <= 100 ký tự, tự động gắn '| <Tên Gợi Nhớ> #Shorts' nếu truyền short_name."""
    t = re.sub(r"\s+", " ", (title or "").strip())
    if not t:
        raise ValueError("Tiêu đề Shorts (--title) không được để trống.")

    sn = re.sub(r"\s+", " ", (short_name or "").strip())
    if sn:
        base = re.sub(r"\s*\|?\s*#Shorts\b", "", t, flags=re.IGNORECASE).strip(" |-")
        if sn.lower() not in base.lower():
            suffix = f" | {sn} #Shorts"
        else:
            suffix = " #Shorts"
        max_base = 100 - len(suffix)
        if len(base) > max_base:
            base = base[: max(20, max_base - 3)].rstrip(" ,|-") + "..."
        t = base + suffix
    elif len(t) > 100:
        t = t[:97].rstrip() + "..."
    return t


def build_short_tags(
    niche_tags: list[str] | None = None,
    short_name: str = "",
    max_chars: int = 470,
) -> list[str]:
    """Ghép bộ tags AI bắt buộc + tên gợi nhớ + tag ngách riêng từng phim (đủ 12-15 tags, tổng < 500 ký tự)."""
    merged = ["MT Reel", "Shorts"]
    if short_name.strip():
        merged.append(short_name.strip().lower())
    if niche_tags:
        for raw in niche_tags:
            t = raw.strip()
            if t:
                merged.append(t)
    merged.extend(CORE_AI_SHORT_TAGS)

    # Đảm bảo tối thiểu 12 tags ngay cả khi không truyền niche_tags
    fallback_extras = ["phim ngôn tình", "phim trọng sinh", "phim xuyên không", "phim đô thị"]
    merged.extend(fallback_extras)

    tags: list[str] = []
    seen: set[str] = set()
    total_len = 0
    for tag in merged:
        key = tag.lower()
        if key in seen:
            continue
        cost = len(tag) + 3  # dấu phẩy + ngoặc kép cho tag có khoảng trắng
        if total_len + cost > max_chars:
            continue
        seen.add(key)
        tags.append(tag)
        total_len += cost
        if len(tags) >= 15:
            break
    return tags


def build_short_description(
    title: str,
    summary: str = "",
    hashtags: list[str] | None = None,
    short_name: str = "",
) -> str:
    """Tạo mô tả chuẩn SEO 2 dòng đầu + CTA Video liên kết, tuyệt đối không chèn URL."""
    clean_title = re.sub(r"\s*#Shorts\b", "", title, flags=re.IGNORECASE).strip(" |-")
    sn = short_name.strip()
    if sn and sn.lower() not in clean_title.lower():
        line1 = f"🎬 {clean_title} | {sn} | Phim AI Trung Quốc Thuyết Minh"
    else:
        line1 = f"🎬 {clean_title} | Phim AI Trung Quốc Thuyết Minh"

    clean_summary = strip_urls(summary)
    if not clean_summary:
        clean_summary = (
            "Phim ngắn AI Trung Quốc thuyết minh Tiếng Việt cực cuốn — xem ngay trọn bộ bản dài "
            "qua Video liên kết phía dưới tiêu đề!"
        )

    ht_list = ["#Shorts", "#PhimAI", "#PhimNganTrungQuoc", "#PhimThuyetMinh", "#MTReel"]
    if hashtags:
        for h in hashtags:
            tag = h.strip()
            if not tag:
                continue
            if not tag.startswith("#"):
                tag = "#" + re.sub(r"\s+", "", tag)
            if tag.lower() not in {x.lower() for x in ht_list}:
                ht_list.append(tag)

    cta_line = (
        f"👉 Bấm ngay vào Video liên kết phía dưới tiêu đề để xem trọn bộ Full: {sn}!"
        if sn
        else "👉 Bấm ngay vào Video liên kết phía dưới tiêu đề để xem trọn bộ Full!"
    )
    parts = [
        f"{line1}\n{clean_summary}",
        AI_NOTE,
        cta_line,
        " ".join(ht_list[:7]),
    ]
    return "\n\n".join(parts)


def post_short_comment(yt, video_id: str, comment_text: str) -> str:
    """Đăng bình luận mẫu điều hướng bấm vào Video liên kết phía dưới tiêu đề."""
    clean_cmt = strip_urls(comment_text) or DEFAULT_PIN_COMMENT
    try:
        existing = yt.commentThreads().list(part="snippet", videoId=video_id, maxResults=20).execute()
        for item in existing.get("items", []):
            top = item["snippet"]["topLevelComment"]["snippet"]
            if "Video liên kết" in top.get("textOriginal", ""):
                return f"EXISTS ({item['id']})"
    except HttpError:
        pass

    try:
        resp = yt.commentThreads().insert(
            part="snippet",
            body={
                "snippet": {
                    "videoId": video_id,
                    "topLevelComment": {"snippet": {"textOriginal": clean_cmt}},
                }
            },
        ).execute()
        return f"POSTED ({resp['id']})"
    except HttpError as e:
        return f"COMMENT_SKIPPED ({e.status_code}: {e._get_reason()})"


def upload_short(
    video_path: Path,
    title: str,
    summary: str = "",
    short_name: str = "",
    niche_tags: list[str] | None = None,
    hashtags: list[str] | None = None,
    comment_text: str = DEFAULT_PIN_COMMENT,
    privacy: str = "public",
    publish_at: str = "",
    channel: str = "vi",
    check_delay: int = 0,
    post_comment: bool = False,
    allow_api_write: bool = False,
) -> dict:
    """Upload 1 YouTube Short (mặc định BỊ CHẶN ghi API theo chuẩn #15 — phải đăng qua Web YouTube Studio)."""
    if not allow_api_write:
        raise RuntimeError(
            "[BLOCKED-STUDIO-ONLY] Chuẩn #15 cấm upload/comment Shorts qua OAuth API. "
            "Hãy đăng và gắn Video liên kết trực tiếp qua Web YouTube Studio."
        )
    if not video_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file video Short: {video_path}")

    creds = get_credentials(channel=channel)
    yt = build("youtube", "v3", credentials=creds)

    norm_title = normalize_title(title, short_name=short_name)
    desc = build_short_description(norm_title, summary=summary, hashtags=hashtags, short_name=short_name)
    tags = build_short_tags(niche_tags=niche_tags, short_name=short_name)

    status_obj: dict = {
        "privacyStatus": "private" if publish_at.strip() else privacy,
        "license": "youtube",
        "embeddable": True,
        "publicStatsViewable": True,
        "selfDeclaredMadeForKids": False,
        "containsSyntheticMedia": True,
    }
    if publish_at.strip():
        status_obj["publishAt"] = publish_at.strip()

    body = {
        "snippet": {
            "title": norm_title,
            "description": desc,
            "tags": tags,
            "categoryId": "1",
            "defaultLanguage": "vi" if channel == "vi" else "en",
            "defaultAudioLanguage": "vi" if channel == "vi" else "en",
        },
        "status": status_obj,
    }

    media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True)
    print(f"[SHORT-UP] Uploading {video_path.name} ({video_path.stat().st_size / 1024 / 1024:.2f} MiB)...", flush=True)
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    while resp is None:
        _, resp = req.next_chunk()
    vid_id = resp["id"]

    blocked_regions: list[str] = []
    if check_delay > 0:
        print(f"[SHORT-UP] Waiting {check_delay}s for Content ID scan on {vid_id}...", flush=True)
        time.sleep(check_delay)
        chk = yt.videos().list(part="contentDetails", id=vid_id).execute().get("items", [])
        if chk:
            rr = chk[0].get("contentDetails", {}).get("regionRestriction") or {}
            blocked_regions = rr.get("blocked") or []

    cmt_status = "SKIPPED"
    if post_comment:
        cmt_status = post_short_comment(yt, vid_id, comment_text)

    return {
        "video_id": vid_id,
        "url": f"https://youtube.com/shorts/{vid_id}",
        "title": norm_title,
        "tags_count": len(tags),
        "privacy": status_obj["privacyStatus"],
        "publishAt": status_obj.get("publishAt"),
        "comment_status": cmt_status,
        "blocked_regions": len(blocked_regions),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload YouTube Short chuẩn SEO AI + tự đăng bình luận mẫu.")
    parser.add_argument("--video", required=True, help="Đường dẫn file .mp4 (9:16)")
    parser.add_argument("--title", required=True, help="Tiêu đề Shorts (<= 100 ký tự)")
    parser.add_argument("--short-name", default="", help="Tên gợi nhớ chuẩn đồng bộ với bản dài (VD: 'Mua Đứt Cả Hầm Xe')")
    parser.add_argument("--summary", default="", help="Tóm tắt 1-2 câu giàu từ khóa cho dòng 2 mô tả (tự lọc bỏ URL)")
    parser.add_argument("--niche-tags", default="", help="Tag ngách cách nhau bởi dấu phẩy, VD: 'bãi đỗ xe,phim đô thị'")
    parser.add_argument("--hashtags", default="", help="Hashtag bổ sung, VD: '#BaiDoXe,#PhimDoThi'")
    parser.add_argument("--comment", default=DEFAULT_PIN_COMMENT, help="Nội dung bình luận mẫu dưới video")
    parser.add_argument("--privacy", default="public", choices=["public", "unlisted", "private"])
    parser.add_argument("--schedule", default="", help="ISO 8601 publishAt (VD: 2026-12-14T11:00:00+07:00)")
    parser.add_argument("--channel", default="vi", choices=["vi", "en"])
    parser.add_argument("--check-delay", type=int, default=0, help="Số giây chờ check Content ID (mặc định 0)")
    parser.add_argument("--post-comment", action="store_true", help="Bật đăng bình luận mẫu (mặc định TẮT theo chuẩn #14 chống 0 view)")
    parser.add_argument("--allow-api-write", action="store_true", help="Mở khóa ghi API (mặc định BỊ CHẶN — phải đăng qua Web YouTube Studio)")
    args = parser.parse_args()

    if not args.allow_api_write:
        print(
            "[BLOCKED-STUDIO-ONLY] Chuẩn #15 cấm upload/comment Shorts qua OAuth API. "
            "Hãy upload & gắn Video liên kết trực tiếp qua Web YouTube Studio.",
            file=sys.stderr,
        )
        return 2

    niche_tags = [t.strip() for t in args.niche_tags.split(",") if t.strip()] if args.niche_tags else []
    hashtags = [h.strip() for h in args.hashtags.split(",") if h.strip()] if args.hashtags else []

    res = upload_short(
        video_path=Path(args.video),
        title=args.title,
        summary=args.summary,
        short_name=args.short_name,
        niche_tags=niche_tags,
        hashtags=hashtags,
        comment_text=args.comment,
        privacy=args.privacy,
        publish_at=args.schedule,
        channel=args.channel,
        check_delay=args.check_delay,
        post_comment=args.post_comment,
        allow_api_write=args.allow_api_write,
    )
    print("=== UPLOAD SHORT THÀNH CÔNG ===")
    for k, v in res.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
