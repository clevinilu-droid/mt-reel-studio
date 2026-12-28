#!/usr/bin/env python3
"""
youtube_playlist_sync.py — Quản lý & đồng bộ Playlist YouTube chuẩn quy trình Kênh 1 / Kênh 2:
1. Chỉ tạo / duy trì Playlist cho các bộ phim có hậu tố/nhãn phần hoặc tập trong tiêu đề
   (VD: '| Phần 01', '| P1', '| P01', '| P1~2', '| Phần 01~04', '| Phần 1~5', '- Tập 01~04', 'Part 1'...).
   Phim lẻ 1 tập trọn bộ không có nhãn Phần/P/Tập thì KHÔNG tạo playlist thừa.
2. Đồng bộ tên Playlist khớp 100% với tiêu đề gốc của bộ phim trên YouTube (bỏ hậu tố '| Phần XX' / '- Tập XX').
3. TUYỆT ĐỐI KHÔNG đưa video #Shorts (<= 180s) vào Playlist phim dài (tránh đứt mạch Autoplay chuyển tập
   và tránh xung đột tính năng Official Series của YouTube; Shorts điều hướng qua Related Video).
4. Tự động xóa các mục 'Deleted video' / 'Private video' rác, xóa #Shorts bị lọt vào playlist cũ,
   và sắp xếp thứ tự chuẩn tăng dần: Phần 01 -> Phần 02 -> Phần 03...
5. Có thể chạy độc lập (--dry-run / --apply) hoặc import hàm ensure_video_in_series_playlist() từ script upload.
"""
from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from youtube_auth import get_credentials

# Nhận diện hậu tố / tiền tố Phần, P, Tập, Part, EP trên tiêu đề video dài
PART_TAIL_RE = re.compile(
    r"\s*\|\s*(?:Phần|Phan|Tập|Tap|Part|EP)\s*0*(\d+)(?:\s*[~\-–—]\s*(?:Phần|Phan|P|Tập|Tap|Part|EP)?\s*0*(\d+))?\s*$"
    r"|\s*\|\s*[pP]0*(\d+)(?:\s*[~\-–—]\s*[pP]?0*(\d+))?\s*$",
    flags=re.IGNORECASE,
)

EP_MID_RE = re.compile(
    r"^(?P<series>.+?)\s*[-–—]\s*(?:Tập|Tap|Phần|Phan|EP)\s*0*(?P<n1>\d+)(?:\s*[~\-–—]\s*0*(?P<n2>\d+))?\s*\|\s*(?P<hook>.+)$",
    flags=re.IGNORECASE,
)

ANY_PART_MARKER_RE = re.compile(
    r"(?:\|\s*(?:Phần|Phan|Tập|Tap|Part|EP)\s*0*\d+)"
    r"|(?:\|\s*[pP]0*\d+(?:\s*[~\-–—]\s*[pP]?0*\d+)?\b)"
    r"|(?:[-–—]\s*(?:Tập|Tap|Phần|Phan|EP)\s*0*\d+(?:\s*[~\-–—]\s*0*\d+)?\s*\|)",
    flags=re.IGNORECASE,
)

PHIM_LINE_RE = re.compile(r"^🎬\s*(?:Phim:\s*)?(.+)$", flags=re.IGNORECASE)


def parse_iso_duration_sec(dur: str) -> int:
    m = re.match(r"^PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?$", dur or "")
    if not m:
        return 0
    return int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0)


def is_short_video(title: str, duration_iso: str) -> bool:
    sec = parse_iso_duration_sec(duration_iso)
    if "#short" in (title or "").lower():
        return True
    if 0 < sec <= 180:
        return True
    return False


def has_part_marker(title: str) -> bool:
    return bool(ANY_PART_MARKER_RE.search(title or ""))


def parse_part_info(title: str) -> tuple[str, int, str]:
    """
    Trả về (base_title, part_number, series_prefix_key):
    - Với 'Tiêu đề Hook | Phần 01' -> ('Tiêu đề Hook', 1, '')
    - Với '8 Lạng Nửa Cân - Tập 28 | Lẻn Ăn Cỗ Cưới...' -> ('8 Lạng Nửa Cân | Lẻn Ăn Cỗ Cưới...', 28, '8 lạng nửa cân')
    """
    t = re.sub(r"\s+", " ", (title or "").strip())
    m_mid = EP_MID_RE.match(t)
    if m_mid:
        series = m_mid.group("series").strip(" |-–—")
        n1 = int(m_mid.group("n1"))
        hook = m_mid.group("hook").strip()
        return f"{series} | {hook}", n1, series.lower()

    m_tail = PART_TAIL_RE.search(t)
    if m_tail:
        nums = [g for g in m_tail.groups() if g is not None]
        pnum = int(nums[0]) if nums else 1
        base = t[: m_tail.start()].strip(" |-–—")
        return base, pnum, ""

    return t, 1, ""


def extract_phim_short_name(desc: str) -> str:
    for raw in (desc or "").splitlines():
        s = raw.strip()
        if not s:
            continue
        m = PHIM_LINE_RE.match(s)
        if m:
            val = m.group(1).split("|")[0].strip()
            val = re.sub(
                r"\s*(?:[-–—(]\s*)?(?:Trọn Bộ\s*)?(?:Phần|Tập|P)\s*0*\d+(?:\s*[~\-–—]\s*0*\d+)?.*$",
                "",
                val,
                flags=re.IGNORECASE,
            ).strip(" |-–—()")
            return val
    return ""


def build_playlist_description(playlist_title: str, sample_desc: str) -> str:
    """Tạo mô tả Playlist chuẩn SEO Tiếng Việt Kênh 1 (không nhắc đa ngôn ngữ cũ)."""
    short_name = extract_phim_short_name(sample_desc)
    # Lấy dòng tóm tắt cốt truyện (dòng 2) từ video mẫu
    synopsis = ""
    for raw in (sample_desc or "").splitlines():
        s = raw.strip()
        if not s:
            continue
        if s.startswith(("🎬", "🎙", "📌", "Cảm ơn bạn", "📺", "⏱", "👉", "#", "✨", "Thuyết minh:")):
            continue
        if len(s) >= 30:
            synopsis = re.sub(r"^🔥\s*", "", s)
            break

    header = (
        f"🎬 Trọn bộ: {short_name} — {playlist_title} | Phim AI Trung Quốc Thuyết Minh Full"
        if short_name and short_name.lower() not in playlist_title.lower()
        else f"🎬 Trọn bộ: {playlist_title} | Phim AI Trung Quốc Thuyết Minh Full"
    )
    parts = [header]
    if synopsis:
        parts.append(synopsis)
    parts.append(
        "📺 Danh sách phát chính thức xếp đúng thứ tự từ Phần 01 — bấm Lưu danh sách phát để xem liền mạch trọn bộ không bị ngắt quãng!"
    )
    parts.append("#PhimAI #PhimNganTrungQuoc #PhimThuyetMinh #MTReel")
    return "\n\n".join(parts)


@dataclass
class VideoEntry:
    video_id: str
    title: str
    description: str
    privacy: str
    duration_iso: str
    published_at: str
    base_title: str
    part_num: int
    series_key: str
    phim_name: str


@dataclass
class SeriesGroup:
    canonical_title: str
    series_key: str
    phim_name: str
    videos: list[VideoEntry] = field(default_factory=list)


def norm_cmp(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def group_multipart_videos(videos: list[VideoEntry]) -> list[SeriesGroup]:
    """Gom các video dài có nhãn Phần/P/Tập thuộc cùng 1 bộ phim thành SeriesGroup."""
    groups: list[SeriesGroup] = []
    # Xử lý theo thứ tự mới nhất trước để canonical_title luôn ưu tiên bản chuẩn mới nhất ( trừ series tập lẻ lấy hook tập 1 )
    for v in sorted(videos, key=lambda x: (x.published_at, -x.part_num), reverse=True):
        matched: SeriesGroup | None = None
        for g in groups:
            if v.series_key and g.series_key and v.series_key == g.series_key:
                matched = g
                break
            if v.phim_name and g.phim_name and norm_cmp(v.phim_name) == norm_cmp(g.phim_name) and len(v.phim_name) >= 6:
                matched = g
                break
            sim = SequenceMatcher(None, norm_cmp(v.base_title), norm_cmp(g.canonical_title)).ratio()
            if sim >= 0.72:
                matched = g
                break
        if matched is None:
            groups.append(
                SeriesGroup(
                    canonical_title=v.base_title,
                    series_key=v.series_key,
                    phim_name=v.phim_name,
                    videos=[v],
                )
            )
        else:
            matched.videos.append(v)

    for g in groups:
        g.videos.sort(key=lambda x: (x.part_num, x.published_at))
        # Với series nhiều tập lẻ dạng '8 Lạng Nửa Cân - Tập XX | Hook', ưu tiên lấy tiêu đề gốc của tập đầu tiên (Tập 01-27 / Tập 01~04)
        if g.series_key:
            g.canonical_title = g.videos[0].base_title
        else:
            # Với phim chia Phần 01, Phần 02..., ưu tiên lấy base_title của video mới nhất vừa chuẩn hóa SEO
            newest = max(g.videos, key=lambda x: x.published_at)
            g.canonical_title = newest.base_title
    return groups


def fetch_all_channel_videos(yt) -> tuple[dict[str, dict], list[VideoEntry]]:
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

    raw_map: dict[str, dict] = {}
    multipart_entries: list[VideoEntry] = []
    for i in range(0, len(vids), 50):
        vr = yt.videos().list(part="snippet,status,contentDetails", id=",".join(vids[i : i + 50])).execute()
        for v in vr.get("items", []):
            raw_map[v["id"]] = v
            sn = v["snippet"]
            st = v["status"]
            cd = v["contentDetails"]
            title = sn.get("title", "")
            dur = cd.get("duration", "")
            if is_short_video(title, dur):
                continue
            if not has_part_marker(title):
                continue
            base_title, pnum, skey = parse_part_info(title)
            multipart_entries.append(
                VideoEntry(
                    video_id=v["id"],
                    title=title,
                    description=sn.get("description", ""),
                    privacy=st.get("privacyStatus", "unlisted"),
                    duration_iso=dur,
                    published_at=sn.get("publishedAt", ""),
                    base_title=base_title,
                    part_num=pnum,
                    series_key=skey,
                    phim_name=extract_phim_short_name(sn.get("description", "")),
                )
            )
    return raw_map, multipart_entries


def fetch_existing_playlists(yt) -> list[dict]:
    playlists: list[dict] = []
    pt = None
    while True:
        r = yt.playlists().list(part="snippet,status,contentDetails", mine=True, maxResults=50, pageToken=pt).execute()
        for pl in r.get("items", []):
            items: list[dict] = []
            ipt = None
            while True:
                ir = yt.playlistItems().list(
                    part="snippet,contentDetails,status",
                    playlistId=pl["id"],
                    maxResults=50,
                    pageToken=ipt,
                ).execute()
                items.extend(ir.get("items", []))
                ipt = ir.get("nextPageToken")
                if not ipt:
                    break
            pl["_items"] = items
            playlists.append(pl)
        pt = r.get("nextPageToken")
        if not pt:
            break
    return playlists


def sync_all_playlists(yt, apply: bool = False, prune_shorts: bool = True) -> int:
    raw_videos, mp_videos = fetch_all_channel_videos(yt)
    groups = group_multipart_videos(mp_videos)
    playlists = fetch_existing_playlists(yt)

    used_pl_ids: set[str] = set()
    print(f"=== PHÁT HIỆN {len(groups)} BỘ PHIM CÓ NHÃN PHẦN/TẬP & {len(playlists)} PLAYLIST HIỆN CÓ ===")

    for g in groups:
        target_vids = [v.video_id for v in g.videos]
        target_set = set(target_vids)
        desired_priv = "public" if any(v.privacy == "public" for v in g.videos) else "unlisted"
        desired_desc = build_playlist_description(g.canonical_title, g.videos[0].description)

        # 1. Tìm playlist khớp theo videoId chung trước, sau đó theo độ giống tên
        matched_pl = None
        for pl in playlists:
            if pl["id"] in used_pl_ids:
                continue
            pl_vids = {it["contentDetails"]["videoId"] for it in pl["_items"]}
            if pl_vids & target_set:
                matched_pl = pl
                break
        if matched_pl is None:
            for pl in playlists:
                if pl["id"] in used_pl_ids:
                    continue
                sim = SequenceMatcher(
                    None, norm_cmp(pl["snippet"].get("title", "")), norm_cmp(g.canonical_title)
                ).ratio()
                if sim >= 0.68:
                    matched_pl = pl
                    break

        if matched_pl is None:
            print(f"\n[CREATE PLAYLIST] ({desired_priv}) {g.canonical_title}")
            for idx, v in enumerate(g.videos):
                print(f"   + pos={idx}: {v.video_id} | {v.title}")
            if apply:
                created = yt.playlists().insert(
                    part="snippet,status",
                    body={
                        "snippet": {
                            "title": g.canonical_title,
                            "description": desired_desc,
                            "defaultLanguage": "vi",
                        },
                        "status": {"privacyStatus": desired_priv},
                    },
                ).execute()
                pid = created["id"]
                for idx, v in enumerate(g.videos):
                    yt.playlistItems().insert(
                        part="snippet",
                        body={
                            "snippet": {
                                "playlistId": pid,
                                "position": idx,
                                "resourceId": {"kind": "youtube#video", "videoId": v.video_id},
                            }
                        },
                    ).execute()
                print(f"   => ĐÃ TẠO: https://www.youtube.com/playlist?list={pid}")
            continue

        used_pl_ids.add(matched_pl["id"])
        pid = matched_pl["id"]
        cur_title = matched_pl["snippet"].get("title", "")
        cur_desc = matched_pl["snippet"].get("description", "")
        cur_priv = matched_pl["status"].get("privacyStatus", "public")

        need_meta_update = (
            cur_title != g.canonical_title
            or cur_priv != desired_priv
            or not cur_desc.strip()
            or "đa ngôn ngữ" in cur_desc.lower()
            or "english" in cur_desc.lower()
        )
        print(f"\n[SYNC PLAYLIST] id={pid} | {g.canonical_title}")
        if cur_title != g.canonical_title:
            print(f"   ~ Đổi tên: '{cur_title}'\n           -> '{g.canonical_title}'")
        if cur_priv != desired_priv:
            print(f"   ~ Privacy: {cur_priv} -> {desired_priv}")
        elif need_meta_update and cur_title == g.canonical_title:
            print("   ~ Cập nhật mô tả Playlist chuẩn SEO Kênh 1 (100% Tiếng Việt)")

        if apply and need_meta_update:
            yt.playlists().update(
                part="snippet,status",
                body={
                    "id": pid,
                    "snippet": {
                        "title": g.canonical_title,
                        "description": desired_desc,
                        "defaultLanguage": "vi",
                    },
                    "status": {"privacyStatus": desired_priv},
                },
            ).execute()

        # 2. Lọc bỏ Deleted video / Private deleted / #Shorts & đồng bộ thứ tự Phần 01 -> Phần 02...
        kept_items: list[dict] = []
        seen_vid_ids: set[str] = set()
        for it in matched_pl["_items"]:
            pi_id = it["id"]
            vid = it["contentDetails"]["videoId"]
            it_title = it["snippet"].get("title", "")
            raw_v = raw_videos.get(vid)
            remove_reason = ""
            if it_title in ("Deleted video", "Private video") or raw_v is None:
                remove_reason = f"video rác/đã xóa ({it_title})"
            elif prune_shorts and is_short_video(
                raw_v["snippet"].get("title", ""), raw_v["contentDetails"].get("duration", "")
            ):
                remove_reason = f"video #Shorts ({raw_v['snippet'].get('title', '')[:55]})"
            elif vid in seen_vid_ids:
                remove_reason = "trùng lặp trong playlist"

            if remove_reason:
                print(f"   - Xóa khỏi playlist: {vid} ({remove_reason})")
                if apply:
                    yt.playlistItems().delete(id=pi_id).execute()
            else:
                seen_vid_ids.add(vid)
                kept_items.append(it)

        # Thêm video phần còn thiếu đúng vị trí
        cur_order = [it["contentDetails"]["videoId"] for it in kept_items]
        manual_sort_unsupported = False
        for v in g.videos:
            if v.video_id not in seen_vid_ids:
                pos_idx = min(target_vids.index(v.video_id), len(cur_order))
                print(f"   + Thêm phần thiếu vào playlist (pos={pos_idx}): {v.video_id} | {v.title}")
                if apply:
                    try:
                        ins = yt.playlistItems().insert(
                            part="snippet",
                            body={
                                "snippet": {
                                    "playlistId": pid,
                                    "position": pos_idx,
                                    "resourceId": {"kind": "youtube#video", "videoId": v.video_id},
                                }
                            },
                        ).execute()
                    except HttpError as e:
                        if "manualSortRequired" in str(e):
                            manual_sort_unsupported = True
                            ins = yt.playlistItems().insert(
                                part="snippet",
                                body={
                                    "snippet": {
                                        "playlistId": pid,
                                        "resourceId": {"kind": "youtube#video", "videoId": v.video_id},
                                    }
                                },
                            ).execute()
                        else:
                            raise
                    kept_items.insert(pos_idx, ins)
                cur_order.insert(pos_idx, v.video_id)

        # Kiểm tra thứ tự chuẩn target_vids
        if apply:
            refreshed = yt.playlistItems().list(
                part="snippet,contentDetails", playlistId=pid, maxResults=50
            ).execute().get("items", [])
            kept_items = refreshed
            cur_order = [it["contentDetails"]["videoId"] for it in kept_items]

        if cur_order != target_vids:
            print(f"   ~ Sắp xếp lại thứ tự chuẩn: {cur_order} -> {target_vids}")
            if apply and not manual_sort_unsupported:
                by_vid = {it["contentDetails"]["videoId"]: it for it in kept_items}
                for idx, vid in enumerate(target_vids):
                    it = by_vid.get(vid)
                    if not it:
                        continue
                    try:
                        yt.playlistItems().update(
                            part="snippet",
                            body={
                                "id": it["id"],
                                "snippet": {
                                    "playlistId": pid,
                                    "position": idx,
                                    "resourceId": {"kind": "youtube#video", "videoId": vid},
                                },
                            },
                        ).execute()
                    except HttpError as e:
                        if "manualSortRequired" in str(e):
                            manual_sort_unsupported = True
                            break
                        raise
            if apply and manual_sort_unsupported:
                # Nếu playlist cũ tạo từ Studio đang để 'Ngày thêm (mới nhất)', xóa & nạp ngược từ phần cuối về Phần 01 để Phần 01 lên đầu
                print(f"   ~ Playlist {pid} đang bật tự sắp xếp theo ngày thêm -> nạp lại theo thứ tự ngược để Phần 01 đứng đầu...")
                for it in kept_items:
                    yt.playlistItems().delete(id=it["id"]).execute()
                for vid in reversed(target_vids):
                    yt.playlistItems().insert(
                        part="snippet",
                        body={
                            "snippet": {
                                "playlistId": pid,
                                "resourceId": {"kind": "youtube#video", "videoId": vid},
                            }
                        },
                    ).execute()

    return 0


def ensure_video_in_series_playlist(
    yt,
    video_id: str,
    title: str,
    description: str = "",
    privacy: str = "unlisted",
) -> str | None:
    """
    Hàm gọi tự động ngay sau khi upload 1 video dài mới:
    Nếu tiêu đề có nhãn Phần/P/Tập (VD: '| Phần 01', '| P1'...), tự động đồng bộ/tạo Playlist cho bộ đó.
    Trả về playlist_id (hoặc None nếu là phim lẻ không có nhãn Phần/P/Tập).
    """
    if not has_part_marker(title) or "#short" in (title or "").lower():
        return None
    sync_all_playlists(yt, apply=True, prune_shorts=True)
    playlists = fetch_existing_playlists(yt)
    for pl in playlists:
        if any(it["contentDetails"]["videoId"] == video_id for it in pl["_items"]):
            return pl["id"]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="Đồng bộ tên & danh sách Playlist YouTube theo chuẩn tên phim.")
    ap.add_argument("--channel", default="vi", choices=("vi", "en"))
    ap.add_argument("--apply", action="store_true", help="Thực thi cập nhật qua API (BỊ CHẶN mặc định nếu thiếu --allow-api-write)")
    ap.add_argument("--allow-api-write", action="store_true", help="Mở khóa ghi API (mặc định BỊ CHẶN — tạo/sắp xếp Playlist qua Web YouTube Studio)")
    ap.add_argument("--keep-shorts", action="store_true", help="Giữ lại Shorts trong playlist cũ (mặc định gỡ Shorts).")
    args = ap.parse_args()

    if args.apply and not args.allow_api_write:
        print(
            "[BLOCKED-STUDIO-ONLY] Chuẩn #15 cấm sửa Playlist qua OAuth API. "
            "Hãy chạy không kèm --apply để xem kế hoạch, rồi tạo/sắp xếp Official Series Playlist trên Web YouTube Studio.",
            file=sys.stderr,
        )
        return 2

    creds = get_credentials(args.channel)
    yt = build("youtube", "v3", credentials=creds, cache_discovery=False)
    return sync_all_playlists(yt, apply=args.apply, prune_shorts=not args.keep_shorts)


if __name__ == "__main__":
    raise SystemExit(main())
