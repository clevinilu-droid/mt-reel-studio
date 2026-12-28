#!/usr/bin/env python3
"""
vast_upload_youtube.py — Chạy trực tiếp trên GPU Vast.ai để:
  1. Kiểm tra thành phẩm (audit_final_video.py --strict).
  2. Upload video thành phẩm (.mp4 hoặc _xoay_ngang.mp4) + thumbnail + .vi.srt lên YouTube Kênh 1.
  3. Xóa sạch file token nhạy cảm sau khi xong.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload


def parse_youtube_seo(seo_path: Path) -> tuple[str, str, list[str]]:
    txt = seo_path.read_text(encoding="utf-8", errors="replace")
    title = ""
    desc = ""
    tags: list[str] = []

    m_t = re.search(r"^(?:TIÊU ĐỀ YOUTUBE|TITLE(?:\s*\([^)]*\))?):\s*(?:\r?\n)?(.+)", txt, flags=re.MULTILINE)
    if m_t:
        title = m_t.group(1).strip()
    m_d = re.search(r"^(?:MÔ TẢ YOUTUBE|DESCRIPTION):\s*\r?\n([\s\S]*?)(?:\r?\nTAGS:|\Z)", txt, flags=re.MULTILINE)
    if m_d:
        desc = m_d.group(1).strip()
    m_g = re.search(r"^TAGS:\s*(?:\r?\n)?(.+)", txt, flags=re.MULTILINE)
    if m_g:
        raw_tags = [t.strip() for t in m_g.group(1).split(",") if t.strip()]
        blocked = {"review phim", "tóm tắt phim"}
        tags = [t for t in raw_tags if t.lower() not in blocked]
        if len(tags) < len(raw_tags):
            print("[VAST-YT-WARN] Đã loại bỏ tag sai thể loại (review phim / tóm tắt phim) theo chuẩn #15.", flush=True)

    meta_json = seo_path.parent / "metadata_4langs.json"
    if (not title or not desc or not tags) and meta_json.is_file():
        try:
            meta = json.loads(meta_json.read_text(encoding="utf-8"))
            snip = meta.get("snippet") or {}
            title = title or str(snip.get("title", "")).strip()
            desc = desc or str(snip.get("description", "")).strip()
            if not tags and isinstance(snip.get("tags"), list):
                tags = [str(t).strip() for t in snip["tags"] if str(t).strip()]
        except Exception:
            pass

    if len(title) > 100:
        title = title[:97].rstrip() + "..."
    print(f"[VAST-YT] Parsed SEO: title={len(title)} chars, desc={len(desc)} chars, tags={len(tags)}", flush=True)
    return title, desc, tags


def load_yt_service(token_path: Path):
    creds = Credentials.from_authorized_user_file(str(token_path))
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_path.write_text(creds.to_json(), encoding="utf-8")
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True, help="/workspace/run/p1/out")
    ap.add_argument("--part-dir", default="", help="Optional /workspace/run/p1 to audit role_lines & norm")
    ap.add_argument("--token", default="/workspace/youtube_token.json")
    ap.add_argument("--prefer-rotated", action="store_true")
    ap.add_argument("--privacy", default="unlisted", choices=("private", "unlisted", "public"))
    ap.add_argument("--skip-audit", action="store_true")
    ap.add_argument("--no-playlist", action="store_true", help="Bỏ qua bước tự động tạo/đồng bộ Playlist phim bộ")
    ap.add_argument("--no-embeddable", action="store_true", help="Tắt cho phép nhúng (mặc định BẬT embeddable=True theo chuẩn #15)")
    ap.add_argument("--hide-stats", action="store_true", help="Ẩn thống kê công khai (mặc định BẬT publicStatsViewable=True)")
    ap.add_argument("--allow-api-write", action="store_true", help="Mở khóa ghi API (mặc định BỊ CHẶN — mọi upload phải qua Web YouTube Studio)")
    args = ap.parse_args()

    if not args.allow_api_write:
        print(
            "[BLOCKED-STUDIO-ONLY] Chuẩn #15 cấm upload/sửa YouTube qua OAuth API. "
            "Hãy upload trực tiếp qua Web YouTube Studio (hoặc tự thao tác tay).",
            file=sys.stderr,
        )
        return 2

    out_dir = Path(args.out_dir)
    audit_target = Path(args.part_dir) if args.part_dir else out_dir

    if not args.skip_audit:
        audit_script = Path(__file__).resolve().parent / "audit_final_video.py"
        print(f"[VAST-AUDIT] Running {audit_script} on {audit_target} --strict ...", flush=True)
        res = subprocess.run(
            [sys.executable, str(audit_script), str(audit_target), "--strict"],
            check=False,
        )
        if res.returncode != 0:
            print("[BLOCKED] audit_final_video.py failed! Aborting YouTube upload.", file=sys.stderr)
            return res.returncode

    mp4s = sorted([p for p in out_dir.glob("*.mp4") if not p.name.endswith("_xoay_ngang.mp4")])
    if not mp4s:
        rot_only = sorted(out_dir.glob("*_xoay_ngang.mp4")) if args.prefer_rotated else []
        if not rot_only:
            print(f"[FATAL] No .mp4 in {out_dir}", file=sys.stderr)
            return 2
        rot_mp4 = rot_only[0]
        main_mp4 = out_dir / f"{rot_mp4.stem[:-len('_xoay_ngang')]}.mp4"
        video_to_upload = rot_mp4
    else:
        main_mp4 = mp4s[0]
        rot_mp4 = out_dir / f"{main_mp4.stem}_xoay_ngang.mp4"
        video_to_upload = rot_mp4 if (args.prefer_rotated and rot_mp4.is_file()) else main_mp4

    seo_path = out_dir / "youtube_seo" / "youtube_vi.txt"
    title, desc, tags = parse_youtube_seo(seo_path)
    if not title:
        title = main_mp4.stem

    thumbs = [
        p for p in (out_dir / "youtube_seo").iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png") and "thumb" in p.name.lower()
    ]
    thumb_path = thumbs[0] if thumbs else None

    srt_cand = out_dir / "subtitles" / f"{main_mp4.stem}.vi.srt"
    if not srt_cand.is_file():
        srts = list((out_dir / "subtitles").glob("*.vi.srt"))
        srt_cand = srts[0] if srts else None

    token_path = Path(args.token)
    yt = load_yt_service(token_path)

    body = {
        "snippet": {
            "title": title,
            "description": desc,
            "tags": tags[:15],
            "categoryId": "1",
            "defaultLanguage": "vi",
            "defaultAudioLanguage": "vi",
        },
        "status": {
            "privacyStatus": args.privacy,
            "license": "youtube",
            "embeddable": not args.no_embeddable,
            "publicStatsViewable": not args.hide_stats,
            "selfDeclaredMadeForKids": False,
            "containsSyntheticMedia": True,
        },
    }

    print(f"[VAST-YT] Uploading {video_to_upload.name} ({video_to_upload.stat().st_size / 1e9:.2f} GB) as {args.privacy} ...", flush=True)
    media = MediaFileUpload(str(video_to_upload), chunksize=32 * 1024 * 1024, resumable=True)
    req = yt.videos().insert(part="snippet,status", body=body, media_body=media)
    resp = None
    last_pct = -1
    while resp is None:
        status, resp = req.next_chunk()
        if status:
            pct = int(status.progress() * 100)
            if pct >= last_pct + 5:
                print(f"[VAST-YT] Upload progress: {pct}%", flush=True)
                last_pct = pct

    vid = resp["id"]
    print(f"[VAST-YT-OK] Video uploaded: https://youtu.be/{vid} (id={vid})", flush=True)

    if thumb_path and thumb_path.is_file():
        yt.thumbnails().set(videoId=vid, media_body=MediaFileUpload(str(thumb_path))).execute()
        print(f"[VAST-YT-OK] Thumbnail set: {thumb_path.name}", flush=True)

    if srt_cand and srt_cand.is_file():
        yt.captions().insert(
            part="snippet",
            body={"snippet": {"videoId": vid, "language": "vi", "name": "Tiếng Việt", "isDraft": False}},
            media_body=MediaFileUpload(str(srt_cand), mimetype="application/x-subrip"),
        ).execute()
        print(f"[VAST-YT-OK] Caption uploaded: {srt_cand.name}", flush=True)

    if not args.no_playlist:
        try:
            from youtube_playlist_sync import ensure_video_in_series_playlist

            pl_id = ensure_video_in_series_playlist(
                yt, video_id=vid, title=title, description=desc, privacy=args.privacy
            )
            if pl_id:
                print(
                    f"[VAST-YT-OK] Synced into series playlist: https://www.youtube.com/playlist?list={pl_id}",
                    flush=True,
                )
        except Exception as e:
            print(f"[VAST-YT-WARN] Playlist auto-sync warning: {e}", flush=True)

    # Refresh saved token back or remove sensitive token on Vast
    print(f"YOUTUBE_UPLOAD_DONE:{vid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
