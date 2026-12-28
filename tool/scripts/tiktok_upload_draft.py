"""Đẩy video dọc 9:16 vào Hộp thư / Bản nháp (Inbox/Draft) trên app TikTok qua Content Posting API.

Cách dùng:
    .venv\\Scripts\\python.exe scripts\\tiktok_upload_draft.py --video "duong_dan\\clip.mp4"
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tiktok_auth import get_access_token

CHUNK_SIZE = 10 * 1024 * 1024  # 10 MB


def upload_draft(video_path: Path) -> str:
    """Khởi tạo phiên upload vào TikTok Inbox/Draft và đẩy các chunk MP4."""
    if not video_path.exists():
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

    size = video_path.stat().st_size
    if size <= 64 * 1024 * 1024:
        chunk_size = size
        total_chunks = 1
    else:
        chunk_size = CHUNK_SIZE
        # TikTok Content Posting API bắt buộc floor division; phần dư được gộp vào chunk cuối (< 128 MB)
        total_chunks = size // chunk_size

    token = get_access_token()
    init_body = json.dumps(
        {
            "source_info": {
                "source": "FILE_UPLOAD",
                "video_size": size,
                "chunk_size": chunk_size,
                "total_chunk_count": total_chunks,
            }
        }
    ).encode("utf-8")

    init_req = urllib.request.Request(
        "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/",
        data=init_body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=UTF-8",
        },
        method="POST",
    )
    with urllib.request.urlopen(init_req, timeout=30) as resp:
        init_resp = json.loads(resp.read().decode("utf-8"))

    data = init_resp.get("data", {})
    upload_url = data.get("upload_url")
    publish_id = data.get("publish_id", "")
    if not upload_url:
        raise RuntimeError(f"Khởi tạo upload TikTok thất bại: {init_resp}")

    with video_path.open("rb") as f:
        for idx in range(total_chunks):
            start = idx * chunk_size
            read_len = (size - start) if idx == total_chunks - 1 else chunk_size
            chunk = f.read(read_len)
            end = start + len(chunk) - 1
            put_req = urllib.request.Request(
                upload_url,
                data=chunk,
                headers={
                    "Content-Type": "video/mp4",
                    "Content-Length": str(len(chunk)),
                    "Content-Range": f"bytes {start}-{end}/{size}",
                },
                method="PUT",
            )
            with urllib.request.urlopen(put_req, timeout=120) as put_resp:
                if put_resp.status not in (200, 201, 206):
                    raise RuntimeError(f"Upload chunk {idx+1}/{total_chunks} lỗi: HTTP {put_resp.status}")
            print(f"Đã đẩy chunk {idx+1}/{total_chunks} ({end+1}/{size} bytes)")

    return publish_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Đẩy video vào TikTok Inbox/Draft.")
    parser.add_argument("--video", required=True, help="Đường dẫn file .mp4 cần đẩy")
    args = parser.parse_args()

    pub_id = upload_draft(Path(args.video))
    print("=== ĐẨY VIDEO VÀO TIKTOK DRAFT THÀNH CÔNG ===")
    print(f"Publish ID: {pub_id}")
    print("Hãy mở app TikTok trên điện thoại -> Hộp thư (Inbox) để kiểm tra và bấm Đăng!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
