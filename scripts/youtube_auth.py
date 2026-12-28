"""Xác thực OAuth2 một lần cho YouTube Data API v3 & YouTube Analytics API.

Cách dùng:
    .venv\\Scripts\\python.exe scripts\\youtube_auth.py --channel vi
    .venv\\Scripts\\python.exe scripts\\youtube_auth.py --channel en
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

ROOT_DIR = Path(__file__).resolve().parent.parent
CLIENT_SECRET_PATH = Path(
    os.environ.get("YOUTUBE_CLIENT_SECRET", ROOT_DIR / "secrets" / "youtube_client_secret.json")
)
TOKEN_PATH = Path(
    os.environ.get("YOUTUBE_TOKEN", ROOT_DIR / "secrets" / "youtube_token.json")
)

SCOPES = [
    "https://www.googleapis.com/auth/youtube",
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.force-ssl",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
]


def resolve_client_secret_path(channel: str = "vi") -> Path:
    """Ưu tiên tách riêng OAuth Client Secret cho Kênh 2 (youtube_client_secret_en.json) nếu có để cách ly rủi ro."""
    env_cs = os.environ.get("YOUTUBE_CLIENT_SECRET")
    if env_cs:
        return Path(env_cs)
    if channel.lower() in ("en", "global", "us"):
        en_cs = ROOT_DIR / "secrets" / "youtube_client_secret_en.json"
        if en_cs.exists():
            return en_cs
    return CLIENT_SECRET_PATH


def resolve_token_path(channel: str = "vi") -> Path:
    """Xác định file token theo kênh ('vi' = MT Reel, 'en' = MT Reel Global)."""
    env_token = os.environ.get("YOUTUBE_TOKEN")
    if env_token:
        return Path(env_token)
    if channel.lower() in ("en", "global", "us"):
        return ROOT_DIR / "secrets" / "youtube_token_en.json"
    return ROOT_DIR / "secrets" / "youtube_token.json"


def get_credentials(channel: str = "vi") -> Credentials:
    """Nạp hoặc xin mới OAuth2 credentials cho YouTube Data + Analytics API."""
    token_path = resolve_token_path(channel)
    creds: Credentials | None = None
    if token_path.exists():
        creds = Credentials.from_authorized_user_file(str(token_path), SCOPES)

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
            token_path.write_text(creds.to_json(), encoding="utf-8")
            return creds
        except Exception as exc:
            print(f"[AUTH] Token cũ hết hạn/bị thu hồi ({exc}); đang mở luồng đăng nhập lại...")
            creds = None

    client_secret_path = resolve_client_secret_path(channel)
    if not client_secret_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy {client_secret_path}. "
            "Hãy tải JSON từ Google Cloud Console và lưu đúng đường dẫn này."
        )

    flow = InstalledAppFlow.from_client_secrets_file(str(client_secret_path), SCOPES)
    creds = flow.run_local_server(
        host="localhost",
        port=0,
        open_browser=False,
        prompt="consent",
        access_type="offline",
    )
    token_path.write_text(creds.to_json(), encoding="utf-8")
    return creds


def main() -> int:
    parser = argparse.ArgumentParser(description="Xác thực OAuth2 cho kênh YouTube.")
    parser.add_argument(
        "--channel",
        default="vi",
        choices=["vi", "en"],
        help="Chọn kênh: 'vi' (MT Reel) hoặc 'en' (MT Reel Global)",
    )
    args = parser.parse_args()

    token_path = resolve_token_path(args.channel)
    creds = get_credentials(channel=args.channel)
    yt = build("youtube", "v3", credentials=creds)
    resp = yt.channels().list(part="snippet,statistics", mine=True).execute()
    items = resp.get("items", [])
    if not items:
        print("Đăng nhập thành công nhưng tài khoản này chưa có kênh YouTube.")
        return 1

    ch = items[0]
    snip = ch.get("snippet", {})
    stats = ch.get("statistics", {})
    print("=== KẾT NỐI YOUTUBE API THÀNH CÔNG ===")
    print(f"Kênh       : {snip.get('title')} (ID: {ch.get('id')})")
    print(f"Subscribers: {stats.get('subscriberCount', '0')}")
    print(f"Videos     : {stats.get('videoCount', '0')}")
    print(f"Views      : {stats.get('viewCount', '0')}")
    print(f"Token lưu  : {token_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
