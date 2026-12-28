"""Đổi User Access Token ngắn hạn -> Page Access Token dài hạn (không hết hạn) cho Fanpage Facebook.

Cách dùng:
    1. Điền FB_APP_ID, FB_APP_SECRET, FB_SHORT_USER_TOKEN vào file .env
    2. Chạy:
       .venv\\Scripts\\python.exe scripts\\fb_auth.py
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"
FB_TOKEN_PATH = Path(os.environ.get("FB_TOKEN_PATH", ROOT_DIR / "secrets" / "fb_token.json"))
GRAPH_VERSION = "v21.0"


def load_env_file() -> dict[str, str]:
    """Đọc biến môi trường từ .env."""
    vals: dict[str, str] = {}
    if not ENV_PATH.exists():
        return vals
    for raw in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def exchange_for_long_lived_page_token() -> dict:
    """Đổi short user token -> long-lived user token -> permanent page token."""
    env_vals = load_env_file()
    app_id = os.environ.get("FB_APP_ID") or env_vals.get("FB_APP_ID", "")
    app_secret = os.environ.get("FB_APP_SECRET") or env_vals.get("FB_APP_SECRET", "")
    short_token = os.environ.get("FB_SHORT_USER_TOKEN") or env_vals.get("FB_SHORT_USER_TOKEN", "")

    if not app_id or not app_secret or not short_token:
        raise RuntimeError(
            "Thiếu FB_APP_ID, FB_APP_SECRET hoặc FB_SHORT_USER_TOKEN trong .env."
        )

    # 1. Đổi sang Long-lived User Access Token (60 ngày)
    ll_url = (
        f"https://graph.facebook.com/{GRAPH_VERSION}/oauth/access_token?"
        + urllib.parse.urlencode(
            {
                "grant_type": "fb_exchange_token",
                "client_id": app_id,
                "client_secret": app_secret,
                "fb_exchange_token": short_token,
            }
        )
    )
    ll_resp = _get_json(ll_url)
    long_user_token = ll_resp.get("access_token")
    if not long_user_token:
        raise RuntimeError(f"Không đổi được Long-lived User Token: {ll_resp}")

    # 2. Lấy danh sách Fanpage kèm Page Access Token (không hết hạn)
    pages_url = (
        f"https://graph.facebook.com/{GRAPH_VERSION}/me/accounts?"
        + urllib.parse.urlencode(
            {
                "fields": "id,name,category,fan_count,followers_count,access_token",
                "access_token": long_user_token,
            }
        )
    )
    pages_resp = _get_json(pages_url)
    pages = pages_resp.get("data", [])
    if not pages:
        raise RuntimeError(
            "Không tìm thấy Fanpage nào. Hãy kiểm tra lại bước chọn Page khi bấm Generate Access Token."
        )

    saved = {
        "graph_version": GRAPH_VERSION,
        "pages": pages,
        "default_page_id": pages[0]["id"],
    }
    FB_TOKEN_PATH.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
    return saved


def get_page_token(page_id: str | None = None) -> tuple[str, str, str]:
    """Trả về (page_id, page_name, page_access_token) từ fb_token.json."""
    if not FB_TOKEN_PATH.exists():
        saved = exchange_for_long_lived_page_token()
    else:
        saved = json.loads(FB_TOKEN_PATH.read_text(encoding="utf-8"))

    pages = saved.get("pages", [])
    if not pages:
        raise RuntimeError("fb_token.json không có Fanpage nào.")
    target = pages[0]
    if page_id:
        for p in pages:
            if p["id"] == page_id:
                target = p
                break
    return target["id"], target["name"], target["access_token"]


def main() -> int:
    saved = exchange_for_long_lived_page_token()
    print("=== KẾT NỐI FACEBOOK FANPAGE API THÀNH CÔNG ===")
    for p in saved["pages"]:
        print(
            f"- Page: {p.get('name')} (ID: {p.get('id')}) | "
            f"Followers: {p.get('followers_count', 0)} | Likes: {p.get('fan_count', 0)}"
        )
    print(f"Token lưu tại: {FB_TOKEN_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
