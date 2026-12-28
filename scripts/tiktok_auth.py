"""Xác thực OAuth2 cho TikTok API v2 (Sandbox / Production).

Cách dùng:
    1. Thêm vào file .env:
       TIKTOK_CLIENT_KEY=sbawaeces9k2u9zn91
       TIKTOK_CLIENT_SECRET=<client_secret_trong_sandbox>
    2. Chạy:
       .venv\\Scripts\\python.exe scripts\\tiktok_auth.py
"""
from __future__ import annotations

import hashlib
import http.server
import json
import os
import secrets
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"
TOKEN_PATH = Path(os.environ.get("TIKTOK_TOKEN", ROOT_DIR / "secrets" / "tiktok_token.json"))
REDIRECT_URI = os.environ.get("TIKTOK_REDIRECT_URI", "http://127.0.0.1:8080/callback/")
SCOPES = "user.info.basic,video.upload,video.list"


def load_env_file() -> dict[str, str]:
    """Đọc biến môi trường từ .env (không ghi đè os.environ sẵn có)."""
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


def get_client_creds() -> tuple[str, str]:
    """Lấy TIKTOK_CLIENT_KEY và TIKTOK_CLIENT_SECRET."""
    env_vals = load_env_file()
    key = os.environ.get("TIKTOK_CLIENT_KEY") or env_vals.get("TIKTOK_CLIENT_KEY", "")
    secret = os.environ.get("TIKTOK_CLIENT_SECRET") or env_vals.get("TIKTOK_CLIENT_SECRET", "")
    if not key or not secret:
        raise RuntimeError(
            "Thiếu TIKTOK_CLIENT_KEY hoặc TIKTOK_CLIENT_SECRET trong .env. "
            "Hãy mở Sandbox trên TikTok Developers và dán 2 giá trị này vào .env."
        )
    return key, secret


def _post_form(url: str, data: dict[str, str]) -> dict:
    body = urllib.parse.urlencode(data).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _get_json(url: str, access_token: str) -> dict:
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"Bearer {access_token}"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _save_token(token_data: dict) -> dict:
    token_data["saved_at"] = int(time.time())
    TOKEN_PATH.write_text(json.dumps(token_data, ensure_ascii=False, indent=2), encoding="utf-8")
    return token_data


def refresh_access_token(refresh_token: str) -> dict:
    """Làm mới access_token bằng refresh_token."""
    client_key, client_secret = get_client_creds()
    resp = _post_form(
        "https://open.tiktokapis.com/v2/oauth/token/",
        {
            "client_key": client_key,
            "client_secret": client_secret,
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
        },
    )
    if "access_token" not in resp:
        raise RuntimeError(f"Refresh token TikTok thất bại: {resp}")
    return _save_token(resp)


def run_oauth_flow() -> dict:
    """Chạy luồng OAuth2 + PKCE qua callback 127.0.0.1:8080."""
    client_key, client_secret = get_client_creds()
    state = secrets.token_urlsafe(16)
    code_verifier = secrets.token_urlsafe(48)
    code_challenge = hashlib.sha256(code_verifier.encode("ascii")).hexdigest()

    auth_url = "https://www.tiktok.com/v2/auth/authorize/?" + urllib.parse.urlencode(
        {
            "client_key": client_key,
            "scope": SCOPES,
            "response_type": "code",
            "redirect_uri": REDIRECT_URI,
            "state": state,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
    )

    result: dict[str, str] = {}

    class CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if "code" in qs:
                result["code"] = qs["code"][0]
                result["state"] = qs.get("state", [""])[0]
                msg = b"TikTok API authorized! You can close this tab."
            else:
                result["error"] = qs.get("error_description", qs.get("error", ["unknown"]))[0]
                msg = f"Authorization failed: {result['error']}".encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(msg)

        def log_message(self, format, *args):
            return

    parsed_redir = urllib.parse.urlparse(REDIRECT_URI)
    host = parsed_redir.hostname or "127.0.0.1"
    port = parsed_redir.port or 8080

    server = http.server.HTTPServer((host, port), CallbackHandler)
    print("\nMở link sau trên trình duyệt để cấp quyền TikTok API:")
    print(auth_url)
    print(f"\nĐang chờ callback tại {REDIRECT_URI} ...")

    while not result:
        server.handle_request()
    server.server_close()

    if "error" in result:
        raise RuntimeError(f"TikTok từ chối cấp quyền: {result['error']}")
    if result.get("state") != state:
        raise RuntimeError("Sai OAuth state (CSRF check failed).")

    token_resp = _post_form(
        "https://open.tiktokapis.com/v2/oauth/token/",
        {
            "client_key": client_key,
            "client_secret": client_secret,
            "code": result["code"],
            "grant_type": "authorization_code",
            "redirect_uri": REDIRECT_URI,
            "code_verifier": code_verifier,
        },
    )
    if "access_token" not in token_resp:
        raise RuntimeError(f"Lấy token TikTok thất bại: {token_resp}")
    return _save_token(token_resp)


def get_access_token() -> str:
    """Nạp access_token còn hạn (tự refresh hoặc xin mới nếu cần)."""
    if TOKEN_PATH.exists():
        data = json.loads(TOKEN_PATH.read_text(encoding="utf-8"))
        saved_at = int(data.get("saved_at", 0))
        expires_in = int(data.get("expires_in", 0))
        if data.get("access_token") and time.time() < saved_at + max(expires_in - 120, 0):
            return data["access_token"]
        if data.get("refresh_token"):
            try:
                refreshed = refresh_access_token(data["refresh_token"])
                return refreshed["access_token"]
            except Exception:
                pass
    new_data = run_oauth_flow()
    return new_data["access_token"]


def main() -> int:
    token = get_access_token()
    info = _get_json(
        "https://open.tiktokapis.com/v2/user/info/?fields=open_id,display_name,avatar_url",
        token,
    )
    user = info.get("data", {}).get("user", {})
    print("=== KẾT NỐI TIKTOK API THÀNH CÔNG ===")
    print(f"Tên hiển thị: {user.get('display_name', '(không có)')}")
    print(f"Open ID     : {user.get('open_id', '(không có)')}")
    print(f"Token lưu   : {TOKEN_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
