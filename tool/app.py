"""MT-Reel Studio Tool — Web UI điều khiển agy CLI tự động trọn quy trình Kênh 1."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

ROOT_DIR = Path(__file__).resolve().parent.parent
TOOL_DIR = Path(__file__).resolve().parent
STATIC_DIR = TOOL_DIR / "static"
DOWNLOAD_DIR = ROOT_DIR / "Download"
PROJECTS_DIR = ROOT_DIR / "projects"
SCRATCH_DIR = ROOT_DIR / "scratch"
AGY_EXE = Path.home() / "AppData" / "Local" / "agy" / "bin" / "agy.EXE"

if str(ROOT_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "scripts"))

import vast_guard  # noqa: E402
from tool.agy_prompt import build_pipeline_prompt  # noqa: E402
from tool.live_probe import LiveProgressProbe  # noqa: E402
from tool.review_config import calc_review_target, expand_parts_spec, get_review_config_payload  # noqa: E402
from tool.review_prompt import build_review_prompt  # noqa: E402
from tool.telemetry import PipelineTelemetry  # noqa: E402

load_dotenv(ROOT_DIR / ".env", override=True)

app = FastAPI(title="MT-Reel Auto Tool", version="4.1.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_LOCK = threading.Lock()
_TELEMETRY = PipelineTelemetry()
_PROBE = LiveProgressProbe(ROOT_DIR)
_PROC: subprocess.Popen[str] | None = None
_KEEP_GPU_ON_EXIT: bool = False
_QUEUE: list[dict[str, Any]] = []
_MERGE_STATE: dict[str, Any] = {
    "status": "idle",
    "message": "Sẵn sàng gộp nhiều phần (0đ GPU)",
    "logs": [],
    "report": None,
}
_VAST_CACHE: tuple[float, list[dict[str, Any]]] = (0.0, [])
_VAST_REFRESHING: bool = False
_AGY_INFO_CACHE: dict[str, Any] = {
    "checked_at": 0.0,
    "logged_in": False,
    "account": "Chưa đăng nhập",
    "active_model": "Orchestrator (Carbon)",
    "quota_text": "--",
    "models": [],
}
_FOLDER_DUR_CACHE: dict[tuple[str, int, int], float] = {}


class MergeRequest(BaseModel):
    series_name: str
    parts: str
    slug: str = ""
    upload_drive: bool = True
    review_mode: bool = False
    sync_meta_only: bool | None = None


class ReviewDryRunRequest(BaseModel):
    script_json: str
    crop_y: int = 0
    crop_top_h: int = 1800
    watermark: str = ""


class ReviewStartRequest(BaseModel):
    mode_run: str = "agy"  # agy | direct_gpu
    series_name: str = ""
    parts: str = "P1"
    source_folder: str = ""
    review_dir_name: str = ""
    output_name: str = ""
    script_json: str = ""
    drive_source: str = ""
    source_minutes: float = 0.0
    duration_mode: str = "auto"  # auto | ratio_1_4 | ratio_1_3 | test_5m | custom
    custom_minutes: float = 10.0
    vi_voice: str = "Ngọc Huyền"
    clone_ref_wav: str = ""
    bgm_mode: str = "auto"
    crop_y: int = 0
    crop_top_h: int = 1800
    workers: int = 0
    max_dph: float = 0.20
    keep_gpu: bool = False
    auto_shutdown: bool = False
    merge_all: bool = False
    model: str = "gemini-pro-orchestrator"
    effort: str = "high"
    start_stage: str = "R1"
    stop_after_stage: str = ""


class StartRequest(BaseModel):
    source_folder: str
    series_name: str
    slug: str
    parts: str = "P1"
    model: str = "gemini-pro-orchestrator"
    effort: str = "high"
    skip_ch0: bool = True
    delogo_top_left: bool = False
    delogo_x: int = 0
    delogo_y: int = 0
    delogo_w: int = 430
    delogo_h: int = 115
    cut_shorts: bool = False
    auto_shutdown: bool = False
    auto_identify: bool = True
    start_stage: str = "C1"


def _get_vast_instances_cached(max_age: float = 12.0) -> list[dict[str, Any]]:
    """Non-blocking stale-while-revalidate để /api/status không bao giờ bị treo khi API Vast.ai lag."""
    global _VAST_CACHE, _VAST_REFRESHING
    now = time.time()
    ts_old, cached = _VAST_CACHE
    if ts_old > 0.0 and (now - ts_old) < max_age:
        return cached

    t_spawned: threading.Thread | None = None
    with _LOCK:
        if not _VAST_REFRESHING:
            _VAST_REFRESHING = True

            def _refresh() -> None:
                global _VAST_CACHE, _VAST_REFRESHING
                try:
                    insts = vast_guard.list_instances()
                    _VAST_CACHE = (time.time(), insts)
                except Exception:
                    # Backoff 5s trước khi thử lại, vẫn giữ dữ liệu cache cũ
                    _VAST_CACHE = (time.time() - max_age + 5.0, _VAST_CACHE[1])
                finally:
                    with _LOCK:
                        _VAST_REFRESHING = False

            t_spawned = threading.Thread(target=_refresh, daemon=True)
            t_spawned.start()

    if ts_old == 0.0 and t_spawned is not None:
        t_spawned.join(timeout=2.5)
    return _VAST_CACHE[1]


def _destroy_all_vast() -> list[int]:
    destroyed: list[int] = []
    try:
        for inst in vast_guard.list_instances():
            iid = int(inst["id"])
            vast_guard.destroy_instance(iid)
            destroyed.append(iid)
    except Exception:
        pass
    return destroyed


def _suggest_next_series_id() -> int:
    max_id = 0
    if PROJECTS_DIR.is_dir():
        for p in PROJECTS_DIR.iterdir():
            m = re.match(r"^(?:K1_)?(\d{3})_", p.name, re.IGNORECASE)
            if m:
                max_id = max(max_id, int(m.group(1)))
    return max_id + 1


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-store"})


def _detect_agy_email() -> str:
    log_dir = Path.home() / ".gemini" / "antigravity-cli" / "log"
    if not log_dir.is_dir():
        return ""
    logs = sorted(log_dir.glob("cli-*.log"), key=lambda p: p.stat().st_mtime, reverse=True)
    for lp in logs[:3]:
        try:
            txt = lp.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", txt)
            if m:
                return m.group(0)
        except Exception:
            pass
    return ""


@app.get("/api/agy/info")
def get_agy_info(refresh: bool = Query(False)) -> dict[str, Any]:
    now = time.time()
    if not refresh and now - _AGY_INFO_CACHE["checked_at"] < 45.0 and _AGY_INFO_CACHE["models"]:
        return _AGY_INFO_CACHE

    models: list[dict[str, str]] = _AGY_INFO_CACHE.get("models") or []
    if AGY_EXE.is_file() and (refresh or not models):
        try:
            out = subprocess.check_output([str(AGY_EXE), "models"], text=True, stderr=subprocess.STDOUT, timeout=12, creationflags=_NO_WIN)
            parsed: list[dict[str, str]] = []
            for ln in out.splitlines():
                if "\t" in ln:
                    mid, mlabel = ln.split("\t", 1)
                    parsed.append({"id": mid.strip(), "label": mlabel.strip()})
            if parsed:
                models = parsed
        except Exception:
            pass

    # Đọc model mặc định trong settings.json nếu có
    cli_settings = Path.home() / ".gemini" / "antigravity-cli" / "settings.json"
    active_model = _AGY_INFO_CACHE.get("active_model", "Orchestrator (Carbon)")
    if cli_settings.is_file():
        try:
            cfg = json.loads(cli_settings.read_text(encoding="utf-8"))
            if cfg.get("model"):
                active_model = str(cfg["model"])
        except Exception:
            pass
    if active_model.strip().lower() in ("gemini-4-hydrogen-medium", "gemini 4 hydrogen (medium)", "gemini-pro-orchestrator"):
        active_model = "Orchestrator (Carbon)"

    logged_in = _AGY_INFO_CACHE.get("logged_in", False)
    account = _AGY_INFO_CACHE.get("account", "Chưa đăng nhập")
    quota_text = _AGY_INFO_CACHE.get("quota_text", "--")

    if AGY_EXE.is_file() and (refresh or _AGY_INFO_CACHE["checked_at"] == 0.0 or (now - _AGY_INFO_CACHE["checked_at"] >= 45.0)):
        # Kiểm tra nhanh xem agy đã đăng nhập chưa (timeout ngắn 6s để không treo nếu hiện URL login)
        try:
            res = subprocess.run(
                [str(AGY_EXE), "-p", "/usage", "--output-format", "json", "--dangerously-skip-permissions"],
                cwd=str(ROOT_DIR),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=12,
                creationflags=_NO_WIN,
            )
            combined = (res.stdout or "") + "\n" + (res.stderr or "")
            if "Authentication required" in combined or "authentication failed" in combined:
                logged_in = False
                account = "Chưa đăng nhập"
                quota_text = "Cần đăng nhập"
            else:
                logged_in = True
                m_email = re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", combined)
                account = m_email.group(0) if m_email else (_detect_agy_email() or "Đã đăng nhập (Google)")
                # Trích riêng Weekly & Five Hour limit cho Gemini Models
                m_wk = re.search(r"Gemini Models\s+Weekly Limit Remaining\s+(\d+%)", combined)
                m_5h = re.search(r"Gemini Models\s+Five Hour Limit Remaining\s+(\d+%)", combined)
                if m_wk and m_5h:
                    quota_text = f"Tuần {m_wk.group(1)} · 5h {m_5h.group(1)}"
                else:
                    m_pct = re.findall(r"(\d+(?:\.\d+)?%)", combined)
                    quota_text = " · ".join(m_pct[:2]) if m_pct else "Sẵn sàng"
        except subprocess.TimeoutExpired as exc:
            out_t = str(exc.stdout or "") + str(exc.stderr or "")
            if "Authentication required" in out_t or "accounts.google.com" in out_t:
                logged_in = False
                account = "Chưa đăng nhập"
                quota_text = "Cần đăng nhập"
            else:
                logged_in = True
                account = "Đã đăng nhập"
                quota_text = "Sẵn sàng"
        except Exception:
            pass

    _AGY_INFO_CACHE.update({
        "checked_at": now,
        "logged_in": logged_in,
        "account": account,
        "active_model": active_model,
        "quota_text": quota_text,
        "models": models,
    })
    return _AGY_INFO_CACHE


@app.post("/api/agy/login")
def trigger_agy_login() -> dict[str, Any]:
    if not AGY_EXE.is_file():
        raise HTTPException(status_code=500, detail="Không tìm thấy agy.EXE")
    # Mở cửa sổ terminal mới để người dùng bấm đăng nhập Google OAuth & lưu Credential
    subprocess.Popen(
        ["cmd", "/c", "start", "Dang nhap Antigravity CLI", str(AGY_EXE)],
        cwd=str(ROOT_DIR),
    )
    _AGY_INFO_CACHE["checked_at"] = 0.0
    return {"ok": True, "message": "Đã mở cửa sổ đăng nhập agy — hoàn tất trên trình duyệt rồi bấm Làm mới."}


@app.post("/api/browse-folder")
def browse_folder() -> dict[str, Any]:
    """Mở hộp thoại chọn thư mục Windows gốc (native Explorer dialog) và quét nhanh số tập .mp4."""
    initial = str(DOWNLOAD_DIR if DOWNLOAD_DIR.is_dir() else ROOT_DIR)
    code = (
        "import json, tkinter as tk; from tkinter import filedialog; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
        f"p = filedialog.askdirectory(initialdir={initial!r}, title='Chọn thư mục chứa các tập phim gốc'); "
        "r.destroy(); print(json.dumps({'path': p}, ensure_ascii=True))"
    )
    try:
        raw = subprocess.check_output(
            [sys.executable, "-c", code],
            text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
            timeout=180,
            creationflags=_NO_WIN,
        ).strip()
        out = str(json.loads(raw.splitlines()[-1]).get("path") or "").strip()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Không mở được hộp thoại chọn thư mục: {exc}")
    if not out:
        return {"cancelled": True}
    p = Path(out)
    mp4s = list(p.rglob("*.mp4")) if p.is_dir() else []
    mb = round(sum(f.stat().st_size for f in mp4s) / (1024 * 1024), 1)
    return {
        "cancelled": False,
        "name": p.name,
        "path": str(p),
        "mp4_count": len(mp4s),
        "size_mb": mb,
    }


def _read_txt_snippet(path: Path, max_chars: int = 2000) -> str:
    raw = path.read_bytes()[: max_chars * 4]
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(enc)[:max_chars]
        except Exception:
            continue
    return raw.decode("utf-8", errors="ignore")[:max_chars]


_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


def _detect_part_hint(text: str) -> int | None:
    patterns = (
        r"(?:^|[\s_\-\[\(])P0*(\d{1,2})(?:$|[\s_\-\]\)])",
        r"(?:^|[\s_\-\[\(])S0*(\d{1,2})(?:$|[\s_\-\]\)])",
        r"(?:phần|phan|part)\s*0*(\d{1,2})\b",
        r"第\s*(\d{1,2})\s*[季部]",
    )
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return int(m.group(1))
    m_cn = re.search(r"第\s*([一二两三四五六七八九十])\s*[季部]", text)
    if m_cn:
        return _CN_NUM.get(m_cn.group(1))
    return None


def _make_slug(name: str, fallback: str) -> str:
    clean = re.sub(r"^(?:K\d+_)?\d+_", "", name, flags=re.IGNORECASE)
    ascii_only = re.sub(r"[^A-Za-z0-9]+", "", clean)
    return ascii_only or fallback


_SEASON_ONLY_RE = re.compile(
    r"^(?:第\s*[\d一二两三四五六七八九十]+\s*[季部]|(?:season|part|phan|phần|s|p)\s*0*\d{1,2})$",
    re.IGNORECASE,
)


def _display_base_name(src: Path) -> str:
    """Nếu folder con chỉ là '第1季' / 'P2' / 'Season 1' thì tự lấy tên phim từ folder cha."""
    name = src.name.strip()
    if _SEASON_ONLY_RE.match(name) and src.parent and src.parent.name and src.parent.name.lower() != "download":
        return src.parent.name.strip()
    return name


def _identify_source_folder(src: Path) -> dict[str, Any]:
    mp4s = list(src.rglob("*.mp4"))
    size_mb = round(sum(f.stat().st_size for f in mp4s) / (1024 * 1024), 1)
    base_name = _display_base_name(src)
    posters = sorted(
        str(p.name)
        for p in src.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )[:5]
    txt_files = sorted(
        p for p in src.iterdir() if p.is_file() and p.suffix.lower() == ".txt"
    )[:5]
    txt_blob = "\n".join(_read_txt_snippet(p) for p in txt_files)
    search_blob = f"{base_name}\n{src.name}\n{txt_blob}"
    search_lower = search_blob.lower()
    src_cjk = set(re.findall(r"[\u4e00-\u9fff]{2,}", search_blob))

    best_dir: Path | None = None
    best_score = 0
    if PROJECTS_DIR.is_dir():
        for d in sorted(PROJECTS_DIR.iterdir()):
            if not d.is_dir():
                continue
            raw_name = re.sub(r"^(?:K\d+_)?\d+_", "", d.name, flags=re.IGNORECASE)
            score = 0
            # Khớp cụm chữ Hán (ưu tiên mạnh nhất)
            for cjk in re.findall(r"[\u4e00-\u9fff]{2,}", raw_name):
                if cjk in search_blob:
                    score += len(cjk) * 10
                else:
                    for sc in src_cjk:
                        if len(sc) >= 3 and (sc in cjk or cjk in sc):
                            score += min(len(sc), len(cjk)) * 6
            # Khớp phần tên không dấu / ASCII
            for tok in re.split(r"[_\-\s]+", raw_name):
                tl = tok.lower()
                if len(tl) >= 5 and re.fullmatch(r"[a-z0-9]+", tl) and tl in search_lower:
                    score += len(tl) * 3
            if score > best_score:
                best_score = score
                best_dir = d

    next_id = f"{_suggest_next_series_id():03d}"
    part_hint = _detect_part_hint(src.name)
    sub_seasons = sorted({
        h
        for ch in src.iterdir()
        if ch.is_dir()
        for h in [_detect_part_hint(ch.name)]
        if h is not None
    })
    is_multi_season = len(sub_seasons) >= 2
    if is_multi_season:
        if sub_seasons == list(range(sub_seasons[0], sub_seasons[-1] + 1)):
            multi_parts_spec = f"P{sub_seasons[0]}-P{sub_seasons[-1]}"
        else:
            multi_parts_spec = ",".join(f"P{n}" for n in sub_seasons)
    else:
        multi_parts_spec = ""

    if best_dir is not None and best_score >= 20:
        existing_parts: list[tuple[int, str]] = []
        for ch in best_dir.iterdir():
            if ch.is_dir():
                m = re.match(r"^P(\d+)$", ch.name, re.IGNORECASE)
                if m:
                    existing_parts.append((int(m.group(1)), ch.name))
        existing_parts.sort(key=lambda x: x[0])
        max_p = existing_parts[-1][0] if existing_parts else 0
        suggested_p = (
            multi_parts_spec
            if is_multi_season
            else (f"P{part_hint}" if (part_hint and part_hint > max_p) else f"P{max_p + 1}")
        )
        # Giữ prefix slug theo tên folder dự án cũ
        old_slug = _make_slug(best_dir.name, f"Phim{best_dir.name[:3]}")
        return {
            "matched": True,
            "match_score": best_score,
            "series_name": best_dir.name,
            "slug": f"{old_slug}_{suggested_p}",
            "parts": suggested_p,
            "is_multi_season": is_multi_season,
            "season_count": len(sub_seasons),
            "existing_parts": [name for _, name in existing_parts],
            "has_ho_so": (best_dir / "HO_SO_NHAN_VAT.md").is_file(),
            "has_glossary": (best_dir / "character_glossary.json").is_file(),
            "txt_count": len(txt_files),
            "poster_count": len(posters),
            "posters": posters,
            "mp4_count": len(mp4s),
            "size_mb": size_mb,
        }

    has_prefix = bool(re.match(r"^(?:K\d+_)?\d{3}_", base_name, re.IGNORECASE))
    series_name = base_name if has_prefix else f"K1_{next_id}_{base_name}"
    suggested_p = multi_parts_spec if is_multi_season else (f"P{part_hint}" if part_hint else "P1")
    base_slug = _make_slug(base_name, f"Phim{next_id}")
    return {
        "matched": False,
        "match_score": best_score,
        "series_name": series_name,
        "slug": f"{base_slug}_{suggested_p}",
        "parts": suggested_p,
        "is_multi_season": is_multi_season,
        "season_count": len(sub_seasons),
        "existing_parts": [],
        "has_ho_so": False,
        "has_glossary": False,
        "txt_count": len(txt_files),
        "poster_count": len(posters),
        "posters": posters,
        "mp4_count": len(mp4s),
        "size_mb": size_mb,
    }


@app.get("/api/identify-source")
def identify_source(folder: str = Query(...)) -> dict[str, Any]:
    src = Path(folder)
    if not src.is_dir():
        raise HTTPException(status_code=404, detail="Không tìm thấy thư mục nguồn")
    return _identify_source_folder(src)


@app.get("/api/sources")
def list_sources() -> dict[str, Any]:
    sources: list[dict[str, Any]] = []
    if DOWNLOAD_DIR.is_dir():
        candidates: list[Path] = []
        for d in sorted(DOWNLOAD_DIR.iterdir()):
            if not d.is_dir():
                continue
            if re.match(r"^K\d+_", d.name, re.IGNORECASE):
                for sub in sorted(d.iterdir()):
                    if sub.is_dir():
                        candidates.append(sub)
            else:
                candidates.append(d)
        for d in candidates:
            mp4s = list(d.rglob("*.mp4"))
            if not mp4s:
                continue
            mb = round(sum(f.stat().st_size for f in mp4s) / (1024 * 1024), 1)
            sources.append({
                "name": d.name,
                "path": str(d),
                "mp4_count": len(mp4s),
                "size_mb": mb,
            })
    return {
        "next_id": f"{_suggest_next_series_id():03d}",
        "sources": sources,
        "agy_ready": AGY_EXE.is_file(),
    }


@app.get("/api/preview-frame")
def preview_frame(folder: str = Query(...)) -> FileResponse:
    p = Path(folder)
    if not p.is_dir():
        raise HTTPException(status_code=404, detail="Không tìm thấy thư mục")
    mp4s = sorted(p.rglob("*.mp4"))
    if not mp4s:
        raise HTTPException(status_code=404, detail="Không có file .mp4")
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    out_jpg = SCRATCH_DIR / "tool_preview_frame.jpg"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-ss", "3.0", "-i", str(mp4s[0]), "-frames:v", "1", "-q:v", "3", str(out_jpg)],
        check=True,
        timeout=20,
        creationflags=_NO_WIN,
    )
    return FileResponse(out_jpg)


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    with _LOCK:
        data = _TELEMETRY.to_dict()
        running_proc = _PROC is not None and _PROC.poll() is None
    insts = _get_vast_instances_cached(max_age=8.0)
    gpu_list = []
    for x in insts:
        ports = (x.get("ports") or {}).get("22/tcp") or []
        hp = ports[0].get("HostPort") if ports else None
        inst_cost = x.get("instance") or {}
        dph_base = float(inst_cost.get("gpuCostPerHour") or x.get("dph_base") or 0)
        dph_disk = float(inst_cost.get("diskHour") or 0)
        dph_total = float(x.get("dph_total") or (dph_base + dph_disk))
        dur_s = float(x.get("duration") or 0)
        gpu_list.append({
            "id": x.get("id"),
            "gpu": x.get("gpu_name") or "--",
            "vram_gb": round(float(x.get("gpu_ram") or 0) / 1024.0, 1),
            "geo": x.get("geolocation") or "--",
            "status": x.get("actual_status") or "--",
            "util_pct": round(float(x.get("gpu_util") or 0), 1),
            "temp_c": round(float(x.get("gpu_temp") or 0), 0),
            "cpu_util_pct": round(float(x.get("cpu_util") or 0) * 100, 1) if float(x.get("cpu_util") or 0) <= 1.0 else round(float(x.get("cpu_util") or 0), 1),
            "ram_used_gb": round(float(x.get("mem_usage") or 0), 1),
            "ram_total_gb": round(float(x.get("mem_limit") or 0), 1),
            "disk_used_gb": round(float(x.get("disk_util") or 0), 1),
            "disk_total_gb": round(float(x.get("disk_space") or 0), 1),
            "dph_base": round(dph_base, 3),
            "dph_disk": round(dph_disk, 3),
            "dph": round(dph_total, 3),
            "duration_sec": int(dur_s),
            "est_cost_usd": round((dur_s / 3600.0) * dph_total, 4),
            "ip_port": f"{x.get('public_ipaddr')}:{hp}" if x.get("public_ipaddr") and hp else "--",
            "ssh_alt": f"{x.get('ssh_host')}:{x.get('ssh_port')}" if x.get("ssh_host") and x.get("ssh_port") else "--",
            "dlperf": round(float(x.get("dlperf") or 0), 1),
            "cuda": x.get("cuda_max_good") or "--",
            "inet_down": round(float(x.get("inet_down") or 0), 0),
            "inet_up": round(float(x.get("inet_up") or 0), 0),
            "host_id": x.get("host_id") or "--",
            "machine_id": x.get("machine_id") or "--",
        })
    data["proc_alive"] = running_proc
    data["vast_gpus"] = gpu_list
    with _LOCK:
        data["queue"] = list(_QUEUE)
        data["merge"] = dict(_MERGE_STATE)
    if running_proc and _TELEMETRY.status == "running" and _TELEMETRY.mode in ("full", "review"):
        _PROBE.refresh(_TELEMETRY, gpu_list)
        with _LOCK:
            data.update(_TELEMETRY.to_dict())
            data["proc_alive"] = running_proc
            data["vast_gpus"] = gpu_list
            data["queue"] = list(_QUEUE)
            data["merge"] = dict(_MERGE_STATE)
    return data


_NOISY_AGY_EVENTS = {"step_update", "heartbeat", "ping", "tick", "init", "session_start"}


def _collect_strings(obj: Any, out: list[str], depth: int = 0) -> None:
    if depth > 8 or obj is None:
        return
    if isinstance(obj, dict):
        # Ưu tiên hiển thị gọn tool calls của agy 1.6.0
        ev = str(obj.get("event") or obj.get("type") or "")
        name = obj.get("tool_name") or obj.get("name") or (obj.get("tool") if isinstance(obj.get("tool"), str) else "")
        if name and any(k in ev.lower() for k in ("tool", "call")) or (name and ("args" in obj or "arguments" in obj or "input" in obj)):
            args = obj.get("args") or obj.get("arguments") or obj.get("input") or {}
            summary = ""
            if isinstance(args, dict):
                summary = str(args.get("toolSummary") or args.get("CommandLine") or args.get("Path") or args.get("focus") or "")
            out.append(f"[TOOL] {name}: {summary[:140]}" if summary else f"[TOOL] {name}")
            return
        for key in (
            "text", "delta", "text_delta", "content_delta", "response_text",
            "message", "output", "stdout", "stderr", "content", "response",
            "error", "summary", "toolSummary", "command", "CommandLine",
            "detail", "status_message", "title", "description", "args_summary",
        ):
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                out.extend(val.splitlines())
            elif isinstance(val, (dict, list)):
                _collect_strings(val, out, depth + 1)
        for key in (
            "data", "step", "step_update", "update", "event_data", "details",
            "metadata", "tool_call", "tool_result", "tool", "call", "result",
            "payload", "part", "parts", "content_block", "delta_content",
            "item", "items", "steps", "chunks",
        ):
            if key in obj and isinstance(obj[key], (dict, list)):
                _collect_strings(obj[key], out, depth + 1)
    elif isinstance(obj, list):
        for item in obj[:20]:
            _collect_strings(item, out, depth + 1)


def _extract_stream_text(raw_line: str) -> list[str]:
    out: list[str] = []
    s = raw_line.strip()
    if not s:
        return out
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            ev = str(obj.get("event") or obj.get("type") or "").strip()
            if ev == "result":
                res = obj.get("result") or {}
                usage = res.get("usage") or {}
                if isinstance(usage.get("total_tokens"), int):
                    _TELEMETRY.session_tokens += usage["total_tokens"]
                if res.get("error"):
                    out.append(f"[AGY-ERROR] {res['error']}")
                if res.get("response"):
                    out.extend(str(res["response"]).splitlines())
                return out
            # Cập nhật token live nếu có usage trong event trung gian
            if isinstance(obj.get("usage"), dict) and isinstance(obj["usage"].get("total_tokens"), int):
                _TELEMETRY.session_tokens = max(_TELEMETRY.session_tokens, obj["usage"]["total_tokens"])
            _collect_strings(obj, out)
            if not out and ev and ev.lower() not in _NOISY_AGY_EVENTS:
                out.append(f"[AGY:{ev}]")
            return out
        except Exception:
            pass
    out.append(s)
    return out


_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _sanitize_images(dirs: list[Path]) -> list[str]:
    """Quét và cách ly (.corrupt) các file ảnh 0 byte hoặc sai định dạng (vd HEIC giả đuôi .jpg)."""
    quarantined: list[str] = []
    try:
        from PIL import Image
    except Exception:
        return quarantined

    seen: set[Path] = set()
    for base in dirs:
        if not base or not base.is_dir():
            continue
        for p in base.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in _IMAGE_EXTS:
                continue
            rp = p.resolve()
            if rp in seen:
                continue
            seen.add(rp)
            bad_reason = ""
            try:
                if p.stat().st_size == 0:
                    bad_reason = "0 byte"
                else:
                    with Image.open(p) as im:
                        im.verify()
            except Exception as exc:
                bad_reason = str(exc) or "corrupt/unsupported"
            if bad_reason:
                dest = p.with_name(p.name + ".corrupt")
                idx = 1
                while dest.exists():
                    dest = p.with_name(f"{p.name}.corrupt.{idx}")
                    idx += 1
                try:
                    p.rename(dest)
                    quarantined.append(f"[IMG-GUARD] Đã cách ly ảnh lỗi: {p.name} ({bad_reason}) -> {dest.name}")
                except Exception as move_exc:
                    quarantined.append(f"[IMG-GUARD] Phát hiện ảnh lỗi nhưng không đổi tên được {p.name}: {move_exc}")
    return quarantined


def _worker_run(cmd: list[str]) -> None:
    global _PROC
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=_NO_WIN,
        )
        with _LOCK:
            _PROC = proc

        assert proc.stdout is not None
        for raw_line in proc.stdout:
            for msg in _extract_stream_text(raw_line):
                with _LOCK:
                    _TELEMETRY.feed_line(msg)

        rc = proc.wait()
        with _LOCK:
            if _TELEMETRY.status == "running":
                if rc == 0:
                    _TELEMETRY.status = "done"
                    _TELEMETRY.finished_at = time.time()
                    _TELEMETRY.current_action = "Hoàn tất!"
                else:
                    _TELEMETRY.status = "error"
                    _TELEMETRY.finished_at = time.time()
                    _TELEMETRY.error_message = f"agy CLI thoát với mã {rc}"
                    _TELEMETRY.current_action = _TELEMETRY.error_message
    except Exception as exc:
        with _LOCK:
            _TELEMETRY.status = "error"
            _TELEMETRY.finished_at = time.time()
            _TELEMETRY.error_message = str(exc)
            _TELEMETRY.current_action = f"Lỗi: {exc}"
    finally:
        # Chốt an toàn cứng: không để sót GPU nếu process chết bất ngờ (trừ khi user chủ động bật keep_gpu và thành công)
        with _LOCK:
            keep_gpu_ok = bool(_KEEP_GPU_ON_EXIT and _TELEMETRY.status == "done")
            _KEEP_GPU_ON_EXIT = False
        if not keep_gpu_ok:
            _destroy_all_vast()
        next_job: dict[str, Any] | None = None
        with _LOCK:
            _PROC = None
            is_full = (_TELEMETRY.mode == "full")
            c4_done = (_TELEMETRY.stages.get("C4") or {}).get("status") == "done"
            if is_full and _TELEMETRY.status == "done" and c4_done and _QUEUE:
                next_job = _QUEUE.pop(0)
            elif is_full and _TELEMETRY.status == "done" and not c4_done and _QUEUE:
                _TELEMETRY.feed_line("[QUEUE] Dừng hàng đợi: phần trước thoát sớm (chưa xong C4), không tự nhảy sang phần tiếp theo.")
        if next_job is not None:
            try:
                _launch_pipeline(StartRequest(**next_job))
            except Exception as exc:
                with _LOCK:
                    _TELEMETRY.status = "error"
                    _TELEMETRY.error_message = f"Không tự chạy được phần tiếp theo trong hàng đợi: {exc}"
                    _TELEMETRY.current_action = _TELEMETRY.error_message


def _agy_supports_effort(model: str) -> bool:
    m_low = (model or "").strip().lower()
    return (
        "orchestrator" not in m_low
        and not re.search(r"-(?:none|low|medium|high|xhigh|max)$", m_low)
    )


def _build_agy_cli_cmd(prompt: str, model: str, effort: str) -> list[str]:
    """Tạo lệnh agy CLI, tự bỏ --effort nếu model không hỗ trợ tham số này."""
    model_id = (model or "gemini-pro-orchestrator").strip()
    effort_val = (effort or "").strip()
    cmd = [str(AGY_EXE), "-p", prompt, "--model", model_id]
    if _agy_supports_effort(model_id) and effort_val:
        cmd.extend(["--effort", effort_val])
    cmd.extend(["--output-format", "stream-json", "--dangerously-skip-permissions"])
    return cmd


def _launch_pipeline(req: StartRequest) -> dict[str, Any]:
    if not AGY_EXE.is_file():
        raise HTTPException(status_code=500, detail=f"Không tìm thấy {AGY_EXE}")
    start_stage = (req.start_stage or "C1").strip().upper()
    if start_stage not in ("C1", "C2", "C3", "C4"):
        start_stage = "C1"
    src = Path(req.source_folder) if req.source_folder.strip() else (ROOT_DIR / "projects" / req.series_name.strip() / (req.parts.strip() or "P1"))
    if start_stage == "C1" and not src.is_dir():
        raise HTTPException(status_code=400, detail="Thư mục nguồn không tồn tại")

    with _LOCK:
        if _PROC is not None and _PROC.poll() is None:
            raise HTTPException(status_code=409, detail="Đang có tác vụ chạy")
        _PROBE.reset()
        _TELEMETRY.reset(
            req.series_name.strip(),
            req.slug.strip(),
            req.skip_ch0,
            source_folder=str(src),
            parts=req.parts.strip() or "P1",
            start_stage=start_stage,
        )

    proj_part_dir = PROJECTS_DIR / req.series_name.strip() / (req.parts.strip() or "P1")
    img_warnings = _sanitize_images([src, proj_part_dir])
    if img_warnings:
        with _LOCK:
            for msg in img_warnings:
                _TELEMETRY.feed_line(msg)

    prompt = build_pipeline_prompt(
        source_folder=str(src),
        series_name=req.series_name.strip(),
        slug=req.slug.strip(),
        parts=req.parts.strip() or "P1",
        skip_ch0=req.skip_ch0,
        delogo_top_left=req.delogo_top_left,
        delogo_box=(req.delogo_x, req.delogo_y, req.delogo_w, req.delogo_h),
        cut_shorts=req.cut_shorts,
        auto_shutdown=req.auto_shutdown,
        auto_identify=req.auto_identify,
        start_stage=start_stage,
    )
    cmd = _build_agy_cli_cmd(prompt, req.model, req.effort)
    t = threading.Thread(target=_worker_run, args=(cmd,), daemon=True)
    t.start()
    return {"ok": True, "series": req.series_name, "parts": req.parts}


@app.post("/api/start")
def start_pipeline(req: StartRequest) -> dict[str, Any]:
    return _launch_pipeline(req)


@app.get("/api/queue")
def get_queue() -> dict[str, Any]:
    with _LOCK:
        return {"queue": list(_QUEUE)}


@app.post("/api/queue/add")
def add_to_queue(req: StartRequest) -> dict[str, Any]:
    start_stage = (req.start_stage or "C1").strip().upper()
    if start_stage == "C1" and not Path(req.source_folder).is_dir():
        raise HTTPException(status_code=400, detail="Thư mục nguồn không tồn tại")
    if start_stage != "C1" and not req.series_name.strip():
        raise HTTPException(status_code=400, detail="Cần nhập Tên dự án khi chạy từ " + start_stage)
    with _LOCK:
        _QUEUE.append(req.model_dump())
        q_len = len(_QUEUE)
    return {"ok": True, "queue_length": q_len}


@app.post("/api/queue/remove/{idx}")
def remove_from_queue(idx: int) -> dict[str, Any]:
    with _LOCK:
        if 0 <= idx < len(_QUEUE):
            _QUEUE.pop(idx)
        return {"ok": True, "queue": list(_QUEUE)}


@app.post("/api/queue/clear")
def clear_queue() -> dict[str, Any]:
    with _LOCK:
        _QUEUE.clear()
    return {"ok": True, "queue": []}


@app.get("/api/series")
def list_series() -> dict[str, Any]:
    def _part_num_key(name: str) -> tuple[int, str]:
        m = re.search(r"(\d+)", name)
        return (int(m.group(1)) if m else 999999, name)

    items: list[dict[str, Any]] = []
    if PROJECTS_DIR.is_dir():
        for d in sorted(PROJECTS_DIR.iterdir(), reverse=True):
            if not d.is_dir() or d.name.startswith("_"):
                continue
            parts = sorted(
                (ch.name for ch in d.iterdir() if ch.is_dir() and re.match(r"^P\d+$", ch.name, re.IGNORECASE)),
                key=_part_num_key,
            )
            review_parts: list[str] = []
            for ch in d.iterdir():
                if not ch.is_dir():
                    continue
                mr = re.fullmatch(r"REVIEW_P(\d+)", ch.name, re.IGNORECASE)
                if mr and any(
                    f.is_file() and f.suffix.lower() == ".mp4" and not f.name.startswith(("tmp_", "_remux"))
                    for f in ch.iterdir()
                ):
                    review_parts.append(f"P{int(mr.group(1))}")
            review_parts = sorted(set(review_parts), key=_part_num_key)
            items.append({"series_name": d.name, "parts": parts, "review_parts": review_parts})
    return {"series": items}


def _merge_worker(
    series_name: str,
    parts: list[str],
    slug: str,
    upload_drive: bool,
    review_mode: bool = False,
    sync_meta_only: bool = False,
) -> None:
    def _log(msg: str) -> None:
        with _LOCK:
            _MERGE_STATE["message"] = msg
            logs = list(_MERGE_STATE.get("logs") or [])
            logs.append(msg)
            _MERGE_STATE["logs"] = logs[-25:]

    try:
        from merge_parts import merge_parts
        report = merge_parts(
            series_name,
            parts,
            out_slug=slug,
            upload_drive=upload_drive,
            log=_log,
            review_mode=review_mode,
            sync_meta_only=sync_meta_only,
        )
        with _LOCK:
            _MERGE_STATE["status"] = "done"
            _MERGE_STATE["report"] = report
            _MERGE_STATE["message"] = (
                f"Đã gộp xong: {Path(report['output_mp4']).name} "
                f"({report['size_bytes'] / (1024**3):.2f} GiB · {report['total_duration_text']})"
            )
    except Exception as exc:
        with _LOCK:
            _MERGE_STATE["status"] = "error"
            _MERGE_STATE["message"] = f"Lỗi gộp video: {exc}"
            logs = list(_MERGE_STATE.get("logs") or [])
            logs.append(f"[ERROR] {exc}")
            _MERGE_STATE["logs"] = logs[-25:]


@app.post("/api/merge-parts")
def start_merge_parts(req: MergeRequest) -> dict[str, Any]:
    series = req.series_name.strip()
    parts = expand_parts_spec(req.parts)
    if not series:
        raise HTTPException(status_code=400, detail="Hãy chọn hoặc nhập Tên dự án")
    if len(parts) < 2:
        raise HTTPException(status_code=400, detail="Hãy nhập ít nhất 2 phần (vd: P7,P8 hoặc P1-P12)")
    slug_clean = req.slug.strip() or _make_slug(series, "Review" if req.review_mode else f"Phim{series[:3]}")
    with _LOCK:
        if _MERGE_STATE.get("status") == "running":
            raise HTTPException(status_code=409, detail="Đang có tiến trình gộp video chạy")
        _MERGE_STATE.update({
            "status": "running",
            "review_mode": bool(req.review_mode),
            "message": f"Đang chuẩn bị gộp {series} ({', '.join(parts)})...",
            "logs": [f"Bắt đầu gộp {series}: {', '.join(parts)}"],
            "report": None,
        })
    eff_sync_meta = bool(req.review_mode) if req.sync_meta_only is None else bool(req.sync_meta_only)
    t = threading.Thread(
        target=_merge_worker,
        args=(series, parts, slug_clean, req.upload_drive, bool(req.review_mode), eff_sync_meta),
        daemon=True,
    )
    t.start()
    return {"ok": True, "series": series, "parts": parts, "review_mode": bool(req.review_mode), "sync_meta_only": eff_sync_meta}


@app.post("/api/abort")
def abort_pipeline() -> dict[str, Any]:
    global _PROC, _KEEP_GPU_ON_EXIT
    with _LOCK:
        proc = _PROC
        _KEEP_GPU_ON_EXIT = False
        _TELEMETRY.status = "aborted"
        _TELEMETRY.finished_at = time.time()
        _TELEMETRY.current_action = "Đã dừng khẩn cấp & hủy GPU"

    if proc is not None and proc.poll() is None:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, creationflags=_NO_WIN)
    destroyed = _destroy_all_vast()
    return {"ok": True, "destroyed_gpus": destroyed}


# ========================= REVIEW PHIM API =========================


def _ffprobe_duration_sec(media_path: Path) -> float:
    try:
        out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(media_path)],
            text=True,
            timeout=15,
            creationflags=_NO_WIN,
        ).strip()
        return max(0.0, float(out or 0.0))
    except Exception:
        return 0.0


def _last_srt_sec(srt_path: Path) -> float:
    try:
        txt = srt_path.read_text(encoding="utf-8", errors="ignore")
        matches = re.findall(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})", txt)
        if not matches:
            return 0.0
        h, m, s, ms = matches[-1]
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0
    except Exception:
        return 0.0


def _last_hardsub_sec(hs_path: Path) -> float:
    try:
        data = json.loads(hs_path.read_text(encoding="utf-8", errors="ignore"))
        events = data if isinstance(data, list) else (data.get("events") or [])
        if not events:
            return 0.0
        last = events[-1]
        return float(last.get("end") or last.get("end_s") or 0.0)
    except Exception:
        return 0.0


@app.get("/api/review/config")
def get_review_config() -> dict[str, Any]:
    payload = get_review_config_payload(ROOT_DIR)
    wavs: list[dict[str, str]] = []
    branding_dir = ROOT_DIR / "branding"
    if branding_dir.is_dir():
        for wp in sorted(branding_dir.rglob("*.wav")):
            if wp.is_file():
                wavs.append({"name": wp.name, "path": str(wp)})
    payload["clone_wavs"] = wavs
    return payload


def _measure_mp4_dir_sec(dir_path: Path) -> float:
    mp4s = sorted(dir_path.glob("*.mp4"))
    if not mp4s:
        mp4s = sorted(dir_path.rglob("*.mp4"))
    if not mp4s:
        return 0.0
    total_sz = sum(f.stat().st_size for f in mp4s)
    key = (str(dir_path.resolve()), len(mp4s), total_sz)
    if key in _FOLDER_DUR_CACHE:
        return _FOLDER_DUR_CACHE[key]
    with ThreadPoolExecutor(max_workers=12) as pool:
        total = float(sum(pool.map(_ffprobe_duration_sec, mp4s)))
    if total > 0:
        _FOLDER_DUR_CACHE[key] = total
    return total


def _find_download_dir_for_series(series_name: str) -> Path | None:
    if not series_name or not DOWNLOAD_DIR.is_dir():
        return None
    raw_name = re.sub(r"^(?:K\d+_)?\d+_", "", series_name, flags=re.IGNORECASE)
    cjk_tokens = re.findall(r"[\u4e00-\u9fff]{2,}", raw_name)
    candidates: list[Path] = []
    for d in DOWNLOAD_DIR.iterdir():
        if not d.is_dir():
            continue
        if re.match(r"^K\d+_", d.name, re.IGNORECASE):
            for sub in d.iterdir():
                if sub.is_dir():
                    candidates.append(sub)
        else:
            candidates.append(d)
    best: Path | None = None
    best_score = 0
    for d in candidates:
        score = 0
        for tok in cjk_tokens:
            if tok in d.name:
                score += len(tok) * 10
        if not score and d.name.lower() in raw_name.lower():
            score = len(d.name)
        if score > best_score:
            best_score = score
            best = d
    return best


def _find_season_subdir(dl_root: Path, part: str) -> Path | None:
    m_num = re.search(r"(\d+)", part)
    if not m_num:
        return None
    idx = int(m_num.group(1))
    for ch in dl_root.iterdir():
        if ch.is_dir() and _detect_part_hint(ch.name) == idx:
            return ch
    return None


@app.get("/api/review/inspect")
def inspect_review_target(
    series: str = Query(""),
    parts: str = Query("P1"),
    folder: str = Query(""),
    duration_mode: str = Query("auto"),
) -> dict[str, Any]:
    src_sec = 0.0
    dur_source = "none"
    has_source_norm = False
    has_vi_srt = False
    has_hardsub = False
    has_grids = False
    series_clean = series.strip()
    parts_list = expand_parts_spec(parts)
    dl_root = Path(folder.strip()) if (folder.strip() and Path(folder.strip()).is_dir()) else _find_download_dir_for_series(series_clean)

    if series_clean or dl_root is not None:
        sdir = PROJECTS_DIR / series_clean if series_clean else None
        for pt in parts_list:
            part_sec = 0.0
            if sdir is not None and sdir.is_dir():
                pdir = sdir / pt
                sn = pdir / "00_buoc1_chuan_hoa" / "source_norm.mp4"
                nr = pdir / "00_buoc1_chuan_hoa" / "norm_report.json"
                vsrt = pdir / "03_buoc4_ban_dich_da_ngon_ngu" / "vi.srt"
                hs = pdir / "02_buoc3_ocr" / "hardsub_events.json"
                if not hs.is_file():
                    hs = pdir / "02_buoc3_hardsub_va_am_thanh" / "hardsub_events.json"
                zsrt = pdir / "02_buoc3_hardsub_va_am_thanh" / "zh_hardsub_raw.srt"
                gd = pdir / "01_buoc2_nhan_vat_va_khung_blur" / "grids"
                if gd.is_dir() and any(gd.glob("grid_*.jpg")):
                    has_grids = True
                if sn.is_file():
                    has_source_norm = True
                    d_part = _ffprobe_duration_sec(sn)
                    if d_part > 0:
                        part_sec = d_part
                        if dur_source == "none":
                            dur_source = "source_norm.mp4"
                if part_sec <= 0 and nr.is_file():
                    try:
                        nr_d = json.loads(nr.read_text(encoding="utf-8", errors="ignore"))
                        d_nr = float(
                            nr_d.get("total_duration_s")
                            or nr_d.get("duration_s")
                            or ((nr_d.get("after") or {}).get("format") or {}).get("duration")
                            or 0.0
                        )
                        if d_nr > 0:
                            part_sec = d_nr
                            if dur_source == "none":
                                dur_source = "norm_report.json"
                    except Exception:
                        pass
                if part_sec <= 0 and vsrt.is_file():
                    has_vi_srt = True
                    d_srt = _last_srt_sec(vsrt)
                    if d_srt > 0:
                        part_sec = d_srt
                        if dur_source == "none":
                            dur_source = "vi.srt"
                if part_sec <= 0 and hs.is_file():
                    has_hardsub = True
                    d_hs = _last_hardsub_sec(hs)
                    if d_hs > 0:
                        part_sec = d_hs
                        if dur_source == "none":
                            dur_source = "hardsub_events.json"
                if part_sec <= 0 and zsrt.is_file():
                    d_zs = _last_srt_sec(zsrt)
                    if d_zs > 0:
                        part_sec = d_zs
                        if dur_source == "none":
                            dur_source = "zh_hardsub_raw.srt"
            if part_sec <= 0 and dl_root is not None:
                sub = _find_season_subdir(dl_root, pt) or (dl_root if len(parts_list) == 1 else None)
                if sub is not None and sub.is_dir():
                    d_dl = _measure_mp4_dir_sec(sub)
                    if d_dl > 0:
                        part_sec = d_dl
                        dur_source = f"Download ({len(parts_list)} phần)" if len(parts_list) > 1 else f"Download/{sub.name}"
            src_sec += part_sec

        if sdir is not None and sdir.is_dir():
            first_pdir = sdir / parts_list[0]
            has_source_norm = has_source_norm or (first_pdir / "00_buoc1_chuan_hoa" / "source_norm.mp4").is_file()
            has_vi_srt = has_vi_srt or (first_pdir / "03_buoc4_ban_dich_da_ngon_ngu" / "vi.srt").is_file()
            has_hardsub = has_hardsub or (first_pdir / "02_buoc3_ocr" / "hardsub_events.json").is_file() or (first_pdir / "02_buoc3_hardsub_va_am_thanh" / "hardsub_events.json").is_file()
            gd0 = first_pdir / "01_buoc2_nhan_vat_va_khung_blur" / "grids"
            has_grids = has_grids or (gd0.is_dir() and any(gd0.glob("grid_*.jpg")))

    src_minutes = round(src_sec / 60.0, 1) if src_sec > 0 else 0.0
    dmode = (duration_mode or "auto").strip().lower()
    force_ratio = "1:4" if dmode == "ratio_1_4" else ("1:3" if dmode == "ratio_1_3" else "")
    calc = calc_review_target(src_minutes, force_ratio=force_ratio)

    scripts: list[dict[str, Any]] = []
    if series_clean and (PROJECTS_DIR / series_clean).is_dir():
        sdir = PROJECTS_DIR / series_clean
        for rd in sorted(sdir.glob("REVIEW*")):
            if not rd.is_dir():
                continue
            for sj in sorted(rd.glob("review_script*.json")):
                scripts.append({
                    "label": f"{rd.name}/{sj.name}",
                    "path": str(sj),
                    "dir": rd.name,
                })

    p_tag = f"{parts_list[0]}_to_{parts_list[-1]}" if len(parts_list) > 4 else "_".join(parts_list)
    base_slug = _make_slug(series_clean, "Review") if series_clean else "Review"
    is_multi = len(parts_list) >= 2
    rev_dir_suggest = f"REVIEW_FULL_{p_tag}" if is_multi else f"REVIEW_{p_tag}"
    out_name_suggest = f"{base_slug}_{p_tag}_Review_Full.mp4" if is_multi else f"{base_slug}_{p_tag}_Review.mp4"
    drive_src_suggest = f"gdrive:MT-Video/projects/{series_clean}/{parts_list[0]}/00_buoc1_chuan_hoa/source_norm.mp4" if series_clean else ""

    completed_rev: list[str] = []
    missing_rev: list[str] = []
    if series_clean and (PROJECTS_DIR / series_clean).is_dir():
        sdir = PROJECTS_DIR / series_clean
        for pt in parts_list:
            rdir = sdir / f"REVIEW_{pt}"
            has_mp4 = rdir.is_dir() and any(
                f.is_file() and f.suffix.lower() == ".mp4" and not f.name.startswith(("tmp_", "_remux"))
                for f in rdir.iterdir()
            )
            if has_mp4:
                completed_rev.append(pt)
            else:
                missing_rev.append(pt)
    else:
        missing_rev = list(parts_list)

    return {
        "series": series_clean,
        "parts": ",".join(parts_list),
        "parts_count": len(parts_list),
        "duration_source": dur_source,
        "has_source_norm": has_source_norm,
        "has_vi_srt": has_vi_srt,
        "has_hardsub": has_hardsub,
        "has_grids": has_grids,
        "completed_review_parts": completed_rev,
        "missing_review_parts": missing_rev,
        "review_scripts": scripts,
        "suggested_review_dir": rev_dir_suggest,
        "suggested_output_name": out_name_suggest,
        "suggested_drive_source": drive_src_suggest,
        **calc,
    }


@app.post("/api/review/browse-wav")
def browse_clone_wav() -> dict[str, Any]:
    initial = str(ROOT_DIR / "branding")
    code = (
        "import json, tkinter as tk; from tkinter import filedialog; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
        f"p = filedialog.askopenfilename(initialdir={initial!r}, title='Chọn file WAV mẫu giọng clone (30-60s)', filetypes=[('WAV audio', '*.wav'), ('All files', '*.*')]); "
        "r.destroy(); print(json.dumps({'path': p}, ensure_ascii=True))"
    )
    try:
        raw = subprocess.check_output(
            [sys.executable, "-c", code],
            text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
            timeout=180,
            creationflags=_NO_WIN,
        ).strip()
        out = str(json.loads(raw.splitlines()[-1]).get("path") or "").strip()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Không mở được hộp thoại chọn file WAV: {exc}")
    if not out:
        return {"cancelled": True}
    return {"cancelled": False, "path": out, "name": Path(out).name}


@app.post("/api/review/dry-run")
def review_dry_run(req: ReviewDryRunRequest) -> dict[str, Any]:
    s_path = Path(req.script_json.strip())
    if not s_path.is_file():
        raise HTTPException(status_code=404, detail=f"Không tìm thấy kịch bản: {s_path}")
    wm = Path(req.watermark.strip()) if req.watermark.strip() else (ROOT_DIR / "branding" / "MT_Review_Watermark.png")
    cmd = [
        sys.executable,
        str(ROOT_DIR / "scripts" / "render_review_video.py"),
        "--script-json", str(s_path),
        "--crop-y", str(int(req.crop_y)),
        "--crop-top-h", str(int(req.crop_top_h)),
        "--out-dir", str(s_path.parent),
        "--dry-run-hud",
    ]
    if wm.is_file():
        cmd += ["--watermark", str(wm)]
    res = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45, creationflags=_NO_WIN)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.returncode != 0:
        raise HTTPException(status_code=400, detail=combined.strip()[-700:] or "Dry-run thất bại")

    meta: dict[str, Any] = {}
    for ln in combined.splitlines():
        if "[VALIDATE-SCRIPT]" in ln:
            try:
                meta = json.loads(ln.split("[VALIDATE-SCRIPT]", 1)[1].strip())
            except Exception:
                pass
    return {
        "ok": True,
        "meta": meta,
        "preview_overlay": str(s_path.parent / "clean_overlay_preview.png"),
        "raw": combined.strip(),
    }


def _resolve_review_request_ctx(req: ReviewStartRequest, *, build_prompt: bool = False) -> dict[str, Any]:
    series = req.series_name.strip()
    src_folder = req.source_folder.strip()
    if not series and not src_folder:
        raise HTTPException(status_code=400, detail="Hãy chọn Dự án hoặc Thư mục nguồn phim gốc!")

    ident: dict[str, Any] | None = None
    if src_folder:
        src_path = Path(src_folder)
        if src_path.is_dir():
            ident = _identify_source_folder(src_path)
            if not series:
                series = ident["series_name"]
        elif not series:
            raise HTTPException(status_code=400, detail=f"Không tìm thấy thư mục nguồn phim gốc: {src_folder}")

    parts_raw = (req.parts or "").strip()
    if ident and ident.get("is_multi_season") and parts_raw in ("", "P1"):
        parts_clean = ident["parts"]
    else:
        parts_clean = parts_raw or "P1"

    parts_list = expand_parts_spec(parts_clean)
    is_multi = len(parts_list) >= 2
    merge_all = bool(req.merge_all) or (not req.series_name.strip() and bool(src_folder) and is_multi)

    source_minutes = float(req.source_minutes or 0.0)
    if source_minutes <= 0.0 and (is_multi or src_folder or series):
        try:
            insp = inspect_review_target(
                series=series,
                parts=parts_clean,
                folder=src_folder,
                duration_mode=req.duration_mode,
            )
            source_minutes = float(insp.get("source_minutes") or 0.0)
        except Exception:
            pass

    p_tag = f"{parts_list[0]}_to_{parts_list[-1]}" if len(parts_list) > 4 else "_".join(parts_list)
    raw_rev_dir = (req.review_dir_name or "").strip()
    raw_out_name = (req.output_name or "").strip()
    if not is_multi and raw_rev_dir.upper().startswith("REVIEW_FULL_"):
        raw_rev_dir = ""
    if not is_multi and "_review_full" in raw_out_name.lower():
        raw_out_name = ""
    rev_dir = raw_rev_dir or (f"REVIEW_FULL_{p_tag}" if is_multi else f"REVIEW_{p_tag}")
    out_dir = PROJECTS_DIR / series / rev_dir
    default_out = f"{_make_slug(series, 'Review')}_{p_tag}_Review_Full.mp4" if is_multi else f"{_make_slug(series, 'Review')}_{p_tag}_Review.mp4"
    out_name = raw_out_name or default_out
    mode_run = (req.mode_run or "agy").strip().lower()
    st_start = (req.start_stage or ("R3" if mode_run == "direct_gpu" else "R1")).strip().upper()
    st_stop = (req.stop_after_stage or "").strip().upper()
    if st_stop not in ("R1", "R2", "R3"):
        st_stop = ""
    model_id = (req.model or "gemini-pro-orchestrator").strip()
    effort_val = (req.effort or "high").strip()

    prompt = ""
    if build_prompt:
        prompt = build_review_prompt(
            series_name=series,
            parts=parts_clean,
            source_folder=src_folder,
            review_dir_name=rev_dir,
            output_name=out_name,
            source_minutes=source_minutes,
            duration_mode=req.duration_mode,
            custom_minutes=req.custom_minutes,
            vi_voice=req.vi_voice.strip() or "Ngọc Huyền",
            clone_ref_wav=req.clone_ref_wav.strip(),
            bgm_mode=(req.bgm_mode or "auto").strip(),
            crop_y=req.crop_y,
            crop_top_h=req.crop_top_h,
            workers=req.workers,
            max_dph=req.max_dph,
            keep_gpu=req.keep_gpu,
            auto_shutdown=req.auto_shutdown,
            start_stage=st_start,
            stop_after_stage=st_stop,
            merge_all=merge_all,
            auto_crop_detect=True,
        )

    effort_flag = f" --effort {effort_val}" if (_agy_supports_effort(model_id) and effort_val) else ""
    cli_preview = (
        f'"{AGY_EXE}" -p "<prompt {len(prompt)} chars>" '
        f'--model {model_id}{effort_flag} '
        f'--output-format stream-json --dangerously-skip-permissions'
    )
    return {
        "series": series,
        "source_folder": src_folder,
        "parts_clean": parts_clean,
        "parts_list": parts_list,
        "is_multi": is_multi,
        "merge_all": merge_all,
        "source_minutes": source_minutes,
        "rev_dir": rev_dir,
        "out_dir": out_dir,
        "out_name": out_name,
        "mode_run": mode_run,
        "st_start": st_start,
        "stop_after_stage": st_stop,
        "model": model_id,
        "effort": effort_val,
        "prompt": prompt,
        "cli_preview": cli_preview,
    }


@app.post("/api/review/preview-prompt")
def preview_review_prompt(req: ReviewStartRequest) -> dict[str, Any]:
    ctx = _resolve_review_request_ctx(req, build_prompt=True)
    return {
        "ok": True,
        "series": ctx["series"],
        "parts": ctx["parts_clean"],
        "is_multi": ctx["is_multi"],
        "merge_all": ctx["merge_all"],
        "source_minutes": ctx["source_minutes"],
        "review_dir": ctx["rev_dir"],
        "output_name": ctx["out_name"],
        "stop_after_stage": ctx["stop_after_stage"],
        "model": ctx["model"],
        "effort": ctx["effort"],
        "cli_preview": ctx["cli_preview"],
        "prompt": ctx["prompt"],
    }


@app.post("/api/review/start")
def start_review_pipeline(req: ReviewStartRequest) -> dict[str, Any]:
    global _KEEP_GPU_ON_EXIT
    mode_run_req = (req.mode_run or "agy").strip().lower()
    ctx = _resolve_review_request_ctx(req, build_prompt=(mode_run_req != "direct_gpu"))
    series = ctx["series"]
    parts_clean = ctx["parts_clean"]
    parts_list = ctx["parts_list"]
    is_multi = ctx["is_multi"]
    rev_dir = ctx["rev_dir"]
    out_dir: Path = ctx["out_dir"]
    mode_run = ctx["mode_run"]
    if is_multi and mode_run != "direct_gpu":
        (PROJECTS_DIR / series).mkdir(parents=True, exist_ok=True)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
    out_name = ctx["out_name"]
    st_start = ctx["st_start"]

    if mode_run == "direct_gpu":
        s_json = Path(req.script_json.strip()) if req.script_json.strip() else (out_dir / "review_script.json")
        if not s_json.is_file():
            raise HTTPException(status_code=400, detail=f"Chế độ Render GPU trực tiếp cần có sẵn kịch bản: {s_json}")
        first_part = parts_list[0]
        drive_src = req.drive_source.strip() or f"gdrive:MT-Video/projects/{series}/{first_part}/00_buoc1_chuan_hoa/source_norm.mp4"
        drive_out = f"gdrive:MT-Video/projects/{series}/{rev_dir}"
        cmd = [
            sys.executable, "-u", str(ROOT_DIR / "scripts" / "run_review_gpu.py"),
            "--drive-source", drive_src,
            "--drive-out", drive_out,
            "--script-json", str(s_json),
            "--local-out", str(out_dir),
            "--name", out_name,
            "--vi-voice", req.vi_voice.strip() or "Ngọc Huyền",
            "--bgm-dir", str(ROOT_DIR / "branding" / "bgm"),
            "--bgm-mode", (req.bgm_mode or "auto").strip(),
            "--watermark", str(ROOT_DIR / "branding" / "MT_Review_Watermark.png"),
            "--crop-y", str(int(req.crop_y)),
            "--crop-top-h", str(int(req.crop_top_h)),
            "--workers", str(int(req.workers)),
            "--max-dph", str(float(req.max_dph)),
        ]
        bgm_plan_cand = s_json.parent / "bgm_plan.json"
        if not bgm_plan_cand.is_file():
            bgm_plan_cand = out_dir / "bgm_plan.json"
        if bgm_plan_cand.is_file():
            cmd += ["--bgm-plan-json", str(bgm_plan_cand)]
        if req.clone_ref_wav.strip():
            cmd += ["--clone-ref-wav", req.clone_ref_wav.strip()]
        if req.keep_gpu:
            cmd.append("--keep-gpu")
        st_start = "R3"
    else:
        if not AGY_EXE.is_file():
            raise HTTPException(status_code=500, detail=f"Không tìm thấy {AGY_EXE}")
        cmd = _build_agy_cli_cmd(ctx["prompt"], ctx["model"], ctx["effort"])

    with _LOCK:
        if _PROC is not None and _PROC.poll() is None:
            raise HTTPException(status_code=409, detail="Đang có tác vụ chạy")
        _KEEP_GPU_ON_EXIT = bool(req.keep_gpu)
        _PROBE.reset()
        _TELEMETRY.reset(
            series,
            out_name,
            True,
            source_folder=req.source_folder.strip() or str(PROJECTS_DIR / series if is_multi else out_dir),
            parts=parts_clean,
            start_stage=st_start,
            mode="review",
        )

    t = threading.Thread(target=_worker_run, args=(cmd,), daemon=True)
    t.start()
    return {"ok": True, "mode": "review", "run_mode": mode_run, "series": series, "output_dir": str(out_dir), "stop_after_stage": ctx["stop_after_stage"]}
