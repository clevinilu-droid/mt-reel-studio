"""Dựng Video Review Phim AI `16:9` (`1920x1080`, SAR 1:1 / DAR 16:9) sạch đẹp, mượt mà & an toàn YPP/Content ID.

Đặc điểm bản chuẩn v3 (Cách 2):
1. Giọng đọc tự nhiên 1.00x (VieNeu-TTS v3 Turbo preset `Ngọc Huyền` hoặc Voice Clone chủ kênh qua `--clone-ref-wav`),
   chuẩn hóa phiên âm thương hiệu (`MT Review` -> `Em Ti Rì viu`) và ép đọc liền mạch 1 hơi (`max_new_frames=450`, `max_chars=512`).
2. Giữ trọn khung hình dọc 1080x1800 (`crop=1080:1800:0:0` -> `scale=648:1080` tại `x=636`), đặt chính giữa trên nền blur dịu mắt;
   để nguyên chữ Trung sắc nét, bắt buộc `,setsar=1` + `-aspect 16:9` để hiển thị đúng tỷ lệ chuẩn, không bóp méo.
3. Khung hình sạch 100% (0 hộp chữ hai bên), giữ bóng mờ mép nhẹ + watermark `MT REVIEW` mờ đặt bên trong khung phim phía trên phụ đề.
4. Chống giật cục tuyệt đối: 1 framing cố định, `fps=30,setpts=PTS-STARTPTS` đầu luồng, không lặp lại shot đã dùng,
   fade 0.20s êm tại ranh giới chuyển Hồi, và `Exact Frame-Accumulator` (0.000s drift).
"""
from __future__ import annotations

import argparse
import bisect
import base64
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

TARGET_SR = 48000
TARGET_FPS = 30
OUT_W = 1920
OUT_H = 1080
CROP_Y = 0
CROP_H = 1800

MOOD_BGM_FILES: dict[str, str] = {
    "chill": "Morning_KevinMacLeod.mp3",
    "tension": "Biz Baz Studio - Apprehensive at Best.mp3",
    "action": "French Fuse - Rain Fuse.mp3",
    "emotional": "Heartbreaking_KevinMacLeod.mp3",
    "comedy": "Wayne Jones - Retro.mp3",
    "fun": "Kevin MacLeod - Local Elevator.mp3",
    "epic": "DOVA_YoshinoriTanaka - Scipio Africanus.mp3",
    "epic_modern": "DOVA_KK - Orchestral Mission.mp3",
    "oriental": "DOVA_AguilaJata - Former Kowloon Walled City site.mp3",
    "oriental_calm": "DOVA_MerryBadEnding - Chinese Tea.mp3",
}
MOOD_BGM_RMS: dict[str, float] = {
    "chill": 0.029,
    "tension": 0.027,
    "action": 0.027,
    "emotional": 0.028,
    "comedy": 0.026,
    "fun": 0.024,
    "epic": 0.026,
    "epic_modern": 0.025,
    "oriental": 0.027,
    "oriental_calm": 0.026,
}


def compute_center_box(crop_h: int) -> tuple[int, int]:
    """Tinh chieu rong va toa do X khung phim giua sao cho giu dung ty le goc."""
    center_w = int(round(OUT_H * 1080.0 / float(crop_h))) // 2 * 2
    center_x = (OUT_W - center_w) // 2
    return center_w, center_x


def normalize_tts_vi(text: str) -> str:
    """Chuan hoa phien am thuong hieu & ky thuat rieng cho VieNeu-TTS (giu nguyen chu dep trong SRT)."""
    rules = [
        (r"\bMT\s+Review\b", "Em Ti Rì viu"),
        (r"\bMT\s+Reel\b", "Em Ti Rì viu"),
        (r"\bA\.?O\.?I\b", "A Ô I"),
        (r"\bI\.?C\.?T\b", "I Xê Tê"),
        (r"\bSMD\b", "Ét Em Đi"),
        (r"\bPCB\b", "Pê Xê Bê"),
        (r"\bU\.?V\b", "U Vê"),
        (r"\bI\.?C\b", "I Xê"),
        (r"\bU12\b", "U mười hai"),
        (r"\bOaksen\b", "Ốc xen"),
        (r"\bAnovo\b", "A nô vô"),
    ]
    out = str(text).strip()
    for pat, rep in rules:
        out = re.sub(pat, rep, out, flags=re.IGNORECASE)
    return out


def fmt_srt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms >= 1000:
        s += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def probe_video_info(video_path: Path) -> dict[str, Any]:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type,width,height,sample_aspect_ratio,display_aspect_ratio,color_space,color_range,duration,nb_frames:format=duration",
            "-of", "json", str(video_path),
        ],
        text=True,
        encoding="utf-8",
        creationflags=_NO_WIN,
    )
    d = json.loads(out)
    streams = d.get("streams") or []
    st = next((s for s in streams if s.get("codec_type") == "video"), {})
    au = next((s for s in streams if s.get("codec_type") == "audio"), {})
    fmt_dur = float((d.get("format") or {}).get("duration") or 0.0)
    v_dur = float(st.get("duration") or fmt_dur or 0.0)
    a_dur = float(au.get("duration") or fmt_dur or 0.0)
    return {
        "width": int(st.get("width") or 1080),
        "height": int(st.get("height") or 1920),
        "sar": st.get("sample_aspect_ratio") or "1:1",
        "dar": st.get("display_aspect_ratio") or "16:9",
        "color_space": str(st.get("color_space") or "bt709").lower(),
        "color_range": str(st.get("color_range") or "tv").lower(),
        "duration": fmt_dur or v_dur,
        "video_duration": v_dur,
        "audio_duration": a_dur,
        "nb_frames": int(st["nb_frames"]) if str(st.get("nb_frames") or "").isdigit() else 0,
    }


def build_clean_overlay(
    watermark_path: Path | None,
    out_png: Path,
    center_x: int,
    center_w: int,
    crop_h: int,
    draw_static_wm: bool = False,
) -> Path:
    """Tạo ảnh overlay 1920x1080 siêu sạch (bóng mờ 2 mép khung giữa; chỉ vẽ watermark tĩnh khi xem trước dry-run)."""
    edge_w = 28
    arr = np.zeros((OUT_H, OUT_W, 4), dtype=np.uint8)
    ramp_left = np.linspace(110, 0, edge_w, dtype=np.uint8)
    ramp_right = np.linspace(0, 110, edge_w, dtype=np.uint8)
    arr[:, center_x - edge_w : center_x, 3] = ramp_left[None, :]
    x_right = center_x + center_w
    arr[:, x_right : x_right + edge_w, 3] = ramp_right[None, :]
    img = Image.fromarray(arr, mode="RGBA")

    if draw_static_wm and watermark_path is not None and watermark_path.is_file():
        wm = Image.open(watermark_path).convert("RGBA")
        target_w = 96
        target_h = max(1, int(round(wm.height * target_w / wm.width)))
        wm = wm.resize((target_w, target_h), Image.Resampling.LANCZOS)
        r, g, b, a = wm.split()
        a = a.point(lambda p: int(p * 0.15))
        wm = Image.merge("RGBA", (r, g, b, a))
        wm_x = center_x + (center_w - target_w) // 2
        sub_top_y = int(round(1265.0 * OUT_H / float(crop_h)))
        wm_y = max(24, min(OUT_H - target_h - 24, sub_top_y - target_h - 24))
        img.alpha_composite(wm, (wm_x, wm_y))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_png), format="PNG")
    return out_png


def build_moving_watermark(
    watermark_path: Path,
    out_png: Path,
    target_w: int = 96,
    opacity: float = 0.15,
) -> tuple[Path, int, int]:
    """Tạo file PNG watermark mờ nhẹ để phủ chuyển động liên tục trong khung phim giữa."""
    wm = Image.open(watermark_path).convert("RGBA")
    target_h = max(2, int(round(wm.height * target_w / wm.width)) // 2 * 2)
    target_w_even = max(2, int(target_w) // 2 * 2)
    wm = wm.resize((target_w_even, target_h), Image.Resampling.LANCZOS)
    r, g, b, a = wm.split()
    a = a.point(lambda p: int(p * opacity))
    wm = Image.merge("RGBA", (r, g, b, a))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    wm.save(str(out_png), format="PNG")
    return out_png, target_w_even, target_h


def trim_silence(wav: np.ndarray, top_db: float = 40.0, pad_ms: float = 35.0, sr: int = TARGET_SR) -> np.ndarray:
    import librosa
    if len(wav) < 400:
        return wav
    _, idx = librosa.effects.trim(wav, top_db=top_db)
    pad = int(round(max(0.0, pad_ms) * sr / 1000.0))
    s0 = max(0, int(idx[0]) - pad)
    s1 = min(len(wav), int(idx[1]) + pad)
    yt = wav[s0:s1]
    return yt if len(yt) >= 400 else wav


def _group_narration_segments(
    segments: list[dict[str, Any]],
    max_segs: int = 2,
    max_chars: int = 215,
) -> tuple[list[list[dict[str, Any]]], set[int]]:
    """Gom tối đa `max_segs` câu kể liên tiếp cùng chapter (nhịp <= 0.22s) để đọc liền hơi tự nhiên."""
    groups: list[list[dict[str, Any]]] = []
    paired_next_ids: set[int] = set()
    cur: list[dict[str, Any]] = []
    for seg in segments:
        if not cur:
            cur = [seg]
            continue
        prev = cur[-1]
        can_merge = (
            max_segs > 1
            and len(cur) < max_segs
            and str(prev.get("chapter") or "") == str(seg.get("chapter") or "")
            and str(prev.get("kind") or "narration") == "narration"
            and str(seg.get("kind") or "narration") == "narration"
            and float(prev.get("pause_after_s", 0.34)) <= 0.22
        )
        if can_merge:
            cand_txt = " ".join(normalize_tts_vi(str(x["text_vi"])) for x in [*cur, seg])
            if len(cand_txt) <= max_chars:
                paired_next_ids.add(int(prev["id"]))
                cur.append(seg)
                continue
        groups.append(cur)
        cur = [seg]
    if cur:
        groups.append(cur)
    return groups, paired_next_ids


def _split_group_waveform(wav: np.ndarray, texts: list[str], sr: int = TARGET_SR) -> list[np.ndarray]:
    """Tách audio nhóm câu tại đáy năng lượng RMS tự nhiên quanh tỷ lệ ký tự để giữ nguyên hơi thở."""
    k = len(texts)
    if k <= 1 or len(wav) < int(0.4 * sr):
        return [wav] if k == 1 else [wav[i * len(wav) // k : (i + 1) * len(wav) // k] for i in range(k)]

    frame = max(16, int(0.020 * sr))
    hop = max(8, int(0.005 * sr))
    n_hops = max(1, (len(wav) - frame) // hop + 1)
    idx_base = np.arange(n_hops) * hop
    rms = np.array([float(np.sqrt(np.mean(wav[s : s + frame].astype(np.float64) ** 2))) for s in idx_base], dtype=np.float64)
    win = np.ones(12, dtype=np.float64) / 12.0
    rms_s = np.convolve(rms, win, mode="same")

    lens = [max(1, len(t)) for t in texts]
    tot_len = float(sum(lens))
    cuts = [0]
    cum = 0
    for i in range(k - 1):
        cum += lens[i]
        exp_idx = int(round((cum / tot_len) * len(wav)))
        prev_cut = cuts[-1]
        span = int(0.18 * len(wav))
        lo = max(prev_cut + int(0.15 * sr), exp_idx - span)
        hi = min(len(wav) - int(0.15 * sr), exp_idx + span)
        if hi <= lo:
            cuts.append(max(prev_cut + 1, min(len(wav) - 1, exp_idx)))
            continue
        best_c = exp_idx
        best_score = float("inf")
        for h_i in range(n_hops):
            c = int(idx_base[h_i] + frame // 2)
            if lo <= c <= hi:
                score = float(rms_s[h_i]) + 0.015 * abs(c - exp_idx) / max(1.0, float(span))
                if score < best_score:
                    best_score = score
                    best_c = c
        cuts.append(best_c)
    cuts.append(len(wav))

    parts: list[np.ndarray] = []
    fade_n = int(0.004 * sr)
    for i in range(k):
        seg_w = wav[cuts[i] : cuts[i + 1]].copy()
        if i > 0 and fade_n > 4 and len(seg_w) > fade_n * 2 and float(np.max(np.abs(seg_w[:fade_n]))) > 0.005:
            seg_w[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
        if i < k - 1 and fade_n > 4 and len(seg_w) > fade_n * 2 and float(np.max(np.abs(seg_w[-fade_n:]))) > 0.005:
            seg_w[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
        parts.append(seg_w)
    return parts


def soft_limit(arr: np.ndarray, knee: float = 0.82, ceil: float = 0.96) -> np.ndarray:
    head = ceil - knee
    mag = np.abs(arr)
    over = mag > knee
    if np.any(over):
        out = arr.copy()
        out[over] = np.sign(arr[over]) * (knee + head * np.tanh((mag[over] - knee) / head))
        return out
    return arr


def synthesize_review_voice(
    segments: list[dict[str, Any]],
    vi_voice: str,
    clone_ref_wav: Path | None,
    allow_cpu: bool,
    group_max_segs: int = 2,
    group_max_chars: int = 215,
) -> tuple[dict[int, np.ndarray], set[int]]:
    """Tổng hợp giọng đọc tự nhiên 1.00x (có gom cụm câu liền mạch để đọc liền hơi không ngắt AI)."""
    import librosa
    import torch
    from vieneu import Vieneu

    if not allow_cpu and not torch.cuda.is_available():
        raise RuntimeError("FATAL: CUDA unavailable for VieNeu-TTS.")

    t0 = time.time()
    tts = Vieneu(mode="v3turbo", device="cuda" if torch.cuda.is_available() else "cpu")
    groups, paired_next_ids = _group_narration_segments(segments, max_segs=group_max_segs, max_chars=group_max_chars)
    group_texts = [" ".join(normalize_tts_vi(str(s["text_vi"])) for s in grp) for grp in groups]

    auto_bs = 24 if clone_ref_wav is not None else 32
    if torch.cuda.is_available():
        try:
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if vram_gb >= 16.0:
                auto_bs = 32 if clone_ref_wav is not None else 48
            elif vram_gb >= 11.0:
                auto_bs = 24 if clone_ref_wav is not None else 32
            else:
                auto_bs = 16 if clone_ref_wav is not None else 24
        except Exception:
            pass

    if clone_ref_wav is not None:
        if not clone_ref_wav.is_file():
            raise FileNotFoundError(f"Không thấy file mẫu clone: {clone_ref_wav}")
        print(f"[TTS-CLONE] Tổng hợp {len(segments)} câu ({len(groups)} cụm, bs={auto_bs}) bằng giọng clone: {clone_ref_wav.name} ...", flush=True)
        wavs = tts.infer_batch(
            group_texts,
            ref_audio=str(clone_ref_wav),
            batch_size=auto_bs,
            max_new_frames=450,
            max_chars=512,
            apply_watermark=False,
        )
    else:
        presets = tts.list_preset_voices()
        target = next(
            (p for p in presets if vi_voice.lower() in p[0].lower() or vi_voice.lower() == p[1].lower()),
            None,
        )
        if target is None:
            raise RuntimeError(f"Không tìm thấy giọng '{vi_voice}' trong VieNeu presets: {presets}")
        print(f"[TTS-PRESET] Tổng hợp {len(segments)} câu ({len(groups)} cụm liền hơi, bs={auto_bs}, 1.00x) giọng: {target[0]} ({target[1]})", flush=True)
        vdict = tts.get_preset_voice(target[1])
        wavs = tts.infer_batch(
            group_texts,
            voice=vdict,
            batch_size=auto_bs,
            max_new_frames=450,
            max_chars=512,
            apply_watermark=False,
        )

    native_sr = int(getattr(tts, "sample_rate", 48000) or 48000)
    print(f"[TTS-DONE] {len(wavs)} group clips ({len(paired_next_ids)} paired) in {time.time() - t0:.1f}s (native_sr={native_sr})", flush=True)

    clips: dict[int, np.ndarray] = {}
    for grp, w in zip(groups, wavs):
        arr = np.asarray(w, dtype=np.float32)
        if arr.ndim > 1:
            arr = np.mean(arr, axis=1)
        if native_sr != TARGET_SR:
            arr = librosa.resample(arr, orig_sr=native_sr, target_sr=TARGET_SR).astype(np.float32)
        arr = trim_silence(arr, top_db=40.0, pad_ms=35.0, sr=TARGET_SR)
        act = arr[np.abs(arr) > 0.015]
        if len(act) > 0:
            rms = float(np.sqrt(np.mean(act.astype(np.float64) ** 2)))
            if rms > 1e-5:
                gain = float(np.clip(0.135 / rms, 0.50, 2.40))
                arr = soft_limit(arr * gain, knee=0.80, ceil=0.95)
        sub_texts = [normalize_tts_vi(str(s["text_vi"])) for s in grp]
        sub_wavs = _split_group_waveform(arr, sub_texts, sr=TARGET_SR)
        for seg, sub_w in zip(grp, sub_wavs):
            clips[int(seg["id"])] = sub_w

    tts.close()
    del tts
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return clips, paired_next_ids


# ---------------------------------------------------------------------------
# Gemini 3.8 Flash TTS Engine (3-Voice Auto-Rotation + Multi-Key Pool + DP Split)
# ---------------------------------------------------------------------------
class GeminiQuotaExhaustedError(RuntimeError):
    """Raised when all Gemini API keys exhaust quota/auth so callers can fall back cleanly."""


GEMINI_ROTATION_VOICES: tuple[str, ...] = ("Sulafat", "Despina", "Aoede")
GEMINI_VOICE_ALIASES: dict[str, str] = {
    "1": "Sulafat",
    "2": "Despina",
    "3": "Aoede",
    "4": "Kore",
    "sulafat": "Sulafat",
    "despina": "Despina",
    "aoede": "Aoede",
    "kore": "Kore",
    "zephyr": "Zephyr",
    "leda": "Leda",
    "callirrhoe": "Callirrhoe",
    "erinome": "Erinome",
    "vindemiatrix": "Vindemiatrix",
}
GEMINI_TTS_DEFAULT_MODEL = "gemini-3.8-flash-tts"


def resolve_gemini_rotation_voice(
    gemini_voice: str,
    script_path: Path | None = None,
    out_name: str = "",
) -> str:
    """Chốt giọng Gemini 3.8 TTS: `auto` tự luân phiên 3 giọng nữ (Sulafat -> Despina -> Aoede)."""
    raw = str(gemini_voice or "auto").strip()
    low = raw.lower()
    if low and low != "auto":
        return GEMINI_VOICE_ALIASES.get(low, raw[:1].upper() + raw[1:])

    series_name = ""
    part_num = 1
    if script_path is not None:
        parent_name = script_path.parent.name
        m_p = re.search(r"P(\d+)", parent_name, flags=re.IGNORECASE)
        if m_p:
            part_num = int(m_p.group(1))
        if parent_name.upper().startswith("REVIEW_") and script_path.parent.parent is not None:
            series_name = script_path.parent.parent.name
        else:
            series_name = parent_name
    if not series_name and out_name:
        series_name = out_name
        m_p = re.search(r"P(\d+)", out_name, flags=re.IGNORECASE)
        if m_p:
            part_num = int(m_p.group(1))

    m_idx = re.search(r"K\d+_(\d+)(?:_|$)", series_name, flags=re.IGNORECASE)
    if m_idx:
        series_seed = int(m_idx.group(1))
    else:
        series_seed = zlib.crc32(series_name.encode("utf-8"))

    v_idx = (series_seed + max(1, part_num) - 1) % len(GEMINI_ROTATION_VOICES)
    return GEMINI_ROTATION_VOICES[v_idx]


def _load_gemini_api_keys(env_file: Path | None = None) -> list[str]:
    """Đọc toàn bộ GEMINI_API_KEY* từ env & `.env`, loại trùng, tuyệt đối KHÔNG log key."""
    candidates: list[str] = []
    # Ưu tiên biến đánh số theo thứ tự để ổn định
    env_items = sorted(
        ((k, v) for k, v in os.environ.items() if k.upper().startswith("GEMINI_API_KEY") and v.strip()),
        key=lambda kv: kv[0],
    )
    for _k, v in env_items:
        for tok in re.split(r"[,;\s]+", v.strip().strip('"').strip("'")):
            if tok:
                candidates.append(tok)

    eff_env = env_file if env_file is not None else (Path(__file__).resolve().parent.parent / ".env")
    if eff_env.is_file():
        file_items: list[tuple[str, str]] = []
        for ln in eff_env.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.strip().upper().startswith("GEMINI_API_KEY"):
                file_items.append((k.strip(), v.strip().strip('"').strip("'")))
        for _k, v in file_items:
            for tok in re.split(r"[,;\s]+", v):
                if tok:
                    candidates.append(tok)

    unique: list[str] = []
    seen: set[str] = set()
    for kv in candidates:
        if len(kv) >= 20 and kv not in seen:
            seen.add(kv)
            unique.append(kv)
    return unique


def _style_for_review_segment(seg: dict[str, Any]) -> str:
    """Sinh chỉ đạo cảm xúc speechMetadata.style tự nhiên theo tâm trạng/loại câu review."""
    kind = str(seg.get("kind") or "narration").strip().lower()
    mood = str(seg.get("mood") or "chill").strip().lower()
    txt = str(seg.get("text_vi") or "").strip()
    if kind == "highlight_quote":
        if "!" in txt:
            return "Giọng nữ miền Bắc đanh thép, dứt khoát, kịch tính cao trào khi nhân vật phản đòn"
        if "?" in txt:
            return "Giọng nữ miền Bắc sắc sảo, nhấn nhá câu hỏi đầy cảm xúc như thoại phim"
        return "Giọng nữ miền Bắc tự nhiên, truyền cảm, nhấn đúng trọng tâm lời thoại nhân vật"
    if mood in ("comedy", "fun"):
        return "Giọng nữ miền Bắc hóm hỉnh, mỉa mai nhẹ, sắc sảo kiểu bình luận review phim cuốn hút"
    if mood in ("tension", "action"):
        return "Giọng nữ miền Bắc kịch tính, dồn dập vừa phải, giữ căng thẳng hấp dẫn cho review phim"
    if mood == "emotional":
        return "Giọng nữ miền Bắc dịu dàng, ấm áp, sâu lắng xúc động khi kể cảnh tình cảm"
    if mood in ("epic", "epic_modern"):
        return "Giọng nữ miền Bắc hào sảng, chắc nhịp, giàu năng lượng ở trường đoạn lật kèo cao trào"
    if mood in ("oriental", "oriental_calm"):
        return "Giọng nữ miền Bắc truyền cảm, thanh lịch, giàu chất kể chuyện phim cổ trang"
    return "Giọng nữ miền Bắc ấm áp, tự nhiên, rõ chữ, cuốn hút kiểu người kể chuyện review phim"


def _split_gemini_batch_waveform(
    arr_48k: np.ndarray,
    texts: list[str],
    sr: int = TARGET_SR,
) -> list[np.ndarray] | None:
    """Tách waveform 1 cụm N câu Gemini 3.8 TTS thành đúng N clip bằng Quy hoạch động trên thung lũng lặng."""
    n = len(texts)
    if n == 0:
        return []
    if n == 1:
        return [trim_silence(arr_48k, top_db=40.0, pad_ms=35.0, sr=sr)]

    trimmed = trim_silence(arr_48k, top_db=42.0, pad_ms=40.0, sr=sr)
    total_len = len(trimmed)
    if total_len < int(n * 0.45 * sr):
        return None

    win = int(0.020 * sr)
    hop = int(0.010 * sr)
    if total_len <= win + hop:
        return None

    # Tính RMS mỗi 10ms bằng prefix sum (nhanh, 0 phụ thuộc ngoài numpy)
    sq = trimmed.astype(np.float64) ** 2
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    starts = np.arange(0, total_len - win + 1, hop)
    rms = np.sqrt(np.maximum(0.0, (cs[starts + win] - cs[starts]) / float(win)))
    if len(rms) < 10:
        return None

    pos_rms = rms[rms > 1e-4]
    if len(pos_rms) == 0:
        return None
    active_rms = float(np.percentile(pos_rms, 75))
    if active_rms < 1e-4:
        return None

    # Thử dần ngưỡng lặng (-32 dB -> -20 dB so với RMS giọng nói) để gom đủ thung lũng rõ ràng
    valleys: list[tuple[int, float, float]] = []  # (center_sample, width_s, min_rms_norm)
    for thr_db in (-32.0, -28.0, -25.0, -22.0, -19.0):
        thr = active_rms * (10.0 ** (thr_db / 20.0))
        quiet = rms < thr
        min_frames = 8 if thr_db <= -22.0 else 6  # >= 80ms (hoặc 60ms ở nấc nới lỏng)
        cands: list[tuple[int, float, float]] = []
        i = 0
        L = len(quiet)
        while i < L:
            if not quiet[i]:
                i += 1
                continue
            j = i
            while j < L and quiet[j]:
                j += 1
            # Bỏ thung lũng sát mép đầu/cuối 0.35s
            center_f = (i + j) // 2
            center_s = center_f * hop + win // 2
            if (j - i) >= min_frames and int(0.35 * sr) <= center_s <= total_len - int(0.35 * sr):
                min_r = float(np.min(rms[i:j])) / active_rms
                width_s = (j - i) * hop / float(sr)
                cands.append((center_s, width_s, min_r))
            i = j
        if len(cands) >= n - 1:
            valleys = cands
            break

    if len(valleys) < n - 1:
        return None

    # Giữ tối đa 130 thung lũng rộng/sâu nhất (giữ thứ tự thời gian) để DP chạy < 1ms
    if len(valleys) > 130:
        ranked = sorted(enumerate(valleys), key=lambda x: -(x[1][1] - 0.6 * x[1][2]))[:130]
        valleys = [valleys[idx] for idx in sorted(r[0] for r in ranked)]

    words_list = [max(1, len(str(t).split())) for t in texts]
    # Bỏ qua dấu thẻ <...> khi tính trọng số độ dài
    weights = []
    for t in texts:
        clean_t = re.sub(r"<[^>]+>", " ", str(t))
        wc = max(1, len(clean_t.split()))
        # Dấu phẩy/dấu chấm nội bộ cũng tốn thêm thời gian hơi thở nhỏ
        punct_bonus = 0.6 * len(re.findall(r"[,!?.;]", clean_t))
        weights.append(float(wc) + 0.5 + punct_bonus)
    cum_w = np.cumsum(weights)
    exp_fracs = (cum_w / cum_w[-1]).tolist()  # độ dài n, phần tử cuối = 1.0

    # DP chọn n-1 vị trí cắt v[0] < v[1] < ... < v[n-2]
    m = len(valleys)
    pts = [0] + [v[0] for v in valleys] + [total_len]
    INF = 1e18
    dp = [[INF] * (m + 1) for _ in range(n)]
    prv = [[-1] * (m + 1) for _ in range(n)]
    dp[0][0] = 0.0

    def _seg_cost(k_seg: int, p_a: int, p_b: int) -> float:
        dur_s = (p_b - p_a) / float(sr)
        if dur_s < 0.42:
            return INF
        wc = words_list[k_seg]
        wps = wc / dur_s
        # Giới hạn tốc độ nói hợp lý (tiếng Việt 1.7..8.2 âm tiết/s, lỏng hơn với câu rất ngắn <=4 từ)
        lo_wps = 1.1 if wc <= 4 else 1.7
        hi_wps = 9.5 if wc <= 4 else 8.2
        if wps < lo_wps or wps > hi_wps:
            return INF
        actual_frac = p_b / float(total_len)
        return 6.5 * ((actual_frac - exp_fracs[k_seg]) ** 2)

    # k_seg = 0 .. n-2 kết thúc tại thung lũng j_idx (1..m)
    for k_seg in range(n - 1):
        for j_v in range(k_seg + 1, m - (n - 2 - k_seg) + 1):
            w_s, min_r = valleys[j_v - 1][1], valleys[j_v - 1][2]
            v_bonus = -0.35 * min(w_s, 0.90) + 1.20 * min_r
            best_c = INF
            best_p = -1
            for i_prev in range(k_seg, j_v):
                if dp[k_seg][i_prev] >= INF * 0.5:
                    continue
                sc = _seg_cost(k_seg, pts[i_prev], pts[j_v])
                if sc >= INF * 0.5:
                    continue
                cand_c = dp[k_seg][i_prev] + sc + v_bonus
                if cand_c < best_c:
                    best_c = cand_c
                    best_p = i_prev
            dp[k_seg + 1][j_v] = best_c
            prv[k_seg + 1][j_v] = best_p

    # Bước cuối: k_seg = n-1 kết thúc tại total_len
    best_final = INF
    best_last = -1
    for j_v in range(n - 1, m + 1):
        if dp[n - 1][j_v] >= INF * 0.5:
            continue
        sc = _seg_cost(n - 1, pts[j_v], total_len)
        if sc >= INF * 0.5:
            continue
        cand_c = dp[n - 1][j_v] + sc
        if cand_c < best_final:
            best_final = cand_c
            best_last = j_v

    if best_last < 0:
        return None

    chosen_vs = []
    cur = best_last
    for k_seg in range(n - 1, 0, -1):
        chosen_vs.append(cur)
        cur = prv[k_seg][cur]
    chosen_vs.reverse()

    cuts_samples = [0] + [valleys[j_v - 1][0] for j_v in chosen_vs] + [total_len]
    out_clips: list[np.ndarray] = []
    for k_seg in range(n):
        sl = trimmed[cuts_samples[k_seg] : cuts_samples[k_seg + 1]]
        sl = trim_silence(sl, top_db=40.0, pad_ms=35.0, sr=sr)
        if len(sl) < int(0.30 * sr):
            return None
        out_clips.append(sl.astype(np.float32))
    return out_clips


def synthesize_review_voice_gemini(
    segments: list[dict[str, Any]],
    gemini_voice: str = "auto",
    gemini_model: str = GEMINI_TTS_DEFAULT_MODEL,
    cache_dir: Path | None = None,
    batch_segs: int = 12,
    env_file: Path | None = None,
    script_path: Path | None = None,
    out_name: str = "",
    parallel_workers: int = 0,
) -> tuple[dict[int, np.ndarray], set[int], str]:
    """Tổng hợp giọng Gemini 3.8 Flash TTS đa luồng song song theo số key (0đ GPU, cache nguyên tử từng câu, tự chia đôi khi lệch)."""
    import librosa

    chosen_voice = resolve_gemini_rotation_voice(gemini_voice, script_path=script_path, out_name=out_name)
    keys = _load_gemini_api_keys(env_file=env_file)
    if not keys:
        raise GeminiQuotaExhaustedError("[GEMINI-QUOTA-EXHAUSTED] Không tìm thấy GEMINI_API_KEY* nào trong env hoặc .env!")

    eff_cache = cache_dir if cache_dir is not None else (Path(tempfile.gettempdir()) / "mt_gemini_tts_cache")
    eff_cache.mkdir(parents=True, exist_ok=True)
    eff_workers = max(1, min(len(keys), 10)) if parallel_workers <= 0 else max(1, min(len(keys), int(parallel_workers)))
    print(f"[GEMINI-TTS] Model={gemini_model} | Voice={chosen_voice} (req={gemini_voice}) | Keys={len(keys)} (redacted) | Workers={eff_workers} | Batch={batch_segs}", flush=True)

    def _cache_file(seg: dict[str, Any]) -> Path:
        sid = int(seg["id"])
        norm_t = normalize_tts_vi(str(seg["text_vi"]))
        h = hashlib.sha1(norm_t.encode("utf-8")).hexdigest()[:10]
        return eff_cache / f"seg_{sid:04d}_{chosen_voice}_{h}.npy"

    def _norm_clip(arr: np.ndarray) -> np.ndarray:
        a = trim_silence(arr.astype(np.float32), top_db=40.0, pad_ms=35.0, sr=TARGET_SR)
        act = a[np.abs(a) > 0.015]
        if len(act) > 0:
            rms_v = float(np.sqrt(np.mean(act.astype(np.float64) ** 2)))
            if rms_v > 1e-5:
                gain = float(np.clip(0.135 / rms_v, 0.50, 2.40))
                a = soft_limit(a * gain, knee=0.80, ceil=0.95)
        return a.astype(np.float32)

    clips: dict[int, np.ndarray] = {}
    missing: list[dict[str, Any]] = []
    for seg in segments:
        cf = _cache_file(seg)
        if cf.is_file() and cf.stat().st_size > 1000:
            clips[int(seg["id"])] = np.load(str(cf)).astype(np.float32)
        else:
            missing.append(seg)

    print(f"[GEMINI-TTS] Cache hit: {len(clips)}/{len(segments)} segs | Need synthesis: {len(missing)} segs", flush=True)
    if not missing:
        return clips, set(), chosen_voice

    pool_lock = threading.Lock()
    next_free_ts: dict[int, float] = {}
    dead_keys: set[int] = set()
    key_401_retried: set[int] = set()
    total_reqs = 0
    abort_evt = threading.Event()
    t0 = time.time()

    def _pick_key_and_wait() -> int:
        if abort_evt.is_set():
            raise RuntimeError("Aborted by peer worker failure")
        with pool_lock:
            live = [i for i in range(len(keys)) if i not in dead_keys]
            if not live:
                raise GeminiQuotaExhaustedError(
                    f"[GEMINI-QUOTA-EXHAUSTED] Hết quota tất cả {len(keys)} Gemini API keys (đã lưu cache an toàn {len(clips)}/{len(segments)} câu tại {eff_cache})."
                )
            now = time.time()
            best_ki = min(live, key=lambda i: next_free_ts.get(i, 0.0))
            slot_ts = max(now, next_free_ts.get(best_ki, 0.0))
            next_free_ts[best_ki] = slot_ts + 21.0
            sleep_s = slot_ts - now
        if sleep_s > 0:
            end_w = time.time() + sleep_s
            while time.time() < end_w:
                if abort_evt.is_set():
                    raise RuntimeError("Aborted by peer worker failure")
                time.sleep(min(0.5, max(0.05, end_w - time.time())))
        return best_ki

    def _call_batch_api(grp: list[dict[str, Any]]) -> np.ndarray:
        nonlocal total_reqs
        parts_payload = []
        for idx_p, seg in enumerate(grp):
            norm_t = normalize_tts_vi(str(seg["text_vi"]))
            prefix = " <long pause> " if idx_p > 0 else ""
            parts_payload.append({
                "text": f"{prefix}{norm_t}",
                "speechMetadata": {"style": _style_for_review_segment(seg)},
            })
        payload = {
            "contents": [{"role": "user", "parts": parts_payload}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": chosen_voice}}},
            },
        }
        payload_bytes = json.dumps(payload).encode("utf-8")

        rate_retries = 0
        while True:
            ki = _pick_key_and_wait()
            api_key = keys[ki]
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={api_key}"
            req = urllib.request.Request(
                url,
                data=payload_bytes,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                with pool_lock:
                    total_reqs += 1
                cand_parts = res["candidates"][0]["content"]["parts"]
                audio_part = next(p for p in cand_parts if "inlineData" in p)
                mime = str(audio_part["inlineData"].get("mimeType") or "")
                raw = base64.b64decode(audio_part["inlineData"]["data"])
                with tempfile.TemporaryDirectory() as td:
                    raw_p = Path(td) / "in.bin"
                    wav_p = Path(td) / "out.wav"
                    raw_p.write_bytes(raw)
                    if raw[:4] == b"RIFF" or "wav" in mime.lower():
                        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(raw_p), "-ar", str(TARGET_SR), "-ac", "1", "-c:a", "pcm_s16le", str(wav_p)]
                    else:
                        m_rate = re.search(r"rate=(\d+)", mime)
                        in_sr = int(m_rate.group(1)) if m_rate else 24000
                        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "s16le", "-ar", str(in_sr), "-ac", "1", "-i", str(raw_p), "-ar", str(TARGET_SR), "-ac", "1", "-c:a", "pcm_s16le", str(wav_p)]
                    subprocess.run(cmd, check=True, creationflags=_NO_WIN)
                    wav_arr, _ = librosa.load(str(wav_p), sr=TARGET_SR, mono=True)
                return wav_arr.astype(np.float32)
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")
                for kv in keys:
                    body = body.replace(kv, "[REDACTED]")
                if e.code == 429:
                    low_b = body.lower()
                    if "perday" in low_b or "per_day" in low_b or "daily" in low_b or "rpd" in low_b:
                        with pool_lock:
                            if ki not in dead_keys:
                                print(f"  [GEMINI-KEY-EXHAUSTED] key_idx={ki} hit daily quota; disabling key.", flush=True)
                                dead_keys.add(ki)
                        continue
                    rate_retries += 1
                    if rate_retries >= max(3, len(keys)):
                        with pool_lock:
                            dead_keys.add(ki)
                        rate_retries = 0
                    time.sleep(2.5)
                    continue
                if e.code in (401, 403):
                    with pool_lock:
                        if e.code == 401 and ki not in key_401_retried:
                            key_401_retried.add(ki)
                            print(f"  [GEMINI-KEY-401-RETRY] key_idx={ki} transient 401; retrying once.", flush=True)
                            retry_once = True
                        else:
                            if ki not in dead_keys:
                                print(f"  [GEMINI-KEY-INVALID] key_idx={ki} HTTP {e.code}; disabling key.", flush=True)
                                dead_keys.add(ki)
                            retry_once = False
                    if retry_once:
                        time.sleep(2.0)
                    continue
                if e.code in (500, 502, 503, 504):
                    rate_retries += 1
                    if rate_retries > 6:
                        raise GeminiQuotaExhaustedError(f"[GEMINI-QUOTA-EXHAUSTED] Gemini TTS HTTP {e.code} persisted: {body[:300]}")
                    time.sleep(min(15.0, 2.5 * rate_retries))
                    continue
                raise RuntimeError(f"Gemini TTS HTTP {e.code} on key_idx={ki}: {body[:400]}")
            except GeminiQuotaExhaustedError:
                raise
            except Exception as exc:
                if abort_evt.is_set():
                    raise
                msg = str(exc)
                for kv in keys:
                    msg = msg.replace(kv, "[REDACTED]")
                rate_retries += 1
                if rate_retries > 4:
                    raise RuntimeError(f"Gemini TTS error persisted: {msg[:300]}")
                time.sleep(3.0)

    def _synth_group_recursive(grp: list[dict[str, Any]], depth: int = 0) -> None:
        arr = _call_batch_api(grp)
        norm_texts = [normalize_tts_vi(str(s["text_vi"])) for s in grp]
        sub_clips = _split_gemini_batch_waveform(arr, norm_texts, sr=TARGET_SR)
        if sub_clips is None or len(sub_clips) != len(grp):
            if len(grp) <= 1:
                sub_clips = [trim_silence(arr, top_db=40.0, pad_ms=35.0, sr=TARGET_SR)]
            else:
                mid = len(grp) // 2
                print(
                    f"  [GEMINI-BISECT] depth={depth} split {len(grp)} segs (#{grp[0]['id']}..#{grp[-1]['id']}) -> {mid} + {len(grp)-mid}",
                    flush=True,
                )
                _synth_group_recursive(grp[:mid], depth + 1)
                _synth_group_recursive(grp[mid:], depth + 1)
                return
        tid = threading.get_ident()
        for seg, sc in zip(grp, sub_clips):
            nc = _norm_clip(sc)
            cf = _cache_file(seg)
            tmp_cf = cf.with_name(f"{cf.stem}.tmp.{tid}.npy")
            np.save(str(tmp_cf), nc)
            os.replace(str(tmp_cf), str(cf))
            with pool_lock:
                clips[int(seg["id"])] = nc

    bs = max(1, min(32, int(batch_segs)))
    batches = [missing[i : i + bs] for i in range(0, len(missing), bs)]
    done_b = 0
    with ThreadPoolExecutor(max_workers=eff_workers) as pool:
        futs = [pool.submit(_synth_group_recursive, grp, 0) for grp in batches]
        try:
            for fut in as_completed(futs):
                fut.result()
                done_b += 1
                with pool_lock:
                    cur_done = len(clips)
                    cur_reqs = total_reqs
                    live_k = len(keys) - len(dead_keys)
                print(
                    f"[GEMINI-TTS] Batch done ({done_b}/{len(batches)}) | Segs {cur_done}/{len(segments)} | Reqs={cur_reqs} | LiveKeys={live_k} | Elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
        except Exception:
            abort_evt.set()
            for f in futs:
                f.cancel()
            raise

    print(f"[GEMINI-TTS-DONE] {len(clips)}/{len(segments)} segs in {time.time()-t0:.1f}s ({total_reqs} API reqs, voice={chosen_voice}, workers={eff_workers})", flush=True)
    return clips, set(), chosen_voice


def make_soft_whoosh(duration_s: float = 0.36, sr: int = TARGET_SR) -> np.ndarray:
    """Âm chuyển hồi sạch bản quyền (không dùng audio phim gốc)."""
    n = int(round(duration_s * sr))
    rng = np.random.default_rng(2026)
    noise = rng.normal(0.0, 1.0, n).astype(np.float32)
    win = np.hanning(181).astype(np.float32)
    win /= win.sum()
    smooth = np.convolve(noise, win, mode="same")
    smooth = np.convolve(smooth, win, mode="same")
    env = np.clip(np.sin(np.linspace(0.0, math.pi, n, dtype=np.float32)), 0.0, 1.0) ** 1.6
    out = smooth * env
    pk = float(np.max(np.abs(out))) or 1.0
    return (out / pk * 0.042).astype(np.float32)


def _load_bgm_unit(bgm_file: Path, target_rms: float = 0.029) -> np.ndarray:
    """Tải 1 bản nhạc nền stereo ở 48kHz, chuẩn hóa RMS êm và nén đỉnh riêng để không lấn giọng đọc."""
    import librosa

    bgm_raw, _ = librosa.load(str(bgm_file), sr=TARGET_SR, mono=False)
    if bgm_raw.ndim == 1:
        bgm_raw = np.vstack([bgm_raw, bgm_raw])
    bgm_raw = bgm_raw[:2, :].T.astype(np.float32)
    bgm_rms = float(np.sqrt(np.mean(bgm_raw ** 2))) or 0.05
    scaled = bgm_raw * (float(target_rms) / bgm_rms)
    return soft_limit(scaled, knee=0.055, ceil=0.085)


def _fill_loop_slice(bgm_norm: np.ndarray, total_samples: int, w0: int, w1: int) -> np.ndarray:
    """Trích chính xác lát cắt [w0:w1] của bản nhạc lặp crossfade 2.5s mà không cần cấp phát cả track 60 phút."""
    w0 = max(0, int(w0))
    w1 = min(total_samples, int(w1))
    out_len = max(0, w1 - w0)
    out = np.zeros((out_len, 2), dtype=np.float32)
    if out_len == 0 or len(bgm_norm) == 0:
        return out

    xfade = int(2.5 * TARGET_SR)
    if len(bgm_norm) <= xfade * 2:
        xfade = max(0, len(bgm_norm) // 6)
    step = max(1, len(bgm_norm) - xfade)

    pos = 0
    while pos < w1:
        c0 = pos
        c1 = min(total_samples, c0 + len(bgm_norm))
        ov0 = max(w0, c0)
        ov1 = min(w1, c1)
        if ov1 > ov0:
            src_seg = bgm_norm[ov0 - c0 : ov1 - c0].copy()
            if c0 > 0 and xfade > 0:
                # Áp dụng fade-in / fade-out trong [c0, c0 + xfade)
                fi0 = max(ov0, c0)
                fi1 = min(ov1, c0 + xfade)
                if fi1 > fi0:
                    idx = np.arange(fi0 - c0, fi1 - c0, dtype=np.float32)[:, None]
                    ramp = idx / float(xfade)
                    out[fi0 - w0 : fi1 - w0] *= (1.0 - ramp)
                    src_seg[fi0 - ov0 : fi1 - ov0] *= ramp
            out[ov0 - w0 : ov1 - w0] += src_seg
        pos += step
    return out


def _build_smooth_bgm_spans(
    placed: list[dict[str, Any]],
    total_samples: int,
    resolve_fn: Any,
    min_span_s: float = 300.0,
) -> list[dict[str, Any]]:
    """Gom khối nhạc nền theo Hồi lớn (>= min_span_s = 5 phút/bài), giữ nguyên mạch cảm xúc liên hoàn."""
    if not placed:
        m_name, m_path = resolve_fn("chill")
        return [{"mood": m_name, "path": m_path, "start": 0, "end": total_samples}]

    # 1. Gom các câu theo từng Hồi (chapter) gốc — không chia cắt giữa chừng trong 1 Hồi
    raw_blocks: list[list[dict[str, Any]]] = []
    for it in placed:
        ch = str(it["seg"].get("chapter") or "DEFAULT")
        if not raw_blocks or str(raw_blocks[-1][0]["seg"].get("chapter") or "DEFAULT") != ch:
            raw_blocks.append([it])
        else:
            raw_blocks[-1].append(it)

    # 2. Chọn mood chủ đạo tự nhiên nhất cho mỗi Hồi (không ép đổi bài nhân tạo)
    spans: list[dict[str, Any]] = []
    for idx_b, blk in enumerate(raw_blocks):
        scores: dict[str, float] = {}
        for it in blk:
            m = str(it["seg"].get("mood") or "chill").strip().lower()
            d = max(0.2, float(it["slot_end"]) - float(it["voice_start"]))
            scores[m] = scores.get(m, 0.0) + d
        chosen = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]

        m_name, m_path = resolve_fn(chosen)
        s0 = 0 if idx_b == 0 else max(0, min(total_samples, int(round((float(blk[0]["voice_start"]) - 0.15) * TARGET_SR))))
        spans.append({"mood": m_name, "path": m_path, "start": s0, "end": total_samples})
        if len(spans) >= 2:
            spans[-2]["end"] = s0

    def _merge_adjacent(sp_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        merged: list[dict[str, Any]] = []
        for sp in sp_list:
            if not merged:
                merged.append(dict(sp))
            elif merged[-1]["path"] == sp["path"]:
                merged[-1]["end"] = sp["end"]
            else:
                merged.append(dict(sp))
        return merged

    spans = _merge_adjacent(spans)

    # 3. Gộp mọi khối ngắn < min_span_s vào khối lân cận phù hợp
    min_samples = int(round(min_span_s * TARGET_SR))
    while len(spans) > 1:
        short_idx = -1
        short_len = min_samples
        for i_sp, sp in enumerate(spans):
            cur_len = sp["end"] - sp["start"]
            if cur_len < short_len:
                short_len = cur_len
                short_idx = i_sp
        if short_idx < 0:
            break
        if short_idx == 0:
            spans[1]["start"] = spans[0]["start"]
            spans.pop(0)
        elif short_idx == len(spans) - 1:
            spans[-2]["end"] = spans[-1]["end"]
            spans.pop()
        else:
            prev_len = spans[short_idx - 1]["end"] - spans[short_idx - 1]["start"]
            next_len = spans[short_idx + 1]["end"] - spans[short_idx + 1]["start"]
            if prev_len >= next_len:
                spans[short_idx - 1]["end"] = spans[short_idx]["end"]
            else:
                spans[short_idx + 1]["start"] = spans[short_idx]["start"]
            spans.pop(short_idx)
        spans = _merge_adjacent(spans)

    if spans:
        spans[0]["start"] = 0
        spans[-1]["end"] = total_samples
    return spans


def _encode_pcm_to_aac(pcm16: np.ndarray, out_path: Path, bitrate: str = "192k") -> None:
    """Nén mảng PCM stereo int16 thành file AAC (.m4a)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "s16le", "-ar", str(TARGET_SR), "-ac", "2", "-i", "pipe:0",
            "-c:a", "aac", "-b:a", bitrate, "-ar", str(TARGET_SR), "-ac", "2",
            str(out_path),
        ],
        stdin=subprocess.PIPE,
        creationflags=_NO_WIN,
    )
    assert proc.stdin is not None
    proc.stdin.write(pcm16.tobytes())
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"FFmpeg audio encode failed rc={rc} for {out_path}")


def _parse_srt_slots(srt_path: Path, target_duration_s: float | None = None) -> tuple[list[dict[str, float | int | str]], float]:
    """Đọc chính xác mốc start/end từ file SRT hiện có để ghép lại audio mới khớp 0.000s drift."""
    def _ts_to_s(ts: str) -> float:
        hh, mm, rest = ts.strip().split(":")
        ss, ms = rest.split(",")
        return int(hh) * 3600.0 + int(mm) * 60.0 + int(ss) + int(ms) / 1000.0

    raw_txt = srt_path.read_text(encoding="utf-8")
    blocks: list[dict[str, float | int | str]] = []
    for chunk in re.split(r"\r?\n\r?\n+", raw_txt.strip()):
        lines = chunk.splitlines()
        if len(lines) >= 3 and "-->" in lines[1]:
            t0, t1 = [x.strip() for x in lines[1].split("-->")]
            blocks.append({
                "idx": int(lines[0].strip()),
                "start": _ts_to_s(t0),
                "end": _ts_to_s(t1),
                "text": " ".join(lines[2:]).strip(),
            })
    if not blocks:
        raise ValueError(f"SRT rỗng hoặc sai định dạng: {srt_path}")
    inferred_dur = float(blocks[-1]["end"]) + 0.85
    total_dur = max(float(target_duration_s or 0.0), float(blocks[-1]["end"]) + 0.15) if target_duration_s else inferred_dur
    for i, blk in enumerate(blocks):
        blk["slot_end"] = float(blocks[i + 1]["start"]) if i + 1 < len(blocks) else total_dur
    return blocks, total_dur


def _time_fit_clip(wav: np.ndarray, max_dur_s: float, max_tempo: float = 1.18) -> tuple[np.ndarray, float]:
    """Giữ nguyên 1.00x nếu vừa slot; chỉ nén nhẹ tempo (<= max_tempo) bằng FFmpeg atempo khi clip dài hơn slot."""
    cur_dur = len(wav) / float(TARGET_SR)
    if cur_dur <= max_dur_s or max_dur_s <= 0.15:
        return wav, 1.0
    needed = cur_dur / max_dur_s
    factor = min(max_tempo, needed)
    if factor <= 1.01:
        max_n = int(round(max_dur_s * TARGET_SR))
        return wav[:max_n], 1.0

    pcm_in = np.clip(wav * 32767.0, -32767.0, 32767.0).astype(np.int16)
    r = subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "s16le", "-ar", str(TARGET_SR), "-ac", "1", "-i", "pipe:0",
            "-af", f"atempo={factor:.4f}",
            "-f", "s16le", "-ar", str(TARGET_SR), "-ac", "1", "pipe:1",
        ],
        input=pcm_in.tobytes(),
        capture_output=True,
        creationflags=_NO_WIN,
    )
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(f"FFmpeg atempo failed: {r.stderr.decode('utf-8', 'ignore')[:200]}")
    fitted = np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32767.0
    max_n = int(round(max_dur_s * TARGET_SR))
    if len(fitted) > max_n:
        fitted = fitted[:max_n].copy()
        fade_n = min(len(fitted), int(0.05 * TARGET_SR))
        if fade_n > 0:
            fitted[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)
    return fitted, round(factor, 4)


def build_review_audio(
    segments: list[dict[str, Any]],
    clips: dict[int, np.ndarray],
    bgm_path: Path,
    out_m4a: Path,
    out_srt: Path | None,
    bgm_dir: Path | None = None,
    bgm_mode: str = "auto",
    existing_srt_slots: list[dict[str, float | int | str]] | None = None,
    fixed_total_dur: float | None = None,
    remix_voice_file: Path | None = None,
    bgm_plan: list[dict[str, Any]] | None = None,
    paired_next_ids: set[int] | None = None,
) -> tuple[list[dict[str, Any]], float, list[str], list[dict[str, Any]]]:
    """Xếp timeline giọng đọc, sinh SRT (hoặc remix từ .voice.m4a sẵn), trộn BGM khối lớn (>=5 phút, crossfade 4.5s) + whoosh."""
    placed: list[dict[str, Any]] = []
    chapter_breaks: list[float] = []
    prev_chap = ""
    atempo_used: list[tuple[int, float]] = []

    if remix_voice_file is not None:
        if existing_srt_slots is None or len(existing_srt_slots) != len(segments):
            raise ValueError("Chế độ --remix-voice-file yêu cầu --audio-only-sync-srt khớp số câu script.")
        for seg, slot in zip(segments, existing_srt_slots):
            chap = str(seg.get("chapter") or "")
            st = float(slot["start"])
            if prev_chap and chap != prev_chap:
                chapter_breaks.append(max(0.0, st - 0.30))
            prev_chap = chap
            placed.append({
                "seg": seg,
                "wav": np.zeros(0, dtype=np.float32),
                "voice_start": st,
                "voice_end": float(slot["end"]),
                "slot_end": float(slot["slot_end"]),
            })
        dec = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(remix_voice_file), "-f", "f32le", "-ac", "1", "-ar", str(TARGET_SR), "pipe:1"],
            capture_output=True,
            creationflags=_NO_WIN,
        )
        if dec.returncode != 0 or not dec.stdout:
            raise RuntimeError(f"FFmpeg decode failed for {remix_voice_file}: {dec.stderr.decode('utf-8', 'ignore')[:200]}")
        v_raw = np.frombuffer(dec.stdout, dtype=np.float32).copy()
        total_dur = float(fixed_total_dur or (len(v_raw) / float(TARGET_SR)))
        total_samples = int(round(total_dur * TARGET_SR))
        voice_track = np.zeros(total_samples, dtype=np.float32)
        copy_n = min(total_samples, len(v_raw))
        voice_track[:copy_n] = v_raw[:copy_n]
        voice_active = np.zeros(total_samples, dtype=np.float32)
        for it in placed:
            s0 = max(0, int(round(it["voice_start"] * TARGET_SR)))
            s1 = min(total_samples, int(round(it["voice_end"] * TARGET_SR)))
            if s1 > s0:
                voice_active[s0:s1] = 1.0
    elif existing_srt_slots is not None:
        if len(existing_srt_slots) != len(segments):
            raise ValueError(f"Số câu SRT ({len(existing_srt_slots)}) != segments ({len(segments)})")
        for seg, slot in zip(segments, existing_srt_slots):
            sid = int(seg["id"])
            chap = str(seg.get("chapter") or "")
            st = float(slot["start"])
            slot_end = float(slot["slot_end"])
            if prev_chap and chap != prev_chap:
                chapter_breaks.append(max(0.0, st - 0.30))
            prev_chap = chap
            avail = max(0.25, slot_end - st - 0.08)
            wav_fit, tempo = _time_fit_clip(clips[sid], max_dur_s=avail, max_tempo=1.18)
            if tempo > 1.001:
                atempo_used.append((sid, tempo))
            placed.append({
                "seg": seg,
                "wav": wav_fit,
                "voice_start": st,
                "voice_end": st + len(wav_fit) / float(TARGET_SR),
                "slot_end": slot_end,
            })
        total_dur = float(fixed_total_dur or existing_srt_slots[-1]["slot_end"])
        if atempo_used:
            over_115 = [x for x in atempo_used if x[1] > 1.15]
            print(f"[SRT-SYNC] Fitted {len(atempo_used)}/{len(segments)} clips with atempo (max={max(x[1] for x in atempo_used):.3f}x, >1.15x count={len(over_115)})", flush=True)
    else:
        cursor = 0.35
        for seg in segments:
            sid = int(seg["id"])
            chap = str(seg.get("chapter") or "")
            if prev_chap and chap != prev_chap:
                chapter_breaks.append(max(0.0, cursor - 0.30))
            prev_chap = chap

            wav = clips[sid]
            dur = len(wav) / TARGET_SR
            st = cursor
            en = st + dur
            pause_after = 0.0 if (paired_next_ids and sid in paired_next_ids) else float(seg.get("pause_after_s", 0.34))
            end_slot = en + pause_after
            placed.append({
                "seg": seg,
                "wav": wav,
                "voice_start": st,
                "voice_end": en,
                "slot_end": end_slot,
            })
            cursor = end_slot
        total_dur = cursor + 0.65

    if remix_voice_file is None:
        total_samples = int(round(total_dur * TARGET_SR))
        voice_track = np.zeros(total_samples, dtype=np.float32)
        voice_active = np.zeros(total_samples, dtype=np.float32)
        srt_blocks: list[str] = []

        for idx, it in enumerate(placed, 1):
            s0 = int(round(it["voice_start"] * TARGET_SR))
            w = it["wav"]
            s1 = min(total_samples, s0 + len(w))
            if s1 > s0:
                voice_track[s0:s1] += w[: s1 - s0]
                voice_active[s0:s1] = 1.0
            if out_srt is not None and existing_srt_slots is None:
                srt_blocks.append(f"{idx}\n{fmt_srt_ts(it['voice_start'])} --> {fmt_srt_ts(it['voice_end'])}\n{it['seg']['text_vi'].strip()}")

        if out_srt is not None and existing_srt_slots is None:
            out_srt.parent.mkdir(parents=True, exist_ok=True)
            out_srt.write_text("\n\n".join(srt_blocks) + "\n", encoding="utf-8")

    # Phân giải nhạc nền theo lộ trình chỉ định (--bgm-plan-json) hoặc gom tự động theo Hồi (>= 5 phút/bài)
    lock_mood = str(bgm_mode or "auto").strip().lower()
    if lock_mood not in MOOD_BGM_FILES:
        lock_mood = ""

    def _resolve_mood_track(raw_mood: str) -> tuple[str, Path]:
        m = lock_mood or str(raw_mood or "chill").strip().lower()
        if m not in MOOD_BGM_FILES:
            m = "chill"
        fname = MOOD_BGM_FILES[m]
        for base in (bgm_dir, bgm_path.parent):
            if base is not None:
                cand = base / fname
                if cand.is_file():
                    return m, cand
        return "chill", bgm_path

    if bgm_plan:
        spans = []
        for idx_p, item in enumerate(bgm_plan):
            m_name, m_path = _resolve_mood_track(str(item.get("mood") or "chill"))
            s0 = 0 if idx_p == 0 else max(0, min(total_samples, int(round(float(item["start_s"]) * TARGET_SR))))
            s1 = total_samples if idx_p == len(bgm_plan) - 1 else max(s0, min(total_samples, int(round(float(item["end_s"]) * TARGET_SR))))
            spans.append({"mood": m_name, "path": m_path, "start": s0, "end": s1})
    else:
        spans = _build_smooth_bgm_spans(placed, total_samples, _resolve_mood_track, min_span_s=300.0)

    track_cache: dict[str, np.ndarray] = {}
    used_moods: list[str] = []
    for sp in spans:
        key = str(sp["path"])
        if key not in track_cache:
            rms = MOOD_BGM_RMS.get(sp["mood"], 0.029)
            track_cache[key] = _load_bgm_unit(sp["path"], target_rms=rms)
        if sp["mood"] not in used_moods:
            used_moods.append(sp["mood"])

    if len(spans) <= 1:
        unit = track_cache[str(spans[0]["path"])] if spans else _load_bgm_unit(bgm_path)
        bgm_loop = _fill_loop_slice(unit, total_samples, 0, total_samples)
    else:
        bgm_loop = np.zeros((total_samples, 2), dtype=np.float32)
        xf_half = int(2.25 * TARGET_SR)  # Crossfade mượt 4.5s giữa 2 bản nhạc
        for i_sp, sp in enumerate(spans):
            s0, s1 = sp["start"], sp["end"]
            if s1 <= s0:
                continue
            unit = track_cache[str(sp["path"])]
            bgm_loop[s0:s1] = _fill_loop_slice(unit, total_samples, s0, s1)
            if i_sp > 0:
                prev_unit = track_cache[str(spans[i_sp - 1]["path"])]
                prev_len = spans[i_sp - 1]["end"] - spans[i_sp - 1]["start"]
                cur_len = s1 - s0
                h = min(xf_half, prev_len // 2, cur_len // 2)
                if h > 100:
                    xs, xe = s0 - h, s0 + h
                    prev_xf = _fill_loop_slice(prev_unit, total_samples, xs, xe)
                    cur_xf = _fill_loop_slice(unit, total_samples, xs, xe)
                    ramp = np.linspace(0.0, 1.0, xe - xs, dtype=np.float32)[:, None]
                    bgm_loop[xs:xe] = prev_xf * (1.0 - ramp) + cur_xf * ramp

    track_cache.clear()

    span_report = [
        {
            "mood": sp["mood"],
            "file": Path(sp["path"]).name,
            "start_s": round(sp["start"] / float(TARGET_SR), 2),
            "end_s": round(sp["end"] / float(TARGET_SR), 2),
            "dur_s": round((sp["end"] - sp["start"]) / float(TARGET_SR), 2),
        }
        for sp in spans
    ]
    print(f"[BGM-MIX] mode={bgm_mode} | moods_used={used_moods} | transitions={max(0, len(spans)-1)}", flush=True)
    for idx_sr, sr_item in enumerate(span_report, 1):
        print(f"   [BGM-SPAN {idx_sr}/{len(span_report)}] {sr_item['start_s']:6.1f}s -> {sr_item['end_s']:6.1f}s ({sr_item['dur_s']:5.1f}s) | {sr_item['mood']:9s} | {sr_item['file']}", flush=True)

    w_len = max(1, int(0.45 * TARGET_SR))
    pad_l = w_len // 2
    pad_r = w_len - 1 - pad_l
    padded_act = np.pad(voice_active, (pad_l, pad_r), mode="constant")
    cs_act = np.empty(len(padded_act) + 1, dtype=np.float64)
    cs_act[0] = 0.0
    np.cumsum(padded_act, dtype=np.float64, out=cs_act[1:])
    active_smooth = ((cs_act[w_len:] - cs_act[:-w_len]) / float(w_len)).astype(np.float32)
    bgm_gain = 1.0 - 0.40 * np.clip(active_smooth, 0.0, 1.0)
    mix = bgm_loop * bgm_gain[:, None]
    mix[:, 0] += voice_track
    mix[:, 1] += voice_track

    whoosh = make_soft_whoosh()
    for ts in chapter_breaks:
        w0 = int(round(ts * TARGET_SR))
        w1 = min(total_samples, w0 + len(whoosh))
        if w1 > w0:
            mix[w0:w1, 0] += whoosh[: w1 - w0]
            mix[w0:w1, 1] += whoosh[: w1 - w0]

    fo = min(total_samples, int(0.6 * TARGET_SR))
    if fo > 0:
        mix[-fo:] *= np.linspace(1.0, 0.0, fo, dtype=np.float32)[:, None]

    mix = soft_limit(mix, knee=0.82, ceil=0.96)
    pcm16 = np.clip(mix * 32767.0, -32767.0, 32767.0).astype(np.int16)
    _encode_pcm_to_aac(pcm16, out_m4a, bitrate="192k")

    # Xuất thêm file giọng đọc sạch không nhạc (.voice.m4a) nếu chưa phải nguồn remix của chính nó
    voice_stem = re.sub(r"\.vi$", "", out_m4a.stem)
    out_voice_m4a = out_m4a.with_name(f"{voice_stem}.voice.m4a")
    if remix_voice_file is None or remix_voice_file.resolve() != out_voice_m4a.resolve():
        voice_stereo = np.stack([voice_track, voice_track], axis=1)
        voice_pcm16 = np.clip(soft_limit(voice_stereo, knee=0.82, ceil=0.96) * 32767.0, -32767.0, 32767.0).astype(np.int16)
        _encode_pcm_to_aac(voice_pcm16, out_voice_m4a, bitrate="160k")

    return placed, total_dur, used_moods, span_report


_ANTI_CID_KB_PROFILES: tuple[dict[str, float], ...] = (
    {"z0": 0.914, "z1": 0.868, "tx0": -0.020, "tx1":  0.020, "ty0": -0.012, "ty1":  0.010, "deg":  1.20, "tint":  1.0},
    {"z0": 0.868, "z1": 0.914, "tx0":  0.020, "tx1": -0.018, "ty0":  0.012, "ty1": -0.010, "deg": -1.20, "tint": -1.0},
    {"z0": 0.912, "z1": 0.866, "tx0":  0.018, "tx1": -0.020, "ty0": -0.014, "ty1":  0.008, "deg":  1.05, "tint":  0.85},
    {"z0": 0.870, "z1": 0.915, "tx0": -0.020, "tx1":  0.018, "ty0":  0.010, "ty1": -0.012, "deg": -1.10, "tint": -0.85},
    {"z0": 0.908, "z1": 0.866, "tx0":  0.000, "tx1":  0.022, "ty0":  0.012, "ty1": -0.012, "deg":  1.25, "tint":  1.0},
    {"z0": 0.866, "z1": 0.912, "tx0":  0.022, "tx1":  0.000, "ty0": -0.010, "ty1":  0.012, "deg": -1.25, "tint": -1.0},
)
_ANTI_CID_SPEEDS: tuple[float, ...] = (1.09, 1.15, 1.11, 1.16)
_ANTI_CID_NEAR_OFFSETS: tuple[float, ...] = (3.8, -3.8, 7.6, -7.6, 11.4, -11.4, 15.2, -15.2)
_ANTI_CID_FAR_OFFSETS: tuple[float, ...] = (20.0, -20.0, 26.0, -26.0, 33.0, -33.0, 40.0, -40.0, 48.0, -48.0, 58.0, -58.0)


def _is_clear_sorted(
    x: float,
    span_src: float,
    alloc_starts: list[float],
    alloc_ivs: list[tuple[float, float]],
    margin: float,
) -> bool:
    """Kiểm tra O(log N) xem [x-margin, x+span_src+margin] có chạm mảnh đã cấp phát nào không."""
    lo_x = x - margin
    hi_x = x + span_src + margin
    idx = bisect.bisect_left(alloc_starts, hi_x)
    # Kiểm tra các mảnh có start < hi_x ngược về cho tới khi chắc chắn không thể chạm lo_x
    # (Mỗi mảnh dài tối đa ~10s, quét tối đa vài phần tử quanh vị trí chèn là đủ; chặn an toàn bằng lo_bound)
    j = idx - 1
    while j >= 0:
        a, b = alloc_ivs[j]
        if b > lo_x:
            return False
        if a < lo_x - 12.0:
            break
        j -= 1
    return True


def _insert_alloc_sorted(
    st: float,
    en: float,
    alloc_starts: list[float],
    alloc_ivs: list[tuple[float, float]],
) -> None:
    pos = bisect.bisect_left(alloc_starts, st)
    alloc_starts.insert(pos, st)
    alloc_ivs.insert(pos, (st, en))


def _resolve_non_close_start(
    cand: float,
    span_src: float,
    src_dur: float,
    alloc_starts: list[float],
    alloc_ivs: list[tuple[float, float]],
    min_gap: float = 3.6,
    fallback_gaps: tuple[float, ...] = (2.4, 1.5, 0.55),
) -> float:
    """Giữ khoảng cách >= min_gap ưu tiên trong phạm vi cảnh gốc (<=15.2s), tránh trôi sang cảnh khác."""
    hi_lim = max(1.5, float(src_dur) - float(span_src) - 0.5)
    c0 = max(1.0, min(hi_lim, float(cand)))

    if _is_clear_sorted(c0, span_src, alloc_starts, alloc_ivs, min_gap):
        return c0

    near_cands = [max(1.0, min(hi_lim, c0 + off)) for off in _ANTI_CID_NEAR_OFFSETS]
    far_cands = [max(1.0, min(hi_lim, c0 + off)) for off in _ANTI_CID_FAR_OFFSETS]

    # Ưu tiên tuyệt đối quanh cảnh gốc (<= 15.2s)
    for g in (min_gap, *fallback_gaps):
        if g < min_gap and _is_clear_sorted(c0, span_src, alloc_starts, alloc_ivs, g):
            return c0
        for x in near_cands:
            if _is_clear_sorted(x, span_src, alloc_starts, alloc_ivs, g):
                return x

    # Chỉ mở rộng ra xa (> 15.2s) khi toàn bộ cửa sổ 30s quanh cảnh đều chật cứng
    for g in (min_gap, 2.4, 1.0, 0.1):
        for x in far_cands:
            if _is_clear_sorted(x, span_src, alloc_starts, alloc_ivs, g):
                return x

    for x in (c0, *near_cands):
        if _is_clear_sorted(x, span_src, alloc_starts, alloc_ivs, 0.05):
            return x
    return c0


def plan_video_cuts(
    placed: list[dict[str, Any]],
    total_dur: float,
    src_dur: float,
    max_broll_s: float = 2.10,
    anti_cid: bool = True,
) -> list[dict[str, Any]]:
    """Chia frame chính xác (0.000s drift), phá vDNA Content ID (<=2.15s, 2-pass chống trôi cảnh, đảo pha cục bộ, 1.09–1.16x, Ken Burns)."""
    cuts: list[dict[str, Any]] = []
    cum_frames = 0
    total_target_frames = int(round(total_dur * TARGET_FPS))
    prev_chap = ""
    eff_max_s = max(1.35, min(float(max_broll_s), 2.15)) if anti_cid else float(max_broll_s)

    if anti_cid:
        # Bước 1: Dựng trước toàn bộ slot cut & neo cảnh cho từng segment
        seg_plans: list[dict[str, Any]] = []
        alloc_starts: list[float] = []
        alloc_ivs: list[tuple[float, float]] = []

        for idx_seg, it in enumerate(placed):
            seg = it["seg"]
            chap = str(seg.get("chapter") or "")
            next_chap = str(placed[idx_seg + 1]["seg"].get("chapter") or "") if idx_seg + 1 < len(placed) else ""
            is_chap_start = (idx_seg == 0) or (chap != prev_chap)
            is_chap_end = (idx_seg == len(placed) - 1) or (next_chap != chap)
            prev_chap = chap

            is_last = idx_seg == len(placed) - 1
            target_cum = total_target_frames if is_last else int(round(it["slot_end"] * TARGET_FPS))
            seg_frames = max(1, target_cum - cum_frames)
            cum_frames += seg_frames

            kind = str(seg.get("kind") or "narration")
            is_hl = kind == "highlight_quote"
            raw_shots = list(seg.get("shots") or [[3.0, 7.0]])
            safe_shots: list[tuple[float, float]] = []
            for s0, s1 in raw_shots:
                a = max(1.0, min(src_dur - 1.5, float(s0)))
                b = max(a + 1.0, min(src_dur - 0.5, float(s1)))
                safe_shots.append((a, b))

            seg_s = seg_frames / TARGET_FPS
            n_sub = max(1, math.ceil(seg_s / eff_max_s))
            if n_sub > seg_frames:
                n_sub = seg_frames
            base_f = seg_frames // n_sub
            rem_f = seg_frames % n_sub
            cfs = [base_f + (1 if j < rem_f else 0) for j in range(n_sub)]

            pool_starts: list[float] = [s[0] for s in safe_shots] or [3.0]
            while len(pool_starts) < n_sub:
                pool_starts.append(min(max(1.0, src_dur - 4.0), pool_starts[-1] + 6.2))

            seg_plans.append({
                "idx_seg": idx_seg,
                "is_hl": is_hl,
                "is_chap_start": is_chap_start,
                "is_chap_end": is_chap_end,
                "n_declared": min(len(safe_shots), n_sub),
                "cfs": cfs,
                "pool_starts": pool_starts[:n_sub],
                "resolved": [0.0] * n_sub,
            })

        # Pass 1: Khóa cứng các shot đã khai báo trong kịch bản trước (0 trôi cảnh, 0 hiệu ứng domino)
        for sp in seg_plans:
            for j in range(sp["n_declared"]):
                cf = sp["cfs"][j]
                if cf <= 0:
                    continue
                span_src = (cf / TARGET_FPS) * 1.16
                st_j = _resolve_non_close_start(
                    sp["pool_starts"][j], span_src, src_dur, alloc_starts, alloc_ivs,
                    min_gap=3.6, fallback_gaps=(2.4, 1.5, 0.55),
                )
                _insert_alloc_sorted(st_j, st_j + span_src, alloc_starts, alloc_ivs)
                sp["resolved"][j] = st_j

        # Pass 2: Điền các sub-cut tổng hợp bổ sung vào khoảng trống quanh cảnh đó (ưu tiên gap >= 3.6s -> 2.4s -> 1.5s -> 0.55s)
        for sp in seg_plans:
            for j in range(sp["n_declared"], len(sp["cfs"])):
                cf = sp["cfs"][j]
                if cf <= 0:
                    continue
                span_src = (cf / TARGET_FPS) * 1.16
                st_j = _resolve_non_close_start(
                    sp["pool_starts"][j], span_src, src_dur, alloc_starts, alloc_ivs,
                    min_gap=3.6, fallback_gaps=(2.4, 1.5, 0.55),
                )
                _insert_alloc_sorted(st_j, st_j + span_src, alloc_starts, alloc_ivs)
                sp["resolved"][j] = st_j

        for sp in seg_plans:
            seg_cuts = [
                {
                    "frames": cf,
                    "src_start": st_j,
                    "is_highlight": sp["is_hl"],
                    "fade_in": False,
                    "fade_out": False,
                }
                for cf, st_j in zip(sp["cfs"], sp["resolved"])
                if cf > 0
            ]
            if len(seg_cuts) >= 2 and sp["idx_seg"] % 2 == 1:
                span_seg = max(c["src_start"] for c in seg_cuts) - min(c["src_start"] for c in seg_cuts)
                if span_seg <= 28.0:
                    starts_rev = [c["src_start"] for c in reversed(seg_cuts)]
                    for c_item, st_r in zip(seg_cuts, starts_rev):
                        c_item["src_start"] = st_r
            if seg_cuts:
                if sp["is_chap_start"]:
                    seg_cuts[0]["fade_in"] = True
                if sp["is_chap_end"]:
                    seg_cuts[-1]["fade_out"] = True
                cuts.extend(seg_cuts)
    else:
        for idx_seg, it in enumerate(placed):
            seg = it["seg"]
            chap = str(seg.get("chapter") or "")
            next_chap = str(placed[idx_seg + 1]["seg"].get("chapter") or "") if idx_seg + 1 < len(placed) else ""
            is_chap_start = (idx_seg == 0) or (chap != prev_chap)
            is_chap_end = (idx_seg == len(placed) - 1) or (next_chap != chap)
            prev_chap = chap

            is_last = idx_seg == len(placed) - 1
            target_cum = total_target_frames if is_last else int(round(it["slot_end"] * TARGET_FPS))
            seg_frames = max(1, target_cum - cum_frames)
            cum_frames += seg_frames

            kind = str(seg.get("kind") or "narration")
            is_hl = kind == "highlight_quote"
            raw_shots = list(seg.get("shots") or [[3.0, 7.0]])
            safe_shots_l: list[tuple[float, float]] = []
            for s0, s1 in raw_shots:
                a = max(1.0, min(src_dur - 1.5, float(s0)))
                b = max(a + 1.0, min(src_dur - 0.5, float(s1)))
                safe_shots_l.append((a, b))

            seg_cuts_l: list[dict[str, Any]] = []
            if is_hl:
                n_q = min(len(safe_shots_l), 2)
                base_f = seg_frames // n_q
                rem_f = seg_frames % n_q
                for j in range(n_q):
                    cf = base_f + (1 if j < rem_f else 0)
                    a, _b = safe_shots_l[j]
                    seg_cuts_l.append({
                        "frames": cf,
                        "src_start": a,
                        "is_highlight": True,
                        "fade_in": False,
                        "fade_out": False,
                    })
            else:
                seg_s = seg_frames / TARGET_FPS
                n_sub = max(1, math.ceil(seg_s / eff_max_s))
                if n_sub > seg_frames:
                    n_sub = seg_frames
                base_f = seg_frames // n_sub
                rem_f = seg_frames % n_sub

                starts: list[float] = []
                if len(safe_shots_l) >= n_sub:
                    starts = [safe_shots_l[j][0] for j in range(n_sub)]
                else:
                    pool_starts_leg: list[float] = []
                    for a, b in safe_shots_l:
                        win_len = b - a
                        if win_len >= 6.5:
                            k_local = max(1, min(n_sub, int(round(win_len / 3.2))))
                            step = win_len / k_local
                            for k in range(k_local):
                                pool_starts_leg.append(a + k * step)
                        else:
                            pool_starts_leg.append(a)
                    while len(pool_starts_leg) < n_sub:
                        last_a = pool_starts_leg[-1]
                        max_b = max(b for _, b in safe_shots_l)
                        next_a = min(last_a + 3.4, max(last_a + 1.5, max_b - 2.0))
                        pool_starts_leg.append(min(src_dur - 4.0, next_a))
                    starts = pool_starts_leg[:n_sub]

                for j in range(n_sub):
                    cf = base_f + (1 if j < rem_f else 0)
                    if cf <= 0:
                        continue
                    seg_cuts_l.append({
                        "frames": cf,
                        "src_start": starts[j],
                        "is_highlight": False,
                        "fade_in": False,
                        "fade_out": False,
                    })

            if seg_cuts_l:
                if is_chap_start:
                    seg_cuts_l[0]["fade_in"] = True
                if is_chap_end:
                    seg_cuts_l[-1]["fade_out"] = True
                cuts.extend(seg_cuts_l)

    out_cursor_f = 0
    for idx_cut, c in enumerate(cuts):
        c["out_start_s"] = out_cursor_f / float(TARGET_FPS)
        if anti_cid:
            c["anti_cid"] = True
            c["alt_zoom"] = False
            c["src_speed"] = _ANTI_CID_SPEEDS[idx_cut % len(_ANTI_CID_SPEEDS)]
            prof = _ANTI_CID_KB_PROFILES[idx_cut % len(_ANTI_CID_KB_PROFILES)]
            c["kb_z0"] = prof["z0"]
            c["kb_z1"] = prof["z1"]
            c["kb_tx0"] = prof["tx0"]
            c["kb_tx1"] = prof["tx1"]
            c["kb_ty0"] = prof["ty0"]
            c["kb_ty1"] = prof["ty1"]
            c["kb_deg"] = prof["deg"]
            c["kb_tint"] = prof["tint"]
        else:
            c["anti_cid"] = False
            c["src_speed"] = 1.0
            c["alt_zoom"] = (idx_cut % 2 == 1 and not c.get("is_highlight"))
        out_cursor_f += int(c["frames"])
    return cuts


def _probe_nvdec(source_video: Path) -> bool:
    """Kiểm tra giải mã phần cứng CUDA NVDEC hoạt động với source_video."""
    try:
        r = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-hwaccel", "cuda", "-ss", "1.0", "-i", str(source_video), "-frames:v", "2", "-f", "null", "-"],
            capture_output=True,
            timeout=10,
            creationflags=_NO_WIN,
        )
        return r.returncode == 0
    except Exception:
        return False


def _probe_h264_nvenc() -> bool:
    try:
        chk = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=640x360:d=0.2", "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True,
            timeout=15,
            creationflags=_NO_WIN,
        )
        return chk.returncode == 0
    except Exception:
        return False


def _resolve_render_backend(requested: str, allow_cpu: bool) -> str:
    """Chọn backend render: auto -> ưu tiên cuda_zerocopy (PyNvVideoCodec + PyTorch CUDA + h264_nvenc), fallback ffmpeg."""
    req = str(requested or "auto").strip().lower()
    if req == "ffmpeg":
        return "ffmpeg"
    if allow_cpu and req == "auto":
        return "ffmpeg"
    has_pynv = False
    has_cuda = False
    try:
        import PyNvVideoCodec as _nvc  # type: ignore  # noqa: F401
        has_pynv = hasattr(_nvc, "SimpleDecoder")
    except Exception:
        has_pynv = False
    try:
        import torch  # type: ignore
        has_cuda = bool(torch.cuda.is_available())
    except Exception:
        has_cuda = False
    if req == "cuda_zerocopy":
        if not (has_pynv and has_cuda):
            raise RuntimeError(f"FATAL: --render-backend cuda_zerocopy requires PyNvVideoCodec + CUDA (pynv={has_pynv}, cuda={has_cuda})")
        if not _probe_h264_nvenc():
            raise RuntimeError("FATAL: h264_nvenc unavailable on GPU for cuda_zerocopy.")
        return "cuda_zerocopy"
    if has_pynv and has_cuda and _probe_h264_nvenc():
        return "cuda_zerocopy"
    return "ffmpeg"


def _auto_render_workers(requested: int, use_nvenc: bool) -> int:
    """Tự động chọn số worker render tối ưu theo VRAM GPU, số CPU core và dòng GPU (1x vs 2x NVENC)."""
    if int(requested) > 0:
        return min(10, int(requested))
    cpu_cores = os.cpu_count() or 4
    if not use_nvenc:
        return max(1, min(4, cpu_cores // 4))
    gpu_name = ""
    vram_mb = 0
    try:
        info = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
            creationflags=_NO_WIN,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in info.split(",")]
        gpu_name = parts[0].lower() if parts else ""
        if len(parts) > 1 and parts[1].isdigit():
            vram_mb = int(parts[1])
    except Exception:
        gpu_name = ""
    dual_tokens = ("4070 ti", "4070s ti", "4080", "4090", "5070 ti", "5080", "5090", "l40", "a5000", "a6000", "4000 ada", "5000 ada", "6000 ada")
    is_dual = ("laptop" not in gpu_name) and any(tok in gpu_name for tok in dual_tokens)
    low_vram = (0 < vram_mb <= 13500)
    if is_dual:
        cap = 4 if low_vram else 6
        return min(cap, max(4, cpu_cores // 2))
    cap = 3 if low_vram else 4
    return min(cap, max(2, cpu_cores // 3))


def _nv12_to_rgb_bt(nv12_u8: Any, src_h: int, src_w: int, src_cs: str, src_range: str, dtype: Any) -> Any:
    """Giải mã NV12 (N, H+H//2, W) CUDA uint8 sang RGB (N, 3, H, W) float [0,1] theo ma trận màu chuẩn (chống ám xanh)."""
    import torch
    import torch.nn.functional as F

    y_p = nv12_u8[:, :src_h, :].to(dtype).unsqueeze(1)  # (N,1,H,W)
    uv = nv12_u8[:, src_h:, :].to(dtype)
    u_s = uv[:, :, 0::2].unsqueeze(1)
    v_s = uv[:, :, 1::2].unsqueeze(1)
    u_p = F.interpolate(u_s, size=(src_h, src_w), mode="bilinear", align_corners=False)
    v_p = F.interpolate(v_s, size=(src_h, src_w), mode="bilinear", align_corners=False)

    is_full = src_range in ("pc", "jpeg", "full")
    if is_full:
        y = y_p / 255.0
        u = (u_p - 128.0) / 255.0
        v = (v_p - 128.0) / 255.0
    else:
        y = (y_p - 16.0) / 219.0
        u = (u_p - 128.0) / 224.0
        v = (v_p - 128.0) / 224.0

    is_bt601 = any(k in src_cs for k in ("601", "bt470", "smpte170"))
    if is_bt601:
        r = y + 1.402000 * v
        g = y - 0.344136 * u - 0.714136 * v
        b = y + 1.772000 * u
    else:
        # ITU-R BT.709
        r = y + 1.574800 * v
        g = y - 0.187324 * u - 0.468124 * v
        b = y + 1.855600 * u
    return torch.clamp(torch.cat([r, g, b], dim=1), 0.0, 1.0)


def _rgb_to_nv12_bt709_tv(rgb: Any, out_h: int, out_w: int) -> Any:
    """Chuyển RGB (N, 3, H, W) [0,1] -> NV12 BT.709 limited range (N, H+H//2, W) uint8 chuẩn YouTube."""
    import torch
    import torch.nn.functional as F

    r = rgb[:, 0:1]
    g = rgb[:, 1:2]
    b = rgb[:, 2:3]
    y = 16.0 + 219.0 * (0.2126 * r + 0.7152 * g + 0.0722 * b)
    u = 128.0 + 224.0 * (-0.114572 * r - 0.385428 * g + 0.500000 * b)
    v = 128.0 + 224.0 * (0.500000 * r - 0.454153 * g - 0.045847 * b)

    uv_h, uv_w = out_h // 2, out_w // 2
    u_sub = F.avg_pool2d(u, kernel_size=2, stride=2)
    v_sub = F.avg_pool2d(v, kernel_size=2, stride=2)

    n = rgb.shape[0]
    nv12 = torch.empty((n, out_h + uv_h, out_w), dtype=torch.uint8, device=rgb.device)
    nv12[:, :out_h, :] = torch.clamp(y.squeeze(1) + 0.5, 16.0, 235.0).to(torch.uint8)
    nv12[:, out_h:, 0::2] = torch.clamp(u_sub.squeeze(1) + 0.5, 16.0, 240.0).to(torch.uint8)
    nv12[:, out_h:, 1::2] = torch.clamp(v_sub.squeeze(1) + 0.5, 16.0, 240.0).to(torch.uint8)
    return nv12


def _cas_sharpen_rgb_luma(rgb: Any, strength: float) -> Any:
    """Áp CAS 0.22 trên độ sáng luma BT.709 để sắc nét đồng đều, không viền màu."""
    if strength <= 0.0:
        return rgb
    import torch
    import torch.nn.functional as F

    y = 0.2126 * rgb[:, 0:1] + 0.7152 * rgb[:, 1:2] + 0.0722 * rgb[:, 2:3]
    p = F.pad(y, (1, 1, 1, 1), mode="replicate")
    top = p[:, :, :-2, 1:-1]
    bot = p[:, :, 2:, 1:-1]
    left = p[:, :, 1:-1, :-2]
    right = p[:, :, 1:-1, 2:]
    mn = torch.minimum(torch.minimum(top, bot), torch.minimum(left, right))
    mn = torch.minimum(mn, y)
    mx = torch.maximum(torch.maximum(top, bot), torch.maximum(left, right))
    mx = torch.maximum(mx, y)
    amp = torch.clamp(torch.minimum(mn, 1.0 - mx) / torch.clamp(mx, min=1e-4), 0.0, 1.0)
    w = -amp * (0.125 + 0.075 * strength)
    y_sharp = torch.clamp((y + w * (top + bot + left + right)) / torch.clamp(1.0 + 4.0 * w, min=1e-4), 0.0, 1.0)
    return torch.clamp(rgb + (y_sharp - y), 0.0, 1.0)


def _run_zerocopy_shard_worker(spec_path: Path, raw_out: Path, done_json: Path, worker_id: int) -> int:
    """Worker độc lập Zero-Copy CUDA: mở DUY NHẤT 1 PyNvVideoCodec.SimpleDecoder + 1 pipe ffmpeg h264_nvenc."""
    import PyNvVideoCodec as nvc  # type: ignore
    import torch
    import torch.nn.functional as F

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    source_video = str(spec["source_video"])
    cuts = spec["cuts"]
    crop_y = int(spec["crop_y"])
    crop_h = int(spec["crop_h"])
    eff_src_h = int(spec["src_h"])
    src_w = int(spec["src_w"])
    src_cs = str(spec.get("color_space") or "bt709")
    src_range = str(spec.get("color_range") or "tv")
    center_w = int(spec["center_w"])
    center_x = int(spec["center_x"])
    wm_path = Path(spec["wm_png"]) if spec.get("wm_png") else None
    wm_w = int(spec.get("wm_w") or 0)
    wm_h = int(spec.get("wm_h") or 0)
    batch_sz = max(1, int(spec.get("decode_batch") or 16))
    expected_frames = sum(int(c["frames"]) for c in cuts)

    device = torch.device("cuda")
    dtype = torch.float16 if torch.cuda.get_device_capability(0)[0] >= 7 else torch.float32

    # Precompute box blur kernel 1D khớp boxblur=7:1 trên nền 160x90
    k_box = torch.full((3, 1, 1, 15), 1.0 / 15.0, device=device, dtype=dtype)
    k_box_v = torch.full((3, 1, 15, 1), 1.0 / 15.0, device=device, dtype=dtype)

    # Precompute edge shadow 28px hai bên khung giữa (không tốn RAM ảnh RGBA 1920x1080)
    edge_w = 28
    ramp_left_keep = (1.0 - torch.linspace(110.0 / 255.0, 0.0, edge_w, device=device, dtype=dtype)).view(1, 1, 1, edge_w)
    ramp_right_keep = (1.0 - torch.linspace(0.0, 110.0 / 255.0, edge_w, device=device, dtype=dtype)).view(1, 1, 1, edge_w)

    # Precompute vignette mềm cho khung giữa (chống Visual Content ID)
    yy_v = torch.linspace(-1.0, 1.0, OUT_H, device=device, dtype=torch.float32).view(1, 1, OUT_H, 1)
    xx_v = torch.linspace(-1.0, 1.0, center_w, device=device, dtype=torch.float32).view(1, 1, 1, center_w)
    vig_fg = torch.clamp(1.0 - 0.095 * (0.5 * (xx_v * xx_v + yy_v * yy_v)), 0.88, 1.0).to(dtype)

    # Preload moving watermark trên GPU
    wm_rgb_t = None
    wm_a_t = None
    x_min = center_x + 18
    x_max = max(x_min + 20, center_x + center_w - wm_w - 18)
    dx = max(1, x_max - x_min)
    sub_top_y = int(round(1265.0 * OUT_H / float(crop_h)))
    y_min = 48
    y_max = max(y_min + 20, sub_top_y - wm_h - 18)
    dy = max(1, y_max - y_min)
    if wm_path is not None and wm_path.is_file() and wm_w > 0 and wm_h > 0:
        wm_arr = np.asarray(Image.open(wm_path).convert("RGBA"), dtype=np.float32) / 255.0
        wm_rgb_t = torch.from_numpy(wm_arr[..., :3]).permute(2, 0, 1).contiguous().to(device=device, dtype=dtype).unsqueeze(0)
        wm_a_t = torch.from_numpy(wm_arr[..., 3:4]).permute(2, 0, 1).contiguous().to(device=device, dtype=dtype).unsqueeze(0)

    crop_w_z = 1038
    crop_h_z = max(2, (int(eff_src_h * 0.96) // 2) * 2)
    zx = max(0, (1080 - crop_w_z) // 2)
    zy = max(0, (eff_src_h - crop_h_z) // 2)

    raw_out.parent.mkdir(parents=True, exist_ok=True)
    enc_cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "nv12",
        "-s", f"{OUT_W}x{OUT_H}", "-r", str(TARGET_FPS),
        "-i", "pipe:0",
        "-aspect", "16:9",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
        "-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19",
        "-b:v", "5000k", "-maxrate", "8000k", "-bf", "0", "-g", "30", "-forced-idr", "1",
        "-pix_fmt", "nv12",
        "-f", "h264", str(raw_out),
    ]

    dec = nvc.SimpleDecoder(source_video, use_device_memory=True, output_color_type=nvc.OutputColorType.NATIVE)
    total_src_frames = len(dec)
    if total_src_frames <= 0:
        raise RuntimeError(f"W{worker_id}: SimpleDecoder returned 0 frames for {source_video}")

    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=8 * 1024 * 1024, creationflags=_NO_WIN)
    assert enc.stdin is not None
    frames_written = 0
    t0 = time.time()
    last_log = t0
    use_batch = hasattr(dec, "get_batch_frames_by_index") and batch_sz > 1

    def _compose_and_write(rgb_src: Any, cut: dict[str, Any], k_start: int) -> int:
        nonlocal frames_written, last_log
        n = int(rgb_src.shape[0])
        dur_s = int(cut["frames"]) / float(TARGET_FPS)

        if cut.get("alt_zoom") and rgb_src.shape[3] >= zx + crop_w_z and rgb_src.shape[2] >= zy + crop_h_z:
            rgb_z = rgb_src[:, :, zy : zy + crop_h_z, zx : zx + crop_w_z]
            rgb_src = F.interpolate(rgb_z, size=(eff_src_h, src_w), mode="bilinear", align_corners=False)

        cropped = rgb_src[:, :, crop_y : crop_y + crop_h, :1080]

        # Nền blur trên GPU (160x90 -> separable boxblur k=15 -> 1920x1080 -> brightness=-0.24, saturation=0.85)
        bg = F.interpolate(cropped, size=(90, 160), mode="bilinear", align_corners=False)
        bg = F.conv2d(F.pad(bg, (7, 7, 0, 0), mode="replicate"), k_box, groups=3)
        bg = F.conv2d(F.pad(bg, (0, 0, 7, 7), mode="replicate"), k_box_v, groups=3)
        bg = F.interpolate(bg, size=(OUT_H, OUT_W), mode="bilinear", align_corners=False)
        bg = torch.clamp(bg - 0.24, 0.0, 1.0)
        bg_l = 0.2126 * bg[:, 0:1] + 0.7152 * bg[:, 1:2] + 0.0722 * bg[:, 2:3]
        canvas = torch.clamp(bg_l + 0.85 * (bg - bg_l), 0.0, 1.0)

        # Khung giữa sắc nét: anti_cid Ken Burns + micro-tilt + tint + vignette (hoặc legacy bicubic)
        if cut.get("anti_cid"):
            denom = float(max(1, int(cut["frames"]) - 1))
            p = torch.arange(k_start, k_start + n, device=device, dtype=torch.float32) / denom
            z0 = float(cut.get("kb_z0", 0.914))
            z1 = float(cut.get("kb_z1", 0.868))
            tx0 = float(cut.get("kb_tx0", 0.0))
            tx1 = float(cut.get("kb_tx1", 0.0))
            ty0 = float(cut.get("kb_ty0", 0.0))
            ty1 = float(cut.get("kb_ty1", 0.0))
            z = z0 + (z1 - z0) * p
            tx = tx0 + (tx1 - tx0) * p
            ty = ty0 + (ty1 - ty0) * p
            rad = float(cut.get("kb_deg") or 0.0) * (math.pi / 180.0)
            ar = float(center_w) / float(OUT_H)
            ca = math.cos(rad)
            sa = math.sin(rad)
            theta = torch.zeros((n, 2, 3), device=device, dtype=torch.float32)
            theta[:, 0, 0] = z * ca
            theta[:, 0, 1] = -z * (sa / ar)
            theta[:, 0, 2] = tx
            theta[:, 1, 0] = z * (sa * ar)
            theta[:, 1, 1] = z * ca
            theta[:, 1, 2] = ty
            grid = F.affine_grid(theta, size=[n, 3, OUT_H, center_w], align_corners=False)
            fg = F.grid_sample(cropped.float(), grid, mode="bilinear", padding_mode="border", align_corners=False).to(dtype)
            fg = torch.clamp(fg, 0.0, 1.0)
            fg = _cas_sharpen_rgb_luma(fg, 0.24)
            fg = torch.clamp((fg - 0.5) * 1.035 + 0.5, 0.0, 1.0)
            fg_l = 0.2126 * fg[:, 0:1] + 0.7152 * fg[:, 1:2] + 0.0722 * fg[:, 2:3]
            fg = torch.clamp(fg_l + 1.05 * (fg - fg_l), 0.0, 1.0)
            tint = float(cut.get("kb_tint") or 0.0) * 0.020
            fg[:, 0:1] = torch.clamp(fg[:, 0:1] * (1.0 + tint), 0.0, 1.0)
            fg[:, 2:3] = torch.clamp(fg[:, 2:3] * (1.0 - tint), 0.0, 1.0)
            fg = fg * vig_fg
            fg[:, :, :, :2] = fg[:, :, :, :2] * 0.92 + 0.068
            fg[:, :, :, -2:] = fg[:, :, :, -2:] * 0.92 + 0.068
        else:
            fg = F.interpolate(cropped.float(), size=(OUT_H, center_w), mode="bicubic", align_corners=False, antialias=True).to(dtype)
            fg = torch.clamp(fg, 0.0, 1.0)
            fg = _cas_sharpen_rgb_luma(fg, 0.22)
            fg = torch.clamp((fg - 0.5) * 1.03 + 0.5, 0.0, 1.0)
            fg_l = 0.2126 * fg[:, 0:1] + 0.7152 * fg[:, 1:2] + 0.0722 * fg[:, 2:3]
            fg = torch.clamp(fg_l + 1.05 * (fg - fg_l), 0.0, 1.0)

        canvas[:, :, :, center_x : center_x + center_w] = fg
        if center_x >= edge_w:
            canvas[:, :, :, center_x - edge_w : center_x] *= ramp_left_keep
        xr = center_x + center_w
        if xr + edge_w <= OUT_W:
            canvas[:, :, :, xr : xr + edge_w] *= ramp_right_keep

        # Watermark chuyển động tam giác liên tục theo out_start_s
        if wm_rgb_t is not None and wm_a_t is not None:
            out_s = float(cut.get("out_start_s") or 0.0)
            for j in range(n):
                t_glob = out_s + (k_start + j) / float(TARGET_FPS)
                wx = int(round(x_min + abs((t_glob * 28.0) % (2.0 * dx) - dx)))
                wy = int(round(y_min + abs((t_glob * 19.0) % (2.0 * dy) - dy)))
                wx = max(0, min(OUT_W - wm_w, wx))
                wy = max(0, min(OUT_H - wm_h, wy))
                roi = canvas[j : j + 1, :, wy : wy + wm_h, wx : wx + wm_w]
                canvas[j : j + 1, :, wy : wy + wm_h, wx : wx + wm_w] = roi * (1.0 - wm_a_t) + wm_rgb_t * wm_a_t

        # Fade 0.20s đầu/cuối Hồi
        if (cut.get("fade_in") or cut.get("fade_out")) and dur_s >= 0.45:
            gains: list[float] = []
            for j in range(n):
                t_loc = (k_start + j) / float(TARGET_FPS)
                g_f = 1.0
                if cut.get("fade_in") and t_loc < 0.20:
                    g_f = min(g_f, max(0.0, t_loc / 0.20))
                if cut.get("fade_out"):
                    st_fo = max(0.05, dur_s - 0.20)
                    if t_loc >= st_fo:
                        g_f = min(g_f, max(0.0, (dur_s - t_loc) / 0.20))
                gains.append(g_f)
            if any(g < 0.999 for g in gains):
                g_t = torch.tensor(gains, device=device, dtype=dtype).view(n, 1, 1, 1)
                canvas *= g_t

        nv12_out = _rgb_to_nv12_bt709_tv(canvas, OUT_H, OUT_W)
        enc.stdin.write(nv12_out.cpu().numpy().tobytes())
        frames_written += n
        now = time.time()
        if now - last_log >= 15.0 or frames_written == expected_frames:
            fps_c = frames_written / max(1e-3, now - t0)
            print(f"[ZC-W{worker_id}] {frames_written}/{expected_frames} frames ({fps_c:.1f} fps)", flush=True)
            last_log = now
        return n

    try:
        with torch.inference_mode():
            for cut in cuts:
                c_frames = int(cut["frames"])
                start_idx = max(0, int(round(float(cut["src_start"]) * TARGET_FPS)))
                src_speed = float(cut.get("src_speed") or 1.0)
                idx_all = [min(total_src_frames - 1, start_idx + int(round(k * src_speed))) for k in range(c_frames)]
                pos = 0
                while pos < c_frames:
                    chunk_idx = idx_all[pos : pos + batch_sz]
                    decoded_tensors = None
                    if use_batch:
                        try:
                            raw_b = dec.get_batch_frames_by_index(chunk_idx)
                            if len(raw_b) == len(chunk_idx):
                                decoded_tensors = [torch.from_dlpack(fr).clone() for fr in raw_b]
                            else:
                                use_batch = False
                        except Exception as exc:
                            print(f"[ZC-W{worker_id}] batch decode fallback to single ({exc})", flush=True)
                            use_batch = False
                    if decoded_tensors is None:
                        decoded_tensors = [torch.from_dlpack(dec[i]).clone() for i in chunk_idx]
                    nv12_batch = torch.stack(decoded_tensors, dim=0)
                    rgb_batch = _nv12_to_rgb_bt(nv12_batch, eff_src_h, src_w, src_cs, src_range, dtype)
                    _compose_and_write(rgb_batch, cut, pos)
                    pos += len(chunk_idx)
    finally:
        del dec
        if enc.stdin and not enc.stdin.closed:
            enc.stdin.close()
        err_bytes = enc.stderr.read() if enc.stderr else b""
        rc_enc = enc.wait()
        if rc_enc != 0:
            raise RuntimeError(f"ZC-W{worker_id} h264_nvenc pipe failed rc={rc_enc}: {err_bytes.decode('utf-8', 'replace')[:300]}")

    done_json.write_text(json.dumps({"worker_id": worker_id, "frames": frames_written}), encoding="utf-8")
    return 0


def _render_cuts_zerocopy(
    cuts: list[dict[str, Any]],
    source_video: Path,
    crop_y: int,
    crop_h: int,
    watermark_path: Path | None,
    audio_m4a: Path,
    out_mp4: Path,
    workers: int,
    src_info: dict[str, Any],
) -> dict[str, Any]:
    """Điều phối shard tuần tự lớn trên GPU: chỉ mở 1 SimpleDecoder + 1 pipe h264_nvenc mỗi worker."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="review_zc_"))
    procs: list[tuple[int, int, Path, Path, subprocess.Popen]] = []
    try:
        center_w, center_x = compute_center_box(crop_h)
        wm_png: str = ""
        wm_w = wm_h = 0
        if watermark_path is not None and watermark_path.is_file():
            p_wm, wm_w, wm_h = build_moving_watermark(watermark_path, tmp_dir / "moving_wm.png", target_w=96, opacity=0.15)
            wm_png = str(p_wm)

        eff_workers = _auto_render_workers(workers, use_nvenc=True)
        # Chia cắt thành shard tuần tự cân bằng số frame (không bao giờ tách đôi 1 cut)
        total_f_all = sum(int(c["frames"]) for c in cuts)
        eff_workers = max(1, min(eff_workers, len(cuts)))
        shards: list[list[dict[str, Any]]] = []
        target_per_shard = max(1, math.ceil(total_f_all / eff_workers))
        cur_shard: list[dict[str, Any]] = []
        cur_f = 0
        for c in cuts:
            if cur_shard and len(shards) + 1 < eff_workers and cur_f >= target_per_shard:
                shards.append(cur_shard)
                cur_shard = []
                cur_f = 0
            cur_shard.append(c)
            cur_f += int(c["frames"])
        if cur_shard:
            shards.append(cur_shard)

        print(
            f"[RENDER-ZC] {len(cuts)} cuts ({total_f_all} frames) | backend=cuda_zerocopy | shards={len(shards)} "
            f"(1 SimpleDecoder + 1 h264_nvenc pipe/worker) | center={center_w}x{OUT_H}@x={center_x} "
            f"| src_cs={src_info.get('color_space')}/{src_info.get('color_range')}",
            flush=True,
        )

        t_ren = time.time()
        for wid, sh_cuts in enumerate(shards):
            sh_frames = sum(int(c["frames"]) for c in sh_cuts)
            spec_p = tmp_dir / f"shard_{wid:02d}.json"
            raw_p = tmp_dir / f"shard_{wid:02d}.h264"
            done_p = tmp_dir / f"shard_{wid:02d}.done.json"
            spec = {
                "source_video": str(source_video),
                "cuts": sh_cuts,
                "crop_y": int(crop_y),
                "crop_h": int(crop_h),
                "src_h": int(src_info.get("height") or (crop_y + crop_h)),
                "src_w": int(src_info.get("width") or 1080),
                "color_space": str(src_info.get("color_space") or "bt709"),
                "color_range": str(src_info.get("color_range") or "tv"),
                "center_w": center_w,
                "center_x": center_x,
                "wm_png": wm_png,
                "wm_w": wm_w,
                "wm_h": wm_h,
                "decode_batch": 16,
            }
            spec_p.write_text(json.dumps(spec), encoding="utf-8")
            proc = subprocess.Popen(
                [
                    sys.executable, "-u", str(Path(__file__).resolve()),
                    "--_zc-shard-spec", str(spec_p),
                    "--_zc-raw-out", str(raw_p),
                    "--_zc-done-json", str(done_p),
                    "--_zc-worker-id", str(wid),
                ],
                creationflags=_NO_WIN,
            )
            procs.append((wid, sh_frames, raw_p, done_p, proc))

        errs: list[str] = []
        tot_got = 0
        for wid, sh_frames, raw_p, done_p, proc in procs:
            rc = proc.wait()
            if rc != 0:
                errs.append(f"W{wid} rc={rc}")
                continue
            if not raw_p.is_file() or raw_p.stat().st_size == 0 or not done_p.is_file():
                errs.append(f"W{wid} missing output")
                continue
            got_f = int(json.loads(done_p.read_text(encoding="utf-8")).get("frames", 0))
            if got_f != sh_frames:
                errs.append(f"W{wid} frames {got_f} != {sh_frames}")
            tot_got += got_f

        if errs or tot_got != total_f_all:
            raise RuntimeError(f"Zero-Copy shard render failed ({'; '.join(errs)}; frames={tot_got}/{total_f_all})")

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        mux_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "h264", "-r", str(TARGET_FPS), "-i", "pipe:0",
            "-i", str(audio_m4a),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "copy",
            "-aspect", "16:9",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        mux = subprocess.Popen(mux_cmd, stdin=subprocess.PIPE, bufsize=8 * 1024 * 1024, creationflags=_NO_WIN)
        assert mux.stdin is not None
        try:
            for _, _, raw_p, _, _ in procs:
                with open(raw_p, "rb") as rf:
                    shutil.copyfileobj(rf, mux.stdin, length=4 * 1024 * 1024)
        finally:
            if not mux.stdin.closed:
                mux.stdin.close()
            rc_mux = mux.wait()
            if rc_mux != 0:
                raise RuntimeError(f"Final ZC mux failed rc={rc_mux}")

        dt_r = time.time() - t_ren
        print(f"[RENDER-ZC-DONE] {tot_got} frames in {dt_r:.1f}s ({tot_got/max(1e-3,dt_r):.1f} fps)", flush=True)
        return {
            "total_cuts": len(cuts),
            "total_frames": tot_got,
            "render_seconds": round(dt_r, 2),
            "render_backend": "cuda_zerocopy",
        }
    finally:
        for _, _, _, _, proc in procs:
            if proc.poll() is None:
                proc.terminate()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def render_cuts_and_mux(
    cuts: list[dict[str, Any]],
    source_video: Path,
    crop_y: int,
    crop_h: int,
    watermark_path: Path | None,
    audio_m4a: Path,
    out_mp4: Path,
    workers: int,
    allow_cpu: bool,
    batch_cuts: int = 18,
    src_h: int | None = None,
) -> dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="review_v3_"))
    try:
        center_w, center_x = compute_center_box(crop_h)
        overlay_png = build_clean_overlay(None, tmp_dir / "clean_overlay.png", center_x, center_w, crop_h, draw_static_wm=False)
        wm_info: tuple[Path, int, int] | None = None
        if watermark_path is not None and watermark_path.is_file():
            wm_info = build_moving_watermark(watermark_path, tmp_dir / "moving_wm.png", target_w=96, opacity=0.15)
            wm_png, wm_w, wm_h = wm_info
            x_min = center_x + 18
            x_max = max(x_min + 20, center_x + center_w - wm_w - 18)
            dx = max(1, x_max - x_min)
            sub_top_y = int(round(1265.0 * OUT_H / float(crop_h)))
            y_min = 48
            y_max = max(y_min + 20, sub_top_y - wm_h - 18)
            dy = max(1, y_max - y_min)

        use_nvenc = False
        if not allow_cpu:
            use_nvenc = _probe_h264_nvenc()
        if not use_nvenc and not allow_cpu:
            raise RuntimeError("FATAL: h264_nvenc unavailable on GPU.")

        use_nvdec = _probe_nvdec(source_video) if use_nvenc else False
        eff_workers = _auto_render_workers(workers, use_nvenc)
        cpu_cores = os.cpu_count() or 4
        per_w_threads = max(2, min(4, cpu_cores // max(1, eff_workers)))
        eff_batch = max(1, int(batch_cuts))

        chunks_dir = tmp_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"[RENDER] {len(cuts)} cuts | center={center_w}x{OUT_H}@x={center_x} | moving_wm={wm_info is not None} "
            f"| clean 16:9 SAR 1:1 | encoder={'h264_nvenc' if use_nvenc else 'libx264'} | nvdec={use_nvdec} "
            f"| workers={eff_workers} | batch_cuts={eff_batch}",
            flush=True,
        )

        eff_src_h = int(src_h) if (src_h is not None and int(src_h) > 0) else (crop_y + crop_h)
        crop_w_z = 1038
        crop_h_z = max(2, (int(eff_src_h * 0.96) // 2) * 2)
        zx = max(0, (1080 - crop_w_z) // 2)
        zy = max(0, (eff_src_h - crop_h_z) // 2)

        def _cut_src_fx(cut: dict[str, Any]) -> tuple[float, str]:
            dur_s_c = int(cut["frames"]) / TARGET_FPS
            spd = float(cut.get("src_speed") or 1.0)
            read_dur_s = dur_s_c * spd + 0.85
            if cut.get("anti_cid"):
                zm = 0.5 * (float(cut.get("kb_z0", 0.89)) + float(cut.get("kb_z1", 0.89)))
                txm = 0.5 * (float(cut.get("kb_tx0", 0.0)) + float(cut.get("kb_tx1", 0.0)))
                tym = 0.5 * (float(cut.get("kb_ty0", 0.0)) + float(cut.get("kb_ty1", 0.0)))
                cw_c = max(2, int(round(1080 * zm)) // 2 * 2)
                ch_c = max(2, int(round(eff_src_h * zm)) // 2 * 2)
                cx_c = max(0, min(1080 - cw_c, int(round((1080 - cw_c) * 0.5 + txm * 540.0))))
                cy_c = max(0, min(eff_src_h - ch_c, int(round((eff_src_h - ch_c) * 0.5 + tym * (eff_src_h * 0.5)))))
                rs = round(float(cut.get("kb_tint", 0.0)) * 0.020, 4)
                chain = (
                    f"setpts=PTS/{spd:.4f},fps={TARGET_FPS},format=yuv420p,"
                    f"tpad=stop_mode=clone:stop_duration=2.5,trim=end_frame={cut['frames']},setpts=PTS-STARTPTS,"
                    f"crop={cw_c}:{ch_c}:{cx_c}:{cy_c},scale=1080:{eff_src_h}:flags=bilinear,"
                    f"colorbalance=rs={rs}:bs={-rs},vignette=PI/7,setsar=1"
                )
                return read_dur_s, chain
            zoom_tail = (
                f",crop={crop_w_z}:{crop_h_z}:{zx}:{zy},scale=1080:{eff_src_h}:flags=bilinear,setsar=1"
                if bool(cut.get("alt_zoom"))
                else ",setsar=1"
            )
            chain = (
                f"fps={TARGET_FPS},setpts=PTS-STARTPTS,format=yuv420p,"
                f"tpad=stop_mode=clone:stop_duration=2.0,trim=end_frame={cut['frames']},setpts=PTS-STARTPTS{zoom_tail}"
            )
            return dur_s_c + 0.80, chain

        def _enc_flags(force_cpu: bool = False) -> list[str]:
            if use_nvenc and not force_cpu:
                return ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "19", "-b:v", "5000k", "-maxrate", "8000k", "-bf", "0", "-g", "30", "-forced-idr", "1"]
            return ["-c:v", "libx264", "-preset", "fast", "-crf", "18", "-bf", "0", "-g", "30"]

        def _compose_filter(src_label: str, out_s: float, tail_fx: str, idx_ov: int, idx_wm: int) -> str:
            base_chain = (
                f"[{src_label}]format=yuv420p,crop=1080:{crop_h}:0:{crop_y},split=2[bg][fg];"
                f"[bg]scale=160:90:flags=fast_bilinear,boxblur=7:1,scale={OUT_W}:{OUT_H}:flags=fast_bilinear,eq=brightness=-0.24:saturation=0.85[bg2];"
                f"[fg]scale={center_w}:{OUT_H}:flags=lanczos,cas=0.22,eq=contrast=1.03:saturation=1.05[fg2];"
                f"[bg2][fg2]overlay={center_x}:0[base];"
                f"[base][{idx_ov}:v]overlay=0:0:eof_action=repeat:shortest=1"
            )
            if wm_info is not None:
                wm_expr_x = f"{x_min}+abs(mod((t+{out_s:.4f})*28.0\\,{2*dx})-{dx})"
                wm_expr_y = f"{y_min}+abs(mod((t+{out_s:.4f})*19.0\\,{2*dy})-{dy})"
                return f"{base_chain}[base2];[base2][{idx_wm}:v]overlay=x='{wm_expr_x}':y='{wm_expr_y}':eof_action=repeat:shortest=1,{tail_fx}[outv]"
            return f"{base_chain},{tail_fx}[outv]"

        def _render_one(idx_cut: int, cut: dict[str, Any], force_cpu: bool = False) -> Path:
            out_h264 = chunks_dir / f"chunk_{idx_cut:04d}.h264"
            dur_s = cut["frames"] / TARGET_FPS
            fade_filters: list[str] = ["setsar=1"]
            if cut.get("fade_in") and dur_s >= 0.45:
                fade_filters.append("fade=t=in:st=0:d=0.20")
            if cut.get("fade_out") and dur_s >= 0.45:
                fade_filters.append(f"fade=t=out:st={max(0.05, dur_s - 0.20):.3f}:d=0.20")
            tail_fx = ",".join(fade_filters)

            hw_in = ["-hwaccel", "cuda"] if (use_nvdec and not force_cpu) else []
            out_s = float(cut.get("out_start_s") or 0.0)
            read_dur_s, src_chain = _cut_src_fx(cut)
            fcomplex = (
                f"[0:v]{src_chain}[raw];"
                + _compose_filter("raw", out_s, tail_fx, 1, 2)
            )
            extra_wm_in = ["-framerate", str(TARGET_FPS), "-loop", "1", "-i", str(wm_info[0])] if wm_info is not None else []
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                *hw_in,
                "-ss", f"{cut['src_start']:.3f}",
                "-t", f"{read_dur_s:.3f}",
                "-i", str(source_video),
                "-framerate", str(TARGET_FPS), "-loop", "1", "-i", str(overlay_png),
                *extra_wm_in,
                "-threads", str(per_w_threads),
                "-filter_complex_threads", str(per_w_threads),
                "-filter_complex", fcomplex,
                "-map", "[outv]",
                "-frames:v", str(cut["frames"]),
                "-r", str(TARGET_FPS),
                "-aspect", "16:9",
                *_enc_flags(force_cpu=force_cpu),
                "-pix_fmt", "yuv420p",
                "-f", "h264",
                str(out_h264),
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, creationflags=_NO_WIN)
            if r.returncode != 0:
                raise RuntimeError(f"Cut {idx_cut} failed: {r.stderr.strip()[:250]}")
            return out_h264

        def _render_batch(batch_idx: int, b_cuts: list[dict[str, Any]]) -> Path:
            if len(b_cuts) == 1:
                return _render_one(batch_idx * 10000, b_cuts[0])
            out_h264 = chunks_dir / f"batch_{batch_idx:04d}.h264"
            k_cuts = len(b_cuts)
            tot_frames = sum(int(c["frames"]) for c in b_cuts)
            tot_dur_s = tot_frames / TARGET_FPS
            batch_out_s = float(b_cuts[0].get("out_start_s") or 0.0)

            fade_filters: list[str] = ["setsar=1"]
            if b_cuts[0].get("fade_in") and (int(b_cuts[0]["frames"]) / TARGET_FPS) >= 0.45:
                fade_filters.append("fade=t=in:st=0:d=0.20")
            if b_cuts[-1].get("fade_out") and (int(b_cuts[-1]["frames"]) / TARGET_FPS) >= 0.45:
                fade_filters.append(f"fade=t=out:st={max(0.05, tot_dur_s - 0.20):.3f}:d=0.20")
            tail_fx = ",".join(fade_filters)

            hw_in = ["-hwaccel", "cuda"] if use_nvdec else []
            in_args: list[str] = []
            branch_filters: list[str] = []
            concat_in: list[str] = []
            for j, c in enumerate(b_cuts):
                read_dur_j, src_chain_j = _cut_src_fx(c)
                in_args.extend([*hw_in, "-ss", f"{c['src_start']:.3f}", "-t", f"{read_dur_j:.3f}", "-i", str(source_video)])
                branch_filters.append(f"[{j}:v]{src_chain_j}[v{j}]")
                concat_in.append(f"[v{j}]")

            fcomplex = (
                ";".join(branch_filters)
                + f";{''.join(concat_in)}concat=n={k_cuts}:v=1:a=0[raw];"
                + _compose_filter("raw", batch_out_s, tail_fx, k_cuts, k_cuts + 1)
            )
            extra_wm_in = ["-framerate", str(TARGET_FPS), "-loop", "1", "-i", str(wm_info[0])] if wm_info is not None else []
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                *in_args,
                "-framerate", str(TARGET_FPS), "-loop", "1", "-i", str(overlay_png),
                *extra_wm_in,
                "-threads", str(per_w_threads),
                "-filter_complex_threads", str(per_w_threads),
                "-filter_complex", fcomplex,
                "-map", "[outv]",
                "-frames:v", str(tot_frames),
                "-r", str(TARGET_FPS),
                "-aspect", "16:9",
                *_enc_flags(force_cpu=False),
                "-pix_fmt", "yuv420p",
                "-f", "h264",
                str(out_h264),
            ]
            r = subprocess.run(cmd, capture_output=True, text=True, creationflags=_NO_WIN)
            if r.returncode != 0:
                raise RuntimeError(f"Batch {batch_idx} failed: {r.stderr.strip()[:250]}")
            return out_h264

        # Chia lô theo eff_batch và tự ngắt lô tại ranh giới fade_in / fade_out của chapter
        batches: list[list[tuple[int, dict[str, Any]]]] = []
        cur_b: list[tuple[int, dict[str, Any]]] = []
        for idx_c, c in enumerate(cuts):
            if cur_b and (c.get("fade_in") or len(cur_b) >= eff_batch):
                batches.append(cur_b)
                cur_b = []
            cur_b.append((idx_c, c))
            if c.get("fade_out"):
                batches.append(cur_b)
                cur_b = []
        if cur_b:
            batches.append(cur_b)

        t_ren = time.time()
        done_batch_files: dict[int, Path] = {}
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {pool.submit(_render_batch, b_i, [c for _, c in b_items]): b_i for b_i, b_items in enumerate(batches)}
            done_cuts_cnt = 0
            next_log = 30
            for fut in as_completed(futs):
                b_i = futs[fut]
                b_items = batches[b_i]
                try:
                    done_batch_files[b_i] = fut.result()
                except Exception as exc:
                    print(f"[RETRY-BATCH] Batch {b_i} falling back to sequential cuts ({exc})", flush=True)
                    fallback_out = chunks_dir / f"batch_{b_i:04d}_fb.h264"
                    with open(fallback_out, "wb") as wf:
                        for orig_idx, orig_cut in b_items:
                            try:
                                seg_p = _render_one(orig_idx, orig_cut, force_cpu=False)
                            except Exception:
                                seg_p = _render_one(orig_idx, orig_cut, force_cpu=(not use_nvenc))
                            with open(seg_p, "rb") as rf:
                                shutil.copyfileobj(rf, wf, length=1024 * 1024)
                    done_batch_files[b_i] = fallback_out
                done_cuts_cnt += len(b_items)
                if done_cuts_cnt >= next_log or done_cuts_cnt == len(cuts):
                    print(f"[RENDER-PROG] {done_cuts_cnt}/{len(cuts)} cuts ({time.time() - t_ren:.1f}s)", flush=True)
                    while next_log <= done_cuts_cnt:
                        next_log += 30

        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        mux_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
            "-f", "h264", "-r", str(TARGET_FPS), "-i", "pipe:0",
            "-i", str(audio_m4a),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "copy",
            "-aspect", "16:9",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        mux = subprocess.Popen(mux_cmd, stdin=subprocess.PIPE, bufsize=8 * 1024 * 1024, creationflags=_NO_WIN)
        assert mux.stdin is not None
        try:
            for b_i in range(len(batches)):
                with open(done_batch_files[b_i], "rb") as rf:
                    shutil.copyfileobj(rf, mux.stdin, length=4 * 1024 * 1024)
        finally:
            if not mux.stdin.closed:
                mux.stdin.close()
            rc_mux = mux.wait()
            if rc_mux != 0:
                raise RuntimeError(f"Final mux failed rc={rc_mux}")

        dt_r = time.time() - t_ren
        tot_f = sum(c["frames"] for c in cuts)
        print(f"[RENDER-DONE] {tot_f} frames in {dt_r:.1f}s ({tot_f/max(1e-3,dt_r):.1f} fps)", flush=True)
        return {
            "total_cuts": len(cuts),
            "total_frames": tot_f,
            "render_seconds": round(dt_r, 2),
            "render_backend": "ffmpeg",
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def run_output_qc(out_mp4: Path, final_info: dict[str, Any]) -> dict[str, Any]:
    """QC tự động ngay trên GPU trước khi hủy máy: A/V sync, SAR/1080p, khoảng lặng >=4.5s, ám xanh cánh phải."""
    errors: list[str] = []
    width = int(final_info.get("width") or 0)
    height = int(final_info.get("height") or 0)
    sar = str(final_info.get("sar") or "")
    v_dur = float(final_info.get("video_duration") or final_info.get("duration") or 0.0)
    a_dur = float(final_info.get("audio_duration") or final_info.get("duration") or 0.0)
    dur = float(final_info.get("duration") or max(v_dur, a_dur))
    av_diff_s = abs(v_dur - a_dur)

    if width != OUT_W or height != OUT_H:
        errors.append(f"Resolution {width}x{height} != {OUT_W}x{OUT_H}")
    if sar != "1:1":
        errors.append(f"SAR {sar} != 1:1")
    if av_diff_s > 0.05:
        errors.append(f"AV_DIFF {av_diff_s:.3f}s > 0.05s (video={v_dur:.3f}s, audio={a_dur:.3f}s)")

    # silencedetect >= 4.5s ở -35dB
    long_silences: list[dict[str, float]] = []
    sil_res = subprocess.run(
        ["ffmpeg", "-hide_banner", "-v", "info", "-i", str(out_mp4), "-af", "silencedetect=n=-35dB:d=4.5", "-f", "null", "-"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
        creationflags=_NO_WIN,
    )
    if sil_res.returncode != 0:
        errors.append(f"silencedetect failed rc={sil_res.returncode}")
    else:
        cur_start: float | None = None
        for ln in (sil_res.stderr or "").splitlines():
            m_st = re.search(r"silence_start:\s*([0-9.]+)", ln)
            if m_st:
                cur_start = float(m_st.group(1))
            m_du = re.search(r"silence_duration:\s*([0-9.]+)", ln)
            if m_du:
                s_dur = float(m_du.group(1))
                long_silences.append({"start_s": round(cur_start or 0.0, 2), "duration_s": round(s_dur, 2)})
                cur_start = None
        if long_silences:
            errors.append(f"Found {len(long_silences)} silence gap(s) >= 4.5s: {long_silences[:5]}")

    # Kiểm tra màu cánh blur bên phải (x >= 1370) trên 2 khung hình mẫu: chống ám xanh lá NVDEC/filter
    sample_times = [round(min(30.0, dur * 0.2), 2), round(min(600.0, dur * 0.7), 2)]
    wing_samples: list[dict[str, Any]] = []
    for ts in sample_times:
        if dur <= 0.2:
            continue
        ts_c = max(0.0, min(dur - 0.1, ts))
        raw_rgb = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-ss", f"{ts_c:.2f}", "-i", str(out_mp4),
                "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
            ],
            capture_output=True,
            timeout=30,
            creationflags=_NO_WIN,
        )
        expected_bytes = width * height * 3
        if raw_rgb.returncode != 0 or len(raw_rgb.stdout) < expected_bytes or width < 1400 or height <= 0:
            errors.append(f"Failed sampling RGB frame at t={ts_c:.2f}s for green-cast QC")
            continue
        arr = np.frombuffer(raw_rgb.stdout[:expected_bytes], dtype=np.uint8).reshape(height, width, 3)
        right_wing = arr[:, 1370:, :].astype(np.float32)
        mean_r = float(right_wing[..., 0].mean())
        mean_g = float(right_wing[..., 1].mean())
        mean_b = float(right_wing[..., 2].mean())
        g_minus_r = mean_g - mean_r
        wing_samples.append({
            "t_s": ts_c,
            "mean_r": round(mean_r, 2),
            "mean_g": round(mean_g, 2),
            "mean_b": round(mean_b, 2),
            "g_minus_r": round(g_minus_r, 2),
        })
        if g_minus_r >= 15.0:
            errors.append(f"Green cast on right blur wing at t={ts_c:.2f}s (mean_G-mean_R={g_minus_r:.2f} >= 15)")

    return {
        "passed": len(errors) == 0,
        "width": width,
        "height": height,
        "sar": sar,
        "video_dur_s": round(v_dur, 3),
        "audio_dur_s": round(a_dur, 3),
        "av_diff_s": round(av_diff_s, 3),
        "long_silences": long_silences,
        "wing_samples": wing_samples,
        "errors": errors,
    }


_META_ACT_RE = re.compile(
    r"\b(?:mở\s+đầu\s+hồi|mở\s+màn\s+hồi|sang\s+hồi|kết\s+thúc\s+hồi"
    r"|hồi\s+(?:[1-9]\d*|một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín|mười)"
    r"|chương\s+(?:[1-9]\d*|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười))\b",
    flags=re.IGNORECASE,
)
_THOUSANDS_DOT_RE = re.compile(r"\b\d{1,3}(?:\.\d{3})+\b")
_INTRO_SLANG_RE = re.compile(r"\b(?:các\s+con\s+vợ|mấy\s+ní)\b", flags=re.IGNORECASE)


def _parse_zh_srt_intervals(srt_path: Path) -> list[tuple[float, float]]:
    if not srt_path.is_file():
        return []
    txt = srt_path.read_text(encoding="utf-8-sig", errors="ignore").replace("\r\n", "\n")
    ivs: list[tuple[float, float]] = []
    for blk in re.split(r"\n{2,}", txt.strip()):
        m = re.search(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", blk)
        if m:
            g = [int(x) for x in m.groups()]
            t0 = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000.0
            t1 = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000.0
            if t1 >= t0:
                ivs.append((t0, t1))
    return ivs


def _auto_find_part_srt_and_dur(script_json_path: Path) -> tuple[list[tuple[float, float]], float, bool]:
    """Tự động tìm zh_hardsub_raw.srt & thời lượng thực của phần phim tương ứng để chống lệch cảnh."""
    parent_name = script_json_path.parent.name
    is_partial_test = "TEST" in parent_name.upper()
    m_p = re.match(r"^REVIEW_(P\d+)", parent_name, flags=re.IGNORECASE)
    if not m_p:
        return [], 0.0, is_partial_test
    part_tag = m_p.group(1).upper()
    series_dir = script_json_path.parent.parent
    zh_srt = series_dir / part_tag / "02_buoc3_hardsub_va_am_thanh" / "zh_hardsub_raw.srt"
    norm_rep = series_dir / part_tag / "00_buoc1_chuan_hoa" / "norm_report.json"
    ivs = _parse_zh_srt_intervals(zh_srt)
    norm_dur = 0.0
    if norm_rep.is_file():
        try:
            nd = json.loads(norm_rep.read_text(encoding="utf-8"))
            cand = float(nd.get("video_duration_s") or nd.get("audio_duration_s") or 0.0)
            if cand <= 60.0:
                cand = float(((nd.get("before") or {}).get("format") or {}).get("duration") or 0.0)
            if cand > 60.0:
                norm_dur = cand
        except Exception:
            pass
    srt_end = ivs[-1][1] if ivs else 0.0
    eff_dur = max(norm_dur, srt_end + 300.0) if srt_end > 0.0 else norm_dur
    return ivs, eff_dur, is_partial_test


def validate_script_json(
    script_data: dict[str, Any],
    src_dur: float = 14400.0,
    allow_legacy_act_labels: bool = False,
    allow_legacy_shots: bool | None = None,
    zh_srt_intervals: list[tuple[float, float]] | None = None,
    is_partial_test: bool = False,
) -> dict[str, Any]:
    """Kiểm định kịch bản: đủ từ, câu đơn gọn <=27 từ / <=135 ký tự, ngắt phẩy hơi thở, số chữ, sạch 10 câu đầu, 0 shot trùng, chống rải đều & chống lệch mốc SRT."""
    eff_allow_legacy_shots = allow_legacy_act_labels if allow_legacy_shots is None else allow_legacy_shots
    segs = script_data["segments"]
    words = sum(len(str(s["text_vi"]).split()) for s in segs)
    pauses = sum(float(s.get("pause_after_s", 0.30)) for s in segs)
    used_intervals: list[tuple[int, float, float]] = []
    short_coverage: list[int] = []
    bad_tts_segs: list[str] = []
    meta_act_ref_segs: list[int] = []
    unpunctuated_long_segs: list[str] = []
    thousands_dot_segs: list[str] = []
    intro_slang_segs: list[str] = []
    long_highlight_segs: list[str] = []

    for idx_seg, s in enumerate(segs):
        sid = int(s["id"])
        txt = str(s["text_vi"]).strip()
        w_cnt = len(txt.split())
        if w_cnt > 27 or len(txt) > 135:
            bad_tts_segs.append(f"#{sid}:len={len(txt)},words={w_cnt}")
        # Kiểm tra dấu ngắt câu giữa chừng (cho phép dấu phẩy và tối đa 1 câu phản ứng ngắn bên trong <=27 từ / <=135 ký tự)
        body = txt[:-1] if len(txt) > 1 else ""
        if re.search(r"[;:—]", body) or len(re.findall(r"[.!?]", body)) > 1:
            bad_tts_segs.append(f"#{sid}:mid_punct")
        if _META_ACT_RE.search(txt):
            meta_act_ref_segs.append(sid)

        # Mục 1.1: Chặn câu >= 18 từ không có dấu phẩy ',' hoặc có vế liên tiếp > 16 từ không ngắt phẩy
        if w_cnt >= 18 and "," not in txt:
            unpunctuated_long_segs.append(f"#{sid}:no_comma({w_cnt}w)")
        else:
            clauses = [c.strip() for c in re.split(r"[,!?;:.—]+", txt) if c.strip()]
            longest_cl = max((len(c.split()) for c in clauses), default=0)
            if longest_cl > 16:
                unpunctuated_long_segs.append(f"#{sid}:clause({longest_cl}w)")

        # Mục 1.2: Chặn số hàng nghìn viết dấu chấm kiểu 2.000 / 10.000
        m_num = _THOUSANDS_DOT_RE.findall(txt)
        if m_num:
            thousands_dot_segs.append(f"#{sid}:{m_num}")

        # Mục 1.3: Chặn từ lóng ("các con vợ", "mấy ní") trong 10 segment đầu tiên
        if idx_seg < 10:
            m_sl = _INTRO_SLANG_RE.findall(txt)
            if m_sl:
                intro_slang_segs.append(f"#{sid}:{m_sl}")

        shots = s.get("shots") or []
        assert len(shots) >= 1, f"Seg #{sid} thiếu shots"
        for a, b in shots:
            a_f, b_f = float(a), float(b)
            assert 1.0 <= a_f < b_f <= src_dur, f"Seg #{sid} shot ngoài biên: {[a_f, b_f]}"
            for prev_id, pa, pb in used_intervals:
                overlap = min(b_f, pb) - max(a_f, pa)
                if overlap > 0.2:
                    raise AssertionError(f"Shot trùng/chồng lấn giữa seg #{prev_id} [{pa},{pb}] và seg #{sid} [{a_f},{b_f}]")
            used_intervals.append((sid, a_f, b_f))
            if s.get("kind") == "highlight_quote" and (b_f - a_f) > 6.5:
                long_highlight_segs.append(f"#{sid}({b_f - a_f:.2f}s)")

        est_dur = w_cnt / 4.5 + float(s.get("pause_after_s", 0.30))
        need_sub = 1 if s.get("kind") == "highlight_quote" else max(1, math.ceil(est_dur / 2.80))
        if s.get("kind") != "highlight_quote" and len(shots) < need_sub:
            max_span = max(float(b) - float(a) for a, b in shots)
            if max_span < need_sub * 2.8:
                short_coverage.append(sid)

    close_shot_gaps: list[str] = []
    dense_shot_chains: list[str] = []
    if used_intervals:
        sorted_ivs = sorted(used_intervals, key=lambda x: (x[1], x[2]))
        for (prev_id, _pa, pb), (sid_i, a_i, _bi) in zip(sorted_ivs, sorted_ivs[1:]):
            gap_iv = a_i - pb
            if gap_iv < 3.8:
                close_shot_gaps.append(f"#{prev_id}->#{sid_i}(gap={gap_iv:.2f}s@{pb:.1f}s)")
        c_sids = [sorted_ivs[0][0]]
        c_start = sorted_ivs[0][1]
        c_end = sorted_ivs[0][2]
        c_cnt = 1
        for sid_i, a_i, b_i in sorted_ivs[1:]:
            if (a_i - c_end) < 4.6:
                c_end = max(c_end, b_i)
                c_sids.append(sid_i)
                c_cnt += 1
            else:
                if (c_cnt >= 3 and (c_end - c_start) >= 11.5) or (c_cnt >= 4 and (c_end - c_start) >= 14.0):
                    dense_shot_chains.append(
                        f"segs #{c_sids[0]}..#{c_sids[-1]} ({c_start:.1f}s-{c_end:.1f}s, span={c_end - c_start:.1f}s, {c_cnt} shots)"
                    )
                c_sids = [sid_i]
                c_start = a_i
                c_end = b_i
                c_cnt = 1
        if (c_cnt >= 3 and (c_end - c_start) >= 11.5) or (c_cnt >= 4 and (c_end - c_start) >= 14.0):
            dense_shot_chains.append(
                f"segs #{c_sids[0]}..#{c_sids[-1]} ({c_start:.1f}s-{c_end:.1f}s, span={c_end - c_start:.1f}s, {c_cnt} shots)"
            )

    if bad_tts_segs:
        raise AssertionError(f"Vi phạm chuẩn câu đơn TTS (<=27 từ, <=135 chars, 0 dấu ngắt giữa câu): {bad_tts_segs[:8]}")
    if unpunctuated_long_segs and not allow_legacy_act_labels:
        raise AssertionError(
            f"Câu >=18 từ không có dấu phẩy hoặc vế liên tiếp >16 từ không ngắt phẩy (VieNeu-TTS dễ ngắt hơi sai): {unpunctuated_long_segs[:8]}"
        )
    if thousands_dot_segs and not allow_legacy_act_labels:
        raise AssertionError(
            f"Số hàng nghìn viết bằng dấu chấm (bắt buộc viết bằng chữ vd 'hai ngàn', 'mười ngàn'): {thousands_dot_segs[:8]}"
        )
    if intro_slang_segs and not allow_legacy_act_labels:
        raise AssertionError(
            f"Từ lóng ('các con vợ', 'mấy ní') xuất hiện trong 10 segment đầu tiên (~35-40s đầu giữ sạch quảng cáo): {intro_slang_segs[:8]}"
        )
    if meta_act_ref_segs and not allow_legacy_act_labels:
        raise AssertionError(
            f"Lời đọc nhắc 'Hồi 1/2/3 / Mở đầu hồi...' (cần kể liền mạch 1 mạch): segs={meta_act_ref_segs[:8]}"
        )
    if close_shot_gaps and not eff_allow_legacy_shots:
        raise AssertionError(
            f"Cặp shot quá sát nhau < 3.8s (nguy cơ Visual Content ID, bắt buộc giãn >= 4.0-15.0s): {close_shot_gaps[:8]}"
        )
    if long_highlight_segs and not eff_allow_legacy_shots:
        raise AssertionError(
            f"Highlight Quote có cửa sổ shot > 6.5s (nguy cơ Visual Content ID, tối đa <= 6.5s): {long_highlight_segs[:8]}"
        )
    if dense_shot_chains and not eff_allow_legacy_shots:
        raise AssertionError(
            f"Chuỗi shot bám sát nguồn (>= 3 shots / >= 11.5s, nguy cơ Visual Content ID, cần nhảy cóc 6-15s): {dense_shot_chains[:6]}"
        )

    # Phát hiện shots rải đều cơ học (công thức cộng đều t_start + i * step thay vì bám mốc thoại thực tế trong SRT)
    linear_step_windows: list[str] = []
    t0_pairs = [(int(s["id"]), float(s["shots"][0][0])) for s in segs if s.get("shots")]
    steps0 = [round(t0_pairs[i][1] - t0_pairs[i - 1][1], 2) for i in range(1, len(t0_pairs))]
    if steps0:
        # (a) Chuỗi liên tiếp >= 12 bước nhảy giống hệt nhau (sai số <= 0.05s)
        run_start = 0
        for i in range(1, len(steps0)):
            if steps0[i] <= 0 or steps0[i - 1] <= 0 or abs(steps0[i] - steps0[i - 1]) > 0.05:
                run_len = i - run_start
                if run_len >= 12:
                    linear_step_windows.append(
                        f"run segs #{t0_pairs[run_start][0]}..#{t0_pairs[i][0]} (step~{steps0[run_start]:.2f}s x {run_len})"
                    )
                run_start = i
        if len(steps0) - run_start >= 12 and steps0[run_start] > 0:
            linear_step_windows.append(
                f"run segs #{t0_pairs[run_start][0]}..#{t0_pairs[-1][0]} (step~{steps0[run_start]:.2f}s x {len(steps0) - run_start})"
            )
        # (b) Cửa sổ trượt 30 bước có >= 75% bước trùng nhau (làm tròn 0.1s)
        for w0 in range(0, max(0, len(steps0) - 24), 10):
            win = [round(x, 1) for x in steps0[w0 : w0 + 30] if x > 0]
            if len(win) < 24:
                continue
            top_val, top_cnt = Counter(win).most_common(1)[0]
            if top_cnt >= int(math.ceil(0.75 * len(win))):
                id0 = t0_pairs[w0][0]
                id1 = t0_pairs[min(w0 + 30, len(t0_pairs) - 1)][0]
                linear_step_windows.append(
                    f"window segs #{id0}..#{id1} (mode_step={top_val:.1f}s, {top_cnt}/{len(win)})"
                )
    if linear_step_windows and not eff_allow_legacy_shots:
        raise AssertionError(
            f"Shots rải đều cơ học (cần bám sát mốc thoại thực tế trong zh_hardsub_raw.srt): {linear_step_windows[:6]}"
        )

    # Cổng chống lệch mốc phim & nhảy cảnh bất thường (cho phép duy nhất 1 bước Cold Open Hook quay về đầu phim trong 10 câu đầu)
    main_story_idx = 0
    if len(t0_pairs) >= 15:
        for i in range(1, min(11, len(t0_pairs))):
            if (t0_pairs[i - 1][1] - t0_pairs[i][1]) > 45.0 and t0_pairs[i][1] <= 240.0:
                main_story_idx = i
                break

    backtrack_jumps: list[str] = []
    for i in range(1, len(t0_pairs)):
        if main_story_idx > 0 and i == main_story_idx:
            continue
        diff = t0_pairs[i][1] - t0_pairs[i - 1][1]
        if diff < -45.0:
            backtrack_jumps.append(f"#{t0_pairs[i-1][0]}({t0_pairs[i-1][1]:.1f}s)->#{t0_pairs[i][0]}({t0_pairs[i][1]:.1f}s)")
    if backtrack_jumps and not eff_allow_legacy_shots:
        raise AssertionError(
            f"Shots nhảy lùi > 45s trái mạch thời gian phim: {backtrack_jumps[:6]}"
        )

    huge_plot_gaps: list[str] = []
    hq_srt_match_ratio: float | None = None
    dead_zone_quotes: list[int] = []
    ivs_srt = zh_srt_intervals or []
    if ivs_srt:
        srt_end = float(ivs_srt[-1][1])
        if (not is_partial_test) and len(segs) >= 50 and srt_end >= 600.0:
            first_t0 = t0_pairs[main_story_idx][1]
            last_t1 = max(float(b) for _a, b in segs[-1]["shots"])
            if first_t0 > max(240.0, 0.06 * srt_end) and not eff_allow_legacy_shots:
                raise AssertionError(
                    f"Kịch bản bỏ sót mở đầu quá dài: shot đầu={first_t0:.1f}s > {max(240.0, 0.06 * srt_end):.1f}s (srt_end={srt_end:.1f}s)"
                )
            if last_t1 < 0.88 * srt_end and not eff_allow_legacy_shots:
                raise AssertionError(
                    f"Kịch bản hụt đuôi phim (timeline_end_shortfall): shot cuối={last_t1:.1f}s < 88% srt_end={srt_end:.1f}s"
                )
            for i in range(max(1, main_story_idx + 1), len(t0_pairs)):
                gap = t0_pairs[i][1] - t0_pairs[i - 1][1]
                if gap > 420.0:
                    a_g, b_g = t0_pairs[i - 1][1] + 10.0, t0_pairs[i][1] - 10.0
                    skipped_lines = sum(1 for s0, s1 in ivs_srt if s0 >= a_g and s1 <= b_g)
                    if skipped_lines >= 30:
                        huge_plot_gaps.append(
                            f"#{t0_pairs[i-1][0]}->{t0_pairs[i][0]} ({gap:.0f}s, {skipped_lines} zh lines)"
                        )
            if huge_plot_gaps and not eff_allow_legacy_shots:
                raise AssertionError(
                    f"Bỏ trống mạch thoại dài > 7 phút (>=30 câu gốc): {huge_plot_gaps[:6]}"
                )

        hq_segs = [s for s in segs if s.get("kind") == "highlight_quote" and s.get("shots")]
        if len(hq_segs) >= 5:
            hit_cnt = 0
            for s in hq_segs:
                qa = min(float(a) for a, _b in s["shots"])
                qb = max(float(b) for _a, b in s["shots"])
                if any(not (s1 < qa - 2.5 or s0 > qb + 2.5) for s0, s1 in ivs_srt):
                    hit_cnt += 1
                else:
                    dead_zone_quotes.append(int(s["id"]))
            hq_srt_match_ratio = round(hit_cnt / float(len(hq_segs)), 3)
            if hq_srt_match_ratio < 0.80 and not eff_allow_legacy_shots:
                raise AssertionError(
                    f"Tỷ lệ Highlight Quote khớp vùng thoại SRT quá thấp ({hit_cnt}/{len(hq_segs)} = {hq_srt_match_ratio:.1%} < 80%): dead_ids={dead_zone_quotes[:10]}"
                )

    return {
        "segments": len(segs),
        "words": words,
        "pauses_s": round(pauses, 2),
        "est_minutes_4.5wps": round((words / 4.5 + pauses) / 60.0, 2),
        "total_unique_shots": len(used_intervals),
        "short_coverage_segs": short_coverage,
        "unpunctuated_long_segs": unpunctuated_long_segs,
        "thousands_dot_segs": thousands_dot_segs,
        "intro_slang_segs": intro_slang_segs,
        "meta_act_ref_segs": meta_act_ref_segs,
        "close_shot_gaps": close_shot_gaps,
        "long_highlight_segs": long_highlight_segs,
        "dense_shot_chains": dense_shot_chains,
        "linear_step_windows": linear_step_windows,
        "backtrack_jumps": backtrack_jumps,
        "huge_plot_gaps": huge_plot_gaps,
        "hq_srt_match_ratio": hq_srt_match_ratio,
        "dead_zone_quotes": dead_zone_quotes,
    }


def main() -> int:
    # Fast-path nội bộ cho shard worker Zero-Copy CUDA (không cần các arg điều phối chính)
    if "--_zc-shard-spec" in sys.argv:
        wp = argparse.ArgumentParser()
        wp.add_argument("--_zc-shard-spec", type=Path, required=True)
        wp.add_argument("--_zc-raw-out", type=Path, required=True)
        wp.add_argument("--_zc-done-json", type=Path, required=True)
        wp.add_argument("--_zc-worker-id", type=int, required=True)
        wa = wp.parse_args()
        return _run_zerocopy_shard_worker(wa._zc_shard_spec, wa._zc_raw_out, wa._zc_done_json, wa._zc_worker_id)

    ap = argparse.ArgumentParser(description="Render Review Phim AI 16:9 v3 (Cach 2: giu nguyen khung doc 648x1080)")
    ap.add_argument("--source-video", type=Path, default=None)
    ap.add_argument("--drive-source", default="", help="Duong dan rclone gdrive de tai nen source_norm.mp4 song song luc GPU chay VieNeu-TTS")
    ap.add_argument("--nvme-cache-path", type=Path, default=None, help="Duong dan hardlink cache NVMe (vd /workspace/cache_norm/<key>/source_norm.mp4)")
    ap.add_argument("--script-json", type=Path, required=True)
    ap.add_argument("--bgm", type=Path, default=None)
    ap.add_argument("--bgm-dir", type=Path, default=None)
    ap.add_argument("--bgm-mode", default="auto", help="auto (gom khoi theo truong doan) hoac chill|tension|action|emotional|comedy|fun|epic|epic_modern|oriental|oriental_calm")
    ap.add_argument("--font", type=Path, default=None)
    ap.add_argument("--watermark", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", default="Review_Output.mp4")
    ap.add_argument("--vi-voice", default="Ngọc Huyền")
    ap.add_argument("--clone-ref-wav", type=Path, default=None)
    ap.add_argument("--crop-y", type=int, default=CROP_Y)
    ap.add_argument("--crop-top-h", type=int, default=CROP_H)
    ap.add_argument("--workers", type=int, default=0, help="So worker render song song (0=tu dong toi uu theo GPU/CPU)")
    ap.add_argument("--batch-cuts", type=int, default=8, help="So cut gop trong 1 phien ffmpeg fallback (mac dinh 8 de tranh OOM NVDEC)")
    ap.add_argument("--render-backend", choices=["auto", "cuda_zerocopy", "ffmpeg"], default="auto", help="Engine render: auto | cuda_zerocopy (PyNvVideoCodec+CUDA) | ffmpeg")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--dry-run-hud", action="store_true", help="Kiem dinh script + xuat overlay sach mau (khong can GPU)")
    ap.add_argument("--audio-only-sync-srt", type=Path, default=None, help="Chi dung lai audio khop 100%% timeline SRT san co (khong render hinh)")
    ap.add_argument("--target-duration-s", type=float, default=None, help="Tong thoi luong video dich (giay) khi chay --audio-only-sync-srt")
    ap.add_argument("--remix-voice-file", type=Path, default=None, help="Tron lai nhac nen local tu file .voice.m4a san co (0 GPU)")
    ap.add_argument("--bgm-plan-json", type=Path, default=None, help="File JSON chi dinh ro cac truong doan mood/start_s/end_s")
    ap.add_argument("--allow-legacy-act-labels", action="store_true", help="Cho phep kich ban cu co nhac Hoi 1/2/3 khi remix lai audio")
    ap.add_argument("--allow-legacy-shots", action="store_true", help="Cho phép render lại kịch bản cũ có shot sát nhau (tầng cắt vẫn tự giãn gap & bật Anti-CID)")
    ap.add_argument("--max-cut-s", type=float, default=2.10, help="Thời lượng tối đa mỗi cú cắt hình (mặc định 2.10s chống Visual Content ID)")
    ap.add_argument("--no-anti-cid", action="store_true", help="Tắt biến đổi Ken Burns / tốc độ / đảo pha chống Visual Content ID")
    ap.add_argument("--reuse-audio-m4a", type=Path, default=None, help="Tai su dung truc tiep file .vi.m4a co san (0s TTS)")
    ap.add_argument("--reuse-srt", type=Path, default=None, help="File .vi.srt tuong ung khi dung --reuse-audio-m4a")
    ap.add_argument("--reuse-voice-m4a", type=Path, default=None, help="File .voice.m4a tuy chon copy kem khi dung --reuse-audio-m4a")
    ap.add_argument("--tts-engine", choices=["vieneu", "gemini"], default="vieneu", help="Engine TTS: vieneu (GPU) | gemini (3.8-flash-tts local 0d GPU)")
    ap.add_argument("--gemini-voice", default="auto", help="auto (luan phien Sulafat/Despina/Aoede) hoac Sulafat|Despina|Aoede|Kore|1|2|3")
    ap.add_argument("--gemini-model", default=GEMINI_TTS_DEFAULT_MODEL)
    ap.add_argument("--gemini-batch-segs", type=int, default=14)
    ap.add_argument("--tts-only", action="store_true", help="Chi tong hop TTS + tron BGM xuat .vi.m4a, .voice.m4a, .vi.srt local (0 GPU)")
    ap.add_argument("--group-max-segs", type=int, default=2, help="Gom toi da N cau lien ke nhau doc lien hoi (1=tat)")
    ap.add_argument("--group-max-chars", type=int, default=215, help="Tran ky tu cho 1 cum cau gom doc lien hoi")
    args = ap.parse_args()

    script_data = json.loads(args.script_json.read_text(encoding="utf-8"))
    zh_srt_ivs, auto_src_dur, is_partial_test = _auto_find_part_srt_and_dur(args.script_json)
    dry_src_dur = float(script_data.get("source_duration_s") or auto_src_dur or 14400.0)
    if args.source_video and args.source_video.is_file():
        info = probe_video_info(args.source_video)
        dry_src_dur = float(info["duration"])
    else:
        info = None
    allow_legacy_text = bool(
        args.allow_legacy_act_labels
        or args.remix_voice_file is not None
        or args.audio_only_sync_srt is not None
        or args.reuse_audio_m4a is not None
    )
    allow_legacy_shots = bool(
        args.allow_legacy_act_labels
        or args.allow_legacy_shots
        or args.remix_voice_file is not None
        or args.audio_only_sync_srt is not None
    )
    v_meta = validate_script_json(
        script_data,
        src_dur=dry_src_dur,
        allow_legacy_act_labels=allow_legacy_text,
        allow_legacy_shots=allow_legacy_shots,
        zh_srt_intervals=zh_srt_ivs,
        is_partial_test=is_partial_test,
    )
    print("[VALIDATE-SCRIPT]", json.dumps(v_meta, ensure_ascii=False), flush=True)

    if args.dry_run_hud:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        crop_h_dry = max(1, int(args.crop_top_h))
        cw, cx = compute_center_box(crop_h_dry)
        ov = build_clean_overlay(args.watermark, args.out_dir / "clean_overlay_preview.png", cx, cw, crop_h_dry, draw_static_wm=True)
        print(f"[DRY-OVERLAY] Saved {ov} (1920x1080, center={cw}x{OUT_H}@x={cx})", flush=True)
        return 0

    if args.reuse_audio_m4a is None:
        if (not args.bgm or not args.bgm.is_file()) and args.bgm_dir and args.bgm_dir.is_dir():
            cand_m = args.bgm_dir / MOOD_BGM_FILES["chill"]
            if cand_m.is_file():
                args.bgm = cand_m
        if not args.bgm or not args.bgm.is_file():
            raise FileNotFoundError(f"Thiếu file nhạc nền BGM: {args.bgm}")

    segs = script_data["segments"]
    out_mp4 = args.out_dir / args.name
    stem = out_mp4.stem
    out_m4a = args.out_dir / f"{stem}.vi.m4a"
    out_srt = args.out_dir / f"{stem}.vi.srt"

    if args.tts_only:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        voice_label = args.vi_voice
        if args.tts_engine == "gemini":
            try:
                clips, paired_next_ids, chosen_g = synthesize_review_voice_gemini(
                    segs,
                    gemini_voice=args.gemini_voice,
                    gemini_model=args.gemini_model,
                    cache_dir=args.out_dir / "_gemini_tts_cache",
                    batch_segs=int(args.gemini_batch_segs),
                    script_path=args.script_json,
                    out_name=args.name,
                )
            except GeminiQuotaExhaustedError as qe:
                print(str(qe), file=sys.stderr, flush=True)
                return 42
            voice_label = f"gemini:{chosen_g}"
        else:
            clips, paired_next_ids = synthesize_review_voice(
                segs,
                args.vi_voice,
                args.clone_ref_wav,
                allow_cpu=args.allow_cpu,
                group_max_segs=int(args.group_max_segs),
                group_max_chars=int(args.group_max_chars),
            )
            voice_label = f"clone:{args.clone_ref_wav.name}" if args.clone_ref_wav else args.vi_voice

        loaded_bgm_plan = json.loads(args.bgm_plan_json.read_text(encoding="utf-8")) if (args.bgm_plan_json and args.bgm_plan_json.is_file()) else None
        placed_tts, total_dur, used_moods, span_report = build_review_audio(
            segs,
            clips,
            args.bgm,
            out_m4a,
            out_srt,
            bgm_dir=args.bgm_dir,
            bgm_mode=args.bgm_mode,
            bgm_plan=loaded_bgm_plan,
            paired_next_ids=paired_next_ids,
        )
        tts_rep = {
            "output_m4a": str(out_m4a),
            "output_voice_m4a": str(out_m4a.with_name(f"{stem}.voice.m4a")),
            "output_srt": str(out_srt),
            "segments": len(placed_tts),
            "duration_s": round(total_dur, 3),
            "voice": voice_label,
            "tts_engine": args.tts_engine,
            "bgm_mode": args.bgm_mode,
            "bgm_moods_used": used_moods,
            "bgm_transitions": max(0, len(span_report) - 1),
            "bgm_spans": span_report,
        }
        (args.out_dir / "tts_only_report.json").write_text(json.dumps(tts_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[TTS-ONLY-COMPLETE]", json.dumps(tts_rep, ensure_ascii=False), flush=True)
        return 0

    if args.audio_only_sync_srt is not None or args.remix_voice_file is not None:
        if not args.audio_only_sync_srt or not args.audio_only_sync_srt.is_file():
            raise FileNotFoundError(f"Không thấy SRT để đồng bộ audio: {args.audio_only_sync_srt}")
        slots, fixed_dur = _parse_srt_slots(args.audio_only_sync_srt, target_duration_s=args.target_duration_s)
        loaded_bgm_plan = json.loads(args.bgm_plan_json.read_text(encoding="utf-8")) if (args.bgm_plan_json and args.bgm_plan_json.is_file()) else None
        if args.remix_voice_file is not None:
            if not args.remix_voice_file.is_file():
                raise FileNotFoundError(f"Không thấy file giọng đọc sạch để remix: {args.remix_voice_file}")
            clips = {}
            paired_next_ids: set[int] = set()
        else:
            clips, paired_next_ids = synthesize_review_voice(
                segs, args.vi_voice, args.clone_ref_wav, allow_cpu=args.allow_cpu, group_max_segs=1, group_max_chars=args.group_max_chars
            )
        _, total_dur, used_moods, span_report = build_review_audio(
            segs,
            clips,
            args.bgm,
            out_m4a,
            None,
            bgm_dir=args.bgm_dir,
            bgm_mode=args.bgm_mode,
            existing_srt_slots=slots,
            fixed_total_dur=fixed_dur,
            remix_voice_file=args.remix_voice_file,
            bgm_plan=loaded_bgm_plan,
            paired_next_ids=paired_next_ids,
        )
        audio_rep = {
            "output_m4a": str(out_m4a),
            "output_voice_m4a": str(out_m4a.with_name(f"{stem}.voice.m4a")),
            "synced_srt": str(args.audio_only_sync_srt),
            "duration_s": round(total_dur, 3),
            "bgm_mode": args.bgm_mode,
            "bgm_moods_used": used_moods,
            "bgm_transitions": max(0, len(span_report) - 1),
            "bgm_spans": span_report,
        }
        (args.out_dir / "audio_only_report.json").write_text(json.dumps(audio_rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print("[AUDIO-ONLY-COMPLETE]", json.dumps(audio_rep, ensure_ascii=False), flush=True)
        return 0

    has_local_src = bool(args.source_video and args.source_video.is_file() and args.source_video.stat().st_size > 50_000_000)
    use_parallel_dl = (not has_local_src) and bool(str(args.drive_source or "").strip()) and (not args.dry_run_hud) and (args.audio_only_sync_srt is None) and (args.remix_voice_file is None)
    if not has_local_src and not use_parallel_dl:
        raise FileNotFoundError(f"Thiếu source-video hợp lệ: {args.source_video}")

    bg_dl: subprocess.Popen | None = None
    dl_tmp: Path | None = None
    try:
        if use_parallel_dl:
            if args.source_video is None:
                args.source_video = args.out_dir.parent / "source_norm.mp4"
            args.source_video.parent.mkdir(parents=True, exist_ok=True)
            dl_tmp = args.source_video.with_name(args.source_video.name + ".part")
            dl_tmp.unlink(missing_ok=True)
            print(f"[PARALLEL-DL] Downloading {args.drive_source} in background while GPU synthesizes VieNeu-TTS...", flush=True)
            bg_dl = subprocess.Popen(
                [
                    "rclone", "copyto", str(args.drive_source).strip(), str(dl_tmp),
                    "--transfers", "8", "--drive-chunk-size", "128M", "--buffer-size", "64M", "--retries", "5",
                ],
                creationflags=_NO_WIN,
            )

        if args.reuse_audio_m4a is not None:
            if not args.reuse_audio_m4a.is_file():
                raise FileNotFoundError(f"Thiếu file --reuse-audio-m4a: {args.reuse_audio_m4a}")
            if not args.reuse_srt or not args.reuse_srt.is_file():
                raise FileNotFoundError(f"Thiếu file --reuse-srt: {args.reuse_srt}")
            au_info = probe_video_info(args.reuse_audio_m4a)
            total_dur = float(au_info["duration"] or au_info["audio_duration"])
            slots, _ = _parse_srt_slots(args.reuse_srt, target_duration_s=total_dur)
            if len(slots) != len(segs):
                raise ValueError(f"Số câu --reuse-srt ({len(slots)}) != segments ({len(segs)})")
            slots[-1]["slot_end"] = total_dur
            placed = [
                {
                    "seg": seg,
                    "voice_start": float(sl["start"]),
                    "voice_end": float(sl["end"]),
                    "slot_end": float(sl["slot_end"]),
                }
                for seg, sl in zip(segs, slots)
            ]
            args.out_dir.mkdir(parents=True, exist_ok=True)
            if args.reuse_audio_m4a.resolve() != out_m4a.resolve():
                shutil.copy2(args.reuse_audio_m4a, out_m4a)
            if args.reuse_srt.resolve() != out_srt.resolve():
                shutil.copy2(args.reuse_srt, out_srt)
            if args.reuse_voice_m4a is not None and args.reuse_voice_m4a.is_file():
                out_voice_m4a = out_m4a.with_name(f"{stem}.voice.m4a")
                if args.reuse_voice_m4a.resolve() != out_voice_m4a.resolve():
                    shutil.copy2(args.reuse_voice_m4a, out_voice_m4a)
            loaded_bgm_plan = json.loads(args.bgm_plan_json.read_text(encoding="utf-8")) if (args.bgm_plan_json and args.bgm_plan_json.is_file()) else None
            if loaded_bgm_plan:
                used_moods = list(dict.fromkeys(str(it.get("mood") or "chill") for it in loaded_bgm_plan))
                span_report = loaded_bgm_plan
            else:
                used_moods = ["reused_audio"]
                span_report = []
            print(f"[REUSE-AUDIO] Reusing {out_m4a.name} ({total_dur:.3f}s, {len(placed)} segs, 0.0s TTS)", flush=True)
        else:
            if args.tts_engine == "gemini":
                clips, paired_next_ids, chosen_g = synthesize_review_voice_gemini(
                    segs,
                    gemini_voice=args.gemini_voice,
                    gemini_model=args.gemini_model,
                    cache_dir=args.out_dir / "_gemini_tts_cache",
                    batch_segs=int(args.gemini_batch_segs),
                    script_path=args.script_json,
                    out_name=args.name,
                )
                args.vi_voice = f"gemini:{chosen_g}"
            else:
                clips, paired_next_ids = synthesize_review_voice(
                    segs,
                    args.vi_voice,
                    args.clone_ref_wav,
                    allow_cpu=args.allow_cpu,
                    group_max_segs=int(args.group_max_segs),
                    group_max_chars=int(args.group_max_chars),
                )

            loaded_bgm_plan = json.loads(args.bgm_plan_json.read_text(encoding="utf-8")) if (args.bgm_plan_json and args.bgm_plan_json.is_file()) else None
            placed, total_dur, used_moods, span_report = build_review_audio(
                segs,
                clips,
                args.bgm,
                out_m4a,
                out_srt,
                bgm_dir=args.bgm_dir,
                bgm_mode=args.bgm_mode,
                bgm_plan=loaded_bgm_plan,
                paired_next_ids=paired_next_ids,
            )

        if bg_dl is not None:
            t_w = time.time()
            rc_dl = bg_dl.wait()
            bg_dl = None
            assert dl_tmp is not None
            if rc_dl != 0 or not dl_tmp.is_file() or dl_tmp.stat().st_size <= 50_000_000:
                raise RuntimeError(f"Background rclone download of source_norm.mp4 failed (rc={rc_dl})")
            dl_tmp.replace(args.source_video)
            print(f"[PARALLEL-DL-DONE] Waited {time.time() - t_w:.1f}s after TTS/BGM ({args.source_video.stat().st_size / 1e9:.2f} GB)", flush=True)
            if args.nvme_cache_path is not None:
                try:
                    free_b = shutil.disk_usage(args.source_video.parent).free
                    if free_b >= 15 * (1024 ** 3):
                        args.nvme_cache_path.parent.mkdir(parents=True, exist_ok=True)
                        if args.nvme_cache_path.exists():
                            args.nvme_cache_path.unlink(missing_ok=True)
                        os.link(str(args.source_video), str(args.nvme_cache_path))
                        print(f"[NVME-CACHE-SAVED] {args.nvme_cache_path}", flush=True)
                except Exception as exc:
                    print(f"[NVME-CACHE-WARN] {exc}", flush=True)
            info = probe_video_info(args.source_video)
    finally:
        if bg_dl is not None and bg_dl.poll() is None:
            bg_dl.terminate()
            try:
                bg_dl.wait(timeout=5)
            except Exception:
                bg_dl.kill()

    assert info is not None
    src_dur = float(info["duration"])
    crop_y = max(0, int(args.crop_y))
    crop_h = min(int(args.crop_top_h), int(info["height"]) - crop_y)

    cuts = plan_video_cuts(
        placed,
        total_dur,
        src_dur=src_dur,
        max_broll_s=float(args.max_cut_s),
        anti_cid=(not args.no_anti_cid),
    )
    chosen_backend = _resolve_render_backend(args.render_backend, args.allow_cpu)
    print(f"[RENDER-BACKEND] requested={args.render_backend} -> selected={chosen_backend}", flush=True)
    if chosen_backend == "cuda_zerocopy":
        try:
            render_meta = _render_cuts_zerocopy(
                cuts=cuts,
                source_video=args.source_video,
                crop_y=crop_y,
                crop_h=crop_h,
                watermark_path=args.watermark,
                audio_m4a=out_m4a,
                out_mp4=out_mp4,
                workers=args.workers,
                src_info=info,
            )
        except Exception as exc:
            if args.render_backend == "cuda_zerocopy":
                raise
            print(f"[RENDER-FALLBACK] cuda_zerocopy failed ({exc}); falling back to ffmpeg (batch_cuts={args.batch_cuts})", flush=True)
            render_meta = render_cuts_and_mux(
                cuts=cuts,
                source_video=args.source_video,
                crop_y=crop_y,
                crop_h=crop_h,
                watermark_path=args.watermark,
                audio_m4a=out_m4a,
                out_mp4=out_mp4,
                workers=args.workers,
                allow_cpu=args.allow_cpu,
                batch_cuts=args.batch_cuts,
                src_h=int(info["height"]),
            )
    else:
        render_meta = render_cuts_and_mux(
            cuts=cuts,
            source_video=args.source_video,
            crop_y=crop_y,
            crop_h=crop_h,
            watermark_path=args.watermark,
            audio_m4a=out_m4a,
            out_mp4=out_mp4,
            workers=args.workers,
            allow_cpu=args.allow_cpu,
            batch_cuts=args.batch_cuts,
            src_h=int(info["height"]),
        )

    final_info = probe_video_info(out_mp4)
    qc_result = run_output_qc(out_mp4, final_info)

    broll_max = max((c["frames"] / TARGET_FPS for c in cuts if not c["is_highlight"]), default=0.0)
    hl_total = sum((c["frames"] / TARGET_FPS for c in cuts if c["is_highlight"]), 0.0)
    report = {
        "output_mp4": str(out_mp4),
        "output_m4a": str(out_m4a),
        "output_voice_m4a": str(out_m4a.with_name(f"{stem}.voice.m4a")),
        "output_srt": str(out_srt),
        "duration_s": round(final_info["duration"], 3),
        "width": final_info["width"],
        "height": final_info["height"],
        "sar": final_info["sar"],
        "dar": final_info["dar"],
        "max_broll_shot_s": round(broll_max, 2),
        "anti_cid": bool(not args.no_anti_cid),
        "max_cut_s": round(float(args.max_cut_s), 2),
        "highlight_total_s": round(hl_total, 2),
        "highlight_ratio_pct": round(100.0 * hl_total / max(1e-3, final_info["duration"]), 2),
        "voice": f"clone:{args.clone_ref_wav.name}" if args.clone_ref_wav else args.vi_voice,
        "bgm_mode": args.bgm_mode,
        "bgm_moods_used": used_moods,
        "bgm_transitions": max(0, len(span_report) - 1),
        "bgm_spans": span_report,
        "qc": qc_result,
        **render_meta,
    }
    (args.out_dir / "review_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not qc_result["passed"]:
        raise RuntimeError(f"FATAL: Auto-QC FAILED on GPU: {qc_result['errors']}")
    print("[REVIEW-COMPLETE]", json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
