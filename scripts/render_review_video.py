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
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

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
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height,sample_aspect_ratio,display_aspect_ratio:format=duration",
            "-of", "json", str(video_path),
        ],
        text=True,
        encoding="utf-8",
    )
    d = json.loads(out)
    st = (d.get("streams") or [{}])[0]
    dur = float((d.get("format") or {}).get("duration") or 0.0)
    return {
        "width": int(st.get("width") or 1080),
        "height": int(st.get("height") or 1920),
        "sar": st.get("sample_aspect_ratio") or "1:1",
        "dar": st.get("display_aspect_ratio") or "16:9",
        "duration": dur,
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

    win = np.ones(int(0.45 * TARGET_SR), dtype=np.float32) / int(0.45 * TARGET_SR)
    active_smooth = np.convolve(voice_active, win, mode="same")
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


def plan_video_cuts(
    placed: list[dict[str, Any]],
    total_dur: float,
    src_dur: float,
    max_broll_s: float = 2.80,
) -> list[dict[str, Any]]:
    """Chia frame chính xác (0.000s drift), B-roll <=2.8s không lặp cảnh & nhảy quãng, fade tại đầu/cuối Hồi."""
    cuts: list[dict[str, Any]] = []
    cum_frames = 0
    total_target_frames = int(round(total_dur * TARGET_FPS))
    prev_chap = ""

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
        raw_shots = list(seg.get("shots") or [[3.0, 7.0]])
        safe_shots: list[tuple[float, float]] = []
        for s0, s1 in raw_shots:
            a = max(1.0, min(src_dur - 1.5, float(s0)))
            b = max(a + 1.0, min(src_dur - 0.5, float(s1)))
            safe_shots.append((a, b))

        seg_cuts: list[dict[str, Any]] = []
        if kind == "highlight_quote":
            n_q = min(len(safe_shots), 2)
            base_f = seg_frames // n_q
            rem_f = seg_frames % n_q
            for j in range(n_q):
                cf = base_f + (1 if j < rem_f else 0)
                a, _b = safe_shots[j]
                seg_cuts.append({
                    "frames": cf,
                    "src_start": a,
                    "is_highlight": True,
                    "fade_in": False,
                    "fade_out": False,
                })
        else:
            seg_s = seg_frames / TARGET_FPS
            n_sub = max(1, math.ceil(seg_s / max_broll_s))
            if n_sub > seg_frames:
                n_sub = seg_frames
            base_f = seg_frames // n_sub
            rem_f = seg_frames % n_sub

            # Cấp mỗi sub-clip một điểm bắt đầu riêng trong phạm vi cửa sổ scene, TUYỆT ĐỐI không lặp hay nhảy xa
            starts: list[float] = []
            if len(safe_shots) >= n_sub:
                starts = [safe_shots[j][0] for j in range(n_sub)]
            else:
                pool_starts: list[float] = []
                for a, b in safe_shots:
                    win_len = b - a
                    if win_len >= 6.5:
                        k_local = max(1, min(n_sub, int(round(win_len / 3.2))))
                        step = win_len / k_local
                        for k in range(k_local):
                            pool_starts.append(a + k * step)
                    else:
                        pool_starts.append(a)
                while len(pool_starts) < n_sub:
                    last_a = pool_starts[-1]
                    max_b = max(b for _, b in safe_shots)
                    next_a = min(last_a + 3.4, max(last_a + 1.5, max_b - 2.0))
                    pool_starts.append(min(src_dur - 4.0, next_a))
                starts = pool_starts[:n_sub]

            for j in range(n_sub):
                cf = base_f + (1 if j < rem_f else 0)
                if cf <= 0:
                    continue
                seg_cuts.append({
                    "frames": cf,
                    "src_start": starts[j],
                    "is_highlight": False,
                    "fade_in": False,
                    "fade_out": False,
                })

        if seg_cuts:
            if is_chap_start:
                seg_cuts[0]["fade_in"] = True
            if is_chap_end:
                seg_cuts[-1]["fade_out"] = True
            cuts.extend(seg_cuts)

    out_cursor_f = 0
    for idx_cut, c in enumerate(cuts):
        c["out_start_s"] = out_cursor_f / float(TARGET_FPS)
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
        )
        return r.returncode == 0
    except Exception:
        return False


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
            chk = subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=640x360:d=0.2", "-c:v", "h264_nvenc", "-f", "null", "-"],
                capture_output=True,
            )
            use_nvenc = (chk.returncode == 0)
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

        def _zoom_fx(use_zoom: bool) -> str:
            if use_zoom:
                return f",crop={crop_w_z}:{crop_h_z}:{zx}:{zy},scale=1080:{eff_src_h}:flags=bilinear,setsar=1"
            return ",setsar=1"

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
            fcomplex = (
                f"[0:v]fps={TARGET_FPS},setpts=PTS-STARTPTS,format=yuv420p,tpad=stop_mode=clone:stop_duration=2.0,trim=end_frame={cut['frames']},setpts=PTS-STARTPTS{_zoom_fx(bool(cut.get('alt_zoom')))}[raw];"
                + _compose_filter("raw", out_s, tail_fx, 1, 2)
            )
            extra_wm_in = ["-framerate", str(TARGET_FPS), "-loop", "1", "-i", str(wm_info[0])] if wm_info is not None else []
            cmd = [
                "ffmpeg", "-y", "-v", "error",
                *hw_in,
                "-ss", f"{cut['src_start']:.3f}",
                "-t", f"{dur_s + 0.80:.3f}",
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
            r = subprocess.run(cmd, capture_output=True, text=True)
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
                dur_j = int(c["frames"]) / TARGET_FPS
                in_args.extend([*hw_in, "-ss", f"{c['src_start']:.3f}", "-t", f"{dur_j + 0.80:.3f}", "-i", str(source_video)])
                branch_filters.append(
                    f"[{j}:v]fps={TARGET_FPS},setpts=PTS-STARTPTS,format=yuv420p,tpad=stop_mode=clone:stop_duration=2.0,trim=end_frame={c['frames']},setpts=PTS-STARTPTS{_zoom_fx(bool(c.get('alt_zoom')))}[v{j}]"
                )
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
            r = subprocess.run(cmd, capture_output=True, text=True)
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
        mux = subprocess.Popen(mux_cmd, stdin=subprocess.PIPE, bufsize=8 * 1024 * 1024)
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
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


_META_ACT_RE = re.compile(
    r"\b(?:mở\s+đầu\s+hồi|mở\s+màn\s+hồi|sang\s+hồi|kết\s+thúc\s+hồi"
    r"|hồi\s+(?:[1-9]\d*|một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín|mười)"
    r"|chương\s+(?:[1-9]\d*|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười))\b",
    flags=re.IGNORECASE,
)


def validate_script_json(
    script_data: dict[str, Any],
    src_dur: float = 14400.0,
    allow_legacy_act_labels: bool = False,
) -> dict[str, Any]:
    """Kiểm định kịch bản: đủ từ, câu đơn gọn <=27 từ / <=135 ký tự, kể liền mạch không nhắc Hồi 1/2/3, 0 shot trùng."""
    segs = script_data["segments"]
    words = sum(len(str(s["text_vi"]).split()) for s in segs)
    pauses = sum(float(s.get("pause_after_s", 0.30)) for s in segs)
    used_intervals: list[tuple[int, float, float]] = []
    short_coverage: list[int] = []
    bad_tts_segs: list[str] = []
    meta_act_ref_segs: list[int] = []

    for s in segs:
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

        est_dur = w_cnt / 4.5 + float(s.get("pause_after_s", 0.30))
        need_sub = 1 if s.get("kind") == "highlight_quote" else max(1, math.ceil(est_dur / 2.80))
        if s.get("kind") != "highlight_quote" and len(shots) < need_sub:
            max_span = max(float(b) - float(a) for a, b in shots)
            if max_span < need_sub * 2.8:
                short_coverage.append(sid)

    dense_shot_chains: list[str] = []
    if used_intervals:
        sorted_ivs = sorted(used_intervals, key=lambda x: (x[1], x[2]))
        c_sids = [sorted_ivs[0][0]]
        c_start = sorted_ivs[0][1]
        c_end = sorted_ivs[0][2]
        c_cnt = 1
        for sid_i, a_i, b_i in sorted_ivs[1:]:
            if (a_i - c_end) < 4.5:
                c_end = max(c_end, b_i)
                c_sids.append(sid_i)
                c_cnt += 1
            else:
                if c_cnt >= 4 and (c_end - c_start) >= 15.0:
                    dense_shot_chains.append(
                        f"segs #{c_sids[0]}..#{c_sids[-1]} ({c_start:.1f}s-{c_end:.1f}s, span={c_end - c_start:.1f}s, {c_cnt} shots)"
                    )
                c_sids = [sid_i]
                c_start = a_i
                c_end = b_i
                c_cnt = 1
        if c_cnt >= 4 and (c_end - c_start) >= 15.0:
            dense_shot_chains.append(
                f"segs #{c_sids[0]}..#{c_sids[-1]} ({c_start:.1f}s-{c_end:.1f}s, span={c_end - c_start:.1f}s, {c_cnt} shots)"
            )

    if bad_tts_segs:
        raise AssertionError(f"Vi phạm chuẩn câu đơn TTS (<=27 từ, <=135 chars, 0 dấu ngắt giữa câu): {bad_tts_segs[:8]}")
    if meta_act_ref_segs and not allow_legacy_act_labels:
        raise AssertionError(
            f"Lời đọc nhắc 'Hồi 1/2/3 / Mở đầu hồi...' (cần kể liền mạch 1 mạch): segs={meta_act_ref_segs[:8]}"
        )
    if dense_shot_chains and not allow_legacy_act_labels:
        raise AssertionError(
            f"Chuỗi shot bám sát nguồn >= 15s (nguy cơ Visual Content ID, cần nhảy cóc 6-15s): {dense_shot_chains[:6]}"
        )

    return {
        "segments": len(segs),
        "words": words,
        "pauses_s": round(pauses, 2),
        "est_minutes_4.5wps": round((words / 4.5 + pauses) / 60.0, 2),
        "total_unique_shots": len(used_intervals),
        "short_coverage_segs": short_coverage,
        "meta_act_ref_segs": meta_act_ref_segs,
        "dense_shot_chains": dense_shot_chains,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Render Review Phim AI 16:9 v3 (Cach 2: giu nguyen khung doc 648x1080)")
    ap.add_argument("--source-video", type=Path, default=None)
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
    ap.add_argument("--batch-cuts", type=int, default=18, help="So cut gop trong 1 phien ffmpeg de giam overhead khoi tao")
    ap.add_argument("--allow-cpu", action="store_true")
    ap.add_argument("--dry-run-hud", action="store_true", help="Kiem dinh script + xuat overlay sach mau (khong can GPU)")
    ap.add_argument("--audio-only-sync-srt", type=Path, default=None, help="Chi dung lai audio khop 100%% timeline SRT san co (khong render hinh)")
    ap.add_argument("--target-duration-s", type=float, default=None, help="Tong thoi luong video dich (giay) khi chay --audio-only-sync-srt")
    ap.add_argument("--remix-voice-file", type=Path, default=None, help="Tron lai nhac nen local tu file .voice.m4a san co (0 GPU)")
    ap.add_argument("--bgm-plan-json", type=Path, default=None, help="File JSON chi dinh ro cac truong doan mood/start_s/end_s")
    ap.add_argument("--allow-legacy-act-labels", action="store_true", help="Cho phep kich ban cu co nhac Hoi 1/2/3 khi remix lai audio")
    ap.add_argument("--group-max-segs", type=int, default=2, help="Gom toi da N cau lien ke nhau doc lien hoi (1=tat)")
    ap.add_argument("--group-max-chars", type=int, default=215, help="Tran ky tu cho 1 cum cau gom doc lien hoi")
    args = ap.parse_args()

    script_data = json.loads(args.script_json.read_text(encoding="utf-8"))
    dry_src_dur = float(script_data.get("source_duration_s") or 14400.0)
    if args.source_video and args.source_video.is_file():
        info = probe_video_info(args.source_video)
        dry_src_dur = float(info["duration"])
    else:
        info = None
    allow_legacy = bool(args.allow_legacy_act_labels or args.remix_voice_file is not None or args.audio_only_sync_srt is not None)
    v_meta = validate_script_json(script_data, src_dur=dry_src_dur, allow_legacy_act_labels=allow_legacy)
    print("[VALIDATE-SCRIPT]", json.dumps(v_meta, ensure_ascii=False), flush=True)

    if args.dry_run_hud:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        crop_h_dry = max(1, int(args.crop_top_h))
        cw, cx = compute_center_box(crop_h_dry)
        ov = build_clean_overlay(args.watermark, args.out_dir / "clean_overlay_preview.png", cx, cw, crop_h_dry, draw_static_wm=True)
        print(f"[DRY-OVERLAY] Saved {ov} (1920x1080, center={cw}x{OUT_H}@x={cx})", flush=True)
        return 0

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

    if not args.source_video or not args.source_video.is_file():
        raise FileNotFoundError(f"Thiếu source-video hợp lệ: {args.source_video}")

    assert info is not None
    src_dur = float(info["duration"])
    crop_y = max(0, int(args.crop_y))
    crop_h = min(int(args.crop_top_h), int(info["height"]) - crop_y)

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
    cuts = plan_video_cuts(placed, total_dur, src_dur=src_dur, max_broll_s=2.80)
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
    if final_info["sar"] != "1:1":
        raise RuntimeError(f"FATAL: Output SAR={final_info['sar']} (expected 1:1)!")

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
        "highlight_total_s": round(hl_total, 2),
        "highlight_ratio_pct": round(100.0 * hl_total / max(1e-3, final_info["duration"]), 2),
        "voice": f"clone:{args.clone_ref_wav.name}" if args.clone_ref_wav else args.vi_voice,
        "bgm_mode": args.bgm_mode,
        "bgm_moods_used": used_moods,
        "bgm_transitions": max(0, len(span_report) - 1),
        "bgm_spans": span_report,
        **render_meta,
    }
    (args.out_dir / "review_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[REVIEW-COMPLETE]", json.dumps(report, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
