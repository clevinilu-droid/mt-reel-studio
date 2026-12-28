"""
Bước 5 (Chạy trên GPU Vast.ai với Image ghcr.io/clevinilu-droid/mt-reel-vast:latest):
  1. Tiếng Việt: VieNeu-TTS v3 Turbo (48 kHz CUDA infer_batch) dùng cố định 1 giọng Nữ tự nhiên duy nhất (Ngọc Huyền).
  2. Anh / Nhật / Hàn (EN / JA / KO): pyVideoTrans (_edgetts / edge-tts) dùng 1 giọng NỮ bản địa
     tự nhiên nhất từng quốc gia (en-US-AvaMultilingualNeural, ja-JP-NanamiNeural, ko-KR-SunHiNeural),
     chỉnh tốc độ nói tự nhiên ngay lúc sinh tiếng + FFmpeg atempo mượt, KHÔNG bao giờ cắt cụt câu.
  3. Tăng âm lượng giọng nhân vật +30% (soft limiter chống rè), giữ 92% tiếng reo hò/tiếng cười ngoài thoại,
     trộn lên instrumental_48k.flac với ducking (-12.4 dB).
  4. Render video Master làm mờ dải hardsub gốc theo blur_config.json bằng NVENC (hevc_nvenc / h264_nvenc),
     KHÔNG burn sub mới vào hình; xuất kèm audio_en/ja/ko.m4a và bộ softsub (.srt / .vtt).
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf


TARGET_SR = 48000
VOICE_GAIN = 1.30  # +30% âm lượng lời thoại theo yêu cầu chuẩn

NATIVE_FEMALE_VOICES = {
    "en": "emily",
    "ja": "ja-JP-NanamiNeural",
    "ko": "ko-KR-SunHiNeural",
}

ANGER_KW = re.compile(
    r"\b(kill|foreigner|shoot|get lost|death wish|shut up|release|let go|kneel|enough|why didn't you|bastard|scram|begone|attack|slap|break his|cripple)\b",
    re.I,
)
SAD_KW = re.compile(
    r"\b(passed away|already gone|gone too|did their best|our best|severe|in peace|miserable|sorry|forgive me|dead|died)\b",
    re.I,
)
FEAR_KW = re.compile(
    r"\b(help|critical condition|wait for me|how is my mother|what will happen|jail too|save her|save him|please don't)\b",
    re.I,
)
SURP_KW = re.compile(
    r"\b(what did you say|want to fight ten|impossible|how could|no way|are you serious)\b",
    re.I,
)


def normalize_en_text(t: str) -> str:
    t = re.sub(r"\bER\b", "emergency room", t)
    t = re.sub(r"\bICU\b", "I.C.U.", t)
    t = re.sub(r"\bCEO\b", "C.E.O.", t)
    t = re.sub(r"\bVIP\b", "V.I.P.", t)
    t = re.sub(r"\bDNA\b", "D.N.A.", t)
    return re.sub(r"\s+", " ", t).strip()


def build_en_hybrid_plan(lines: list[dict], orig_vocals: np.ndarray, sr: int) -> list[dict]:
    """Cách A: Đo RMS trực tiếp từ vocal gốc + ngữ cảnh câu thoại để gán cảm xúc có chọn lọc."""
    rms_vals: list[float] = []
    for x in lines:
        s0 = max(0, int(parse_ts(x["start"]) * sr))
        s1 = min(len(orig_vocals), int(parse_ts(x["end"]) * sr))
        seg = orig_vocals[s0:s1]
        rms_vals.append(float(np.sqrt(np.mean(seg ** 2))) if len(seg) else 0.0)

    nz = [r for r in rms_vals if r > 0]
    med = float(np.median(nz)) if nz else 0.1
    loud = float(np.percentile(nz, 78)) if nz else 0.15
    soft = med * 0.72

    plan: list[dict] = []
    counts: dict[str, int] = {}
    for x, rms in zip(lines, rms_vals):
        en_raw = x.get("en", "").strip()
        en = normalize_en_text(en_raw)
        is_loud = rms >= loud
        is_soft = rms <= soft
        emo = "neutral"
        if en:
            if SURP_KW.search(en_raw) or (en_raw.lower().rstrip(".!") == "wait" and is_loud):
                emo = "surprised"
            elif SAD_KW.search(en_raw) and not is_loud:
                emo = "sad"
            elif FEAR_KW.search(en_raw) and (is_loud or "?" in en_raw or "!" in en_raw or is_soft):
                emo = "fearful"
            elif ANGER_KW.search(en_raw) and (is_loud or "!" in en_raw or rms >= med * 0.95):
                emo = "angry"
            elif is_loud and en_raw.endswith("!") and len(en_raw.split()) <= 8:
                emo = "angry"
        counts[emo] = counts.get(emo, 0) + 1
        plan.append({"id": x["id"], "en": en, "emotion": emo})

    print(f"[5.2-EN] Hybrid emotion plan ({len(plan)} lines): {counts}", flush=True)
    return plan


def synthesize_en_neutts2e(
    lines: list[dict],
    orig_vocals: np.ndarray,
    work_dir: Path,
    speaker: str = "emily",
    batch_size: int = 64,
    neutts_python: str = "/opt/neutts_venv/bin/python",
) -> dict[int, np.ndarray]:
    """Sinh giọng Tiếng Anh bản địa bằng NeuTTS-2E (batch_size=64, bucket sort) rồi resample lên 48kHz."""
    py_exe = neutts_python if Path(neutts_python).exists() else sys.executable
    plan = build_en_hybrid_plan(lines, orig_vocals, TARGET_SR)

    clips_24k = work_dir / "en_clips_24k"
    clips_24k.mkdir(parents=True, exist_ok=True)
    plan_p = work_dir / "en_hybrid_plan.json"
    plan_p.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")

    batch_mod_dir = str(Path(__file__).resolve().parent)
    runner = work_dir / "run_neutts2e_step5.py"
    runner.write_text(
        "\n".join([
            "import json, sys, time",
            "from pathlib import Path",
            "import soundfile as sf",
            "from neutts import NeuTTS2E",
            f"sys.path.insert(0, {batch_mod_dir!r})",
            "from neutts2e_batch import infer_neutts2e_batch",
            f"plan = json.loads(Path({str(plan_p)!r}).read_text(encoding='utf-8'))",
            f"clips_dir = Path({str(clips_24k)!r})",
            "todo = [x for x in plan if x['en'].strip() and not (clips_dir / f\"{x['id']:05d}.wav\").exists()]",
            "print('[5.2-EN] NeuTTS-2E (' + " + repr(speaker) + " + f') total={len(plan)}, todo={len(todo)}', flush=True)",
            "if todo:",
            "    tts = NeuTTS2E(backbone_device='cuda', codec_device='cuda')",
            "    tts.warmup()",
            "    t0 = time.time()",
            "    done = 0",
            "    ckpt = max(128, bs * 5)".replace("bs", str(int(batch_size))),
            "    for s in range(0, len(todo), ckpt):",
            "        sub = todo[s : s + ckpt]",
            f"        wavs = infer_neutts2e_batch(tts, [x['en'] for x in sub], speaker={speaker!r}, emotions=[x['emotion'] for x in sub], batch_size={int(batch_size)}, sort_by_length=True)",
            "        for it, w in zip(sub, wavs):",
            "            sf.write(str(clips_dir / f\"{it['id']:05d}.wav\"), w, 24000)",
            "        done += len(sub)",
            "        dt = time.time() - t0",
            "        print(f'[5.2-EN] {done}/{len(todo)} in {dt:.1f}s ({dt/done:.3f}s/line)', flush=True)",
        ]),
        encoding="utf-8",
    )
    subprocess.run([py_exe, "-u", str(runner)], check=True)

    clips: dict[int, np.ndarray] = {}
    for item in lines:
        wp = clips_24k / f"{item['id']:05d}.wav"
        if not wp.exists():
            continue
        w, wsr = sf.read(str(wp), dtype="float32")
        if w.ndim > 1:
            w = w.mean(axis=1)
        if wsr != TARGET_SR:
            w = librosa.resample(w, orig_sr=wsr, target_sr=TARGET_SR)
        clips[item["id"]] = trim_silence(w.astype(np.float32), top_db=36.0)
    return clips


def parse_ts(ts: str | float | int) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    s_raw = str(ts).strip()
    if ":" not in s_raw:
        return float(s_raw)
    h, m, s_ms = s_raw.split(":")
    s, ms = s_ms.replace(".", ",").split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def fmt_srt_ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms == 1000:
        s += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def trim_silence(wav: np.ndarray, top_db: float = 38.0) -> np.ndarray:
    if len(wav) < 400:
        return wav
    yt, _ = librosa.effects.trim(wav, top_db=top_db)
    return yt if len(yt) >= 400 else wav


def fit_to_slot(wav: np.ndarray, sr: int, max_dur: float, max_speed: float = 1.22, allow_cut: bool = False) -> np.ndarray:
    """Fit speech clip inside available slot cleanly via FFmpeg atempo (cap speed <= 1.28x to prevent voice distortion)."""
    dur = len(wav) / sr
    if dur <= max_dur or max_dur <= 0.15:
        return wav
    rate = dur / max_dur
    if not allow_cut:
        # Keep <= max_speed (e.g. 1.20x) so VieNeu voice stays smooth and natural
        rate = min(max_speed, rate)
    else:
        rate = min(max_speed, rate)
    if rate <= 1.03:
        return wav
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.wav"
        out_p = Path(td) / "out.wav"
        sf.write(str(in_p), wav.astype(np.float32), sr, subtype="PCM_16")
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-i", str(in_p),
            "-af", f"atempo={rate:.4f}", str(out_p),
        ], check=True)
        stretched, _ = sf.read(str(out_p), dtype="float32")
        if stretched.ndim > 1:
            stretched = np.mean(stretched, axis=1)
    if allow_cut:
        max_samp = int(max_dur * sr)
        if len(stretched) > max_samp:
            fade = min(480, max_samp // 4)
            stretched = stretched[:max_samp].copy()
            if fade > 0:
                stretched[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return stretched.astype(np.float32)


def pick_vieneu_roles(tts, single_voice: str = "Ngọc Huyền") -> dict[str, tuple[str, dict]]:
    """Chuẩn quy trình đã duyệt: dùng 1 giọng đối thoại tự nhiên êm tai duy nhất (Ngọc Huyền) cho toàn bộ vai Tiếng Việt."""
    presets = tts.list_preset_voices()
    print(f"[5.1] VieNeu preset voices ({len(presets)}): {presets[:8]}", flush=True)
    target = next(
        (p for p in presets if single_voice.lower() in p[0].lower() or single_voice.lower() == p[1].lower()),
        None,
    )
    if target is None:
        raise RuntimeError(f"Không tìm thấy giọng cố định '{single_voice}' trong VieNeu presets: {presets}")
    print(f"  -> Single Vietnamese voice for ALL roles: {target[0]} ({target[1]})", flush=True)
    vdict = tts.get_preset_voice(target[1])
    return {
        "NAM_TRE": (target[0], vdict),
        "NAM_GIA": (target[0], vdict),
        "NU_TRE": (target[0], vdict),
        "NU_GIA": (target[0], vdict),
    }


def _auto_vieneu_batch() -> int:
    try:
        import torch
        if torch.cuda.is_available():
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if vram_gb >= 22.0:
                return 96
            if vram_gb >= 14.0:
                return 64
    except Exception:
        pass
    return 32


def preflight_gpu_check(allow_cpu: bool = False, need_render: bool = True, need_zerocopy: bool = True) -> None:
    """Fail fast before doing any heavy work if CUDA / NVENC / PyNvVideoCodec is unavailable."""
    if allow_cpu:
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError(
            "FATAL: torch.cuda.is_available() is False! Refusing to run VieNeu-TTS on CPU. "
            "Check CUDA / PyTorch cu124 installation or pass --allow-cpu if intentional."
        )
    if need_render:
        pick_video_encoder(allow_cpu=False)
        if need_zerocopy:
            try:
                import PyNvVideoCodec  # noqa: F401
            except Exception as e:
                raise RuntimeError(
                    f"FATAL: PyNvVideoCodec is not importable ({e})! Refusing slow CPU/pipe fallback."
                )


def synthesize_vieneu(lines: list[dict], single_voice: str = "Ngọc Huyền", allow_cpu: bool = False) -> dict[int, np.ndarray]:
    import torch
    from vieneu import Vieneu

    if not allow_cpu and not torch.cuda.is_available():
        raise RuntimeError("FATAL: CUDA unavailable for VieNeu-TTS. Refusing CPU fallback.")
    t0 = time.time()
    tts = Vieneu(mode="v3turbo", device="cuda" if torch.cuda.is_available() else "cpu")
    role_voices = pick_vieneu_roles(tts, single_voice=single_voice)
    clips: dict[int, np.ndarray] = {}

    todo = [x for x in lines if x.get("vi", "").strip()]
    if todo:
        texts = [x["vi"].strip() for x in todo]
        _, voice_dict = role_voices["NU_TRE"]
        bs = _auto_vieneu_batch()
        print(f"[5.1] VieNeu single-voice batch ({single_voice}, batch_size={bs}): {len(texts)} lines...", flush=True)
        wavs = tts.infer_batch(texts, voice=voice_dict, batch_size=bs, apply_watermark=False)
        for item, wav in zip(todo, wavs):
            w = np.asarray(wav, dtype=np.float32)
            if w.ndim > 1:
                w = np.mean(w, axis=1)
            clips[item["id"]] = trim_silence(w)
        try:
            import torch
            if torch.cuda.is_available():
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                print(f"[5.1] VieNeu peak GPU VRAM used: {peak_mb:.0f} MB", flush=True)
        except Exception:
            pass

    tts.close()
    del tts
    import gc
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    print(f"[OK] VieNeu synthesized {len(clips)} lines in {time.time() - t0:.1f}s", flush=True)
    return clips


def ensure_edge_tts():
    if importlib.util.find_spec("edge_tts") is not None:
        return
    subprocess.run(["pip", "install", "--no-cache-dir", "-q", "edge-tts"], check=True)


async def _synth_edge_lang(lang: str, lines: list[dict], tmp_dir: Path) -> dict[int, np.ndarray]:
    import edge_tts

    voice = NATIVE_FEMALE_VOICES[lang]
    sem = asyncio.Semaphore(12)
    clips: dict[int, np.ndarray] = {}

    async def one(idx: int, item: dict):
        text = item.get(lang, "").strip()
        if not text:
            return
        st = parse_ts(item["start"])
        en = parse_ts(item["end"])
        next_st = parse_ts(lines[idx + 1]["start"]) if idx + 1 < len(lines) else en + 2.0
        avail = max(en - st, min(next_st - st - 0.05, (en - st) + 0.55))
        # Estimate natural speaking seconds (~13 chars/s EN, ~6 chars/s JA/KO) to pick clean native rate upfront
        cps = 13.0 if lang == "en" else 5.5
        est = max(0.5, len(text) / cps)
        ratio = est / max(0.35, avail)
        pct = min(32, max(0, int((ratio - 1.0) * 100)))
        rate_str = f"+{pct}%"
        mp3_path = tmp_dir / f"{lang}_{item['id']:04d}.mp3"
        async with sem:
            for attempt in range(6):
                try:
                    comm = edge_tts.Communicate(text, voice=voice, rate=rate_str)
                    await comm.save(str(mp3_path))
                    break
                except Exception as exc:
                    if attempt == 5:
                        print(f"[WARN] Edge-TTS failed {lang} line #{item['id']}: {exc}", flush=True)
                        return
                    await asyncio.sleep(0.8 * (attempt + 1))
        wav, _ = librosa.load(str(mp3_path), sr=TARGET_SR, mono=True)
        clips[item["id"]] = trim_silence(wav.astype(np.float32), top_db=34.0)

    await asyncio.gather(*(one(i, x) for i, x in enumerate(lines)))
    return clips


def soft_limit(arr: np.ndarray, knee: float = 0.78, ceil: float = 0.96) -> np.ndarray:
    """Apply smooth soft-knee limiting above `knee` up to `ceil` without shrinking quiet speech."""
    head = ceil - knee
    mag = np.abs(arr)
    over = mag > knee
    if np.any(over):
        out = arr.copy()
        out[over] = np.sign(arr[over]) * (knee + head * np.tanh((mag[over] - knee) / head))
        return out
    return arr


def build_timeline_and_mix(
    lines: list[dict],
    clips: dict[int, np.ndarray],
    vocals_path: Path,
    instr_path: Path,
    total_samples: int,
    out_m4a: Path,
    tmp_dir: Path,
    bgm_duck: float = 0.0,
    orig_keep: float = 0.0,
    orig_floor: float = 0.0,
    level_bgm: bool = False,
    voice_reverb: bool = True,
    room_tone_db: float = -90.0,
    match_orig_voice: bool = False,
    voice_mult: float = 1.0,
    master_gain: float = 1.0,
    bgm_gain: float = 0.0,
):
    import gc

    hop = 480  # 10ms frame resolution
    n_frames = (total_samples + hop - 1) // hop

    voice_mmap_path = tmp_dir / f"{out_m4a.stem}_voice.mmap"
    voice_track = np.memmap(voice_mmap_path, dtype=np.float32, mode="w+", shape=(total_samples,))
    # Keep non-dialogue vocals (crowd cheers, laughter, fight grunts) outside subtitle spans
    orig_keep_frames = np.ones(n_frames, dtype=np.float32) * float(orig_keep)

    voice_gain = VOICE_GAIN
    if match_orig_voice:
        # Measure active RMS of original vocals & synthesized clips so dubbing matches original voice loudness
        orig_sq, orig_cnt = 0.0, 0
        with sf.SoundFile(str(vocals_path), "r") as fv_rms:
            while True:
                blk = fv_rms.read(frames=48000 * 30, dtype="float32", always_2d=False)
                if len(blk) == 0:
                    break
                if blk.ndim > 1:
                    blk = np.mean(blk, axis=1)
                act = blk[np.abs(blk) > 0.015]
                if len(act) > 0:
                    orig_sq += float(np.sum(act.astype(np.float64) ** 2))
                    orig_cnt += int(len(act))
        dub_sq, dub_cnt = 0.0, 0
        for w in clips.values():
            if w is not None and len(w) > 0:
                act = w[np.abs(w) > 0.015]
                if len(act) > 0:
                    dub_sq += float(np.sum(act.astype(np.float64) ** 2))
                    dub_cnt += int(len(act))
        if orig_cnt > 0 and dub_cnt > 0:
            orig_rms = (orig_sq / orig_cnt) ** 0.5
            dub_rms = (dub_sq / dub_cnt) ** 0.5
            if dub_rms > 1e-5:
                voice_gain = float(np.clip((orig_rms / dub_rms) * float(voice_mult), 0.70, 2.50))
                print(f"[AUDIO-MATCH] orig_rms={orig_rms:.4f}, dub_rms={dub_rms:.4f}, mult={voice_mult:.2f} -> voice_gain={voice_gain:.3f}", flush=True)

    from concurrent.futures import ThreadPoolExecutor

    def _prepare_clip(idx: int, item: dict, w: np.ndarray | None) -> tuple[int, float, float, np.ndarray | None]:
        st = parse_ts(item["start"])
        en = parse_ts(item["end"])
        if w is None or len(w) == 0:
            return idx, st, en, None
        next_st = parse_ts(lines[idx + 1]["start"]) if idx + 1 < len(lines) else total_samples / TARGET_SR
        # Single-pass gentle speed-up capped at 1.20x; NEVER slice/cut words (allow_cut=False)
        allowed_end = max(en, min(next_st - 0.03, en + 0.85))
        max_dur = max(0.35, allowed_end - st)
        w_fit = fit_to_slot(w, TARGET_SR, max_dur, max_speed=1.20, allow_cut=False)
        # Apply voice gain with smooth soft-knee limiting
        w_fit = soft_limit(w_fit * voice_gain, knee=0.78, ceil=0.95)
        return idx, st, en, w_fit

    tasks = [(idx, item, clips.pop(item["id"], None)) for idx, item in enumerate(lines)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        fitted = list(pool.map(lambda args: _prepare_clip(*args), tasks))

    prev_end_sec = 0.0
    for idx, st, en, w_fit in fitted:
        mute_end_sec = en + 0.10
        if w_fit is not None and len(w_fit) > 0:
            dur_sec = len(w_fit) / TARGET_SR
            # Allow slight -0.10s pre-shift into prior silence if needed, and never overlap previous cue
            next_st = parse_ts(lines[idx + 1]["start"]) if idx + 1 < len(lines) else total_samples / TARGET_SR
            actual_st = max(st, prev_end_sec + 0.03)
            if actual_st + dur_sec > next_st - 0.03 and st - 0.10 > prev_end_sec + 0.03:
                actual_st = max(prev_end_sec + 0.03, st - 0.10)
            s0 = int(actual_st * TARGET_SR)
            s1 = min(total_samples, s0 + len(w_fit))
            if s1 > s0:
                voice_track[s0:s1] += w_fit[: s1 - s0]
                prev_end_sec = s1 / TARGET_SR
                mute_end_sec = max(mute_end_sec, prev_end_sec + 0.06)

        f0 = max(0, int((st - 0.08) * TARGET_SR // hop))
        f1 = min(n_frames, int(mute_end_sec * TARGET_SR // hop) + 1)
        orig_keep_frames[f0:f1] = 0.0

    clips.clear()
    gc.collect()
    voice_track.flush()

    fade_win = np.ones(15, dtype=np.float32) / 15.0
    orig_keep_smooth = np.convolve(orig_keep_frames, fade_win, mode="same")
    orig_keep_smooth[:15] = orig_keep_frames[:15]
    orig_keep_smooth[-15:] = orig_keep_frames[-15:]
    if orig_floor > 0.0:
        orig_keep_smooth = np.maximum(orig_keep_smooth, float(orig_floor))

    env = np.zeros(n_frames, dtype=np.float32)
    for f_start in range(0, n_frames, 20000):
        f_end = min(n_frames, f_start + 20000)
        s_start = f_start * hop
        s_end = min(total_samples, f_end * hop)
        chunk = np.asarray(voice_track[s_start:s_end], dtype=np.float32)
        need = (f_end - f_start) * hop
        if len(chunk) < need:
            chunk = np.pad(chunk, (0, need - len(chunk)))
        env[f_start:f_end] = np.max(np.abs(chunk.reshape(f_end - f_start, hop)), axis=1)

    active = (env > 0.015).astype(np.float32)
    # Hangover 1.2s (120 frames) so short pauses between lines do NOT pump BGM up and down
    hang_frames = 120
    held = active.copy()
    if hang_frames > 1:
        # Forward dilation: keep active=1 for 1.2s after speech ends
        c = np.cumsum(np.insert(active, 0, 0.0))
        win_sum = np.zeros_like(active)
        win_sum[:hang_frames] = c[1:hang_frames + 1]
        win_sum[hang_frames:] = c[hang_frames + 1:] - c[1:-hang_frames]
        held = (win_sum > 0).astype(np.float32)
    # Smooth attack/release (~0.6s window = 61 frames) so BGM transitions seamlessly
    win = np.ones(61, dtype=np.float32) / 61.0
    smooth = np.clip(np.convolve(held, win, mode="same") * 1.25, 0.0, 1.0)
    gain_frames = 1.0 - float(bgm_duck) * smooth

    mix_instr_path = instr_path
    leveled_instr_path = tmp_dir / f"{out_m4a.stem}_instr_leveled.flac"
    if level_bgm:
        print("[5.2] Leveling instrumental BGM dynamics (acompressor) to remove source pumping...", flush=True)
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-i", str(instr_path),
            "-af", "acompressor=threshold=-38dB:ratio=5:attack=10:release=220:makeup=3.5,dynaudnorm=f=120:g=11:p=0.90:m=15.0:s=10.0,alimiter=limit=0.18:attack=5:release=120,volume=-3dB",
            "-ar", str(TARGET_SR), "-c:a", "flac", str(leveled_instr_path),
        ], check=True)
        mix_instr_path = leveled_instr_path

    # Auto-headroom for hot BGM stems (prevents limiter crushing/cutting BGM when dubbed voice speaks)
    bgm_scale = 1.0
    if bgm_gain and float(bgm_gain) > 0.0:
        bgm_scale = float(bgm_gain)
    else:
        try:
            with sf.SoundFile(str(mix_instr_path), "r") as fi_m:
                step_f = max(1, int(fi_m.frames // 20))
                sq_sum = 0.0
                n_cnt = 0
                for off in range(0, fi_m.frames, step_f):
                    fi_m.seek(off)
                    blk = fi_m.read(frames=min(48000, fi_m.frames - off), dtype="float32", always_2d=True)
                    if blk.size == 0:
                        continue
                    mono = np.mean(blk, axis=1)
                    sq_sum += float(np.sum(mono * mono))
                    n_cnt += len(mono)
                if n_cnt > 0:
                    instr_rms = float(np.sqrt(sq_sum / n_cnt))
                    instr_db = 20.0 * np.log10(max(instr_rms, 1e-9))
                    target_db = -22.0
                    if instr_db > target_db:
                        bgm_scale = float(np.clip(10.0 ** ((target_db - instr_db) / 20.0), 0.30, 1.0))
                        print(f"[BGM-HEADROOM] instrumental={instr_db:.1f} dBFS (hot) -> constant gain={bgm_scale:.3f} ({20*np.log10(bgm_scale):.1f} dB) to keep BGM smooth", flush=True)
        except Exception as _he:
            print(f"[BGM-HEADROOM-WARN] {_he}", flush=True)

    block_frames = 30000  # 300s per streaming block (~115 MB RAM)
    # Pipe PCM s16le thẳng sang FFmpeg để tránh giới hạn 4 GiB của file RIFF WAV khi phim dài > 6h12m
    ff_proc = subprocess.Popen(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "s16le", "-ar", str(TARGET_SR), "-ac", "2", "-i", "pipe:0",
            "-c:a", "aac", "-b:a", "128k", "-ar", str(TARGET_SR), "-ac", "2",
            str(out_m4a),
        ],
        stdin=subprocess.PIPE,
    )
    try:
        with sf.SoundFile(str(vocals_path), "r") as fv, sf.SoundFile(str(mix_instr_path), "r") as fi:
            for f0 in range(0, n_frames, block_frames):
                f1 = min(n_frames, f0 + block_frames)
                s0 = f0 * hop
                s1 = min(total_samples, f1 * hop)
                n_samp = s1 - s0
                if n_samp <= 0:
                    break

                v_blk = fv.read(frames=n_samp, dtype="float32", always_2d=False)
                if v_blk.ndim > 1:
                    v_blk = np.mean(v_blk, axis=1)
                if len(v_blk) < n_samp:
                    v_blk = np.pad(v_blk, (0, n_samp - len(v_blk)))

                i_blk = fi.read(frames=n_samp, dtype="float32", always_2d=True)
                if i_blk.shape[1] == 1:
                    i_blk = np.column_stack([i_blk[:, 0], i_blk[:, 0]])
                elif i_blk.shape[1] > 2:
                    i_blk = i_blk[:, :2]
                if len(i_blk) < n_samp:
                    i_blk = np.pad(i_blk, ((0, n_samp - len(i_blk)), (0, 0)))

                # Dùng float64 cho lưới sample vì float32 mất độ chính xác sau 2^24 mẫu (~5.8 phút ở 48kHz)
                f_slice_end = min(n_frames, f1 + 1)
                f_grid = np.arange(f0, f_slice_end, dtype=np.float64) * hop
                s_grid = np.arange(s0, s1, dtype=np.float64)
                ok_blk = np.interp(s_grid, f_grid, orig_keep_smooth[f0:f_slice_end]).astype(np.float32)
                gn_blk = np.interp(s_grid, f_grid, gain_frames[f0:f_slice_end]).astype(np.float32)

                amb_blk = v_blk * ok_blk
                mixed_blk = i_blk * np.float32(bgm_scale)
                mixed_blk[:, 0] += amb_blk
                mixed_blk[:, 1] += amb_blk
                mixed_blk *= gn_blk[:, None]
                vt_blk = np.asarray(voice_track[s0:s1], dtype=np.float32)
                if voice_reverb and len(vt_blk) > 0:
                    d2 = 1488  # 31ms @ 48kHz
                    d1 = 816   # 17ms @ 48kHz
                    pad_start = max(0, s0 - d2)
                    ctx = np.asarray(voice_track[pad_start:s1], dtype=np.float32)
                    if s0 < d2:
                        ctx = np.pad(ctx, (d2 - s0, 0))
                    tap1 = ctx[d2 - d1 : d2 - d1 + len(vt_blk)]
                    tap2 = ctx[: len(vt_blk)]
                    vt_blk = vt_blk + 0.08 * tap1 + 0.04 * tap2
                mixed_blk[:, 0] += vt_blk
                mixed_blk[:, 1] += vt_blk
                if room_tone_db > -80.0:
                    # Subtle warm low-passed room tone (zero melody) to fill -60dBFS AI gaps
                    rng = np.random.default_rng(s0)
                    wn = rng.standard_normal(len(vt_blk), dtype=np.float32)
                    # Simple 1-pole low-pass (~500Hz @ 48kHz, alpha=0.06) for warm brown/room ambience
                    rt = np.empty_like(wn)
                    acc = np.float32(0.0)
                    a = np.float32(0.06)
                    for k_rt in range(len(wn)):
                        acc = acc + a * (wn[k_rt] - acc)
                        rt[k_rt] = acc
                    rt_rms = float(np.sqrt(np.mean(rt ** 2) + 1e-12))
                    target_amp = 10.0 ** (float(room_tone_db) / 20.0)
                    rt *= np.float32(target_amp / rt_rms)
                    mixed_blk[:, 0] += rt
                    mixed_blk[:, 1] += rt
                if master_gain != 1.0:
                    mixed_blk *= float(master_gain)
                mixed_blk = soft_limit(mixed_blk, knee=0.88, ceil=0.97)
                pcm16 = (np.clip(mixed_blk, -1.0, 1.0) * 32767.0).astype("<i2")
                ff_proc.stdin.write(pcm16.tobytes())
    finally:
        if ff_proc.stdin and not ff_proc.stdin.closed:
            ff_proc.stdin.close()
        ret = ff_proc.wait()
        if getattr(voice_track, "_mmap", None) is not None:
            voice_track._mmap.close()
        del voice_track
        gc.collect()
        try:
            voice_mmap_path.unlink(missing_ok=True)
            leveled_instr_path.unlink(missing_ok=True)
        except OSError:
            pass
    if ret != 0:
        raise subprocess.CalledProcessError(ret, ff_proc.args)


def pick_video_encoder(allow_cpu: bool = False) -> tuple[str, list[str]]:
    last_err = ""
    for enc, args in (
        ("hevc_nvenc", ["-c:v", "hevc_nvenc", "-rc", "vbr", "-cq", "25", "-b:v", "1500k", "-maxrate", "2500k", "-bufsize", "5000k", "-preset", "p6", "-multipass", "fullres", "-spatial-aq", "1", "-temporal-aq", "1", "-pix_fmt", "yuv420p", "-tag:v", "hvc1"]),
        ("h264_nvenc", ["-c:v", "h264_nvenc", "-rc", "vbr", "-cq", "24", "-b:v", "1800k", "-maxrate", "2800k", "-bufsize", "5600k", "-preset", "p6", "-multipass", "fullres", "-spatial-aq", "1", "-temporal-aq", "1", "-pix_fmt", "yuv420p"]),
    ):
        r = subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=640x640:d=0.2",
            "-c:v", enc, "-f", "null", "-",
        ], capture_output=True, text=True)
        if r.returncode == 0:
            return enc, args
        last_err = (r.stderr or r.stdout or "").strip()
    if not allow_cpu:
        raise RuntimeError(
            f"FATAL: Neither hevc_nvenc nor h264_nvenc is available ({last_err}). "
            "Refusing to fall back to CPU libx264! Pass --allow-cpu only if intentional."
        )
    return "libx264", ["-c:v", "libx264", "-crf", "26", "-b:v", "800k", "-maxrate", "1300k", "-bufsize", "2600k", "-preset", "veryfast", "-pix_fmt", "yuv420p"]


def srt_to_vtt(srt_path: Path, vtt_path: Path):
    txt = srt_path.read_text(encoding="utf-8")
    vtt_body = re.sub(r"(\d{2}:\d{2}:\d{2}),(\d{3})", r"\1.\2", txt)
    header = (
        "WEBVTT\n\n"
        "STYLE\n"
        "::cue {\n"
        "  color: #FFEB50;\n"
        "  background-color: rgba(0, 0, 0, 0.55);\n"
        "  text-shadow: 0 2px 3px #000000;\n"
        "}\n\n"
    )
    vtt_path.write_text(header + vtt_body, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Step 5 GPU: VieNeu-TTS + Edge-TTS + Ducking + NVENC Blur Render.")
    ap.add_argument("video", type=Path, help="Normalized video (.mp4)")
    ap.add_argument("vocals", type=Path, help="vocals_48k_mono.flac (used as voice clone ref)")
    ap.add_argument("instrumental", type=Path, help="instrumental_48k.flac")
    ap.add_argument("role_lines", type=Path, help="role_lines.json")
    ap.add_argument("blur_config", type=Path, help="blur_config.json")
    ap.add_argument("out_dir", type=Path, help="Output directory")
    ap.add_argument("--name", default="Phim_P1.mp4", help="Output master MP4 filename (audio/subtitles match its stem for MPC-HC)")
    ap.add_argument("--langs", default="vi", help="Comma-separated tracks to synthesize (default: vi; ja/ko are subtitle-only)")
    ap.add_argument("--vi-voice", default="Ngọc Huyền", help="Fixed Vietnamese voice preset (default: Ngọc Huyền)")
    ap.add_argument("--en-engine", choices=["neutts2e", "edge"], default="neutts2e", help="English TTS engine (default: neutts2e)")
    ap.add_argument("--en-voice", default="emily", help="Fixed English NeuTTS-2E voice preset (default: emily)")
    ap.add_argument("--en-batch-size", type=int, default=64, help="NeuTTS-2E batch size (default: 64)")
    ap.add_argument("--en-python", default="/opt/neutts_venv/bin/python", help="Python interpreter with neutts installed")
    ap.add_argument("--watermark", type=Path, default=Path(__file__).resolve().parent.parent / "branding" / "MT_Reel_Strip_Watermark.png", help="Optional strip watermark PNG overlaid at ~10%% opacity")
    ap.add_argument("--no-blur", action="store_true", default=True, help="Skip bottom subtitle blurring (default: True, keep original video 100%% sharp)")
    ap.add_argument("--wm-y-offset", type=int, default=-160, help="Vertical offset in px for watermark relative to blur_box (default: -160, above subtitles)")
    ap.add_argument("--skip-render", action="store_true", help="Only synthesize/mix audio tracks, skip video render")
    ap.add_argument("--no-rotate-copy", action="store_true", help="Skip generating <stem>_xoay_ngang.mp4 (rotation=90 stream copy)")
    ap.add_argument("--landscape", action="store_true", help="Render 1920x1080 dynamic blurred-bg shifted 30%% right instead of 1080x1920 + _xoay_ngang.mp4")
    ap.add_argument("--bgm-duck", type=float, default=0.0, help="BGM ducking amount during speech (default: 0.0 = 100%% original BGM, untouched)")
    ap.add_argument("--bgm-gain", type=float, default=0.0, help="Constant BGM gain multiplier (0.0 = auto headroom to -22 dBFS if instrumental is too hot)")
    ap.add_argument("--orig-keep", type=float, default=0.0, help="Original vocal level kept outside dialogue (0.0 = clean Vietnamese dub)")
    ap.add_argument("--orig-floor", type=float, default=0.0, help="Steady ambient floor of original track kept everywhere (default: 0.0)")
    ap.add_argument("--no-level-bgm", action="store_true", help="Disable acompressor leveling on instrumental BGM")
    ap.add_argument("--no-voice-reverb", action="store_true", help="Disable subtle micro-reverb on dubbed voice")
    ap.add_argument("--room-tone-db", type=float, default=-90.0, help="Warm neutral room-tone level in dBFS (-90 to disable, default: -90.0)")
    ap.add_argument("--match-orig-voice", action="store_true", help="Match dubbing active RMS loudness to original vocals_48k_mono.flac")
    ap.add_argument("--voice-mult", type=float, default=1.25, help="Multiplier applied on top of matched original voice RMS (e.g. 1.25 = +25%%)")
    ap.add_argument("--master-gain", type=float, default=1.0, help="Final master gain before soft-limiter (e.g. 1.80 = +5.1 dB for quiet Bilibili sources)")
    ap.add_argument("--hardsub-events", type=Path, default=None, help="Optional hardsub_events.json from Step 3.2 for exact blur gating/boxes")
    ap.add_argument("--hardsub-gate-srt", type=Path, default=None, help="Optional zh_hardsub_raw.srt for exact hardsub blur time-gate")
    ap.add_argument("--render-workers", type=int, default=0, help="Parallel PyNvVideoCodec workers (0=auto: 4 for >=10m, 3 for >=2m, 1 for <2m)")
    ap.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback (disabled by default to prevent slow costly runs)")
    args = ap.parse_args()

    preflight_gpu_check(
        allow_cpu=args.allow_cpu,
        need_render=not args.skip_render,
        need_zerocopy=(not args.skip_render) and (not args.landscape),
    )

    t_all = time.time()
    gpu_samples: list[tuple[float, float, float, float, float]] = []
    stop_mon = False

    def _mon_gpu():
        import threading as _th
        while not stop_mon:
            try:
                r = subprocess.run(
                    ["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,power.draw", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, timeout=4,
                )
                if r.returncode == 0 and r.stdout.strip():
                    parts = [float(x.strip()) for x in r.stdout.strip().splitlines()[0].split(",")[:5]]
                    if len(parts) == 5:
                        gpu_samples.append(tuple(parts))
            except Exception:
                pass
            time.sleep(2.0)

    import threading
    mon_th = threading.Thread(target=_mon_gpu, daemon=True)
    mon_th.start()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.name).stem
    sub_dir = args.out_dir / "subtitles"
    sub_dir.mkdir(exist_ok=True)

    lines = json.loads(args.role_lines.read_text(encoding="utf-8"))
    meta_re = re.compile(r"^\s*\[[^\]]+\]\s*\.?\s*$")
    silent_speakers = {"", "chú thích", "biển hiệu", "tiêu đề", "tiếng cười", "âm thanh"}
    silent_zh_re = re.compile(r"^(?:第.{1,4}[集季部幕回]|剧终|全剧终|本集完|大结局|第.{1,3}季完|未完待续|敬请期待.*)$")
    dub_lines = []
    rescued_cnt = 0
    for x in lines:
        vi_s = str(x.get("vi", ""))
        if meta_re.match(vi_s):
            continue
        vr_s = str(x.get("voice_role", "")).strip().upper()
        if vr_s == "CHU_THICH_CAM":
            spk_s = str(x.get("speaker", "")).strip().lower()
            zh_s = str(x.get("zh", "")).strip()
            if spk_s in silent_speakers or silent_zh_re.match(zh_s):
                continue
            # Safety guard: preserve real dialogue mislabeled as CHU_THICH_CAM
            x["voice_role"] = "NAM_TRE" if str(x.get("role", "")).strip().upper().startswith("NAM") else "NU_TRE"
            rescued_cnt += 1
        dub_lines.append(x)
    skipped_cnt = len(lines) - len(dub_lines)
    if rescued_cnt:
        print(f"[5.0-GUARD] Rescued {rescued_cnt} dialogue lines that had CHU_THICH_CAM tag", flush=True)
    if skipped_cnt:
        print(f"[5.0] Filtered {skipped_cnt} CHU_THICH_CAM/meta lines -> {len(dub_lines)} dialogue lines for TTS & SRT", flush=True)
    lines = dub_lines
    blur_cfg = json.loads(args.blur_config.read_text(encoding="utf-8"))
    vf_blur = blur_cfg.get("ffmpeg_filter")
    if not vf_blur:
        bb = blur_cfg["blur_box"]
        sig = int(blur_cfg.get("sigma", 22))
        vf_blur = f"split[main][tmp];[tmp]crop={int(bb['w'])}:{int(bb['h'])}:{int(bb['x'])}:{int(bb['y'])},gblur=sigma={sig}[blurred];[main][blurred]overlay={int(bb['x'])}:{int(bb['y'])}"

    print("[5.0] Inspecting vocals & instrumental 48kHz metadata...", flush=True)
    v_info = sf.info(str(args.vocals))
    i_info = sf.info(str(args.instrumental))
    if i_info.samplerate != TARGET_SR:
        raise RuntimeError(f"Expected 48kHz instrumental, got {i_info.samplerate}")
    if v_info.samplerate != TARGET_SR:
        raise RuntimeError(f"Expected 48kHz vocals, got {v_info.samplerate}")
    base_samples = min(i_info.frames, v_info.frames) if v_info.frames else i_info.frames
    try:
        vd_out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=duration", "-of", "default=noprint_wrappers=1:nokey=1",
                str(args.video),
            ],
            text=True,
        ).strip()
        video_dur_s = float(vd_out)
    except Exception:
        video_dur_s = 0.0
    video_samples = int(round(video_dur_s * TARGET_SR)) if video_dur_s > 0 else 0
    total_samples = max(base_samples, video_samples) if video_samples > 0 else base_samples
    if total_samples > base_samples:
        print(f"[5.0] Padding trailing audio duration from {base_samples / TARGET_SR:.3f}s -> {total_samples / TARGET_SR:.3f}s to match video duration cleanly", flush=True)

    sub_langs = [lg for lg in ("vi", "en", "ja", "ko", "es") if lines and lg in lines[0]]
    for lang in sub_langs:
        blocks = [f"{idx}\n{fmt_srt_ts(parse_ts(x['start']))} --> {fmt_srt_ts(parse_ts(x['end']))}\n{x[lang]}\n" for idx, x in enumerate(lines, 1)]
        srt_p = sub_dir / f"{stem}.{lang}.srt"
        srt_p.write_text("\n".join(blocks), encoding="utf-8")

    wanted_langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    other_langs = [x for x in wanted_langs if x in ("en", "ja", "ko")]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        vi_m4a = args.out_dir / f"{stem}.vi.m4a"
        if "vi" in wanted_langs:
            # 1. VieNeu-TTS v3 Turbo (Fixed permanent Vietnamese voice: Ngọc Huyền)
            vi_clips = synthesize_vieneu(lines, single_voice=args.vi_voice, allow_cpu=args.allow_cpu)
            build_timeline_and_mix(
                lines, vi_clips, args.vocals, args.instrumental, total_samples, vi_m4a, tmp_dir,
                bgm_duck=args.bgm_duck, orig_keep=args.orig_keep, orig_floor=args.orig_floor,
                level_bgm=not args.no_level_bgm, voice_reverb=not args.no_voice_reverb, room_tone_db=args.room_tone_db,
                match_orig_voice=args.match_orig_voice, voice_mult=args.voice_mult, master_gain=args.master_gain,
                bgm_gain=args.bgm_gain,
            )

        # 2. English (NeuTTS-2E emily Cách A mặc định) & tùy chọn JA / KO nếu truyền thủ công
        if other_langs:
            edge_langs = [l for l in other_langs if not (l == "en" and args.en_engine == "neutts2e")]
            if edge_langs:
                ensure_edge_tts()
            orig_vocals_arr = None
            for lang in other_langs:
                tl = time.time()
                if lang == "en" and args.en_engine == "neutts2e":
                    if orig_vocals_arr is None:
                        orig_vocals_arr, _ = sf.read(str(args.vocals), dtype="float32")
                        if orig_vocals_arr.ndim > 1:
                            orig_vocals_arr = np.mean(orig_vocals_arr, axis=1)
                    lang_clips = synthesize_en_neutts2e(
                        lines,
                        orig_vocals_arr,
                        args.out_dir / "_en_work",
                        speaker=args.en_voice,
                        batch_size=args.en_batch_size,
                        neutts_python=args.en_python,
                    )
                    label = f"NeuTTS-2E:{args.en_voice}"
                else:
                    lang_clips = asyncio.run(_synth_edge_lang(lang, lines, tmp_dir))
                    label = NATIVE_FEMALE_VOICES[lang]
                out_m4a = args.out_dir / f"{stem}.{lang}.m4a"
                build_timeline_and_mix(
                    lines, lang_clips, args.vocals, args.instrumental, total_samples, out_m4a, tmp_dir,
                    bgm_duck=args.bgm_duck, orig_keep=args.orig_keep, orig_floor=args.orig_floor,
                    level_bgm=not args.no_level_bgm, voice_reverb=not args.no_voice_reverb, room_tone_db=args.room_tone_db,
                    match_orig_voice=args.match_orig_voice, voice_mult=args.voice_mult, master_gain=args.master_gain,
                    bgm_gain=args.bgm_gain,
                )
                print(f"[OK] {lang.upper()} ({label}) mixed in {time.time() - tl:.1f}s -> {out_m4a.name}", flush=True)

        if not args.skip_render:
            # 3. Render final blurred MP4 (+ watermark inside blur_box; default 1080x1920 + _xoay_ngang.mp4)
            enc_name, enc_flags = pick_video_encoder(allow_cpu=args.allow_cpu)
            out_mp4 = args.out_dir / f"{stem}.mp4"
            t_v = time.time()
            wm_path = args.watermark
            use_landscape = bool(args.landscape)
            has_wm = bool(wm_path and wm_path.exists() and "blur_box" in blur_cfg)

            gpu_render_script = Path(__file__).resolve().parent / "gpu_sharpen_blur_render.py"
            has_cuda = False
            try:
                import torch
                has_cuda = torch.cuda.is_available()
            except Exception:
                pass
            if (not use_landscape) and has_wm and enc_name in ("hevc_nvenc", "h264_nvenc") and has_cuda and gpu_render_script.exists():
                print(f"[5.3] Rendering video with Zero-Copy GPU ({gpu_render_script.name}, {enc_name})...", flush=True)
                gpu_cmd = [
                    sys.executable, "-u", str(gpu_render_script),
                    str(args.video), str(out_mp4),
                    "--watermark", str(wm_path),
                    "--blur-config", str(args.blur_config),
                    "--audio-file", str(vi_m4a),
                    "--color-grade",
                    "--codec", enc_name,
                    "--cas-strength", "0.22",
                    "--cq", "25" if enc_name == "hevc_nvenc" else "24",
                    "--bv", "1500k" if enc_name == "hevc_nvenc" else "1800k",
                    "--maxrate", "2500k" if enc_name == "hevc_nvenc" else "2800k",
                    "--preset", "p6",
                    "--workers", str(args.render_workers),
                ]
                if args.no_blur:
                    gpu_cmd += ["--no-blur"]
                gpu_cmd += ["--wm-y-offset", str(args.wm_y_offset)]
                if (not args.no_blur) and args.hardsub_events and args.hardsub_events.exists():
                    gpu_cmd += ["--hardsub-events", str(args.hardsub_events)]
                if (not args.no_blur) and args.hardsub_gate_srt and args.hardsub_gate_srt.exists():
                    gpu_cmd += ["--sub-srt", str(args.hardsub_gate_srt)]
                subprocess.run(gpu_cmd, check=True)
            else:
                if (not use_landscape) and (not args.allow_cpu):
                    raise RuntimeError(
                        "FATAL: Zero-Copy GPU render prerequisites missing (watermark/blur_box/CUDA/gpu_sharpen_blur_render.py). "
                        "Refusing slow CPU/FFmpeg fallback!"
                    )
                inputs = ["-i", str(args.video), "-i", str(vi_m4a)]
                if args.no_blur:
                    fc_parts = []
                    cur_v = "[0:v]"
                else:
                    fc_parts = [f"[0:v]{vf_blur}[vblur]"]
                    cur_v = "[vblur]"
                next_idx = 2

                if has_wm:
                    zones = blur_cfg.get("blur_zones") or []
                    if zones and len(zones) > 1:
                        n_z = len(zones)
                        wm_h = min(72, max(40, int(min(int(z["h"]) for z in zones) * 0.62)))
                        inputs.extend(["-loop", "1", "-i", str(wm_path)])
                        wm_outs = "".join(f"[wm{i}]" for i in range(n_z))
                        fc_parts.append(f"[{next_idx}:v]fps=30,scale=-1:{wm_h},format=rgba,colorchannelmixer=aa=0.10,split={n_z}{wm_outs}")
                        for i, z in enumerate(zones):
                            bx, by, bw, bh = int(z["x"]), int(z["y"]), int(z["w"]), int(z["h"])
                            en = f"lt(t,{z['end_s']})" if i == 0 else (f"gte(t,{z['start_s']})" if i == n_z - 1 else f"between(t,{z['start_s']},{z['end_s']})")
                            nxt_v = f"[vwm{i}]"
                            fc_parts.append(f"{cur_v}[wm{i}]overlay={bx}+({bw}-w)/2:{by}+({bh}-h)/2+({args.wm_y_offset}):enable='{en}':shortest=1{nxt_v}")
                            cur_v = nxt_v
                        next_idx += 1
                    else:
                        bb = blur_cfg["blur_box"]
                        bx, by, bw, bh = int(bb["x"]), int(bb["y"]), int(bb["w"]), int(bb["h"])
                        wm_h = min(72, max(40, int(bh * 0.62)))
                        inputs.extend(["-i", str(wm_path)])
                        fc_parts.append(f"[{next_idx}:v]scale=-1:{wm_h},format=rgba,colorchannelmixer=aa=0.10[wm]")
                        fc_parts.append(f"{cur_v}[wm]overlay={bx}+({bw}-w)/2:{by}+({bh}-h)/2+({args.wm_y_offset})[vwm]")
                        cur_v = "[vwm]"
                        next_idx += 1

                if use_landscape:
                    # Dynamic blurred background from source video itself (480x270 -> gblur=10 -> 1920x1080 = 16x faster & Content-ID safe)
                    fc_parts.append("[0:v]scale=480:270:force_original_aspect_ratio=increase,crop=480:270,gblur=sigma=10,scale=1920:1080:flags=bilinear,eq=brightness=-0.12[bg]")
                    fc_parts.append(f"{cur_v}scale=-2:1080[fg]")
                    fc_parts.append("[bg][fg]overlay=(W-w)*0.65:0:shortest=1[vout]")
                    cur_v = "[vout]"

                fc = ";".join(fc_parts)
                print(f"[5.3] Rendering video with {enc_name} (wm={has_wm}, landscape_dynamic={use_landscape})...", flush=True)
                subprocess.run([
                    "ffmpeg", "-y", "-v", "warning", "-stats",
                    *inputs,
                    "-filter_complex", fc,
                    "-map", cur_v, "-map", "1:a:0",
                    *enc_flags,
                    "-c:a", "copy",
                    "-shortest",
                    "-movflags", "+faststart",
                    str(out_mp4),
                ], check=True)
            print(f"[OK] Video rendered with {enc_name} in {time.time() - t_v:.1f}s -> {out_mp4.name} ({out_mp4.stat().st_size/1e6:.1f} MB)", flush=True)
            is_native_landscape = int(blur_cfg.get("video_width", 0)) > int(blur_cfg.get("video_height", 0))
            if not args.no_rotate_copy and not use_landscape and not is_native_landscape:
                rot_mp4 = args.out_dir / f"{stem}_xoay_ngang.mp4"
                try:
                    rot_res = subprocess.run([
                        "ffmpeg", "-y", "-v", "error",
                        "-display_rotation:v:0", "90",
                        "-i", str(out_mp4),
                        "-map", "0:v:0", "-map", "0:a:0",
                        "-c:v", "copy", "-c:a", "copy", "-movflags", "+faststart",
                        str(rot_mp4),
                    ], capture_output=True, text=True)
                    if rot_res.returncode != 0:
                        subprocess.run([
                            "ffmpeg", "-y", "-v", "error",
                            "-i", str(out_mp4),
                            "-map", "0:v:0", "-map", "0:a:0",
                            "-c:v", "copy", "-c:a", "copy",
                            "-metadata:s:v:0", "rotate=90",
                            "-movflags", "+faststart",
                            str(rot_mp4),
                        ], check=True)
                    print(f"[OK] Rotated stream-copy -> {rot_mp4.name} ({rot_mp4.stat().st_size/1e6:.1f} MB)", flush=True)
                except Exception as rot_exc:
                    print(f"[WARN] Rotated copy failed (main MP4 preserved): {rot_exc}", flush=True)

    stop_mon = True
    if gpu_samples:
        max_u = max(r[0] for r in gpu_samples)
        avg_u = sum(r[0] for r in gpu_samples) / len(gpu_samples)
        max_v = max(r[2] for r in gpu_samples)
        tot_v = gpu_samples[0][3]
        max_p = max(r[4] for r in gpu_samples)
        print(f"[GPU-TELEMETRY] samples={len(gpu_samples)} max_gpu={max_u:.0f}% avg_gpu={avg_u:.0f}% max_vram={max_v:.0f}/{tot_v:.0f}MB max_pwr={max_p:.0f}W", flush=True)
    print(f"[DONE] Step 5 completed in {time.time() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
