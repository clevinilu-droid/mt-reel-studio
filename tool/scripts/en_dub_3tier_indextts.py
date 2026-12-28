"""Lồng tiếng Anh 3 tầng trên GPU Vast.ai bằng IndexTTS-2 / IndexTTS-2.5:
- Tầng 1: Gộp câu bị tách (...) + đọc kịch bản đã nén chữ (role_lines_5m_dub.json).
- Tầng 2: Clone màu giọng từ ref_heart.wav (Nữ) & ref_echo.wav (Nam), truyền cảm xúc trực tiếp từ đoạn vocal gốc (emo_audio_prompt).
- Tầng 3: Mở rộng slot 2 chiều vào khoảng lặng + nhả trim_silence (đệm 45ms) + khóa trần atempo <= 1.20x + trộn BGM.
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def fast_resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample nhanh bằng polyphase FIR (nhanh hơn librosa.resample ~15-20x)."""
    if orig_sr == target_sr:
        return wav.astype(np.float32, copy=False)
    g = math.gcd(int(orig_sr), int(target_sr))
    up, down = int(target_sr) // g, int(orig_sr) // g
    if wav.ndim == 1:
        return resample_poly(wav, up, down).astype(np.float32)
    return resample_poly(wav, up, down, axis=0).astype(np.float32)

TARGET_SR = 48000
VOICE_GAIN = 1.30
MAX_ATEMPO = 1.28
MIN_ATEMPO = 0.88

DUB_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bER\b"), "emergency room"),
    (re.compile(r"\bICU\b"), "I.C.U."),
    (re.compile(r"\bCEO\b"), "C.E.O."),
    (re.compile(r"\bVIP\b"), "V.I.P."),
    (re.compile(r"\bDNA\b"), "D.N.A."),
    (re.compile(r"\bI do not\b", re.I), "I don't"),
    (re.compile(r"\bI am\b"), "I'm"),
    (re.compile(r"\bYou are\b", re.I), "You're"),
    (re.compile(r"\bWe are\b", re.I), "We're"),
    (re.compile(r"\bThey are\b", re.I), "They're"),
    (re.compile(r"\bIt is\b", re.I), "It's"),
    (re.compile(r"\bThat is\b", re.I), "That's"),
    (re.compile(r"\bWhat is\b", re.I), "What's"),
    (re.compile(r"\bWho is\b", re.I), "Who's"),
    (re.compile(r"\bdo not\b", re.I), "don't"),
    (re.compile(r"\bdoes not\b", re.I), "doesn't"),
    (re.compile(r"\bdid not\b", re.I), "didn't"),
    (re.compile(r"\bcannot\b", re.I), "can't"),
    (re.compile(r"\bcan not\b", re.I), "can't"),
    (re.compile(r"\bwill not\b", re.I), "won't"),
    (re.compile(r"\bwould not\b", re.I), "wouldn't"),
    (re.compile(r"\bshould not\b", re.I), "shouldn't"),
    (re.compile(r"\bcould not\b", re.I), "couldn't"),
    (re.compile(r"\bgoing to\b", re.I), "gonna"),
    (re.compile(r"\bwant to\b", re.I), "wanna"),
    (re.compile(r"\bgot to\b", re.I), "gotta"),
]


def parse_ts(ts: str | float | int) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    s_raw = str(ts).strip()
    if ":" not in s_raw:
        return float(s_raw)
    h, m, s_ms = s_raw.split(":")
    s, ms = s_ms.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def fmt_ts(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms >= 1000:
        s += 1
        ms -= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _preserve_case_sub(pat: re.Pattern[str], rep: str, text: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        src = m.group(0)
        if src[:1].isupper() and rep[:1].islower():
            return rep[:1].upper() + rep[1:]
        return rep
    return pat.sub(_repl, text)


def normalize_en_dub(text: str) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    for pat, rep in DUB_REPLACEMENTS:
        t = _preserve_case_sub(pat, rep, t)
    return re.sub(r"\s+", " ", t).strip()


def merge_dub_cues(lines: list[dict], max_tight_gap: float = 0.20, max_cont_gap: float = 0.90, max_merged_dur: float = 6.5) -> list[dict]:
    if not lines:
        return []
    merged: list[dict] = []
    cur = dict(lines[0])
    cur["st"] = parse_ts(cur["start"])
    cur["en_t"] = parse_ts(cur["end"])
    cur["en"] = cur.get("en", "").strip()
    cur["merged_ids"] = [cur["id"]]

    for nxt_raw in lines[1:]:
        nxt = dict(nxt_raw)
        nxt_st = parse_ts(nxt["start"])
        nxt_en = parse_ts(nxt["end"])
        nxt_txt = nxt.get("en", "").strip()

        same_speaker = (
            (cur.get("speaker") and cur.get("speaker") == nxt.get("speaker"))
            or (cur.get("voice_role", "")[:3] == nxt.get("voice_role", "")[:3] and not cur.get("speaker"))
        )
        gap = nxt_st - cur["en_t"]
        combined_dur = nxt_en - cur["st"]
        cur_txt = cur["en"]
        ends_incomplete = (
            cur_txt.endswith("...")
            or cur_txt.endswith(",")
            or cur_txt.endswith("-")
            or (cur_txt and cur_txt[-1] not in ".!?")
        )
        starts_continuation = nxt_txt.startswith("...") or (nxt_txt[:1].islower())

        tight_same_turn = gap <= max_tight_gap
        cont_same_turn = gap <= max_cont_gap and (ends_incomplete or starts_continuation)

        if same_speaker and combined_dur <= max_merged_dur and cur_txt and nxt_txt and (tight_same_turn or cont_same_turn):
            left = cur_txt.rstrip(".").rstrip() if cur_txt.endswith("...") else cur_txt
            right = nxt_txt.lstrip(".").lstrip() if nxt_txt.startswith("...") else nxt_txt
            if cur_txt.endswith("...") and right[:1].islower():
                joiner = ", " if gap < 0.25 else " "
            else:
                joiner = " "
            cur["en"] = f"{left}{joiner}{right}"
            cur["en_t"] = nxt_en
            cur["end"] = nxt["end"]
            cur["merged_ids"].append(nxt["id"])
        else:
            merged.append(cur)
            cur = nxt
            cur["st"] = nxt_st
            cur["en_t"] = nxt_en
            cur["en"] = nxt_txt
            cur["merged_ids"] = [nxt["id"]]

    merged.append(cur)
    for item in merged:
        item["en"] = normalize_en_dub(item["en"])
    return merged


def trim_silence_gentle(wav: np.ndarray, sr: int, top_db: float = 42.0, pad_ms: float = 45.0) -> np.ndarray:
    if len(wav) < int(0.05 * sr):
        return wav
    _, idx = librosa.effects.trim(wav, top_db=top_db)
    pad = int(pad_ms * sr / 1000.0)
    s0 = max(0, int(idx[0]) - pad)
    s1 = min(len(wav), int(idx[1]) + pad)
    out = wav[s0:s1].copy()
    fade = min(int(0.012 * sr), len(out) // 6)
    if fade > 0:
        out[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        out[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return out.astype(np.float32)


def normalize_clip_rms(wav: np.ndarray, is_male: bool) -> np.ndarray:
    """Chuẩn hóa âm lượng active RMS từng clip để giọng Nam và Nữ nghe cân bằng nhau."""
    active = wav[np.abs(wav) > 0.015]
    if len(active) < 400:
        return wav
    rms = float(np.sqrt(np.mean(active ** 2)))
    if rms < 1e-4:
        return wav
    target = 0.175 if is_male else 0.170
    gain = float(np.clip(target / rms, 0.5, 2.4))
    return (wav * gain).astype(np.float32)


def soft_limit(arr: np.ndarray, knee: float = 0.78, ceil: float = 0.96) -> np.ndarray:
    head = ceil - knee
    mag = np.abs(arr)
    over = mag > knee
    if np.any(over):
        out = arr.copy()
        out[over] = np.sign(arr[over]) * (knee + head * np.tanh((mag[over] - knee) / head))
        return out
    return arr


def ffmpeg_atempo(wav: np.ndarray, sr: int, rate: float) -> np.ndarray:
    if 0.98 <= rate <= 1.02:
        return wav
    with tempfile.TemporaryDirectory() as td:
        in_p = Path(td) / "in.wav"
        out_p = Path(td) / "out.wav"
        sf.write(str(in_p), wav.astype(np.float32), sr, subtype="PCM_16")
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(in_p), "-af", f"atempo={rate:.4f}", str(out_p)],
            check=True,
        )
        stretched, _ = sf.read(str(out_p), dtype="float32")
        if stretched.ndim > 1:
            stretched = np.mean(stretched, axis=1)
    return stretched.astype(np.float32)


def _load_indextts(checkpoints_dir: Path):
    for mod_name in ("indextts.infer_v2_5", "indextts.infer_v2"):
        for attempt in range(4):
            try:
                mod = __import__(mod_name, fromlist=["IndexTTS2"])
                cls = getattr(mod, "IndexTTS2")
                init_params = set(inspect.signature(cls.__init__).parameters.keys())
                kw: dict = {
                    "cfg_path": str(checkpoints_dir / "config.yaml"),
                    "model_dir": str(checkpoints_dir),
                }
                if "use_fp16" in init_params:
                    kw["use_fp16"] = True
                elif "use_bf16" in init_params:
                    kw["use_bf16"] = True
                print(f"[INDEXTTS] Loading {mod_name}.IndexTTS2 with {list(kw.keys())}", flush=True)
                return cls(**kw)
            except FileExistsError as e:
                print(f"[INDEXTTS] Waiting for tagger_cache race ({attempt+1}/4): {e}", flush=True)
                time.sleep(4)
            except Exception as e:
                print(f"[INDEXTTS] Skip {mod_name}: {e}", flush=True)
                break
    raise RuntimeError("Khong nap duoc IndexTTS2 tu indextts.infer_v2_5 / infer_v2")


def synthesize_indextts_3tier(
    cues: list[dict],
    orig_vocals: np.ndarray,
    ref_female: Path,
    ref_male: Path,
    checkpoints_dir: Path,
    work_dir: Path,
    worker_idx: int = 0,
    num_workers: int = 1,
) -> dict[int, np.ndarray]:
    tts = _load_indextts(checkpoints_dir)
    infer_params = set(inspect.signature(tts.infer).parameters.keys())
    print(f"[INDEXTTS W{worker_idx}/{num_workers}] infer() params: {sorted(infer_params)}", flush=True)

    clips_dir = work_dir / "clips_raw"
    emo_dir = work_dir / "emo_refs"
    clips_dir.mkdir(parents=True, exist_ok=True)
    emo_dir.mkdir(parents=True, exist_ok=True)

    my_cues = cues[worker_idx::num_workers] if num_workers > 1 else cues
    clips: dict[int, np.ndarray] = {}
    t0 = time.time()
    for i, cue in enumerate(my_cues, start=1):
        txt = cue["en"].strip()
        if not txt:
            continue
        role = (cue.get("voice_role") or "").upper()
        spk_ref = ref_male if role.startswith("NAM") else ref_female

        # Trích đoạn vocal gốc tại đúng câu thoại để truyền cảm xúc (nếu đủ dài & rõ)
        s0 = max(0, int(cue["st"] * TARGET_SR))
        s1 = min(len(orig_vocals), int(cue["en_t"] * TARGET_SR))
        seg = orig_vocals[s0:s1]
        emo_ref = None
        if len(seg) >= int(1.1 * TARGET_SR):
            rms = float(np.sqrt(np.mean(seg ** 2)))
            if rms >= 0.015:
                emo_p = emo_dir / f"emo_{cue['id']:05d}.wav"
                seg_24k = fast_resample(seg, TARGET_SR, 24000)
                sf.write(str(emo_p), seg_24k.astype(np.float32), 24000)
                emo_ref = emo_p

        out_wav = clips_dir / f"{cue['id']:05d}.wav"
        kwargs: dict = {
            "spk_audio_prompt": str(spk_ref),
            "text": txt,
            "output_path": str(out_wav),
        }
        if "lang" in infer_params:
            kwargs["lang"] = "EN"
        if emo_ref is not None and "emo_audio_prompt" in infer_params:
            kwargs["emo_audio_prompt"] = str(emo_ref)
            if "emo_alpha" in infer_params:
                kwargs["emo_alpha"] = 0.75
        if "verbose" in infer_params:
            kwargs["verbose"] = False

        tts.infer(**kwargs)
        w, wsr = sf.read(str(out_wav), dtype="float32")
        if w.ndim > 1:
            w = np.mean(w, axis=1)
        if wsr != TARGET_SR:
            w = fast_resample(w, wsr, TARGET_SR)
        clips[cue["id"]] = trim_silence_gentle(w.astype(np.float32), TARGET_SR)
        if i % 10 == 0 or i == len(my_cues):
            print(f"[INDEXTTS W{worker_idx}/{num_workers}] {i}/{len(my_cues)} ({time.time() - t0:.1f}s)", flush=True)

    return clips


def align_and_mix(
    cues: list[dict],
    clips: dict[int, np.ndarray],
    orig_vocals: np.ndarray,
    instr_path: Path,
    out_dir: Path,
    stem: str,
    max_sec: float,
    effects_path: Path | None = None,
    bgm_duck: float = 0.55,
    video_dur_s: float = 0.0,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    instr, isr = sf.read(str(instr_path), dtype="float32")
    if isr != TARGET_SR:
        instr = fast_resample(instr, isr, TARGET_SR)
    if instr.ndim == 1:
        instr = np.column_stack([instr, instr])

    sfx: np.ndarray | None = None
    if effects_path is not None and effects_path.is_file():
        sfx_raw, esr = sf.read(str(effects_path), dtype="float32")
        if esr != TARGET_SR:
            sfx_raw = fast_resample(sfx_raw, esr, TARGET_SR)
        if sfx_raw.ndim == 1:
            sfx_raw = np.column_stack([sfx_raw, sfx_raw])
        sfx = sfx_raw

    base_samples = min(int(max_sec * TARGET_SR), len(instr), len(orig_vocals))
    target_samples = int(round(min(max_sec, video_dur_s) * TARGET_SR)) if (video_dur_s > 0 and max_sec > 0) else (
        int(round(video_dur_s * TARGET_SR)) if video_dur_s > 0 else base_samples
    )
    total_samples = max(base_samples, target_samples)
    if total_samples > len(instr):
        instr = np.pad(instr, ((0, total_samples - len(instr)), (0, 0)))
    if total_samples > len(orig_vocals):
        orig_vocals = np.pad(orig_vocals, (0, total_samples - len(orig_vocals)))
    if sfx is not None and total_samples > len(sfx):
        sfx = np.pad(sfx, ((0, total_samples - len(sfx)), (0, 0)))
    hop = 480
    n_frames = (total_samples + hop - 1) // hop
    pad_len = n_frames * hop - total_samples

    voice_track = np.zeros(total_samples, dtype=np.float32)
    orig_keep_frames = np.zeros(n_frames, dtype=np.float32)  # 0.0 = TAT SACH 100% vocal goc (tranh lot tieng Trung)
    stats = {"total": len(cues), "atempo_used": 0, "over_cap": 0}
    prev_placed_end = 0.0

    for idx, cue in enumerate(cues):
        f0 = max(0, int((cue["st"] - 0.08) * TARGET_SR // hop))
        f1 = min(n_frames, int((cue["en_t"] + 0.10) * TARGET_SR // hop) + 1)
        orig_keep_frames[f0:f1] = 0.0

        w = clips.get(cue["id"])
        if w is None or len(w) == 0:
            continue

        st = cue["st"]
        en = cue["en_t"]
        next_st = cues[idx + 1]["st"] if idx + 1 < len(cues) else max_sec

        earliest_st = max(prev_placed_end + 0.06, st - 0.12)
        latest_en = min(next_st - 0.06, en + 0.35, max_sec)
        avail_dur = max(0.30, latest_en - earliest_st)
        base_start = max(st, prev_placed_end + 0.05)
        slot_dur = max(0.30, en - st)
        nominal_dur = max(0.30, latest_en - base_start)

        dur = len(w) / TARGET_SR
        chosen_start = base_start
        used_atempo = 1.0

        if dur > nominal_dur:
            if dur <= avail_dur:
                chosen_start = max(earliest_st, base_start - (dur - nominal_dur))
            else:
                chosen_start = earliest_st
                rate = min(MAX_ATEMPO, dur / avail_dur)
                if rate > 1.02:
                    stats["atempo_used"] += 1
                    used_atempo = rate
                    w = ffmpeg_atempo(w, TARGET_SR, rate)
                if (len(w) / TARGET_SR) > avail_dur + 0.02:
                    stats["over_cap"] += 1
        elif dur < slot_dur * 0.78:
            target_dur = min(nominal_dur, slot_dur * 0.90)
            rate = max(MIN_ATEMPO, dur / max(0.30, target_dur))
            if rate < 0.98:
                stats["atempo_used"] += 1
                used_atempo = rate
                w = ffmpeg_atempo(w, TARGET_SR, rate)

        is_male = (cue.get("voice_role") or "").upper().startswith("NAM")
        w = normalize_clip_rms(w, is_male=is_male)
        w_fit = soft_limit(w * VOICE_GAIN, knee=0.78, ceil=0.95)
        s0 = max(0, int(chosen_start * TARGET_SR))
        s1 = min(total_samples, s0 + len(w_fit))
        if s1 > s0:
            voice_track[s0:s1] += w_fit[: s1 - s0]
            pf0 = max(0, int((chosen_start - 0.05) * TARGET_SR // hop))
            pf1 = min(n_frames, int((s1 / TARGET_SR + 0.05) * TARGET_SR // hop) + 1)
            orig_keep_frames[pf0:pf1] = 0.0
            prev_placed_end = s1 / TARGET_SR

        cue["_dub"] = {
            "chosen_start": round(chosen_start, 3),
            "avail_dur": round(avail_dur, 3),
            "final_dur": round(len(w) / TARGET_SR, 3),
            "atempo": round(used_atempo, 2),
        }

    print(f"[INDEXTTS-3TIER] Align stats: {stats}", flush=True)

    fade_win = np.ones(9, dtype=np.float32) / 9.0
    orig_keep_smooth = np.convolve(orig_keep_frames, fade_win, mode="same")
    orig_keep_samples = np.interp(
        np.arange(total_samples, dtype=np.float32),
        np.arange(n_frames, dtype=np.float32) * hop,
        orig_keep_smooth,
    ).astype(np.float32)

    v_pad = np.pad(voice_track, (0, pad_len))
    env = np.max(np.abs(v_pad.reshape(n_frames, hop)), axis=1)
    active = (env > 0.015).astype(np.float32)
    win = np.ones(25, dtype=np.float32) / 25.0
    smooth = np.clip(np.convolve(active, win, mode="same") * 1.8, 0.0, 1.0)
    duck_amt = float(np.clip(bgm_duck, 0.0, 0.85))
    gain_frames = 1.0 - duck_amt * smooth
    gain_samples = np.interp(
        np.arange(total_samples, dtype=np.float64),
        np.arange(n_frames, dtype=np.float64) * hop,
        gain_frames,
    ).astype(np.float32)

    ambient_vocals = orig_vocals[:total_samples] * orig_keep_samples
    mixed = instr[:total_samples].copy() * gain_samples[:, None]
    if sfx is not None:
        mixed += sfx[:total_samples]
    mixed[:, 0] += ambient_vocals
    mixed[:, 1] += ambient_vocals
    mixed[:, 0] += voice_track
    mixed[:, 1] += voice_track
    mixed = soft_limit(mixed, knee=0.86, ceil=0.97)

    out_m4a = out_dir / f"{stem}.en.m4a"
    out_srt = out_dir / f"{stem}.en.srt"

    with tempfile.TemporaryDirectory() as td:
        tmp_wav = Path(td) / f"{stem}.wav"
        sf.write(str(tmp_wav), mixed, TARGET_SR, subtype="PCM_16")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error", "-i", str(tmp_wav),
                "-af", "loudnorm=I=-14:TP=-1.0:LRA=9",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2", str(out_m4a),
            ],
            check=True,
        )

    srt_blocks = []
    for i, c in enumerate(cues, start=1):
        dub_meta = c.get("_dub")
        if dub_meta:
            c_st = float(dub_meta["chosen_start"])
            c_en = max(c_st + 0.35, max(c["en_t"], c_st + float(dub_meta["final_dur"])))
            if i < len(cues):
                nxt_dub = cues[i].get("_dub")
                nxt_st = float(nxt_dub["chosen_start"]) if nxt_dub else cues[i]["st"]
                c_en = min(c_en, max(c_st + 0.25, nxt_st - 0.04))
        else:
            c_st, c_en = c["st"], c["en_t"]
        srt_blocks.append(f"{i}\n{fmt_ts(c_st)} --> {fmt_ts(c_en)}\n{c['en']}\n")
    out_srt.write_text("\n".join(srt_blocks), encoding="utf-8")
    (out_dir / f"{stem}_report.json").write_text(json.dumps(cues, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved: {out_m4a} (192k -14LUFS), {out_srt}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("role_lines", type=Path)
    ap.add_argument("vocals", type=Path)
    ap.add_argument("instrumental", type=Path)
    ap.add_argument("ref_female", type=Path)
    ap.add_argument("ref_male", type=Path)
    ap.add_argument("checkpoints_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--stem", default="P1_5m_EN_IndexTTS_3tier")
    ap.add_argument("--effects", type=Path, default=None, help="Optional separate effects_48k.flac stem (kept 100%% unducked)")
    ap.add_argument("--bgm-duck", type=float, default=0.55, help="Music/BGM ducking ratio during speech (default: 0.55)")
    ap.add_argument("--video-dur", type=float, default=0.0, help="Exact target video duration in seconds for trailing audio pad")
    ap.add_argument("--max-sec", type=float, default=300.0, help="Gioi han thoi luong giay (<=0 de chay full)")
    ap.add_argument("--female-only", action="store_true", help="Dung duy nhat giong nu (ref_female) cho moi vai")
    ap.add_argument("--workers", type=int, default=1, help="So worker song song tren GPU (2 cho 16GB, 3 cho 24GB)")
    ap.add_argument("--worker-idx", type=int, default=0, help="Chi so worker noi bo")
    ap.add_argument("--synth-only", action="store_true", help="Chi sinh wav cho shard cua worker nay")
    args = ap.parse_args()

    t0 = time.time()
    raw_all = json.loads(args.role_lines.read_text(encoding="utf-8"))
    meta_re = re.compile(r"^\s*\[[^\]]+\]\s*\.?\s*$")
    raw_lines = [
        x for x in raw_all
        if str(x.get("voice_role", "")).strip().upper() != "CHU_THICH_CAM"
        and not meta_re.match(str(x.get("en", "")))
        and str(x.get("en", "")).strip()
    ]
    sub_lines = [x for x in raw_lines if args.max_sec <= 0 or parse_ts(x["start"]) < args.max_sec]
    cues = merge_dub_cues(sub_lines)
    if not args.synth_only:
        print(f"[TIER-1] Raw={len(sub_lines)} -> Merged={len(cues)}", flush=True)

    orig_vocals, vsr = sf.read(str(args.vocals), dtype="float32")
    if orig_vocals.ndim > 1:
        orig_vocals = np.mean(orig_vocals, axis=1)
    if vsr != TARGET_SR:
        orig_vocals = fast_resample(orig_vocals, vsr, TARGET_SR)

    ref_male = args.ref_female if args.female_only else args.ref_male
    max_sec = args.max_sec if args.max_sec > 0 else (len(orig_vocals) / TARGET_SR)
    work_dir = args.out_dir / "_work"

    if args.synth_only:
        synthesize_indextts_3tier(
            cues, orig_vocals, args.ref_female, ref_male, args.checkpoints_dir, work_dir,
            worker_idx=args.worker_idx, num_workers=args.workers,
        )
        return

    if args.workers > 1:
        print(f"[INDEXTTS] Spawning {args.workers} parallel GPU workers...", flush=True)
        procs = []
        for w_idx in range(args.workers):
            if w_idx > 0:
                time.sleep(8)
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                str(args.role_lines), str(args.vocals), str(args.instrumental),
                str(args.ref_female), str(args.ref_male), str(args.checkpoints_dir), str(args.out_dir),
                "--stem", args.stem, "--max-sec", str(args.max_sec),
                "--workers", str(args.workers), "--worker-idx", str(w_idx), "--synth-only",
            ]
            if args.female_only:
                cmd.append("--female-only")
            procs.append(subprocess.Popen(cmd))
        for p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f"IndexTTS worker exited with code {rc}")
        clips_dir = work_dir / "clips_raw"
        clips = {}
        for cue in cues:
            if not cue["en"].strip():
                continue
            wav_p = clips_dir / f"{cue['id']:05d}.wav"
            w, wsr = sf.read(str(wav_p), dtype="float32")
            if w.ndim > 1:
                w = np.mean(w, axis=1)
            if wsr != TARGET_SR:
                w = fast_resample(w, wsr, TARGET_SR)
            clips[cue["id"]] = trim_silence_gentle(w.astype(np.float32), TARGET_SR)
    else:
        clips = synthesize_indextts_3tier(
            cues, orig_vocals, args.ref_female, ref_male, args.checkpoints_dir, work_dir
        )

    align_and_mix(
        cues, clips, orig_vocals, args.instrumental, args.out_dir, args.stem, max_sec,
        effects_path=args.effects, bgm_duck=args.bgm_duck, video_dur_s=args.video_dur,
    )
    print(f"[DONE] Completed in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
