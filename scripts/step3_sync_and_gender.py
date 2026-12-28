"""
Bước 3.4: Khớp sóng âm (Audio-Snap), gộp câu dài, đo giới tính (F0 Hz)
và KIỂM TRA CHÉO 2 LỚP phát hiện mọi đoạn có tiếng nói trên vocals nhưng chưa có trong .srt.
Đầu vào: zh_hardsub_raw.srt + vocals (.flac/.wav) [+ optional video gốc để chụp frame bổ sung]
Đầu ra: zh_master_synced.srt + voice_profile.json + missing_speech_gaps.json
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

try:
    from silero_vad_onnx import HOP_SAMPLES_16K, compute_vad_probs_16k
except ImportError:
    HOP_SAMPLES_16K = 512
    compute_vad_probs_16k = None  # type: ignore


SRT_BLOCK_RE = re.compile(
    r"(\d+)\s*\n(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})\s*\n([\s\S]*?)(?=\n{2,}|\Z)"
)
_SILENT_TITLE_ZH_RE = re.compile(
    r"^(?:第.{1,4}[集季部幕回]|剧终|全剧终|本集完|大结局|第.{1,3}季完|未完待续|敬请期待.*)$"
)


def parse_ts(ts: str) -> float:
    h, m, s_ms = ts.split(":")
    s, ms = s_ms.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def fmt_ts(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def load_srt(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8").strip()
    out = []
    for m in SRT_BLOCK_RE.finditer(raw):
        out.append({
            "id": int(m.group(1)),
            "start": parse_ts(m.group(2)),
            "end": parse_ts(m.group(3)),
            "text": " ".join(line.strip() for line in m.group(4).splitlines() if line.strip()),
        })
    return out


def snap_bounds(
    audio: np.ndarray,
    sr: int,
    start: float,
    end: float,
    pad: float = 0.25,
    vad_probs: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Snap [start, end] to actual speech onset/offset (Silero VAD v5 + RMS) within +-pad seconds."""
    n = len(audio)
    w_s = max(0, int((start - pad) * sr))
    w_e = min(n, int((end + pad) * sr))
    if w_e <= w_s + int(0.05 * sr):
        return start, end, 0.0, 0.0

    win = audio[w_s:w_e]
    hop = int(0.01 * sr)
    frame_len = int(0.025 * sr)
    rms = librosa.feature.rms(y=win, frame_length=frame_len, hop_length=hop)[0]
    peak = float(np.max(rms)) if len(rms) else 0.0

    vad_mean = 0.0
    active = np.array([], dtype=np.int64)
    if vad_probs is not None and len(vad_probs) > 0 and len(rms) > 0:
        # Map each 10ms RMS frame center to 32ms Silero VAD grid (512 samples @ 16kHz)
        centers = w_s + np.arange(len(rms)) * hop + (frame_len // 2)
        v_idx = np.clip(centers // HOP_SAMPLES_16K, 0, len(vad_probs) - 1)
        v_win = vad_probs[v_idx]
        core_mask = (centers >= int(start * sr)) & (centers <= int(end * sr))
        vad_mean = float(np.mean(v_win[core_mask])) if np.any(core_mask) else float(np.mean(v_win))
        if float(np.max(v_win)) >= 0.30 and peak >= 0.004:
            thresh_v = max(0.004, peak * 0.08)
            active = np.where((v_win >= 0.25) & (rms >= thresh_v))[0]

    if len(active) == 0:
        if peak < 0.008:
            return start, end, peak, round(vad_mean, 3)
        if vad_probs is not None and vad_mean < 0.12 and peak < 0.015:
            return start, end, peak, round(vad_mean, 3)
        thresh = max(0.008, peak * 0.12)
        active = np.where(rms >= thresh)[0]
        if len(active) == 0:
            return start, end, peak, round(vad_mean, 3)

    new_s = max(0.0, (w_s + active[0] * hop) / sr - 0.03)
    # Hardsub visual onset is the anchor: never let Audio-Snap push start > +0.05s later than hardsub!
    new_s = max(max(0.0, start - 0.15), min(new_s, start + 0.05))
    new_e = min(n / sr, (w_s + active[-1] * hop + frame_len) / sr + 0.04)
    new_e = max(new_e, min(end, new_s + 0.20))
    if new_e - new_s < 0.18:
        return start, end, peak, round(vad_mean, 3)
    return round(new_s, 3), round(new_e, 3), round(peak, 4), round(vad_mean, 3)


def estimate_voice_profile(
    seg: np.ndarray,
    sr: int,
    vad_mean: float | None = None,
    orig_seg: np.ndarray | None = None,
    zh_text: str = "",
) -> tuple[float, str]:
    """Estimate median F0 (Hz) and classify NAM / NU / UNKNOWN / CHU_THICH_CAM.

    CHU_THICH_CAM chi danh cho bang chu cam/tieu de tap; tuyet doi khong day cau thoai
    bi Demucs tach hut sang CHU_THICH_CAM (tranh mat thoai o Buoc 5).
    """
    zh_s = str(zh_text or "").strip()
    if zh_s and _SILENT_TITLE_ZH_RE.match(zh_s):
        return 0.0, "CHU_THICH_CAM"

    rms = float(np.sqrt(np.mean(seg ** 2))) if len(seg) > 0 else 0.0
    demucs_weak = (len(seg) < int(0.08 * sr)) or (rms < 0.004) or (vad_mean is not None and vad_mean < 0.10 and rms < 0.014)

    probe_seg = seg
    if demucs_weak:
        if orig_seg is not None and len(orig_seg) >= int(0.08 * sr):
            orig_rms = float(np.sqrt(np.mean(orig_seg ** 2)))
            if orig_rms >= 0.006:
                probe_seg = orig_seg
            else:
                return 0.0, "UNKNOWN"
        else:
            return 0.0, "UNKNOWN"

    f0 = librosa.yin(probe_seg, fmin=65.0, fmax=420.0, sr=sr, frame_length=1024, hop_length=256)
    valid = f0[(f0 >= 70.0) & (f0 <= 400.0)]
    if len(valid) < 3:
        return 0.0, "UNKNOWN"
    med_f0 = float(np.median(valid))
    gender = "NAM" if med_f0 < 175.0 else "NU"
    return round(med_f0, 1), gender


def find_uncovered_speech(
    audio: np.ndarray,
    sr: int,
    items: list[dict],
    min_dur: float = 0.30,
    vad_probs: np.ndarray | None = None,
) -> list[dict]:
    """Cross-check Layer 2: detect true human speech segments >= min_dur not covered by any subtitle line."""
    if vad_probs is not None and len(vad_probs) > 0:
        hop = HOP_SAMPLES_16K  # 32ms Silero VAD grid (512 samples @ 16kHz)
        n_f = len(vad_probs)
        pad_len = max(0, n_f * hop - len(audio))
        wav_pad = np.pad(audio, (0, pad_len)) if pad_len > 0 else audio[: n_f * hop]
        rms = np.sqrt(np.mean(wav_pad.reshape(n_f, hop) ** 2, axis=1))
        covered = np.zeros(n_f, dtype=bool)
        for it in items:
            i0 = max(0, int((it["start"] - 0.15) * sr / hop))
            i1 = min(n_f, int((it["end"] + 0.15) * sr / hop) + 1)
            covered[i0:i1] = True
        active = (vad_probs >= 0.42) & (rms >= 0.006) & (~covered)
    else:
        hop = int(0.02 * sr)  # 20ms fallback RMS grid
        rms = librosa.feature.rms(y=audio, frame_length=int(0.04 * sr), hop_length=hop)[0]
        covered = np.zeros(len(rms), dtype=bool)
        for it in items:
            i0 = max(0, int((it["start"] - 0.15) * sr / hop))
            i1 = min(len(rms), int((it["end"] + 0.15) * sr / hop) + 1)
            covered[i0:i1] = True
        active = (rms >= 0.015) & (~covered)

    gaps = []
    start_idx = None
    for idx, val in enumerate(active):
        if val and start_idx is None:
            start_idx = idx
        elif not val and start_idx is not None:
            dur = (idx - start_idx) * hop / sr
            if dur >= min_dur:
                g_item = {
                    "start": round(start_idx * hop / sr, 2),
                    "end": round(idx * hop / sr, 2),
                    "duration": round(dur, 2),
                    "rms_peak": round(float(np.max(rms[start_idx:idx])), 4),
                }
                if vad_probs is not None and len(vad_probs) > 0:
                    g_item["vad_peak"] = round(float(np.max(vad_probs[start_idx:idx])), 3)
                gaps.append(g_item)
            start_idx = None
    if start_idx is not None:
        dur = (len(active) - start_idx) * hop / sr
        if dur >= min_dur:
            g_item = {
                "start": round(start_idx * hop / sr, 2),
                "end": round(len(active) * hop / sr, 2),
                "duration": round(dur, 2),
                "rms_peak": round(float(np.max(rms[start_idx:])), 4),
            }
            if vad_probs is not None and len(vad_probs) > 0:
                g_item["vad_peak"] = round(float(np.max(vad_probs[start_idx:])), 3)
            gaps.append(g_item)
    return gaps


def main():
    ap = argparse.ArgumentParser(description="Audio-Snap hardsub SRT, tag gender/F0, and cross-check uncovered speech.")
    ap.add_argument("raw_srt", type=Path, help="Input zh_hardsub_raw.srt")
    ap.add_argument("vocals", type=Path, help="Clean vocals audio (.flac or .wav)")
    ap.add_argument("out_dir", type=Path, help="Output directory")
    ap.add_argument("--video", type=Path, default=None, help="Optional video to snapshot frames for uncovered speech gaps")
    ap.add_argument("--merge-gap", type=float, default=-1.0, help="Max gap (s) to merge split continuous lines (-1.0 = 1:1 hardsub, no merge)")
    args = ap.parse_args()

    # Fast 16kHz mono float32 decode via FFmpeg (~1-2s even for 5+ hour FLAC)
    sr = 16000
    raw_pcm = subprocess.check_output([
        "ffmpeg", "-y", "-v", "error", "-i", str(args.vocals),
        "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
    ])
    audio = np.frombuffer(raw_pcm, dtype=np.float32)

    orig_audio: np.ndarray | None = None
    if args.video and args.video.exists():
        try:
            orig_pcm = subprocess.check_output(
                ["ffmpeg", "-y", "-v", "error", "-i", str(args.video), "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1"],
                stderr=subprocess.DEVNULL,
            )
            if orig_pcm:
                orig_audio = np.frombuffer(orig_pcm, dtype=np.float32)
        except Exception:
            orig_audio = None

    vad_probs = compute_vad_probs_16k(audio) if compute_vad_probs_16k is not None else None
    if vad_probs is not None:
        print(f"[STEP3-VAD] Silero VAD v5 ONNX active ({len(vad_probs)} frames @ 32ms)", flush=True)
    else:
        print("[STEP3-VAD] Silero VAD ONNX not found -> using RMS fallback", flush=True)

    items = load_srt(args.raw_srt)

    def _snap_item(it: dict) -> dict:
        ns, ne, peak, v_mean = snap_bounds(audio, sr, it["start"], it["end"], vad_probs=vad_probs)
        seg = audio[int(ns * sr) : int(ne * sr)]
        orig_seg = orig_audio[int(ns * sr) : int(ne * sr)] if orig_audio is not None else None
        f0, tag = estimate_voice_profile(
            seg, sr, vad_mean=v_mean if vad_probs is not None else None, orig_seg=orig_seg, zh_text=it["text"]
        )
        return {
            "start": ns,
            "end": ne,
            "text": it["text"],
            "f0_hz": f0,
            "tag": tag,
            "rms_peak": peak,
            "vad_prob": v_mean,
        }

    from concurrent.futures import ThreadPoolExecutor
    import os as _os
    with ThreadPoolExecutor(max_workers=min(8, (_os.cpu_count() or 4))) as pool:
        snapped = list(pool.map(_snap_item, items))

    merged = []
    for cur in snapped:
        if (
            merged
            and cur["tag"] in ("NAM", "NU")
            and merged[-1]["tag"] == cur["tag"]
            and (cur["start"] - merged[-1]["end"]) <= args.merge_gap
            and abs(cur["f0_hz"] - merged[-1]["f0_hz"]) <= 45.0
            and not merged[-1]["text"].endswith(("。", "？", "！", ".", "?", "!"))
            and len(merged[-1]["text"]) + len(cur["text"]) <= 26
        ):
            merged[-1]["end"] = max(merged[-1]["end"], cur["end"])
            merged[-1]["text"] = merged[-1]["text"] + "，" + cur["text"]
            seg = audio[int(merged[-1]["start"] * sr) : int(merged[-1]["end"] * sr)]
            orig_seg = orig_audio[int(merged[-1]["start"] * sr) : int(merged[-1]["end"] * sr)] if orig_audio is not None else None
            f0, tag = estimate_voice_profile(seg, sr, orig_seg=orig_seg, zh_text=merged[-1]["text"])
            merged[-1]["f0_hz"] = f0
            merged[-1]["tag"] = tag
        else:
            merged.append(cur)

    for i in range(len(merged) - 1):
        if merged[i]["end"] > merged[i + 1]["start"]:
            mid = round((merged[i]["end"] + merged[i + 1]["start"]) / 2, 3)
            mid = max(merged[i]["start"] + 0.04, min(mid, merged[i + 1]["end"] - 0.04))
            merged[i]["end"] = round(mid, 3)
            merged[i + 1]["start"] = round(max(merged[i]["end"], merged[i + 1]["start"] if merged[i]["end"] <= merged[i + 1]["start"] else mid), 3)

    # Lọc bỏ dòng trùng lặp kề nhau bị chồng khít < 0.08s hoặc end <= start
    dedup_merged: list[dict] = []
    for m in merged:
        if float(m["end"]) <= float(m["start"]) + 0.02:
            continue
        if dedup_merged and m["text"] == dedup_merged[-1]["text"] and (float(m["start"]) - float(dedup_merged[-1]["end"])) <= 0.15:
            dedup_merged[-1]["end"] = max(float(dedup_merged[-1]["end"]), float(m["end"]))
            continue
        dedup_merged.append(m)
    merged = dedup_merged

    args.out_dir.mkdir(parents=True, exist_ok=True)
    srt_lines = []
    for idx, m in enumerate(merged, 1):
        m["id"] = idx
        srt_lines.append(f"{idx}\n{fmt_ts(m['start'])} --> {fmt_ts(m['end'])}\n{m['text']}\n")

    out_srt = args.out_dir / "zh_master_synced.srt"
    out_prof = args.out_dir / "voice_profile.json"
    out_srt.write_text("\n".join(srt_lines), encoding="utf-8")
    out_prof.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")

    # Cross-check Layer 2: detect uncovered speech segments on vocals
    gaps = find_uncovered_speech(audio, sr, merged, vad_probs=vad_probs)
    (args.out_dir / "missing_speech_gaps.json").write_text(json.dumps(gaps, indent=2), encoding="utf-8")
    if gaps and args.video and args.video.exists():
        miss_dir = args.out_dir / "missing_check"
        miss_dir.mkdir(parents=True, exist_ok=True)
        snap_gaps = sorted(gaps, key=lambda g: g["duration"], reverse=True)[:30]
        for i, g in enumerate(snap_gaps, 1):
            mid_t = round((g["start"] + g["end"]) / 2.0, 2)
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-ss", str(mid_t), "-i", str(args.video),
                "-vf", "crop=iw*0.92:ih*0.32:iw*0.04:ih*0.56", "-frames:v", "1", "-q:v", "2",
                str(miss_dir / f"gap_{i:02d}_{mid_t:.2f}s.jpg")
            ], check=True)

    counts = {k: sum(1 for x in merged if x["tag"] == k) for k in ("NAM", "NU", "UNKNOWN", "CHU_THICH_CAM")}
    gap_dur_s = round(sum(float(g.get("duration", 0.0)) for g in gaps), 2)
    total_speech_s = 0.0
    if vad_probs is not None and len(vad_probs) > 0:
        hop_v = HOP_SAMPLES_16K
        n_fv = len(vad_probs)
        pad_v = max(0, n_fv * hop_v - len(audio))
        wav_v = np.pad(audio, (0, pad_v)) if pad_v > 0 else audio[: n_fv * hop_v]
        rms_v = np.sqrt(np.mean(wav_v.reshape(n_fv, hop_v) ** 2, axis=1))
        total_speech_s = round(float(np.sum((vad_probs >= 0.42) & (rms_v >= 0.006))) * hop_v / sr, 2)
    cov_pct = round(100.0 * max(0.0, total_speech_s - gap_dur_s) / total_speech_s, 2) if total_speech_s > 0 else 100.0
    low_vad_lines = sum(1 for x in merged if float(x.get("vad_prob", 1.0)) < 0.15)
    audit_summary = {
        "raw_lines": len(items),
        "synced_lines": len(merged),
        "tags": counts,
        "total_speech_s": total_speech_s,
        "uncovered_gaps": len(gaps),
        "uncovered_gap_s": gap_dur_s,
        "speech_coverage_pct": cov_pct,
        "low_vad_lines_lt_015": low_vad_lines,
    }
    (args.out_dir / "vocal_sync_audit.json").write_text(json.dumps(audit_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[VOCAL-SYNC-AUDIT] Coverage={cov_pct:.2f}% ({total_speech_s:.1f}s speech, missed={gap_dur_s:.1f}s in {len(gaps)} gaps) | "
        f"low_vad(<0.15)={low_vad_lines}/{len(merged)} | UNKNOWN={counts['UNKNOWN']}",
        flush=True,
    )
    if gap_dur_s >= 15.0 or cov_pct < 97.0:
        print(
            f"[VOCAL-SYNC-WARN] Con nhieu thoai bi sot ({gap_dur_s:.1f}s / {len(gaps)} gaps) -> xem missing_speech_gaps.json & missing_check/",
            flush=True,
        )
    print(f"[OK] {len(items)} raw -> {len(merged)} synced lines -> {out_srt.name} | Tags: {counts} | Uncovered speech gaps: {len(gaps)}")


if __name__ == "__main__":
    main()
