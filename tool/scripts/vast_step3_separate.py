"""
Bước 3.1 (Chạy trên GPU Vast.ai):
Mặc định tách âm thanh điện ảnh 3 kênh bằng BandIt v2 Multilingual (DnR v3 @ 48kHz):
  - Dialogue (speech)       -> vocals_48k_mono.flac (phục vụ Silero VAD, Audio-Snap, F0 Nam/Nữ)
  - Music + Effects (sfx)   -> instrumental_48k.flac (giữ nguyên cả Nhạc nền lẫn Tiếng động còi xe, bước chân, va chạm)
Hỗ trợ fallback `--engine roformer` (Mel-Band-RoFormer InstVoc Duality V2) khi cần.
Tự động chia đoạn 30 phút (có 2s đệm chồng lấn) nếu phim dài > 30 phút để giữ RAM thấp và tránh giới hạn 4 GiB RIFF WAV.
"""
from __future__ import annotations

import argparse
import gc
import os
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

ROFORMER_MODEL_NAME = "melband_roformer_instvox_duality_v2.ckpt"
BANDIT_CFG_NAME = "config_dnr_bandit_v2_mus64.yaml"
BANDIT_CKPT_NAME = "checkpoint-multi_fixed.ckpt"
BANDIT_HF_BASE = "https://huggingface.co/Politrees/UVR_resources/resolve/main/models/Bandit/Bandit_v2"

CHUNK_SEC = 1800.0  # 30 phút / đoạn để giữ RAM thấp & tránh giới hạn 4 GiB RIFF WAV
PAD_SEC = 2.0       # Đệm 2s mỗi đầu tránh lỗi biên STFT


def _probe_duration_sec(media_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        text=True,
    ).strip()
    return float(out)


def _extract_audio_chunk(media_path: Path, start_s: float, dur_s: float, out_wav: Path) -> None:
    fast_seek = max(0.0, start_s - 5.0)
    fine_seek = start_s - fast_seek
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if fast_seek > 0:
        cmd.extend(["-ss", f"{fast_seek:.6f}"])
    cmd.extend(["-i", str(media_path)])
    if fine_seek > 0:
        cmd.extend(["-ss", f"{fine_seek:.6f}"])
    cmd.extend(
        [
            "-t",
            f"{dur_s:.6f}",
            "-vn",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ]
    )
    subprocess.run(cmd, check=True)


def _find_roformer_stems(out_files: list[str], base_dir: Path) -> tuple[Path, Path]:
    vocal_src = None
    instr_src = None
    for f in out_files:
        p = base_dir / f if not Path(f).is_absolute() else Path(f)
        low = p.name.lower()
        if "(vocals)" in low or "vocal" in low:
            vocal_src = p
        elif "(instrumental)" in low or "instr" in low or "no_vocals" in low:
            instr_src = p
    if not vocal_src or not instr_src:
        raise RuntimeError(f"Could not identify vocal/instrumental stems from: {out_files}")
    return vocal_src, instr_src


def _ensure_bandit_files(bandit_dir: Path) -> tuple[Path, Path]:
    bandit_dir.mkdir(parents=True, exist_ok=True)
    cfg_p = bandit_dir / BANDIT_CFG_NAME
    ckpt_p = bandit_dir / BANDIT_CKPT_NAME
    if not cfg_p.is_file() or cfg_p.stat().st_size < 100:
        url = f"{BANDIT_HF_BASE}/{BANDIT_CFG_NAME}"
        print(f"[3.1-BANDIT] Downloading {BANDIT_CFG_NAME}...", flush=True)
        urllib.request.urlretrieve(url, cfg_p)
    if not ckpt_p.is_file() or ckpt_p.stat().st_size < 50_000_000:
        url = f"{BANDIT_HF_BASE}/{BANDIT_CKPT_NAME}"
        print(f"[3.1-BANDIT] Downloading {BANDIT_CKPT_NAME} (~142 MB)...", flush=True)
        urllib.request.urlretrieve(url, ckpt_p)
    return cfg_p, ckpt_p


def _separate_wav_bandit(
    wav_path: Path,
    model,
    cfg: dict,
    device,
    out_vocal_flac: Path,
    out_instr_flac: Path,
    trim_off_s: float = 0.0,
    keep_dur_s: float | None = None,
    batch_size: int = 8,
    num_overlap: int = 4,
) -> None:
    from bandit_v2_dnr import demix_bandit_v2

    mix, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)  # (T, 2)
    if sr != 48000:
        raise RuntimeError(f"Expected 48000 Hz chunk WAV, got {sr} Hz")
    stems = demix_bandit_v2(model, cfg, mix.T, device=device, batch_size=batch_size, num_overlap=num_overlap)

    speech_st = stems["speech"]                  # (2, T)
    bg_st = stems["music"] + stems["sfx"]        # (2, T): Nhạc nền + Tiếng động hiện trường (SFX)

    if trim_off_s > 0.0 or keep_dur_s is not None:
        i0 = max(0, int(round(trim_off_s * sr)))
        i1 = speech_st.shape[-1] if keep_dur_s is None else min(speech_st.shape[-1], i0 + int(round(keep_dur_s * sr)))
        speech_st = speech_st[:, i0:i1]
        bg_st = bg_st[:, i0:i1]

    speech_mono = np.mean(speech_st, axis=0, dtype=np.float32)
    sp_peak = float(np.max(np.abs(speech_mono))) if speech_mono.size else 0.0
    if sp_peak > 0.995:
        speech_mono = speech_mono * (0.995 / sp_peak)

    bg_peak = float(np.max(np.abs(bg_st))) if bg_st.size else 0.0
    if bg_peak > 0.995:
        bg_st = bg_st * (0.995 / bg_peak)

    sf.write(str(out_vocal_flac), speech_mono, 48000, format="FLAC", subtype="PCM_16")
    sf.write(str(out_instr_flac), bg_st.T, 48000, format="FLAC", subtype="PCM_16")


def main() -> None:
    ap = argparse.ArgumentParser(description="Separate cinematic 3-stem Dialogue vs (Music+SFX) at 48kHz FLAC on GPU.")
    ap.add_argument("input_media", type=Path, help="Input .mp4 or .wav/.flac file")
    ap.add_argument("out_dir", type=Path, help="Output directory for vocals_48k_mono.flac and instrumental_48k.flac")
    ap.add_argument("--engine", choices=("bandit_v2", "roformer"), default="bandit_v2", help="Default: bandit_v2 (Dialogue vs Music+SFX)")
    ap.add_argument("--bandit-dir", default=os.environ.get("BANDIT_MODEL_DIR", "/opt/bandit-v2-models"))
    ap.add_argument("--batch-size", type=int, default=8, help="BandIt v2 GPU inference batch size")
    ap.add_argument("--num-overlap", type=int, default=4, help="BandIt v2 overlap factor (default 4)")
    ap.add_argument("--allow-cpu", action="store_true", help="Allow CPU fallback for unit testing only")
    ap.add_argument("--model-dir", default=os.environ.get("AUDIO_SEPARATOR_MODEL_DIR", "/opt/audio-separator-models"))
    ap.add_argument("--model", default=ROFORMER_MODEL_NAME)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out_vocals = args.out_dir / "vocals_48k_mono.flac"
    out_instr = args.out_dir / "instrumental_48k.flac"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        dur_s = _probe_duration_sec(args.input_media)
        print(f"[3.1] Total media duration: {dur_s:.2f}s ({dur_s/60:.1f} min) | engine={args.engine}", flush=True)

        if args.engine == "bandit_v2":
            import torch
            from bandit_v2_dnr import load_bandit_v2

            if not torch.cuda.is_available() and not args.allow_cpu:
                raise RuntimeError("FATAL: CUDA GPU required for BandIt v2 separation! Pass --allow-cpu only for testing.")
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            cfg_p, ckpt_p = _ensure_bandit_files(Path(args.bandit_dir))
            print(f"[3.1-BANDIT] Loading BandIt v2 Multilingual 3-stem (speech / music / sfx) on {device}...", flush=True)
            model, cfg = load_bandit_v2(cfg_p, ckpt_p, device=device)

            if dur_s <= CHUNK_SEC:
                raw_wav = tmp_path / "input_48k.wav"
                print("[3.1-BANDIT] Extracting 48kHz stereo WAV from input...", flush=True)
                _extract_audio_chunk(args.input_media, 0.0, dur_s, raw_wav)
                _separate_wav_bandit(
                    raw_wav,
                    model,
                    cfg,
                    device,
                    out_vocals,
                    out_instr,
                    batch_size=args.batch_size,
                    num_overlap=args.num_overlap,
                )
            else:
                n_chunks = int((dur_s + CHUNK_SEC - 1) // CHUNK_SEC)
                v_parts: list[Path] = []
                i_parts: list[Path] = []
                print(f"[3.1-BANDIT] Long audio -> splitting into {n_chunks} chunks of {CHUNK_SEC/60:.0f}m...", flush=True)
                for idx in range(n_chunks):
                    c_start = idx * CHUNK_SEC
                    c_end = min(dur_s, (idx + 1) * CHUNK_SEC)
                    c_dur = c_end - c_start
                    ext_start = max(0.0, c_start - PAD_SEC)
                    ext_end = min(dur_s, c_end + PAD_SEC)
                    ext_dur = ext_end - ext_start
                    trim_off = c_start - ext_start

                    chunk_wav = tmp_path / f"chunk_{idx:03d}.wav"
                    _extract_audio_chunk(args.input_media, ext_start, ext_dur, chunk_wav)
                    print(f"[3.1-BANDIT] Separating chunk {idx+1}/{n_chunks} ({c_start/60:.1f}m -> {c_end/60:.1f}m)...", flush=True)

                    v_clean = tmp_path / f"v_clean_{idx:03d}.flac"
                    i_clean = tmp_path / f"i_clean_{idx:03d}.flac"
                    _separate_wav_bandit(
                        chunk_wav,
                        model,
                        cfg,
                        device,
                        v_clean,
                        i_clean,
                        trim_off_s=trim_off,
                        keep_dur_s=c_dur,
                        batch_size=args.batch_size,
                        num_overlap=args.num_overlap,
                    )
                    chunk_wav.unlink(missing_ok=True)
                    v_parts.append(v_clean)
                    i_parts.append(i_clean)
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                v_list = tmp_path / "v_concat.txt"
                i_list = tmp_path / "i_concat.txt"
                v_list.write_text("\n".join(f"file '{p.as_posix()}'" for p in v_parts), encoding="utf-8")
                i_list.write_text("\n".join(f"file '{p.as_posix()}'" for p in i_parts), encoding="utf-8")

                print("[3.1-BANDIT] Concatenating chunks into lossless 48kHz FLAC outputs...", flush=True)
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(v_list),
                        "-ac", "1", "-ar", "48000", "-c:a", "flac", "-compression_level", "5", str(out_vocals),
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(i_list),
                        "-ac", "2", "-ar", "48000", "-c:a", "flac", "-compression_level", "5", str(out_instr),
                    ],
                    check=True,
                )
        else:
            from audio_separator.separator import Separator  # type: ignore

            print(f"[3.1-ROFORMER] Loading {args.model} via audio-separator...", flush=True)
            sep = Separator(
                model_file_dir=args.model_dir,
                output_dir=str(tmp_path),
                output_format="WAV",
                sample_rate=48000,
                use_autocast=True,
            )
            sep.load_model(model_filename=args.model)

            if dur_s <= CHUNK_SEC:
                raw_wav = tmp_path / "input_48k.wav"
                _extract_audio_chunk(args.input_media, 0.0, dur_s, raw_wav)
                out_files = sep.separate(str(raw_wav))
                vocal_src, instr_src = _find_roformer_stems(out_files, tmp_path)
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-i", str(vocal_src),
                        "-ac", "1", "-ar", "48000", "-c:a", "flac", "-compression_level", "5", str(out_vocals),
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-i", str(instr_src),
                        "-ac", "2", "-ar", "48000", "-c:a", "flac", "-compression_level", "5", str(out_instr),
                    ],
                    check=True,
                )
            else:
                n_chunks = int((dur_s + CHUNK_SEC - 1) // CHUNK_SEC)
                v_parts = []
                i_parts = []
                for idx in range(n_chunks):
                    c_start = idx * CHUNK_SEC
                    c_end = min(dur_s, (idx + 1) * CHUNK_SEC)
                    c_dur = c_end - c_start
                    ext_start = max(0.0, c_start - PAD_SEC)
                    ext_end = min(dur_s, c_end + PAD_SEC)
                    ext_dur = ext_end - ext_start
                    trim_off = c_start - ext_start

                    chunk_wav = tmp_path / f"chunk_{idx:03d}.wav"
                    _extract_audio_chunk(args.input_media, ext_start, ext_dur, chunk_wav)
                    out_files = sep.separate(str(chunk_wav))
                    v_stem, i_stem = _find_roformer_stems(out_files, tmp_path)

                    v_clean = tmp_path / f"v_clean_{idx:03d}.flac"
                    i_clean = tmp_path / f"i_clean_{idx:03d}.flac"
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-v", "error", "-ss", f"{trim_off:.6f}", "-t", f"{c_dur:.6f}",
                            "-i", str(v_stem), "-ac", "1", "-ar", "48000", "-c:a", "flac", "-compression_level", "3", str(v_clean),
                        ],
                        check=True,
                    )
                    subprocess.run(
                        [
                            "ffmpeg", "-y", "-v", "error", "-ss", f"{trim_off:.6f}", "-t", f"{c_dur:.6f}",
                            "-i", str(i_stem), "-ac", "2", "-ar", "48000", "-c:a", "flac", "-compression_level", "3", str(i_clean),
                        ],
                        check=True,
                    )
                    v_parts.append(v_clean)
                    i_parts.append(i_clean)
                    for p in (chunk_wav, v_stem, i_stem):
                        p.unlink(missing_ok=True)
                    gc.collect()

                v_list = tmp_path / "v_concat.txt"
                i_list = tmp_path / "i_concat.txt"
                v_list.write_text("\n".join(f"file '{p.as_posix()}'" for p in v_parts), encoding="utf-8")
                i_list.write_text("\n".join(f"file '{p.as_posix()}'" for p in i_parts), encoding="utf-8")
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(v_list),
                        "-ac", "1", "-ar", "48000", "-c:a", "flac", "-compression_level", "5", str(out_vocals),
                    ],
                    check=True,
                )
                subprocess.run(
                    [
                        "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(i_list),
                        "-ac", "2", "-ar", "48000", "-c:a", "flac", "-compression_level", "5", str(out_instr),
                    ],
                    check=True,
                )

    dt = time.time() - t0
    print(
        f"[OK] Step 3.1 ({args.engine}) done in {dt:.1f}s -> "
        f"{out_vocals.name} ({out_vocals.stat().st_size/1e6:.1f} MB), "
        f"{out_instr.name} ({out_instr.stat().st_size/1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
