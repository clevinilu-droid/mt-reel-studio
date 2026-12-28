"""
Silero VAD v5 Pure-ONNX Helper (16 kHz, 32ms frame grid = 512 samples + 64 context).
Zero PyTorch dependency (uses onnxruntime CPUExecutionProvider + numpy).
Supports batched parallel segment evaluation for ultra-fast (<0.5s/hour) long-form movie VAD.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np

HOP_SAMPLES_16K = 512       # 32 ms per VAD probability frame at 16 kHz
CONTEXT_SAMPLES_16K = 64    # Silero VAD v5 mandatory 64-sample context prefix


def find_silero_onnx(explicit_path: Optional[Path] = None) -> Optional[Path]:
    if explicit_path and Path(explicit_path).is_file():
        return Path(explicit_path)
    here = Path(__file__).resolve().parent
    candidates = [
        here.parent / "branding" / "silero_vad.onnx",
        Path("/workspace/branding/silero_vad.onnx"),
        Path("/opt/silero-vad/silero_vad.onnx"),
    ]
    for c in candidates:
        if c.is_file():
            return c
    try:
        import silero_vad  # type: ignore

        pkg_p = Path(silero_vad.__file__).resolve().parent / "data" / "silero_vad.onnx"
        if pkg_p.is_file():
            return pkg_p
    except Exception:
        pass
    return None


@lru_cache(maxsize=2)
def _get_ort_session(onnx_path_str: str):
    import onnxruntime as ort  # type: ignore

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(onnx_path_str, providers=["CPUExecutionProvider"], sess_options=opts)


def compute_vad_probs_16k(
    audio_16k: np.ndarray,
    onnx_path: Optional[Path] = None,
    batch_segments: int = 16,
) -> Optional[np.ndarray]:
    """
    Compute per-frame (32ms = 512 samples @ 16kHz) speech probability in [0.0, 1.0].
    Returns 1-D float32 array of length ceil(len(audio_16k) / 512), or None if ONNX model unavailable.
    """
    model_p = find_silero_onnx(onnx_path)
    if model_p is None:
        return None
    try:
        sess = _get_ort_session(str(model_p))
    except Exception:
        return None

    wav = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        return np.zeros(0, dtype=np.float32)

    peak = float(np.max(np.abs(wav)))
    if peak > 1.0:
        wav = wav / peak

    n_frames = int((wav.size + HOP_SAMPLES_16K - 1) // HOP_SAMPLES_16K)
    pad_len = n_frames * HOP_SAMPLES_16K - wav.size
    if pad_len > 0:
        wav = np.pad(wav, (0, pad_len), mode="constant")

    frames_2d = wav.reshape(n_frames, HOP_SAMPLES_16K)
    sr_arr = np.array(16000, dtype=np.int64)

    # Short clips (< 90s): single sequential stream
    if n_frames < 2800 or batch_segments <= 1:
        state = np.zeros((2, 1, 128), dtype=np.float32)
        ctx = np.zeros((1, CONTEXT_SAMPLES_16K), dtype=np.float32)
        x_buf = np.empty((1, CONTEXT_SAMPLES_16K + HOP_SAMPLES_16K), dtype=np.float32)
        probs = np.empty(n_frames, dtype=np.float32)
        for i in range(n_frames):
            x_buf[0, :CONTEXT_SAMPLES_16K] = ctx[0]
            x_buf[0, CONTEXT_SAMPLES_16K:] = frames_2d[i]
            out, state = sess.run(None, {"input": x_buf, "state": state, "sr": sr_arr})
            ctx[0] = x_buf[0, -CONTEXT_SAMPLES_16K:]
            probs[i] = float(out[0, 0])
        return probs

    # Long movies: split into B parallel segments with 16-frame (0.512s) warmup overlap
    warmup = 16
    b = min(batch_segments, max(2, n_frames // 512))
    seg_core = int((n_frames + b - 1) // b)
    seg_total = warmup + seg_core

    batched_frames = np.zeros((b, seg_total, HOP_SAMPLES_16K), dtype=np.float32)
    valid_ranges: list[tuple[int, int, int]] = []  # (b_idx, local_start, core_len)
    for bi in range(b):
        c0 = bi * seg_core
        if c0 >= n_frames:
            break
        c1 = min(n_frames, c0 + seg_core)
        core_len = c1 - c0
        w0 = max(0, c0 - warmup)
        w_actual = c0 - w0
        local_st = warmup - w_actual
        batched_frames[bi, local_st : local_st + w_actual + core_len] = frames_2d[w0:c1]
        valid_ranges.append((bi, warmup, core_len))

    b_eff = len(valid_ranges)
    batched_frames = batched_frames[:b_eff]
    state = np.zeros((2, b_eff, 128), dtype=np.float32)
    ctx = np.zeros((b_eff, CONTEXT_SAMPLES_16K), dtype=np.float32)
    x_buf = np.empty((b_eff, CONTEXT_SAMPLES_16K + HOP_SAMPLES_16K), dtype=np.float32)
    out_grid = np.empty((b_eff, seg_total), dtype=np.float32)

    for t in range(seg_total):
        x_buf[:, :CONTEXT_SAMPLES_16K] = ctx
        x_buf[:, CONTEXT_SAMPLES_16K:] = batched_frames[:, t, :]
        out, state = sess.run(None, {"input": x_buf, "state": state, "sr": sr_arr})
        ctx[:] = x_buf[:, -CONTEXT_SAMPLES_16K:]
        out_grid[:, t] = out[:, 0]

    probs = np.empty(n_frames, dtype=np.float32)
    cursor = 0
    for bi, local_core_st, core_len in valid_ranges:
        probs[cursor : cursor + core_len] = out_grid[bi, local_core_st : local_core_st + core_len]
        cursor += core_len
    return probs
