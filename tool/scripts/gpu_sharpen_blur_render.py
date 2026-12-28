"""
GPU-accelerated video filter + NVENC render pipeline:
  FFmpeg (NVDEC decode -> yuv420p pipe)
    -> PyTorch CUDA FP16:
       1. Contrast Adaptive Sharpening (CAS) on Luma (Y)
       2. Separable 2D Gaussian Blur (sigma=22) on hardsub box (Y, U, V)
       3. Alpha-blend watermark PNG inside blur box
    -> FFmpeg (yuv420p pipe -> hevc_nvenc + copy original audio)

Eliminates CPU filter bottleneck (cas/gblur/overlay) so NVENC runs at full speed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont


def _probe_video(video_path: Path) -> tuple[int, int, str, float]:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate:format=duration",
        "-of", "json", str(video_path),
    ]
    data = json.loads(subprocess.check_output(cmd, text=True))
    st = data["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    fps_str = st.get("r_frame_rate", "30/1")
    dur = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    return w, h, fps_str, dur


def _make_gaussian_kernel_1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    radius = max(1, int(round(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    k = k / k.sum()
    return k.to(dtype)


def _separable_blur(t: torch.Tensor, k1d: torch.Tensor) -> torch.Tensor:
    """t: (N, 1, H, W) float tensor on CUDA."""
    r = k1d.numel() // 2
    kh = k1d.view(1, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1)
    out = F.pad(t, (r, r, 0, 0), mode="replicate")
    out = F.conv2d(out, kh)
    out = F.pad(out, (0, 0, r, r), mode="replicate")
    out = F.conv2d(out, kv)
    return out


def _cas_sharpen_y(y: torch.Tensor, strength: float) -> torch.Tensor:
    """
    Fast Contrast Adaptive Sharpening on Luma Y (N, 1, H, W) in [0, 1] range.
    Approximates AMD FidelityFX CAS using 4-neighbor min/max local contrast.
    """
    if strength <= 0.0:
        return y
    p = F.pad(y, (1, 1, 1, 1), mode="replicate")
    top = p[:, :, :-2, 1:-1]
    bot = p[:, :, 2:, 1:-1]
    left = p[:, :, 1:-1, :-2]
    right = p[:, :, 1:-1, 2:]

    mn = torch.minimum(torch.minimum(top, bot), torch.minimum(left, right))
    mn = torch.minimum(mn, y)
    mx = torch.maximum(torch.maximum(top, bot), torch.maximum(left, right))
    mx = torch.maximum(mx, y)

    # Weight adapts to local contrast: less sharpening where contrast is already extreme
    amp = torch.clamp(torch.minimum(mn, 1.0 - mx) / torch.clamp(mx, min=1e-4), 0.0, 1.0)
    w = -amp * (0.125 + 0.075 * strength)
    num = y + w * (top + bot + left + right)
    den = 1.0 + 4.0 * w
    return torch.clamp(num / torch.clamp(den, min=1e-4), 0.0, 1.0)


def _load_watermark_yuv(
    wm_path: Path, target_h: int, opacity: float, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Load watermark PNG, resize to target_h, return Y, U, V, alpha tensors on CUDA."""
    im = Image.open(wm_path).convert("RGBA")
    ow, oh = im.size
    nw = max(2, int(round(ow * (target_h / oh))) // 2 * 2)
    nh = max(2, target_h // 2 * 2)
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0  # (nh, nw, 4)
    r, g, b, a = arr[..., 0], arr[..., 1], arr[..., 2], np.clip(arr[..., 3] * opacity, 0.0, 1.0)
    # BT.709 / standard limited-to-full approximate RGB->YUV
    wy = 0.299 * r + 0.587 * g + 0.114 * b
    wu = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    wv = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5

    ty = torch.from_numpy(wy).to(device=device, dtype=dtype).view(1, 1, nh, nw)
    ta = torch.from_numpy(a).to(device=device, dtype=dtype).view(1, 1, nh, nw)

    # Subsample U, V, alpha for 4:2:0
    tu = F.avg_pool2d(torch.from_numpy(wu).to(device=device, dtype=dtype).view(1, 1, nh, nw), 2)
    tv = F.avg_pool2d(torch.from_numpy(wv).to(device=device, dtype=dtype).view(1, 1, nh, nw), 2)
    ta_uv = F.avg_pool2d(ta, 2)
    return ty, tu, tv, ta_uv, nw, nh


def _load_rgba_yuv(
    img_path: Path, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Load RGBA PNG at native size, return Y, U, V, A_Y, A_UV, w, h tensors on CUDA."""
    im = Image.open(img_path).convert("RGBA")
    nw, nh = im.size[0] // 2 * 2, im.size[1] // 2 * 2
    if (nw, nh) != im.size:
        im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    r, g, b, a = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
    wy = 0.299 * r + 0.587 * g + 0.114 * b
    wu = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    wv = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    ty = torch.from_numpy(wy).to(device=device, dtype=dtype).view(1, 1, nh, nw)
    ta_y = torch.from_numpy(a).to(device=device, dtype=dtype).view(1, 1, nh, nw)
    tu = F.avg_pool2d(torch.from_numpy(wu).to(device=device, dtype=dtype).view(1, 1, nh, nw), 2)
    tv = F.avg_pool2d(torch.from_numpy(wv).to(device=device, dtype=dtype).view(1, 1, nh, nw), 2)
    ta_uv = F.avg_pool2d(ta_y, 2)
    return ty, tu, tv, ta_y, ta_uv, nw, nh


def _apply_delogo_cuda(y_t: torch.Tensor, u_t: torch.Tensor, v_t: torch.Tensor, box: dict) -> None:
    """Fast GPU delogo via 2D border-weighted interpolation in YUV."""
    bx, by, bw, bh = box["x"], box["y"], box["w"], box["h"]
    for t, x0, y0, w0, h0 in (
        (y_t, bx, by, bw, bh),
        (u_t, bx // 2, by // 2, bw // 2, bh // 2),
        (v_t, bx // 2, by // 2, bw // 2, bh // 2),
    ):
        H, W = t.shape[2], t.shape[3]
        x1, y1 = min(W - 1, x0 + w0), min(H - 1, y0 + h0)
        x0, y0 = max(1, x0), max(1, y0)
        cw, ch = x1 - x0, y1 - y0
        if cw < 2 or ch < 2:
            continue
        top = t[:, :, y0 - 1 : y0, x0:x1]
        bot = t[:, :, y1 : y1 + 1, x0:x1]
        left = t[:, :, y0:y1, x0 - 1 : x0]
        right = t[:, :, y0:y1, x1 : x1 + 1]
        wy = torch.linspace(0.0, 1.0, ch, device=t.device, dtype=t.dtype).view(1, 1, ch, 1)
        wx = torch.linspace(0.0, 1.0, cw, device=t.device, dtype=t.dtype).view(1, 1, 1, cw)
        interp_v = top * (1.0 - wy) + bot * wy
        interp_h = left * (1.0 - wx) + right * wx
        t[:, :, y0:y1, x0:x1] = 0.5 * (interp_v + interp_h)


def _load_glyph_mask(
    mask_path: Path, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Load grayscale glyph mask PNG, return binary mask_y (1,1,H,W), mask_uv (1,1,H/2,W/2), w, h."""
    im = Image.open(mask_path).convert("L")
    nw, nh = im.size[0] // 2 * 2, im.size[1] // 2 * 2
    if (nw, nh) != im.size:
        im = im.resize((nw, nh), Image.Resampling.NEAREST)
    arr = (np.asarray(im, dtype=np.float32) > 127.0).astype(np.float32)
    m_y = torch.from_numpy(arr).to(device=device, dtype=dtype).view(1, 1, nh, nw)
    m_uv = (F.max_pool2d(m_y, 2) > 0.5).to(dtype)
    return m_y, m_uv, nw, nh


def _glyph_inpaint_step_precompute(
    m: torch.Tensor, max_steps: int = 24
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Precompute static valid/fill_now/inv_wt tensors for boundary-inward marching."""
    inv_m = 1.0 - m
    valid = inv_m.clone()
    steps: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for _ in range(max_steps):
        if int((valid < 0.5).sum().item()) == 0:
            break
        wt_sum = F.avg_pool2d(F.pad(valid, (1, 1, 1, 1), mode="replicate"), 3, stride=1) * 9.0
        fill_now = (valid < 0.5) & (wt_sum > 0.5)
        inv_wt = 1.0 / torch.clamp(wt_sum, min=1.0)
        steps.append((valid.clone(), fill_now, inv_wt.to(m.dtype)))
        valid = torch.where(fill_now, torch.ones_like(valid), valid)
    return steps


def _init_glyph_delogo_steps(dm: dict) -> None:
    """Precompute boundary-inward marching steps until 100% of masked pixels are covered (zero green holes)."""
    dm["inv_my"] = 1.0 - dm["m_y"]
    dm["inv_muv"] = 1.0 - dm["m_uv"]
    dm["steps_y"] = _glyph_inpaint_step_precompute(dm["m_y"], 128)
    dm["steps_uv"] = _glyph_inpaint_step_precompute(dm["m_uv"], 96)


def _apply_glyph_delogo_cuda(y_t: torch.Tensor, u_t: torch.Tensor, v_t: torch.Tensor, dm: dict) -> None:
    """Fast GPU harmonic inpainting ONLY on masked glyph pixels (precomputed steps + batched UV, zero CUDAGraph)."""
    gx, gy, gw, gh = dm["x"], dm["y"], dm["w"], dm["h"]
    if "steps_y" not in dm:
        _init_glyph_delogo_steps(dm)

    # Y plane
    roi_y = y_t[:, :, gy : gy + gh, gx : gx + gw]
    inv_my = dm["inv_my"]
    m_y = dm["m_y"]
    cur_y = roi_y * inv_my
    for v_mask, fill_now, inv_wt in dm["steps_y"]:
        nbr_sum = F.avg_pool2d(F.pad(cur_y * v_mask, (1, 1, 1, 1), mode="replicate"), 3, stride=1) * 9.0
        cur_y = torch.where(fill_now, nbr_sum * inv_wt, cur_y)
    for _ in range(3):
        nbr = F.avg_pool2d(F.pad(cur_y, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        cur_y = roi_y * inv_my + nbr * m_y
    y_t[:, :, gy : gy + gh, gx : gx + gw] = cur_y

    # Batched U + V planes
    ux, uy, uw, uh = gx // 2, gy // 2, gw // 2, gh // 2
    roi_uv = torch.cat([u_t[:, :, uy : uy + uh, ux : ux + uw], v_t[:, :, uy : uy + uh, ux : ux + uw]], dim=0)
    inv_muv = dm["inv_muv"]
    m_uv = dm["m_uv"]
    cur_uv = roi_uv * inv_muv
    for v_mask, fill_now, inv_wt in dm["steps_uv"]:
        nbr_sum = F.avg_pool2d(F.pad(cur_uv * v_mask, (1, 1, 1, 1), mode="replicate"), 3, stride=1) * 9.0
        cur_uv = torch.where(fill_now, nbr_sum * inv_wt, cur_uv)
    for _ in range(3):
        nbr = F.avg_pool2d(F.pad(cur_uv, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
        cur_uv = roi_uv * inv_muv + nbr * m_uv
    u_t[:, :, uy : uy + uh, ux : ux + uw] = cur_uv[0:1]
    v_t[:, :, uy : uy + uh, ux : ux + uw] = cur_uv[1:2]


def _detect_sub_bbox_cuda(
    y_t: torch.Tensor, sub_x0: int, sub_y0: int, sub_x1: int, sub_y1: int
) -> tuple[int, int, int, int] | None:
    """Detect bright outlined subtitle bbox on CUDA Luma channel, filtering out stray bright background speckles."""
    roi = y_t[:, :, sub_y0:sub_y1, sub_x0:sub_x1]
    white = roi > 0.74
    if int(white.sum().item()) < 40:
        return None
    dark = (roi < 0.30).to(roi.dtype)
    dark_near = F.max_pool2d(dark, kernel_size=7, stride=1, padding=3) > 0.5
    outlined = white & dark_near
    col_counts = outlined.sum(dim=2).squeeze(0).squeeze(0)
    row_counts = outlined.sum(dim=3).squeeze(0).squeeze(0)
    ac = torch.nonzero(col_counts >= 4, as_tuple=False).squeeze(-1)
    ar = torch.nonzero(row_counts >= 4, as_tuple=False).squeeze(-1)
    if ac.numel() < 8 or ar.numel() < 4:
        return None
    # Keep only the main contiguous cluster of columns near the center (drop stray bright spots >50px away)
    if ac.numel() > 1:
        diffs = ac[1:] - ac[:-1]
        breaks = torch.nonzero(diffs > 50, as_tuple=False).squeeze(-1)
        if breaks.numel() > 0:
            splits = [-1] + [int(b.item()) for b in breaks] + [int(ac.numel()) - 1]
            mid_x = (sub_x1 - sub_x0) * 0.5
            best_seg = None
            best_score = -1e9
            for k in range(len(splits) - 1):
                s_idx, e_idx = splits[k] + 1, splits[k + 1]
                seg = ac[s_idx : e_idx + 1]
                if seg.numel() < 6:
                    continue
                seg_cx = 0.5 * (float(seg[0].item()) + float(seg[-1].item()))
                score = float(seg.numel()) - 0.15 * abs(seg_cx - mid_x)
                if score > best_score:
                    best_score = score
                    best_seg = seg
            if best_seg is not None:
                ac = best_seg
    x0 = int(ac[0].item()) + sub_x0
    x1 = int(ac[-1].item()) + sub_x0
    y0 = int(ar[0].item()) + sub_y0
    y1 = int(ar[-1].item()) + sub_y0
    # Ensure minimum vertical span of 28px before padding so black outlines never leak while fitting small subs
    if y1 - y0 < 28:
        ym = (y0 + y1) // 2
        y0, y1 = ym - 14, ym + 14
    return (x0, y0, x1, y1)


def _make_pill_mask_cuda(
    w: int,
    h: int,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    k_mx: torch.Tensor,
    k_my: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int, int]:
    """Generate true soft rounded-pill SDF + wide Gaussian-feathered mask on CUDA (zero rectangular edges)."""
    cx0, cy0 = x0 - 16, y0 - 10
    cx1, cy1 = x1 + 16, y1 + 10
    pad_x, pad_y = 84, 52
    bx0 = max(0, (cx0 - pad_x) // 2 * 2)
    by0 = max(0, (cy0 - pad_y) // 2 * 2)
    bx1 = min(w, ((cx1 + pad_x + 1) // 2) * 2)
    by1 = min(h, ((cy1 + pad_y + 1) // 2) * 2)
    bw, bh = bx1 - bx0, by1 - by0

    lx0, ly0 = float(cx0 - bx0), float(cy0 - by0)
    lx1, ly1 = float(cx1 - bx0), float(cy1 - by0)
    r = max(12.0, 0.48 * (ly1 - ly0))
    sx0 = min(0.5 * (lx0 + lx1), lx0 + r)
    sx1 = max(0.5 * (lx0 + lx1), lx1 - r)
    sy0 = min(0.5 * (ly0 + ly1), ly0 + r)
    sy1 = max(0.5 * (ly0 + ly1), ly1 - r)

    yy = torch.arange(bh, device=device, dtype=torch.float32).view(1, 1, bh, 1)
    xx = torch.arange(bw, device=device, dtype=torch.float32).view(1, 1, 1, bw)
    qx = torch.clamp(xx, sx0, sx1)
    qy = torch.clamp(yy, sy0, sy1)
    dist = torch.sqrt((xx - qx) ** 2 + (yy - qy) ** 2) - r
    core = torch.clamp(1.0 - torch.clamp(dist / 16.0, 0.0, 1.0), 0.0, 1.0).to(dtype)
    rx = k_mx.numel() // 2
    ry = k_my.numel() // 2
    m = F.pad(core, (rx, rx, 0, 0), mode="replicate")
    m = F.conv2d(m, k_mx.view(1, 1, 1, -1))
    m = F.pad(m, (0, 0, ry, ry), mode="replicate")
    m = F.conv2d(m, k_my.view(1, 1, -1, 1))
    m_max = float(m.max().item())
    if m_max > 1e-5:
        m = torch.clamp(m / m_max, 0.0, 1.0)
    m_uv = F.avg_pool2d(m, 2)
    return m, m_uv, bx0, by0, bw, bh


def main() -> int:
    ap = argparse.ArgumentParser(description="PyTorch CUDA sharpen + blur (single or multi-zone) + watermark -> NVENC")
    ap.add_argument("input_video", type=Path)
    ap.add_argument("output_video", type=Path)
    ap.add_argument("--watermark", type=Path, required=True)
    ap.add_argument("--blur-config", type=Path, default=None, help="Optional blur_config.json (reads blur_zones / blur_box / sigma)")
    ap.add_argument("--sub-srt", type=Path, default=None, help="Optional zh_hardsub_raw.srt file to time-gate subtitle blur")
    ap.add_argument("--hardsub-events", type=Path, default=None, help="Optional hardsub_events.json (from Step 3.2) for exact pre-verified blur boxes")
    ap.add_argument("--hardsub-srt", type=Path, default=None, help="Optional .srt file to burn #FFEB50 hardsubs inside blur_box")
    ap.add_argument("--wm-y-offset", type=int, default=0, help="Vertical offset in px for watermark (e.g. -100 to sit above hardsub)")
    ap.add_argument("--blur-x", type=int, default=280)
    ap.add_argument("--blur-y", type=int, default=915)
    ap.add_argument("--blur-w", type=int, default=1360)
    ap.add_argument("--blur-h", type=int, default=85)
    ap.add_argument("--blur-sigma", type=float, default=22.0)
    ap.add_argument("--wm-height", type=int, default=72)
    ap.add_argument("--wm-opacity", type=float, default=0.10)
    ap.add_argument("--cas-strength", type=float, default=0.22)
    ap.add_argument("--batch-frames", type=int, default=16)
    ap.add_argument("--codec", choices=["hevc_nvenc", "h264_nvenc"], default="hevc_nvenc")
    ap.add_argument("--cq", type=int, default=25)
    ap.add_argument("--bv", default="1500k")
    ap.add_argument("--maxrate", default="2500k")
    ap.add_argument("--preset", default="p6")
    ap.add_argument("--audio-filter", default="", help="Optional FFmpeg -af filter string (if empty, copies audio stream)")
    ap.add_argument("--audio-file", type=Path, default=None, help="Optional separate audio file (e.g. dubbed .m4a) to mux instead of input audio")
    ap.add_argument("--backend", choices=["auto", "pynv", "ffmpeg"], default="auto", help="pynv=Zero-Copy PyNvVideoCodec in VRAM; ffmpeg=raw pipe fallback")
    ap.add_argument("--upscale-2k", action="store_true", help="Upscale 1080x1920 -> 1440x2560 (2K) on GPU for YouTube VP9/AV1")
    ap.add_argument("--color-grade", action="store_true", help="Apply subtle cinematic contrast (+5%%) & saturation (+6%%) on GPU")
    ap.add_argument("--no-blur", action="store_true", help="Skip bottom subtitle blurring (keep video sharp; only CAS + color-grade + watermark)")
    ap.add_argument("--allow-legacy-delogo-box", action="store_true", help="Allow deprecated rectangular delogo_boxes (not recommended)")
    ap.add_argument("--seconds", type=float, default=0.0, help="Optional limit for quick benchmark")
    ap.add_argument("--workers", type=int, default=0, help="Parallel PyNvVideoCodec workers (0=auto: 4 for >=10m, 3 for >=2m, 1 for <2m)")
    ap.add_argument("--decode-batch", type=int, default=32, help="NVDEC batch frames per get_batch_frames_by_index call (default: 32)")
    ap.add_argument("--start-frame", type=int, default=0, help="Internal worker start frame (inclusive)")
    ap.add_argument("--end-frame", type=int, default=-1, help="Internal worker end frame (exclusive, -1=end)")
    ap.add_argument("--raw-out", type=Path, default=None, help="Internal worker elementary bitstream output path")
    ap.add_argument("--worker-id", type=int, default=-1, help="Internal worker index for logging")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for gpu_sharpen_blur_render.py")

    def _build_audio_mux_args() -> list[str]:
        audio_src = args.audio_file if args.audio_file else args.input_video
        out = ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a:0?"]
        if args.audio_filter.strip():
            out += ["-af", args.audio_filter.strip(), "-c:a", "aac", "-b:a", "128k", "-ar", "44100", "-ac", "2"]
        else:
            out += ["-c:a", "copy"]
        return out

    w, h, fps_str, dur = _probe_video(args.input_video)
    fps_parts = fps_str.split("/")
    fps_val = float(fps_parts[0]) / float(fps_parts[1]) if len(fps_parts) == 2 and float(fps_parts[1]) else float(fps_parts[0])

    # Coordinator mode: split long PyNvVideoCodec renders across parallel NVDEC+CUDA+NVENC workers
    if (
        args.raw_out is None
        and args.start_frame == 0
        and args.end_frame < 0
        and args.seconds <= 0.0
        and args.backend in ("auto", "pynv")
        and args.workers != 1
    ):
        eff_workers = (4 if dur >= 600.0 else (3 if dur >= 120.0 else 1)) if args.workers <= 0 else int(args.workers)
        if eff_workers > 1:
            try:
                import PyNvVideoCodec as nvc  # type: ignore
                tmp_dec = nvc.SimpleDecoder(str(args.input_video), use_device_memory=True, output_color_type=nvc.OutputColorType.NATIVE)
                total_frames = len(tmp_dec)
                del tmp_dec
            except ImportError:
                if args.backend == "pynv":
                    raise
                eff_workers = 1
                total_frames = 0

            if eff_workers > 1 and total_frames > 0:
                pts_sync = bool(dur > 1.0 and abs(total_frames / fps_val - dur) > 0.2)
                max_frames = int(round(dur * fps_val)) if pts_sync else total_frames
                if max_frames >= eff_workers * 60:
                    codec_short = "hevc" if args.codec == "hevc_nvenc" else "h264"
                    args.output_video.parent.mkdir(parents=True, exist_ok=True)
                    chunk_dir = args.output_video.parent / f".tmp_render_chunks_{args.output_video.stem}_{int(time.time())}"
                    chunk_dir.mkdir(parents=True, exist_ok=True)
                    print(f"[GPU-MULTI] Sharding {max_frames} frames ({dur:.1f}s) across {eff_workers} NVENC workers (decode_batch={args.decode_batch}) ...", flush=True)
                    t_multi = time.time()

                    # Preserve caller flags while stripping coordinator-only options
                    fwd_args: list[str] = []
                    skip_next = False
                    for tok in sys.argv[1:]:
                        if skip_next:
                            skip_next = False
                            continue
                        if tok in ("--workers", "--start-frame", "--end-frame", "--raw-out", "--worker-id"):
                            skip_next = True
                            continue
                        if any(tok.startswith(p + "=") for p in ("--workers", "--start-frame", "--end-frame", "--raw-out", "--worker-id")):
                            continue
                        fwd_args.append(tok)

                    step = (max_frames + eff_workers - 1) // eff_workers
                    workers_meta: list[tuple[int, int, int, Path, Path, subprocess.Popen]] = []
                    try:
                        for wid in range(eff_workers):
                            s_f = wid * step
                            e_f = min(max_frames, (wid + 1) * step)
                            if s_f >= e_f:
                                continue
                            raw_p = chunk_dir / f"chunk_{wid:02d}.{codec_short}"
                            done_p = chunk_dir / f"chunk_{wid:02d}.done.json"
                            w_cmd = [
                                sys.executable, "-u", str(Path(__file__).resolve()),
                                *fwd_args,
                                "--workers", "1",
                                "--start-frame", str(s_f),
                                "--end-frame", str(e_f),
                                "--raw-out", str(raw_p),
                                "--worker-id", str(wid),
                            ]
                            proc = subprocess.Popen(w_cmd)
                            workers_meta.append((wid, s_f, e_f, raw_p, done_p, proc))

                        failed: list[str] = []
                        total_reported = 0
                        for wid, s_f, e_f, raw_p, done_p, proc in workers_meta:
                            rc = proc.wait()
                            if rc != 0:
                                failed.append(f"worker {wid} rc={rc}")
                                continue
                            if not raw_p.is_file() or raw_p.stat().st_size == 0 or not done_p.is_file():
                                failed.append(f"worker {wid} missing output chunk")
                                continue
                            meta = json.loads(done_p.read_text(encoding="utf-8"))
                            got_f = int(meta.get("frames", 0))
                            if got_f != (e_f - s_f):
                                failed.append(f"worker {wid} frames {got_f} != expected {e_f - s_f}")
                            total_reported += got_f

                        if failed or total_reported != max_frames:
                            raise RuntimeError(f"Sharded render failed ({'; '.join(failed)}; frames={total_reported}/{max_frames})")

                        mux_cmd = [
                            "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
                            "-f", codec_short, "-r", fps_str, "-i", "pipe:0",
                        ] + _build_audio_mux_args()
                        if codec_short == "hevc":
                            mux_cmd += ["-c:v", "copy", "-tag:v", "hvc1"]
                        else:
                            mux_cmd += ["-c:v", "copy"]
                        mux_cmd += ["-movflags", "+faststart", str(args.output_video)]

                        print(f"[GPU-MULTI] Concat-muxing {len(workers_meta)} chunks + audio -> {args.output_video.name} ...", flush=True)
                        mux = subprocess.Popen(mux_cmd, stdin=subprocess.PIPE, bufsize=8 * 1024 * 1024)
                        try:
                            for _, _, _, raw_p, _, _ in workers_meta:
                                with open(raw_p, "rb") as rf:
                                    shutil.copyfileobj(rf, mux.stdin, length=8 * 1024 * 1024)
                        finally:
                            if mux.stdin and not mux.stdin.closed:
                                mux.stdin.close()
                            rc_mux = mux.wait()
                            if rc_mux != 0:
                                raise RuntimeError(f"Multi-worker muxer failed: rc={rc_mux}")

                        dt_m = time.time() - t_multi
                        print(f"[GPU-ZEROCOPY-DONE] {total_reported} frames in {dt_m:.1f}s ({total_reported/max(1e-3,dt_m):.1f} fps, {total_reported/max(1e-3,dt_m)/fps_val:.2f}x, workers={len(workers_meta)})", flush=True)
                        return 0
                    finally:
                        for _, _, _, _, _, proc in workers_meta:
                            if proc.poll() is None:
                                proc.terminate()
                        shutil.rmtree(chunk_dir, ignore_errors=True)

    device = torch.device("cuda")
    dtype = torch.float16

    # Load blur zones & optional Way-1/Pill-Feather settings from blur_config.json
    zones: list[dict] = []
    delogo_boxes: list[dict] = []
    delogo_masks: list[dict] = []
    overlay_cards: list[dict] = []
    pill_feather = False
    dynamic_pill = False
    sigma = args.blur_sigma
    if args.blur_config is not None and args.blur_config.exists():
        cfg = json.loads(args.blur_config.read_text(encoding="utf-8"))
        sigma = float(cfg.get("sigma", sigma))
        pill_feather = bool(cfg.get("pill_feather", False))
        dynamic_pill = bool(cfg.get("dynamic_pill", False))
        if args.sub_srt is None and cfg.get("sub_srt"):
            sp = Path(cfg["sub_srt"])
            args.sub_srt = sp if sp.is_absolute() else (args.blur_config.parent / sp)
        if (cfg.get("delogo_boxes") or []) and not args.allow_legacy_delogo_box:
            raise RuntimeError(
                "Legacy rectangular 'delogo_boxes' is blocked by default (QUY_TRINH_CHUAN 4.2). "
                "Generate logo_glyph_mask.png via scripts/make_glyph_mask.py and use 'delogo_masks' instead, "
                "or pass --allow-legacy-delogo-box to override."
            )
        for db in cfg.get("delogo_boxes") or []:
            delogo_boxes.append({
                "x": int(db["x"]) // 2 * 2,
                "y": int(db["y"]) // 2 * 2,
                "w": int(db["w"]) // 2 * 2,
                "h": int(db["h"]) // 2 * 2,
            })
        for dm in cfg.get("delogo_masks") or []:
            mp = Path(dm["path"])
            if not mp.is_absolute():
                mp = args.blur_config.parent / mp
            if mp.is_file():
                my, muv, mw, mh = _load_glyph_mask(mp, device, dtype)
                delogo_masks.append({
                    "x": int(dm["x"]) // 2 * 2,
                    "y": int(dm["y"]) // 2 * 2,
                    "w": mw,
                    "h": mh,
                    "m_y": my,
                    "m_uv": muv,
                })
        for oc in cfg.get("overlay_cards") or []:
            cp = Path(oc["path"])
            if not cp.is_absolute():
                cp = args.blur_config.parent / cp
            if cp.is_file():
                cy, cu, cv, ca_y, ca_uv, cw, ch = _load_rgba_yuv(cp, device, dtype)
                overlay_cards.append({
                    "x": int(oc["x"]) // 2 * 2,
                    "y": int(oc["y"]) // 2 * 2,
                    "w": cw,
                    "h": ch,
                    "start_s": float(oc.get("start_s", 0.0)),
                    "end_s": float(oc.get("end_s", 1e12)),
                    "blur_pad": int(oc.get("blur_pad", 12)) // 2 * 2,
                    "y_t": cy, "u_t": cu, "v_t": cv, "a_y": ca_y, "a_uv": ca_uv,
                })
        raw_zones = cfg.get("blur_zones") or []
        if raw_zones:
            for z in raw_zones:
                zones.append({
                    "start_s": float(z.get("start_s", 0.0)),
                    "end_s": float(z.get("end_s", 1e12)),
                    "x": int(z["x"]) // 2 * 2,
                    "y": int(z["y"]) // 2 * 2,
                    "w": int(z["w"]) // 2 * 2,
                    "h": int(z["h"]) // 2 * 2,
                })
        elif "blur_box" in cfg:
            bb = cfg["blur_box"]
            zones.append({
                "start_s": 0.0,
                "end_s": 1e12,
                "x": int(bb["x"]) // 2 * 2,
                "y": int(bb["y"]) // 2 * 2,
                "w": int(bb["w"]) // 2 * 2,
                "h": int(bb["h"]) // 2 * 2,
            })
    if not zones:
        zones.append({
            "start_s": 0.0,
            "end_s": 1e12,
            "x": args.blur_x // 2 * 2,
            "y": args.blur_y // 2 * 2,
            "w": args.blur_w // 2 * 2,
            "h": args.blur_h // 2 * 2,
        })

    # Optional pre-verified hardsub_events.json (exact start/end + optional x_min/y_min/x_max/y_max)
    # Eliminates per-frame white-shirt/lamp false positives & missed yellow/dim subtitles.
    hb_events: list[tuple[float, float, int | None, int | None, int | None, int | None]] = []
    hb_starts: list[float] = []
    if args.hardsub_events is not None and args.hardsub_events.exists():
        import bisect as _eb
        raw_evs = json.loads(args.hardsub_events.read_text(encoding="utf-8"))
        for ev in raw_evs:
            st_e = max(0.0, float(ev["start"]) - 0.12)
            en_e = float(ev["end"]) + 0.12
            if all(k in ev for k in ("x_min", "y_min", "x_max", "y_max")):
                hb_events.append((st_e, en_e, int(ev["x_min"]), int(ev["y_min"]), int(ev["x_max"]), int(ev["y_max"])))
            elif all(k in ev for k in ("y_min", "y_max")):
                hb_events.append((st_e, en_e, None, int(ev["y_min"]), None, int(ev["y_max"])))
            else:
                hb_events.append((st_e, en_e, None, None, None, None))
        hb_events.sort(key=lambda x: x[0])
        hb_starts = [e[0] for e in hb_events]
        pill_feather = True
        print(f"[HARDSUB-EVENTS] Loaded {len(hb_events)} pre-verified blur events from {args.hardsub_events.name}", flush=True)

    def _event_box_for_time(t_sec: float, z: dict) -> tuple[bool, tuple[int, int, int, int] | None]:
        """Return (has_sub, dyn_bbox) from pre-verified hardsub_events.json."""
        if not hb_events:
            return True, None
        idx = _eb.bisect_right(hb_starts, t_sec) - 1
        # Check nearby overlapping events around idx
        best: list[tuple[int, int, int, int]] = []
        for j in range(max(0, idx - 2), min(len(hb_events), idx + 2)):
            st_e, en_e, ex0, ey0, ex1, ey1 = hb_events[j]
            if st_e <= t_sec <= en_e:
                bx0 = ex0 if ex0 is not None else z["x"]
                bx1 = ex1 if ex1 is not None else (z["x"] + z["w"])
                by0 = ey0 if ey0 is not None else z["y"]
                by1 = ey1 if ey1 is not None else (z["y"] + z["h"])
                best.append((bx0, by0, bx1, by1))
        if not best:
            return False, None
        return True, (
            min(b[0] for b in best),
            min(b[1] for b in best),
            max(b[2] for b in best),
            max(b[3] for b in best),
        )

    # Optional .srt time-gate so blur never triggers on non-subtitle frames (white shirts, lights, etc.)
    sub_intervals: list[tuple[float, float]] = []
    sub_starts: list[float] = []
    if args.sub_srt is not None and args.sub_srt.exists():
        import bisect
        import re as _re

        def _parse_srt_ts(ts: str) -> float:
            h_s, m_s, rest = ts.strip().split(":")
            s_s, ms_s = rest.split(",")
            return int(h_s) * 3600 + int(m_s) * 60 + int(s_s) + int(ms_s) / 1000.0

        raw_iv: list[tuple[float, float]] = []
        for blk in _re.split(r"\n\s*\n", args.sub_srt.read_text(encoding="utf-8", errors="ignore").strip()):
            ls = [l.strip() for l in blk.splitlines() if l.strip()]
            if len(ls) >= 2 and "-->" in ls[1]:
                a_s, b_s = ls[1].split("-->", 1)
                raw_iv.append((max(0.0, _parse_srt_ts(a_s) - 0.06), _parse_srt_ts(b_s) + 0.06))
        raw_iv.sort()
        for a_t, b_t in raw_iv:
            if sub_intervals and a_t <= sub_intervals[-1][1]:
                sub_intervals[-1] = (sub_intervals[-1][0], max(sub_intervals[-1][1], b_t))
            else:
                sub_intervals.append((a_t, b_t))
        sub_starts = [iv[0] for iv in sub_intervals]
        print(f"[SUB-GATE] Loaded {len(sub_intervals)} merged .srt intervals from {args.sub_srt.name}", flush=True)

    def _in_sub_gate(t_sec: float) -> bool:
        if not sub_intervals:
            return True
        idx = bisect.bisect_right(sub_starts, t_sec) - 1
        return idx >= 0 and t_sec <= sub_intervals[idx][1]

    k_y = _make_gaussian_kernel_1d(sigma, device, dtype)
    k_uv = _make_gaussian_kernel_1d(max(1.0, sigma / 2.0), device, dtype)
    k_mx = _make_gaussian_kernel_1d(16.0, device, dtype)
    k_my = _make_gaussian_kernel_1d(10.0, device, dtype)
    pill_mask_cache: dict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor, int, int, int, int]] = {}

    ref_zone_h = min(z["h"] for z in zones) if zones else 100
    eff_wm_h = min(args.wm_height, max(44, int(ref_zone_h * 0.62) // 2 * 2))
    wm_y, wm_u, wm_v, wm_a_uv, wm_w, wm_h = _load_watermark_yuv(
        args.watermark, eff_wm_h, args.wm_opacity, device, dtype
    )
    # Reload exact Y alpha without downsampling loss
    im_a = Image.open(args.watermark).convert("RGBA").resize((wm_w, wm_h), Image.Resampling.LANCZOS)
    wm_a_y = torch.from_numpy(np.clip(np.asarray(im_a, dtype=np.float32)[..., 3] / 255.0 * args.wm_opacity, 0.0, 1.0)).to(
        device=device, dtype=dtype
    ).view(1, 1, wm_h, wm_w)

    for z in zones:
        z["wx"] = (z["x"] + (z["w"] - wm_w) // 2) // 2 * 2
        raw_wy = z["y"] + (z["h"] - wm_h) // 2 + args.wm_y_offset
        if args.wm_y_offset < 0:
            raw_wy = min(raw_wy, z["y"] - wm_h - 40)
        z["wy"] = max(0, min(h - wm_h, raw_wy // 2 * 2))

    # Optional English/target hardsub renderer (cached CUDA FP16 YUVA textures per cue)
    hardsub_cues: list[tuple[float, float, str]] = []
    hardsub_starts: list[float] = []
    hardsub_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int]] = {}
    hardsub_font = None
    hardsub_fonts: list = []
    if args.hardsub_srt is not None and args.hardsub_srt.exists():
        import bisect as _hb
        import re as _hre

        def _parse_hts(ts: str) -> float:
            h_s, m_s, rest = ts.strip().split(":")
            s_s, ms_s = rest.split(",")
            return int(h_s) * 3600 + int(m_s) * 60 + int(s_s) + int(ms_s) / 1000.0

        for blk in _hre.split(r"\n\s*\n", args.hardsub_srt.read_text(encoding="utf-8", errors="ignore").strip()):
            ls = [l.strip() for l in blk.splitlines() if l.strip()]
            if len(ls) >= 3 and "-->" in ls[1]:
                a_s, b_s = ls[1].split("-->", 1)
                txt = " ".join(ls[2:]).strip()
                if txt:
                    hardsub_cues.append((_parse_hts(a_s), _parse_hts(b_s), txt))
        hardsub_cues.sort(key=lambda x: x[0])
        hardsub_starts = [c[0] for c in hardsub_cues]
        for fp in (
            r"C:\Windows\Fonts\arialbd.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ):
            if Path(fp).is_file():
                hardsub_fonts = [ImageFont.truetype(fp, sz) for sz in (52, 46, 42, 38)]
                hardsub_font = hardsub_fonts[0]
                break
        if hardsub_font is None:
            hardsub_font = ImageFont.load_default()
            hardsub_fonts = [hardsub_font]
        print(f"[HARDSUB] Loaded {len(hardsub_cues)} cues from {args.hardsub_srt.name}", flush=True)

    def _get_hardsub_for_time(t_sec: float) -> str | None:
        if not hardsub_cues:
            return None
        idx = _hb.bisect_right(hardsub_starts, t_sec) - 1
        if idx >= 0 and hardsub_cues[idx][0] <= t_sec <= hardsub_cues[idx][1]:
            return hardsub_cues[idx][2]
        return None

    def _get_hardsub_tex(txt: str, max_w: int):
        if txt in hardsub_cache:
            return hardsub_cache[txt]
        if len(hardsub_cache) > 16:
            hardsub_cache.clear()
        dummy = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
        dd = ImageDraw.Draw(dummy)
        limit_w = min(max(max_w - 20, 1000), 1560)
        words = txt.split()
        chosen_font = hardsub_font
        lines_out: list[str] = []
        for fnt in hardsub_fonts:
            lines_out = []
            cur = ""
            for wd in words:
                cand = f"{cur} {wd}".strip()
                if dd.textbbox((0, 0), cand, font=fnt, stroke_width=4)[2] <= limit_w or not cur:
                    cur = cand
                else:
                    lines_out.append(cur)
                    cur = wd
            if cur:
                lines_out.append(cur)
            chosen_font = fnt
            if len(lines_out) <= 2:
                break
        wrapped = "\n".join(lines_out)
        bbox = dd.multiline_textbbox((0, 0), wrapped, font=chosen_font, stroke_width=4, spacing=6, align="center")
        pad = 10
        tw = int(((bbox[2] - bbox[0]) + pad * 2 + 1) // 2 * 2)
        th = int(((bbox[3] - bbox[1]) + pad * 2 + 1) // 2 * 2)
        im_txt = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        td = ImageDraw.Draw(im_txt)
        td.multiline_text(
            (tw // 2, pad - bbox[1]),
            wrapped,
            font=chosen_font,
            fill=(255, 235, 80, 255),
            stroke_width=4,
            stroke_fill=(0, 0, 0, 255),
            spacing=6,
            align="center",
            anchor="ma",
        )
        arr = np.asarray(im_txt, dtype=np.float32) / 255.0
        r, g, b, a = arr[..., 0], arr[..., 1], arr[..., 2], arr[..., 3]
        yy = np.clip(0.299 * r + 0.587 * g + 0.114 * b, 0.0, 1.0)
        uu = np.clip(-0.168736 * r - 0.331264 * g + 0.5 * b + 0.5, 0.0, 1.0)
        vv = np.clip(0.5 * r - 0.418688 * g - 0.081312 * b + 0.5, 0.0, 1.0)
        yt = torch.from_numpy(yy).to(device=device, dtype=dtype).view(1, 1, th, tw)
        ay = torch.from_numpy(a).to(device=device, dtype=dtype).view(1, 1, th, tw)
        ut = torch.from_numpy(uu[0::2, 0::2]).to(device=device, dtype=dtype).view(1, 1, th // 2, tw // 2)
        vt = torch.from_numpy(vv[0::2, 0::2]).to(device=device, dtype=dtype).view(1, 1, th // 2, tw // 2)
        auv = torch.from_numpy(a[0::2, 0::2]).to(device=device, dtype=dtype).view(1, 1, th // 2, tw // 2)
        hardsub_cache[txt] = (yt, ut, vt, ay, auv, tw, th)
        return hardsub_cache[txt]

    def _zone_for_time(t_sec: float) -> dict:
        for z in zones:
            if z["start_s"] <= t_sec < z["end_s"]:
                return z
        return zones[-1]

    def _apply_zone_fx(
        y_t: torch.Tensor,
        u_t: torch.Tensor,
        v_t: torch.Tensor,
        z: dict,
        t_sec: float = 0.0,
        dyn_bbox: tuple[int, int, int, int] | None = None,
        skip_blur: bool = False,
    ) -> None:
        """Apply delogo, dynamic/pill/zone Gaussian blur, overlay cards, and watermark blend in-place."""
        for db in delogo_boxes:
            _apply_delogo_cuda(y_t, u_t, v_t, db)
        for dm in delogo_masks:
            _apply_glyph_delogo_cuda(y_t, u_t, v_t, dm)

        if not skip_blur and not args.no_blur:
            if pill_feather and dyn_bbox is not None:
                key = dyn_bbox
                if key not in pill_mask_cache:
                    if len(pill_mask_cache) > 512:
                        pill_mask_cache.clear()
                    pill_mask_cache[key] = _make_pill_mask_cuda(w, h, *dyn_bbox, k_mx, k_my, device, dtype)
                m_y, m_uv, bx, by, bw, bh = pill_mask_cache[key]
                y_roi = y_t[:, :, by : by + bh, bx : bx + bw]
                y_t[:, :, by : by + bh, bx : bx + bw] = y_roi * (1.0 - m_y) + _separable_blur(y_roi, k_y) * m_y
                ubx, uby, ubw, ubh = bx // 2, by // 2, bw // 2, bh // 2
                u_roi = u_t[:, :, uby : uby + ubh, ubx : ubx + ubw]
                v_roi = v_t[:, :, uby : uby + ubh, ubx : ubx + ubw]
                u_t[:, :, uby : uby + ubh, ubx : ubx + ubw] = u_roi * (1.0 - m_uv) + _separable_blur(u_roi, k_uv) * m_uv
                v_t[:, :, uby : uby + ubh, ubx : ubx + ubw] = v_roi * (1.0 - m_uv) + _separable_blur(v_roi, k_uv) * m_uv
            else:
                # Hard rectangular blur removed: always fall back to soft feathered pill over zone bbox.
                fb_box = (z["x"], z["y"], z["x"] + z["w"], z["y"] + z["h"])
                key = fb_box
                if key not in pill_mask_cache:
                    if len(pill_mask_cache) > 512:
                        pill_mask_cache.clear()
                    pill_mask_cache[key] = _make_pill_mask_cuda(w, h, *fb_box, k_mx, k_my, device, dtype)
                m_y, m_uv, bx, by, bw, bh = pill_mask_cache[key]
                y_roi = y_t[:, :, by : by + bh, bx : bx + bw]
                y_t[:, :, by : by + bh, bx : bx + bw] = y_roi * (1.0 - m_y) + _separable_blur(y_roi, k_y) * m_y
                ubx, uby, ubw, ubh = bx // 2, by // 2, bw // 2, bh // 2
                u_roi = u_t[:, :, uby : uby + ubh, ubx : ubx + ubw]
                v_roi = v_t[:, :, uby : uby + ubh, ubx : ubx + ubw]
                u_t[:, :, uby : uby + ubh, ubx : ubx + ubw] = u_roi * (1.0 - m_uv) + _separable_blur(u_roi, k_uv) * m_uv
                v_t[:, :, uby : uby + ubh, ubx : ubx + ubw] = v_roi * (1.0 - m_uv) + _separable_blur(v_roi, k_uv) * m_uv

        for oc in overlay_cards:
            if oc["start_s"] <= t_sec < oc["end_s"]:
                bp = oc["blur_pad"]
                bx0, by0 = max(0, oc["x"] - bp), max(0, oc["y"] - bp)
                bx1, by1 = min(w, oc["x"] + oc["w"] + bp), min(h, oc["y"] + oc["h"] + bp)
                y_t[:, :, by0:by1, bx0:bx1] = _separable_blur(y_t[:, :, by0:by1, bx0:bx1], k_y)
                u_t[:, :, by0 // 2 : by1 // 2, bx0 // 2 : bx1 // 2] = _separable_blur(
                    u_t[:, :, by0 // 2 : by1 // 2, bx0 // 2 : bx1 // 2], k_uv
                )
                v_t[:, :, by0 // 2 : by1 // 2, bx0 // 2 : bx1 // 2] = _separable_blur(
                    v_t[:, :, by0 // 2 : by1 // 2, bx0 // 2 : bx1 // 2], k_uv
                )
                ox, oy, ow, oh = oc["x"], oc["y"], oc["w"], oc["h"]
                y_t[:, :, oy : oy + oh, ox : ox + ow] = y_t[:, :, oy : oy + oh, ox : ox + ow] * (1.0 - oc["a_y"]) + oc["y_t"] * oc["a_y"]
                uox, uoy, uow, uoh = ox // 2, oy // 2, ow // 2, oh // 2
                u_t[:, :, uoy : uoy + uoh, uox : uox + uow] = u_t[:, :, uoy : uoy + uoh, uox : uox + uow] * (1.0 - oc["a_uv"]) + oc["u_t"] * oc["a_uv"]
                v_t[:, :, uoy : uoy + uoh, uox : uox + uow] = v_t[:, :, uoy : uoy + uoh, uox : uox + uow] * (1.0 - oc["a_uv"]) + oc["v_t"] * oc["a_uv"]

        htxt = _get_hardsub_for_time(t_sec)
        if htxt is not None:
            hy, hu, hv, hay, hauv, htw, hth = _get_hardsub_tex(htxt, z["w"])
            hx = max(0, min(w - htw, (z["x"] + (z["w"] - htw) // 2) // 2 * 2))
            hy0 = max(0, min(h - hth, (z["y"] + (z["h"] - hth) // 2) // 2 * 2))
            y_t[:, :, hy0 : hy0 + hth, hx : hx + htw] = y_t[:, :, hy0 : hy0 + hth, hx : hx + htw] * (1.0 - hay) + hy * hay
            uhx, uhy = hx // 2, hy0 // 2
            utw, uth = htw // 2, hth // 2
            u_t[:, :, uhy : uhy + uth, uhx : uhx + utw] = u_t[:, :, uhy : uhy + uth, uhx : uhx + utw] * (1.0 - hauv) + hu * hauv
            v_t[:, :, uhy : uhy + uth, uhx : uhx + utw] = v_t[:, :, uhy : uhy + uth, uhx : uhx + utw] * (1.0 - hauv) + hv * hauv

        wx, wy = z["wx"], z["wy"]
        y_t[:, :, wy : wy + wm_h, wx : wx + wm_w] = y_t[:, :, wy : wy + wm_h, wx : wx + wm_w] * (1.0 - wm_a_y) + wm_y * wm_a_y
        uwx, uwy, uww, uwh = wx // 2, wy // 2, wm_w // 2, wm_h // 2
        u_t[:, :, uwy : uwy + uwh, uwx : uwx + uww] = u_t[:, :, uwy : uwy + uwh, uwx : uwx + uww] * (1.0 - wm_a_uv) + wm_u * wm_a_uv
        v_t[:, :, uwy : uwy + uwh, uwx : uwx + uww] = v_t[:, :, uwy : uwy + uwh, uwx : uwx + uww] * (1.0 - wm_a_uv) + wm_v * wm_a_uv

    def _parse_bitrate(s: str) -> int:
        s = str(s).strip().lower()
        if s.endswith("k"):
            return int(float(s[:-1]) * 1000)
        if s.endswith("m"):
            return int(float(s[:-1]) * 1_000_000)
        return int(float(s))

    def _audio_mux_args() -> list[str]:
        return _build_audio_mux_args()

    args.output_video.parent.mkdir(parents=True, exist_ok=True)
    y_size = w * h
    uv_w, uv_h = w // 2, h // 2
    uv_size = uv_w * uv_h

    out_w, out_h = w, h
    if args.upscale_2k and w == 1080 and h == 1920:
        out_w, out_h = 1440, 2560
    elif args.upscale_2k and w == 1920 and h == 1080:
        out_w, out_h = 2560, 1440
    out_y_size = out_w * out_h
    out_uv_w, out_uv_h = out_w // 2, out_h // 2
    out_uv_size = out_uv_w * out_uv_h

    use_pynv = False
    if args.backend in ("auto", "pynv"):
        try:
            import PyNvVideoCodec as nvc  # type: ignore
            use_pynv = True
        except ImportError:
            if args.backend == "pynv":
                raise
            print("[GPU-PIPE] PyNvVideoCodec not installed; falling back to FFmpeg pipe", flush=True)

    if use_pynv:
        class _DLPackTensor(torch.Tensor):
            """Wrap Tensor.__dlpack__ so PyTorch >= 2.10 accepts positional stream from PyNvVideoCodec."""
            def __dlpack__(self, stream=None, **kwargs):
                return super().__dlpack__(stream=stream, **kwargs)

        codec_short = "hevc" if args.codec == "hevc_nvenc" else "h264"
        dec = nvc.SimpleDecoder(str(args.input_video), use_device_memory=True, output_color_type=nvc.OutputColorType.NATIVE)
        total_frames = len(dec)
        pts_sync = bool(dur > 1.0 and total_frames > 0 and abs(total_frames / fps_val - dur) > 0.2)
        total_out_frames = int(round(dur * fps_val)) if pts_sync else total_frames
        max_frames = min(total_out_frames, max(1, int(args.seconds * fps_val))) if args.seconds > 0 else total_out_frames
        start_f = max(0, min(max_frames, int(args.start_frame)))
        end_f = min(max_frames, int(args.end_frame)) if args.end_frame >= 0 else max_frames
        target_frames = max(0, end_f - start_f)
        enc_nvc = nvc.CreateEncoder(
            out_w, out_h, "NV12", False,
            codec=codec_short,
            preset=args.preset.upper(),
            bitrate=str(_parse_bitrate(args.bv)),
            maxbitrate=str(_parse_bitrate(args.maxrate)),
            rc="vbr",
            fps=str(int(round(fps_val))),
        )
        raw_fp = None
        mux = None
        if args.raw_out is not None:
            args.raw_out.parent.mkdir(parents=True, exist_ok=True)
            raw_fp = open(args.raw_out, "wb", buffering=4 * 1024 * 1024)
            out_sink = raw_fp
        else:
            mux_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
                "-f", codec_short, "-r", fps_str, "-i", "pipe:0",
            ] + _audio_mux_args()
            if args.seconds > 0:
                mux_cmd += ["-t", str(args.seconds)]
            if codec_short == "hevc":
                mux_cmd += ["-c:v", "copy", "-tag:v", "hvc1"]
            else:
                mux_cmd += ["-c:v", "copy"]
            mux_cmd += ["-movflags", "+faststart", str(args.output_video)]

            mux = subprocess.Popen(mux_cmd, stdin=subprocess.PIPE, bufsize=4 * 1024 * 1024)
            out_sink = mux.stdin
        nv12_out = torch.empty((out_h + out_uv_h, out_w), dtype=torch.uint8, device=device).as_subclass(_DLPackTensor)
        def _pkt_bytes(pkt) -> bytes | memoryview:
            if isinstance(pkt, (bytes, bytearray, memoryview)):
                return pkt
            data = pkt["data"] if isinstance(pkt, dict) else getattr(pkt, "data", pkt)
            return data if isinstance(data, (bytes, bytearray, memoryview)) else bytes(data)

        nvc_ver = getattr(nvc, "__version__", "unknown")
        t0 = time.time()
        last_log = t0
        frames_done = 0
        log_tag = f"GPU-W{args.worker_id}" if args.worker_id >= 0 else "GPU-ZEROCOPY"
        log_interval = 10.0 if args.worker_id >= 0 else 5.0
        print(f"[{log_tag}] PyNvVideoCodec {nvc_ver} NVDEC(batch={args.decode_batch}) -> CUDA FP16 ({out_w}x{out_h}) -> NVENC ({codec_short}, frames [{start_f},{end_f})/{max_frames})", flush=True)
        def _process_one_pynv(fi: int, nv12_in: torch.Tensor, dyn_bbox: tuple[int, int, int, int] | None, skip_blur: bool) -> None:
            nonlocal frames_done, last_log
            y_t = nv12_in[:h, :].to(dtype).view(1, 1, h, w) / 255.0
            uv_in = nv12_in[h:, :]
            u_t = uv_in[:, 0::2].to(dtype).view(1, 1, uv_h, uv_w) / 255.0
            v_t = uv_in[:, 1::2].to(dtype).view(1, 1, uv_h, uv_w) / 255.0

            t_sec = fi / fps_val
            _apply_zone_fx(y_t, u_t, v_t, _zone_for_time(t_sec), t_sec=t_sec, dyn_bbox=dyn_bbox, skip_blur=skip_blur)
            if args.color_grade:
                y_t = torch.clamp((y_t - 0.5) * 1.05 + 0.505, 0.0, 1.0)
                u_t = torch.clamp((u_t - 0.5) * 1.06 + 0.5, 0.0, 1.0)
                v_t = torch.clamp((v_t - 0.5) * 1.06 + 0.5, 0.0, 1.0)
            if out_w != w or out_h != h:
                y_t = torch.clamp(F.interpolate(y_t, size=(out_h, out_w), mode="bicubic", align_corners=False), 0.0, 1.0)
                u_t = torch.clamp(F.interpolate(u_t, size=(out_uv_h, out_uv_w), mode="bicubic", align_corners=False), 0.0, 1.0)
                v_t = torch.clamp(F.interpolate(v_t, size=(out_uv_h, out_uv_w), mode="bicubic", align_corners=False), 0.0, 1.0)
            y_t = _cas_sharpen_y(y_t, args.cas_strength)

            nv12_out[:out_h, :] = torch.clamp(y_t.view(out_h, out_w) * 255.0 + 0.5, 0, 255).to(torch.uint8)
            nv12_out[out_h:, 0::2] = torch.clamp(u_t.view(out_uv_h, out_uv_w) * 255.0 + 0.5, 0, 255).to(torch.uint8)
            nv12_out[out_h:, 1::2] = torch.clamp(v_t.view(out_uv_h, out_uv_w) * 255.0 + 0.5, 0, 255).to(torch.uint8)

            for pkt in enc_nvc.Encode(nv12_out):
                b = _pkt_bytes(pkt)
                if len(b):
                    out_sink.write(b)
            frames_done += 1
            now = time.time()
            if now - last_log >= log_interval:
                fps_cur = frames_done / max(1e-3, now - t0)
                pct = frames_done / max(1, target_frames) * 100.0
                print(f"[{log_tag}] frames={frames_done}/{target_frames} ({pct:.1f}%) fps={fps_cur:.1f} speed={fps_cur/fps_val:.2f}x", flush=True)
                last_log = now

        def _src_frame_idx(out_i: int) -> int:
            if not pts_sync:
                return min(total_frames - 1, out_i)
            t_s = out_i / fps_val
            try:
                return max(0, min(total_frames - 1, int(dec.get_index_from_time_in_seconds(t_s))))
            except Exception:
                return min(total_frames - 1, out_i)

        def _iter_decoded_range(indices: list[int]):
            batch_sz = max(1, int(args.decode_batch))
            use_batch = hasattr(dec, "get_batch_frames_by_index") and batch_sz > 1
            pos = 0
            n_idx = len(indices)
            while pos < n_idx:
                chunk_out = indices[pos : pos + batch_sz]
                pos += len(chunk_out)
                if use_batch:
                    src_list = [_src_frame_idx(i) for i in chunk_out]
                    try:
                        frames = dec.get_batch_frames_by_index(src_list)
                        if len(frames) == len(chunk_out):
                            for fi, fr in zip(chunk_out, frames):
                                yield fi, fr
                            continue
                    except Exception:
                        use_batch = False
                for fi in chunk_out:
                    yield fi, dec[_src_frame_idx(fi)]

        try:
            with torch.inference_mode():
                if (not args.no_blur) and zones and hb_events:
                    for i, fr in _iter_decoded_range(list(range(start_f, end_f))):
                        nv12_in = torch.from_dlpack(fr)
                        t_s = i / fps_val
                        has_sub, ev_box = _event_box_for_time(t_s, _zone_for_time(t_s))
                        _process_one_pynv(i, nv12_in, ev_box, skip_blur=(not has_sub))
                elif (not args.no_blur) and zones and dynamic_pill and pill_feather:
                    from collections import deque
                    z0 = zones[0]
                    sx0, sy0 = max(0, z0["x"]), max(0, z0["y"])
                    sx1, sy1 = min(w, z0["x"] + z0["w"]), min(h, z0["y"] + z0["h"])
                    pad_t = 2
                    dec_start = max(0, start_f - pad_t)
                    dec_end = min(max_frames, end_f + pad_t)
                    ring: deque[tuple[int, torch.Tensor, tuple[int, int, int, int] | None]] = deque()

                    def _emit_head() -> None:
                        fi_h, nv_h, _ = ring[0]
                        if start_f <= fi_h < end_f:
                            bs = [b for (_, _, b) in ring if b is not None]
                            if bs:
                                db = (
                                    min(b[0] for b in bs),
                                    min(b[1] for b in bs),
                                    max(b[2] for b in bs),
                                    max(b[3] for b in bs),
                                )
                                _process_one_pynv(fi_h, nv_h, db, skip_blur=False)
                            else:
                                _process_one_pynv(fi_h, nv_h, None, skip_blur=True)
                        ring.popleft()

                    for i, fr in _iter_decoded_range(list(range(dec_start, dec_end))):
                        nv12_in = torch.from_dlpack(fr).clone()
                        if sub_intervals and not _in_sub_gate(i / fps_val):
                            bbox = None
                        else:
                            y_scan = nv12_in[:h, :].to(dtype).view(1, 1, h, w) / 255.0
                            bbox = _detect_sub_bbox_cuda(y_scan, sx0, sy0, sx1, sy1)
                        ring.append((i, nv12_in, bbox))
                        if len(ring) >= pad_t * 2 + 1:
                            _emit_head()
                    while ring:
                        _emit_head()
                else:
                    for i, fr in _iter_decoded_range(list(range(start_f, end_f))):
                        t_s = i / fps_val
                        nv12_in = torch.from_dlpack(fr)
                        _process_one_pynv(i, nv12_in, None, skip_blur=(bool(sub_intervals) and not _in_sub_gate(t_s)))
                for pkt in enc_nvc.EndEncode():
                    b = _pkt_bytes(pkt)
                    if len(b):
                        out_sink.write(b)
        finally:
            if raw_fp is not None:
                raw_fp.flush()
                raw_fp.close()
            if mux is not None:
                mux.stdin.close()
                rc_mux = mux.wait()
                if rc_mux != 0:
                    raise RuntimeError(f"Muxer failed: rc={rc_mux}")
        if args.raw_out is not None:
            args.raw_out.with_suffix(".done.json").write_text(
                json.dumps({"worker_id": args.worker_id, "start": start_f, "end": end_f, "frames": frames_done}),
                encoding="utf-8",
            )
        dt = time.time() - t0
        print(f"[{log_tag}-DONE] {frames_done} frames in {dt:.1f}s ({frames_done/max(1e-3,dt):.1f} fps, {frames_done/max(1e-3,dt)/fps_val:.2f}x)", flush=True)
        return 0

    frame_bytes = y_size + 2 * uv_size
    out_frame_bytes = out_y_size + 2 * out_uv_size

    dec_cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-hwaccel", "cuda"]
    if args.seconds > 0:
        dec_cmd += ["-t", str(args.seconds)]
    dec_cmd += ["-i", str(args.input_video), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"]

    enc_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "warning",
        "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{out_w}x{out_h}", "-r", fps_str, "-i", "-",
    ] + _audio_mux_args()
    if args.seconds > 0:
        enc_cmd += ["-t", str(args.seconds)]
    enc_cmd += [
        "-c:v", args.codec, "-rc", "vbr", "-cq", str(args.cq),
        "-b:v", args.bv, "-maxrate", args.maxrate, "-bufsize", "5000k",
        "-preset", args.preset, "-multipass", "fullres", "-spatial-aq", "1", "-temporal-aq", "1",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(args.output_video),
    ]

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=frame_bytes * args.batch_frames)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, bufsize=out_frame_bytes * args.batch_frames)

    t0 = time.time()
    last_log = t0
    frames_done = 0
    bs = args.batch_frames

    try:
        while True:
            raw = dec.stdout.read(frame_bytes * bs)
            if not raw:
                break
            n = len(raw) // frame_bytes
            if n == 0:
                break
            buf = np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, frame_bytes)
            y_np = buf[:, :y_size].reshape(n, 1, h, w)
            u_np = buf[:, y_size : y_size + uv_size].reshape(n, 1, uv_h, uv_w)
            v_np = buf[:, y_size + uv_size :].reshape(n, 1, uv_h, uv_w)

            with torch.inference_mode():
                y_t = torch.from_numpy(y_np).to(device=device, dtype=dtype) / 255.0
                u_t = torch.from_numpy(u_np).to(device=device, dtype=dtype) / 255.0
                v_t = torch.from_numpy(v_np).to(device=device, dtype=dtype) / 255.0

                # 1. Gaussian blur & watermark on active zone (original 1080p coords)
                z0 = _zone_for_time(frames_done / fps_val)
                z1 = _zone_for_time((frames_done + n - 1) / fps_val)
                if z0 is z1:
                    _apply_zone_fx(y_t, u_t, v_t, z0)
                else:
                    for fi in range(n):
                        zf = _zone_for_time((frames_done + fi) / fps_val)
                        _apply_zone_fx(y_t[fi : fi + 1], u_t[fi : fi + 1], v_t[fi : fi + 1], zf)

                # 2. Optional subtle cinematic color grade
                if args.color_grade:
                    y_t = torch.clamp((y_t - 0.5) * 1.05 + 0.505, 0.0, 1.0)
                    u_t = torch.clamp((u_t - 0.5) * 1.06 + 0.5, 0.0, 1.0)
                    v_t = torch.clamp((v_t - 0.5) * 1.06 + 0.5, 0.0, 1.0)

                # 3. Optional 2K upscale on GPU before CAS sharpen
                if out_w != w or out_h != h:
                    y_t = torch.clamp(F.interpolate(y_t, size=(out_h, out_w), mode="bicubic", align_corners=False), 0.0, 1.0)
                    u_t = torch.clamp(F.interpolate(u_t, size=(out_uv_h, out_uv_w), mode="bicubic", align_corners=False), 0.0, 1.0)
                    v_t = torch.clamp(F.interpolate(v_t, size=(out_uv_h, out_uv_w), mode="bicubic", align_corners=False), 0.0, 1.0)

                # 4. CAS sharpen on Luma
                y_t = _cas_sharpen_y(y_t, args.cas_strength)

                y_out = torch.clamp(y_t * 255.0 + 0.5, 0, 255).to(torch.uint8).reshape(n, out_y_size)
                u_out = torch.clamp(u_t * 255.0 + 0.5, 0, 255).to(torch.uint8).reshape(n, out_uv_size)
                v_out = torch.clamp(v_t * 255.0 + 0.5, 0, 255).to(torch.uint8).reshape(n, out_uv_size)
                packed = torch.cat([y_out, u_out, v_out], dim=1).cpu().numpy()

            enc.stdin.write(packed.tobytes())
            frames_done += n
            now = time.time()
            if now - last_log >= 5.0:
                fps_cur = frames_done / max(1e-3, now - t0)
                pct = (frames_done / (dur * 30.0) * 100.0) if dur > 0 else 0.0
                print(f"[GPU-PIPE] frames={frames_done} ({pct:.1f}%) fps={fps_cur:.1f} speed={fps_cur/30.0:.2f}x", flush=True)
                last_log = now
    finally:
        dec.stdout.close()
        enc.stdin.close()
        rc_dec = dec.wait()
        rc_enc = enc.wait()
        if rc_dec != 0 or rc_enc != 0:
            raise RuntimeError(f"Pipe failed: dec={rc_dec}, enc={rc_enc}")

    dt = time.time() - t0
    print(f"[GPU-PIPE-DONE] {frames_done} frames in {dt:.1f}s ({frames_done/max(1e-3,dt):.1f} fps, {frames_done/max(1e-3,dt)/30.0:.2f}x)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
