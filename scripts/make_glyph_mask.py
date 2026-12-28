"""Extract a static Glyph-Mask PNG for corner logos (e.g. Bilibili / Douyin / AI watermark) from sample frames.

Features:
- Captures bright glyph cores across N evenly spaced frames.
- Auto-dilate (default `--dilate auto`) measures whether a dark drop-shadow/stroke rim still borders
  the mask on bright scenes and expands `dilate` (2..6px) until the sampling rim is clean.
- Boundary-inward inpaint dry-run preview (`<out_stem>_preview.jpg` by default) lets you visually and
  numerically verify 1:1 delogo cleanliness BEFORE renting a GPU.

Usage:
    python scripts/make_glyph_mask.py input.mp4 --x 22 --y 20 --w 260 --h 106 \\
        --out projects/.../logo_glyph_mask.png \\
        --update-blur-config projects/.../blur_config.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def probe_duration(video_path: Path) -> float:
    """Return video duration in seconds via ffprobe."""
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        text=True,
    )
    return float(out.strip())


def _dilate_bin(bin_mask: np.ndarray, radius: int) -> np.ndarray:
    """Dilate a boolean mask by `radius` pixels via PIL MaxFilter."""
    if radius <= 0:
        return bin_mask.copy()
    im = Image.fromarray((bin_mask.astype(np.uint8) * 255), mode="L")
    im = im.filter(ImageFilter.MaxFilter(2 * radius + 1))
    return np.asarray(im) > 127


def _choose_auto_dilate(
    core_mask: np.ndarray,
    arr: np.ndarray,
    min_dilate: int = 2,
    max_dilate: int = 6,
    halo_thresh: float = 6.0,
) -> tuple[int, dict[int, float]]:
    """Expand dilate radius from min_dilate..max_dilate until dark stroke/shadow rim disappears."""
    # p85 keeps clean background bright on most samples while static drop-shadow stays visibly darker.
    ref = np.percentile(arr, 85, axis=0)
    clean_ring = _dilate_bin(core_mask, max_dilate + 5) & (~_dilate_bin(core_mask, max_dilate + 1))
    clean_val = float(ref[clean_ring].mean()) if clean_ring.any() else float(ref.mean())

    rim_drops: dict[int, float] = {}
    chosen = max_dilate
    for d in range(min_dilate, max_dilate + 1):
        cand = _dilate_bin(core_mask, d)
        near_rim = _dilate_bin(cand, 2) & (~cand)
        if not near_rim.any():
            rim_drops[d] = 0.0
            chosen = d
            break
        drop = clean_val - float(ref[near_rim].mean())
        rim_drops[d] = round(drop, 2)
        if drop <= halo_thresh:
            chosen = d
            break
    return chosen, rim_drops


def _numpy_boundary_inpaint(gray: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
    """Mirror `_apply_glyph_delogo_cuda` boundary-inward marching + 3 smoothing steps in NumPy."""
    h, w = gray.shape
    cur = gray.astype(np.float32).copy()
    valid = ~mask_bool
    cur[~valid] = 0.0

    # Pre-marching inward 1px per step until 100% covered
    for _ in range(128):
        if valid.all():
            break
        pad_c = np.pad(cur * valid.astype(np.float32), ((1, 1), (1, 1)), mode="edge")
        pad_v = np.pad(valid.astype(np.float32), ((1, 1), (1, 1)), mode="edge")
        nbr_c = np.zeros_like(cur)
        nbr_v = np.zeros_like(cur)
        for dy in range(3):
            for dx in range(3):
                nbr_c += pad_c[dy : dy + h, dx : dx + w]
                nbr_v += pad_v[dy : dy + h, dx : dx + w]
        fill_now = (~valid) & (nbr_v > 0.5)
        if not fill_now.any():
            break
        cur = np.where(fill_now, nbr_c / np.maximum(nbr_v, 1.0), cur)
        valid = valid | fill_now

    # 3 smoothing passes on masked pixels only
    orig_inv = ~mask_bool
    for _ in range(3):
        pad_c = np.pad(cur, ((1, 1), (1, 1)), mode="edge")
        nbr = np.zeros_like(cur)
        for dy in range(3):
            for dx in range(3):
                nbr += pad_c[dy : dy + h, dx : dx + w]
        nbr /= 9.0
        cur = np.where(orig_inv, gray.astype(np.float32), nbr)
    return np.clip(cur, 0, 255).astype(np.uint8)


def _save_dryrun_preview(
    arr: np.ndarray,
    core_mask: np.ndarray,
    final_mask: np.ndarray,
    dilate_used: int,
    preview_path: Path,
) -> tuple[int, float]:
    """Run dry-run delogo on brightest sampled frame and save 1:1 Original | Mask | Inpainted preview."""
    med_luma = [float(np.median(arr[i])) for i in range(arr.shape[0])]
    best_idx = int(np.argmax(med_luma))
    orig = np.clip(arr[best_idx], 0, 255).astype(np.uint8)
    inpainted = _numpy_boundary_inpaint(orig, final_mask)

    clean_ring = _dilate_bin(core_mask, 11) & (~_dilate_bin(core_mask, 7))
    eval_zone = final_mask | (_dilate_bin(core_mask, 4) & (~core_mask))
    halo_drop = 0.0
    if clean_ring.any() and eval_zone.any():
        halo_drop = round(float(inpainted[clean_ring].mean() - inpainted[eval_zone].mean()), 2)

    h, w = orig.shape
    mask_vis = np.where(final_mask, 255, 0).astype(np.uint8)
    pad_top = 24
    canvas = Image.new("RGB", (w * 3 + 8, h + pad_top), (18, 18, 18))
    canvas.paste(Image.fromarray(orig, mode="L").convert("RGB"), (0, pad_top))
    canvas.paste(Image.fromarray(mask_vis, mode="L").convert("RGB"), (w + 4, pad_top))
    canvas.paste(Image.fromarray(inpainted, mode="L").convert("RGB"), (w * 2 + 8, pad_top))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), f"Orig (frame #{best_idx})", fill=(255, 220, 100))
    draw.text((w + 8, 4), f"Mask dilate={dilate_used}", fill=(120, 230, 255))
    draw.text((w * 2 + 12, 4), f"Inpaint (drop={halo_drop})", fill=(140, 255, 160))
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(preview_path, quality=95)
    return best_idx, halo_drop


def build_glyph_mask(
    video_path: Path,
    x: int,
    y: int,
    w: int,
    h: int,
    num_samples: int = 50,
    p15_thresh: float = 130.0,
    p25_thresh: float = 155.0,
    dilate_spec: str | int = "auto",
    max_dilate: int = 6,
    preview_path: Path | None = None,
) -> tuple[Image.Image, int, float, int]:
    """Extract evenly spaced corner crops, build static glyph mask (with auto shadow dilate), and verify."""
    x, y = x // 2 * 2, y // 2 * 2
    w, h = w // 2 * 2, h // 2 * 2
    dur = max(1.0, probe_duration(video_path))
    interval = max(0.5, dur / max(1, num_samples))
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vf",
        f"fps=1/{interval:.3f},crop={w}:{h}:{x}:{y},format=gray",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-",
    ]
    raw = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
    frame_bytes = w * h
    n = len(raw) // frame_bytes
    if n < 5:
        raise RuntimeError(f"Too few frames extracted ({n}) from {video_path}")
    arr = np.frombuffer(raw[: n * frame_bytes], dtype=np.uint8).reshape(n, h, w).astype(np.float32)
    p15 = np.percentile(arr, 15, axis=0)
    p25 = np.percentile(arr, 25, axis=0)
    core_mask = (p15 > p15_thresh) | (p25 > p25_thresh)

    if str(dilate_spec).strip().lower() == "auto":
        dilate_px, rim_drops = _choose_auto_dilate(core_mask, arr, min_dilate=2, max_dilate=max_dilate)
        print(f"[GLYPH-AUTO-DILATE] rim_drops={rim_drops} -> selected dilate={dilate_px}", flush=True)
    else:
        dilate_px = int(dilate_spec)

    final_mask = _dilate_bin(core_mask, dilate_px)
    im = Image.fromarray((final_mask.astype(np.uint8) * 255), mode="L")
    cov = float(final_mask.mean() * 100.0)

    if preview_path is not None:
        best_idx, halo_drop = _save_dryrun_preview(arr, core_mask, final_mask, dilate_px, preview_path)
        print(f"[GLYPH-PREVIEW] frame=#{best_idx} halo_drop={halo_drop} saved={preview_path}", flush=True)
        if halo_drop > 10.0:
            print(f"[WARN] Delogo preview still shows dark halo (drop={halo_drop:.2f} > 10.0). Consider --dilate {min(8, dilate_px + 2)}", flush=True)

    return im, n, cov, dilate_px


def main() -> None:
    ap = argparse.ArgumentParser(description="Build static corner Glyph-Mask PNG for Glyph-Mask Delogo.")
    ap.add_argument("input_video", type=Path)
    ap.add_argument("--x", type=int, required=True)
    ap.add_argument("--y", type=int, required=True)
    ap.add_argument("--w", type=int, required=True)
    ap.add_argument("--h", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=50)
    ap.add_argument("--dilate", default="auto", help="So pixel no mask (vd: 2..6) hoac 'auto' de tu do bong den")
    ap.add_argument("--max-dilate", type=int, default=6, help="Gioi han toi da khi dung --dilate auto")
    ap.add_argument("--no-preview", action="store_true", help="Tat tao anh dry-run preview")
    ap.add_argument("--update-blur-config", type=Path, default=None)
    args = ap.parse_args()

    preview_path = None if args.no_preview else args.out.with_name(f"{args.out.stem}_preview.jpg")
    im, n, cov, used_dilate = build_glyph_mask(
        args.input_video,
        args.x,
        args.y,
        args.w,
        args.h,
        num_samples=args.samples,
        dilate_spec=args.dilate,
        max_dilate=args.max_dilate,
        preview_path=preview_path,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    im.save(args.out)
    print(f"[GLYPH-MASK] samples={n} dilate={used_dilate} coverage={cov:.2f}% saved={args.out}")

    if args.update_blur_config is not None:
        cfg = json.loads(args.update_blur_config.read_text(encoding="utf-8")) if args.update_blur_config.exists() else {}
        cfg.pop("delogo_boxes", None)
        masks = [m for m in (cfg.get("delogo_masks") or []) if m.get("path") != args.out.name]
        try:
            rel_path = str(args.out.relative_to(args.update_blur_config.parent)).replace("\\", "/")
        except ValueError:
            rel_path = args.out.name
        masks.append({"path": rel_path, "x": args.x // 2 * 2, "y": args.y // 2 * 2})
        cfg["delogo_masks"] = masks
        cfg["pill_feather"] = True
        cfg["dynamic_pill"] = True
        args.update_blur_config.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
