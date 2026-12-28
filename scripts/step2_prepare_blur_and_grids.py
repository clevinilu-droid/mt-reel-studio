"""
Bước 2 tự động (chạy trên GPU Vast.ai hoặc máy cục bộ):
- Lấy mẫu khung hình đều khắp video (`source_norm.mp4`) để dựng lưới ảnh `grids/grid_*.jpg`
  giúp nhận diện nhân vật + kiểm tra vị trí hardsub tiếng Trung trên toàn bộ thời lượng.
- Tự động dò vùng tọa độ phụ đề gốc (`blur_box`: `{x, y, w, h}`) từ độ tương phản chữ sáng viền tối.
- Xuất `blur_config.json` chuẩn quy trình và `blur_truoc_sau.jpg` (so sánh Trước/Sau làm mờ)
  ngay tại khung hình có chữ rõ nhất để duyệt trước Bước 3/5.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def probe_video(video: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate",
        "-show_entries", "format=duration",
        "-of", "json", str(video),
    ]
    data = json.loads(subprocess.check_output(cmd, text=True, creationflags=_NO_WIN))
    st = data["streams"][0]
    num, den = st["r_frame_rate"].split("/")
    fps = round(float(num) / float(den), 3) if float(den) else 30.0
    return {
        "width": int(st["width"]),
        "height": int(st["height"]),
        "fps": fps,
        "duration": float(data["format"]["duration"]),
    }


def _subtitle_mask_score(frame_bgr: np.ndarray) -> np.ndarray:
    """Tính mật độ điểm chữ phụ đề (trắng/vàng nhạt có độ bão hòa thấp, có viền tối xung quanh)."""
    b, g, r = cv2.split(frame_bgr)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    # Chữ phụ đề trắng sáng: độ sáng cao VÀ không quá rực màu (loại chấm bi đỏ/áo hoa)
    is_white_sub = (mx > 220) & ((mx.astype(np.int16) - mn.astype(np.int16)) < 48)
    # Chữ phụ đề vàng: R & G đều cao, B thấp
    is_yellow_sub = (r > 210) & (g > 195) & (b < 140)
    bright = (is_white_sub | is_yellow_sub).astype(np.uint8)
    dark = (mx < 85).astype(np.uint8)
    dark_dil = cv2.dilate(dark, np.ones((7, 7), np.uint8), iterations=1)
    return cv2.bitwise_and(bright, dark_dil)


def estimate_blur_box(frames: list[np.ndarray], width: int, height: int) -> tuple[dict[str, int], int, int]:
    """Ước lượng khung blur phụ đề Trung (kể cả các cảnh chữ tụt thấp) và chọn frame preview + frame chữ thấp nhất."""
    y_min = int(height * (0.76 if width > height else 0.55))
    y_max = int(height * (0.985 if width > height else 0.93))
    x_min = int(width * 0.06)
    x_max = int(width * 0.94)

    acc = np.zeros((y_max - y_min, x_max - x_min), dtype=np.float32)
    best_idx = 0
    best_score = -1.0
    lowest_idx = 0
    lowest_y_abs = -1
    y_bottoms: list[int] = []
    y_tops: list[int] = []
    for idx, fr in enumerate(frames):
        roi = fr[y_min:y_max, x_min:x_max]
        mask = _subtitle_mask_score(roi)
        # Chỉ tính mật độ thành phần ngang (chữ phụ đề dàn ngang ở trung tâm)
        col_span = mask.max(axis=0).sum()
        sc = float(mask.sum()) * (1.0 + col_span / max(1.0, mask.shape[1]))
        if sc > best_score:
            best_score = sc
            best_idx = idx
        acc += mask.astype(np.float32)

        # Theo dõi mép trên/dưới riêng của từng frame có chữ rõ (70% giữa) để không bỏ sót cảnh chữ tụt thấp
        cx0_f, cx1_f = int(mask.shape[1] * 0.15), int(mask.shape[1] * 0.85)
        row_cnt = mask[:, cx0_f:cx1_f].sum(axis=1)
        valid_rows = np.where(row_cnt >= max(12, int((cx1_f - cx0_f) * 0.03)))[0]
        if len(valid_rows) >= 6 and col_span >= mask.shape[1] * 0.14:
            yt = int(valid_rows.min())
            yb = int(valid_rows.max())
            y_tops.append(yt)
            y_bottoms.append(yb)
            if y_min + yb > lowest_y_abs:
                lowest_y_abs = y_min + yb
                lowest_idx = idx

    # Mặc định chuẩn 1080x1920 theo quy chuẩn kênh
    default_box = {
        "x": int(round(width * 60 / 1080)),
        "y": int(round(height * 1440 / 1920)),
        "w": int(round(width * 960 / 1080)),
        "h": int(round(height * 125 / 1920)),
    }
    if not frames or acc.max() < max(2.0, len(frames) * 0.05):
        return default_box, best_idx, best_idx

    # Tính năng lượng theo từng dòng ở 70% dải giữa (nơi chữ căn giữa) và khóa vào cụm đỉnh chính
    cx0, cx1 = int(acc.shape[1] * 0.15), int(acc.shape[1] * 0.85)
    row_energy = acc[:, cx0:cx1].mean(axis=1)
    peak_idx = int(np.argmax(row_energy))
    peak = float(row_energy[peak_idx])
    thresh = max(peak * 0.35, float(np.percentile(row_energy, 75)))
    active_rows = np.where(row_energy >= thresh)[0]
    if len(active_rows) < 6:
        return default_box, best_idx, lowest_idx

    # Gom hợp toàn bộ dải y có hardsub qua mọi tập (phòng phim ghép nhiều tập bị nhảy/tụt vị trí sub)
    max_band_h = int(height * 0.38)
    band_rows = list(active_rows)
    ry0 = max(0, int(min(band_rows)) - 32)
    ry1 = min(acc.shape[0], int(max(band_rows)) + 40)
    if y_bottoms:
        low_p98 = int(np.percentile(y_bottoms, 98)) + 32
        ry1 = min(acc.shape[0], max(ry1, low_p98))
    if y_tops:
        top_p02 = max(0, int(np.percentile(y_tops, 2)) - 32)
        ry0 = max(0, min(ry0, top_p02))
    bh = max(default_box["h"], ry1 - ry0)
    bh = min(bh, max_band_h)
    by = y_min + ry0
    return {
        "x": default_box["x"],
        "y": int(by),
        "w": default_box["w"],
        "h": int(bh),
    }, best_idx, lowest_idx


def _parse_box(spec: str) -> dict[str, int]:
    parts = [int(p.strip()) for p in spec.split(":")]
    if len(parts) != 4:
        raise ValueError(f"--blur-box must be x:y:w:h, got {spec}")
    return {"x": parts[0], "y": parts[1], "w": parts[2], "h": parts[3]}


def _extract_frames_pynv(video: Path, timestamps: np.ndarray) -> list[np.ndarray] | None:
    """Trích toàn bộ frame mẫu trong 1 tiến trình Python bằng PyNvVideoCodec SimpleDecoder (~2-3s)."""
    try:
        import PyNvVideoCodec as nvc  # type: ignore
    except ImportError:
        return None

    dec = None
    try:
        dec = nvc.SimpleDecoder(
            str(video),
            use_device_memory=False,
            output_color_type=nvc.OutputColorType.RGB,
        )
        total_frames = len(dec)
        if total_frames <= 0:
            return None

        meta = probe_video(video)
        fps_val = float(meta.get("fps") or 30.0)
        indices: list[int] = []
        for ts in timestamps:
            ts_f = float(ts)
            idx = -1
            if hasattr(dec, "get_index_from_time_in_seconds"):
                try:
                    idx = int(dec.get_index_from_time_in_seconds(ts_f))
                except Exception:
                    idx = -1
            if idx < 0:
                idx = int(round(ts_f * fps_val))
            indices.append(max(0, min(total_frames - 1, idx)))

        frames_bgr: list[np.ndarray] = []
        use_batch = hasattr(dec, "get_batch_frames_by_index")
        batch_sz = 32
        for pos in range(0, len(indices), batch_sz):
            b_idx = indices[pos : pos + batch_sz]
            raw_batch = None
            if use_batch:
                try:
                    raw_batch = dec.get_batch_frames_by_index(b_idx)
                    if len(raw_batch) != len(b_idx):
                        raw_batch = None
                        use_batch = False
                except Exception:
                    raw_batch = None
                    use_batch = False
            if raw_batch is None:
                raw_batch = [dec[i] for i in b_idx]
            for fr in raw_batch:
                arr = np.asarray(fr)
                if arr.ndim == 3 and arr.shape[2] >= 3:
                    frames_bgr.append(cv2.cvtColor(np.ascontiguousarray(arr[..., :3]), cv2.COLOR_RGB2BGR))
                else:
                    raise ValueError(f"Unexpected frame shape from PyNvVideoCodec RGB: {arr.shape}")

        if len(frames_bgr) == len(indices):
            print(f"[STEP2-PYNV] Extracted {len(frames_bgr)} frames via single PyNvVideoCodec decoder!", flush=True)
            return frames_bgr
        return None
    except Exception as exc:
        print(f"[STEP2-PYNV-FALLBACK] PyNvVideoCodec extraction unavailable ({exc}); falling back to ffmpeg.", flush=True)
        return None
    finally:
        if dec is not None:
            del dec


def build_contact_grids(
    video: Path,
    duration: float,
    grids_dir: Path,
    interval_sec: float = 30.0,
    cols: int = 4,
    rows: int = 4,
) -> list[np.ndarray]:
    grids_dir.mkdir(parents=True, exist_ok=True)
    for old in grids_dir.glob("grid_*.jpg"):
        old.unlink(missing_ok=True)

    n_samples = max(cols * rows, int(duration // interval_sec))
    n_samples = min(n_samples, 360)  # tối đa ~22 tờ grid cho phim 3 tiếng
    timestamps = np.linspace(3.0, max(4.0, duration - 3.0), num=n_samples)

    sampled_frames = _extract_frames_pynv(video, timestamps)
    if sampled_frames is None:
        sampled_frames = []
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # Dùng input seeking (-ss trước -i) song song để trích nhanh nếu không có PyNvVideoCodec
            from concurrent.futures import ThreadPoolExecutor

            has_cuda = False
            try:
                has_cuda = subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=4, creationflags=_NO_WIN).returncode == 0
            except Exception:
                pass

            def _grab(pair: tuple[int, float]) -> Path | None:
                idx, ts = pair
                out_img = td_p / f"f_{idx:04d}.jpg"
                if has_cuda:
                    r = subprocess.run([
                        "ffmpeg", "-y", "-v", "error", "-hwaccel", "cuda",
                        "-ss", f"{ts:.2f}", "-i", str(video),
                        "-frames:v", "1", "-q:v", "3", str(out_img),
                    ], capture_output=True, creationflags=_NO_WIN)
                    if r.returncode == 0 and out_img.is_file():
                        return out_img
                r = subprocess.run([
                    "ffmpeg", "-y", "-v", "error",
                    "-ss", f"{ts:.2f}", "-i", str(video),
                    "-frames:v", "1", "-q:v", "3", str(out_img),
                ], capture_output=True, creationflags=_NO_WIN)
                return out_img if r.returncode == 0 and out_img.is_file() else None

            with ThreadPoolExecutor(max_workers=12 if has_cuda else 6) as pool:
                img_paths = list(pool.map(_grab, enumerate(timestamps)))
            for p in img_paths:
                if p is not None:
                    fr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
                    if fr is not None:
                        sampled_frames.append(fr)

    if not sampled_frames:
        raise RuntimeError(f"Khong trich duoc khung hinh nao tu {video}")

    per_sheet = cols * rows
    thumb_w, thumb_h = 270, 480
    sheet_idx = 0
    for s in range(0, len(sampled_frames), per_sheet):
        chunk = sampled_frames[s : s + per_sheet]
        sheet_idx += 1
        canvas = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)
        for j, fr in enumerate(chunk):
            r_idx, c_idx = divmod(j, cols)
            cell = cv2.resize(fr, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
            global_i = s + j
            ts_sec = float(timestamps[min(global_i, len(timestamps) - 1)])
            mm, ss = divmod(int(ts_sec), 60)
            hh, mm = divmod(mm, 60)
            label = f"#{global_i + 1} {hh:02d}:{mm:02d}:{ss:02d}"
            cv2.rectangle(cell, (4, 4), (178, 30), (0, 0, 0), -1)
            cv2.putText(cell, label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 235, 255), 1, cv2.LINE_AA)
            y0, x0 = r_idx * thumb_h, c_idx * thumb_w
            canvas[y0 : y0 + thumb_h, x0 : x0 + thumb_w] = cell
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 88])
        if ok:
            (grids_dir / f"grid_{sheet_idx:02d}.jpg").write_bytes(buf.tobytes())

    print(f"[STEP2] Extracted {len(sampled_frames)} frames -> {sheet_idx} contact sheets in {grids_dir}", flush=True)
    return sampled_frames


def render_before_after(frame_bgr: np.ndarray, blur_box: dict[str, int], sigma: int, out_path: Path) -> None:
    x, y, w, h = blur_box["x"], blur_box["y"], blur_box["w"], blur_box["h"]
    left = frame_bgr.copy()
    cv2.rectangle(left, (x, y), (x + w, y + h), (0, 255, 120), 4)
    cv2.putText(left, "ORIGINAL + BLUR_BOX", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 120), 3, cv2.LINE_AA)

    right = frame_bgr.copy()
    k = max(3, int(sigma) * 4 + 1)
    if k % 2 == 0:
        k += 1
    right[y : y + h, x : x + w] = cv2.GaussianBlur(right[y : y + h, x : x + w], (k, k), float(sigma))
    cv2.putText(right, f"BLURRED (sigma={sigma})", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 215, 255), 3, cv2.LINE_AA)

    both = np.hstack([left, right])
    scale = 1080.0 / both.shape[1]
    both_resized = cv2.resize(both, (1080, int(round(both.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", both_resized, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if ok:
        out_path.write_bytes(buf.tobytes())


def main() -> int:
    ap = argparse.ArgumentParser(description="Bước 2: Tạo grids nhận diện nhân vật + tự động dò blur_config.json")
    ap.add_argument("video", type=Path, help="Đường dẫn tới 00_buoc1_chuan_hoa/source_norm.mp4")
    ap.add_argument("out_dir", type=Path, help="Thư mục 01_buoc2_nhan_vat_va_khung_blur")
    ap.add_argument("--interval", type=float, default=30.0, help="Khoảng cách giây giữa các khung mẫu")
    ap.add_argument("--sigma", type=int, default=22, help="Độ mờ Gaussian blur (mặc định 22)")
    ap.add_argument("--blur-box", default="", help="Chỉ định tay x:y:w:h nếu không tự dò")
    ap.add_argument("--preview-blur", action="store_true", help="Tùy chọn xuất thêm blur_truoc_sau.jpg (mặc định tắt vì Bước 5 dùng --no-blur)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta = probe_video(args.video)
    frames = build_contact_grids(args.video, meta["duration"], args.out_dir / "grids", interval_sec=args.interval)

    if args.blur_box.strip():
        blur_box = _parse_box(args.blur_box)
        preview_idx = min(len(frames) - 1, max(0, len(frames) // 4))
        lowest_idx = preview_idx
    else:
        blur_box, preview_idx, lowest_idx = estimate_blur_box(frames, meta["width"], meta["height"])

    bx, by, bw, bh = blur_box["x"], blur_box["y"], blur_box["w"], blur_box["h"]
    cfg_path = args.out_dir / "blur_config.json"
    old_cfg: dict = {}
    if cfg_path.is_file():
        try:
            old_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            old_cfg = {}
    cfg = {
        "video_width": meta["width"],
        "video_height": meta["height"],
        "fps": meta["fps"],
        "duration": round(meta["duration"], 3),
        "ocr_only": True,
        "blur_box": blur_box,
        "sigma": 0,
        "note": "OCR ROI only for Step 3 (step3_vsf_ocr.py); DO NOT blur bottom subtitles on Step 5 or TikTok 9:16 (--no-blur).",
    }
    for keep_key in ("delogo_masks", "delogo_boxes", "overlay_cards"):
        if keep_key in old_cfg:
            cfg[keep_key] = old_cfg[keep_key]
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.preview_blur:
        preview_path = args.out_dir / "blur_truoc_sau.jpg"
        render_before_after(frames[preview_idx], blur_box, args.sigma, preview_path)
        lowest_path = args.out_dir / "blur_lowest_sub.jpg"
        render_before_after(frames[lowest_idx], blur_box, args.sigma, lowest_path)
        print(f"[STEP2-OK] preview={preview_path} lowest_sub={lowest_path}", flush=True)

    print(f"[STEP2-OK] ocr_roi_config={cfg_path} box={blur_box}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
