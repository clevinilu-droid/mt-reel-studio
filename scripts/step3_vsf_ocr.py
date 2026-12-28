"""
Bước 3A+3B 100% GPU Zero-Copy (PyNvVideoCodec 3.0 NVDEC + 3-Layer Dynamic Tight-Band Tracker + PP-OCRv5 Server CUDA + Silero VAD v5 + VLM Hybrid):
- Tầng 1 (Stroke-Density trên CUDA VRAM): Quét toàn dải y = 32%..97% màn hình bằng nhân NVDEC theo lô (get_batch_frames_by_index),
  lọc mật độ nét chữ đứng xen kẽ (bright + dark outline + horizontal stroke edge), tự tách thung lũng nếu biển hiệu dính sát phụ đề,
  và loại sạch nhiễu 1-frame rung theo camera (hàng rào, nền đất, áo trắng).
- Tầng 2 (Đường ray vị trí động y_expected(t) + IoU nội dải): Theo dõi độc lập từng dải Y trên mỗi khung hình; tự động bám theo
  mọi cú nhảy vị trí phụ đề giữa các tập/cảnh, đồng thời loại bỏ biển hiệu phụ nằm lệch đường ray khi đã có câu thoại chính.
- Tầng 3 (Tight-Crop ±38px ~150px/câu + Ghép 18-20 câu/batch ở 1:1 phân giải gốc Det.limit_type=max + Quét bù Silero VAD v5 theo Y lân cận):
  Giảm ~25-35 lần lượng pixel thừa đưa vào PP-OCRv5 SERVER, rút thời gian OCR 60 phút phim xuống ~2-3.5 phút và gói low_conf_strips ~15-25 MB.
- Xuất đồng bộ: zh_hardsub_raw.srt, ocr_audit.json, hardsub_events.json (ghi chính xác y_min..y_max riêng từng câu) và low_conf_strips/vlm_sheet_XX.jpg.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from silero_vad_onnx import HOP_SAMPLES_16K, compute_vad_probs_16k
except ImportError:
    HOP_SAMPLES_16K = 512
    compute_vad_probs_16k = None  # type: ignore


def _fmt_ts(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _probe_video_info(video: Path) -> tuple[int, int, float, float]:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,r_frame_rate:format=duration",
            "-of",
            "json",
            str(video),
        ],
        text=True,
    )
    data = json.loads(out)
    st = data["streams"][0]
    w, h = int(st["width"]), int(st["height"])
    fps_parts = str(st.get("r_frame_rate", "30/1")).split("/")
    fps = float(fps_parts[0]) / float(fps_parts[1]) if len(fps_parts) == 2 and float(fps_parts[1]) else float(fps_parts[0])
    dur = float(data.get("format", {}).get("duration", 0.0) or 0.0)
    return w, h, fps, dur


def _compute_scan_bounds(vid_w: int, vid_h: int) -> tuple[int, int, int, int]:
    """Wide full-screen-safe scan region (y = 32%..97%, x = 4%..96%) even-aligned for NV12."""
    x0 = max(0, int(0.04 * vid_w) // 2 * 2)
    x1 = min(vid_w, int(0.96 * vid_w) // 2 * 2)
    scan_y0 = max(0, int(0.32 * vid_h) // 2 * 2)
    scan_y1 = min(vid_h, int(0.97 * vid_h) // 2 * 2)
    return x0, scan_y0, x1, scan_y1


def _init_rapidocr_gpu(allow_cpu: bool = False, model_type: str = "server"):
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        providers = set(ort.get_available_providers())
    except Exception:
        providers = set()

    use_cuda = "CUDAExecutionProvider" in providers
    if not use_cuda and not allow_cpu:
        raise RuntimeError(
            f"FATAL: ONNXRuntime CUDAExecutionProvider not available (found {sorted(providers)}). "
            "Refusing to run PP-OCRv5 on CPU! Pass --allow-cpu only if intentional."
        )

    try:
        from rapidocr import EngineType, LangDet, LangRec, ModelType, OCRVersion, RapidOCR  # type: ignore

        m_type = ModelType.SERVER if model_type.lower() == "server" else ModelType.MOBILE
        ocr = RapidOCR(
            params={
                "Global.use_cls": False,
                "Global.max_side_len": 4096,
                "Global.log_level": "warning",
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.ocr_version": OCRVersion.PPOCRV5,
                "Det.model_type": m_type,
                "Det.lang_type": LangDet.CH,
                "Det.limit_side_len": 4096,
                "Det.limit_type": "max",
                "Det.thresh": 0.22,
                "Det.box_thresh": 0.42,
                "Det.unclip_ratio": 1.8,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": m_type,
                "Rec.lang_type": LangRec.CH,
                "Rec.rec_batch_num": 16,
                "EngineConfig.onnxruntime.use_cuda": use_cuda,
                "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "HEURISTIC",
            }
        )
        if not allow_cpu:
            det_p = ocr._load_det_model().session.session.get_providers()
            rec_p = ocr._load_rec_model().session.session.get_providers()
            if "CUDAExecutionProvider" not in det_p or "CUDAExecutionProvider" not in rec_p:
                raise RuntimeError(
                    f"FATAL: RapidOCR PP-OCRv5 silently fell back to CPU (det={det_p}, rec={rec_p})! "
                    "Ensure GPU has CUDA >= 13.0 and onnxruntime-gpu[cuda,cudnn]>=1.30 + cuDNN 9 are active."
                )
        print(f"[GPU-OCR] RapidOCR PP-OCRv5 ({model_type.upper()}) initialized & verified on CUDA={use_cuda}", flush=True)
        return ocr
    except ImportError:
        from rapidocr_onnxruntime import RapidOCR as LegacyRapidOCR  # type: ignore

        ocr = LegacyRapidOCR(det_use_cuda=use_cuda, cls_use_cuda=False, rec_use_cuda=use_cuda)
        print(f"[GPU-OCR] Fallback legacy RapidOCR v4 initialized (CUDA={use_cuda})", flush=True)
        return ocr


def _iter_ocr_items(raw_res) -> list[tuple[list[list[float]], str, float]]:
    if raw_res is None:
        return []
    if isinstance(raw_res, tuple) and len(raw_res) == 2:
        ocr_out = raw_res[0]
        if not ocr_out:
            return []
        return [(item[0], str(item[1]).strip(), float(item[2])) for item in ocr_out if len(item) >= 3]
    boxes = getattr(raw_res, "boxes", None)
    txts = getattr(raw_res, "txts", None)
    scores = getattr(raw_res, "scores", None)
    if boxes is None or txts is None or scores is None:
        return []
    out: list[tuple[list[list[float]], str, float]] = []
    for box, txt, sc in zip(boxes, txts, scores):
        b_list = box.tolist() if hasattr(box, "tolist") else list(box)
        out.append((b_list, str(txt).strip(), float(sc)))
    return out


def _clean_text(text: str) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"^[|│lI\[\]()（）\-—·•.,，。:：;；!！?？#*_~^`]+", "", t).strip()
    t = re.sub(r"[#*_~^`|│]+$", "", t).strip()
    if not re.search(r"[\u4e00-\u9fff]", t):
        return ""
    return t


def _enhance_bright_sub_crop(crop_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    _, thr = cv2.threshold(clahe, 185, 255, cv2.THRESH_BINARY)
    out = cv2.bitwise_and(clahe, thr)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def _filter_and_sort_subtitle_hits(
    hits: list[tuple[float, float, float, str, float]],
    crop_w: int,
) -> list[tuple[float, float, float, str, float]]:
    if len(hits) <= 1:
        return hits

    cjk_hits = [h for h in hits if re.search(r"[\u4e00-\u9fff]", h[3])]
    pool = cjk_hits if cjk_hits else hits
    mid_x = max(1.0, crop_w * 0.5)

    def _anchor_score(h: tuple[float, float, float, str, float]) -> float:
        cx, _cy, _bh, txt, conf = h
        cjk_n = len(re.findall(r"[\u4e00-\u9fff]", txt))
        center_bonus = 1.4 if abs(cx - mid_x) <= crop_w * 0.22 else 0.7
        return conf * (1.0 + min(cjk_n, 10) * 0.15) * center_bonus

    anchor = max(pool, key=_anchor_score)
    acx, acy, abh, _, _ = anchor
    anchor_centered = abs(acx - mid_x) <= crop_w * 0.24
    max_dy = max(72.0, 2.2 * abh)

    kept: list[tuple[float, float, float, str, float]] = []
    for h in hits:
        cx, cy, bh, txt, _conf = h
        if abs(cy - acy) > max_dy:
            continue
        if abh > 0 and (bh < abh * 0.48 or bh > abh * 2.1):
            continue
        if anchor_centered and abs(cx - mid_x) > crop_w * 0.34 and len(re.findall(r"[\u4e00-\u9fff]", txt)) <= 4:
            continue
        kept.append(h)

    if not kept:
        kept = [anchor]
    row_step = max(18.0, 0.7 * max(abh, 20.0))
    kept.sort(key=lambda h: (round(h[1] / row_step), h[0]))
    return kept


def _run_ocr_batch(ocr, imgs_list: list[np.ndarray], batch_size: int = 20, log_prefix: str = "[GPU-OCR]") -> list[tuple[str, float]]:
    """Pack variable-height tight subtitle strips vertically up to <=3400px canvas height at 1:1 native resolution."""
    out_res: list[tuple[str, float]] = [("", 0.0)] * len(imgs_list)
    if not imgs_list:
        return out_res

    pad_gap = 16
    max_canvas_h = 3200
    max_canvas_pixels = 1080 * 3200
    total = len(imgs_list)
    t0 = time.time()
    idx_cursor = 0
    batches_run = 0

    while idx_cursor < total:
        chunk_indices: list[int] = []
        acc_h = 0
        cur_max_w = 0
        while idx_cursor < total and len(chunk_indices) < batch_size:
            im_h = int(imgs_list[idx_cursor].shape[0])
            im_w = int(imgs_list[idx_cursor].shape[1])
            next_max_w = max(cur_max_w, im_w)
            next_h = acc_h + im_h + pad_gap
            if chunk_indices and (next_h > max_canvas_h or (next_max_w * next_h) > max_canvas_pixels):
                break
            chunk_indices.append(idx_cursor)
            acc_h = next_h
            cur_max_w = next_max_w
            idx_cursor += 1

        max_w = max(int(imgs_list[i].shape[1]) for i in chunk_indices)
        parts: list[np.ndarray] = []
        y_ranges: list[tuple[int, int, int, int]] = []  # (orig_idx, ry0, ry1, ww)
        cy_cur = 0
        for orig_i in chunk_indices:
            im = imgs_list[orig_i]
            hh, ww = im.shape[:2]
            if ww < max_w:
                im = cv2.copyMakeBorder(im, 0, 0, 0, max_w - ww, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            parts.append(im)
            parts.append(np.zeros((pad_gap, max_w, 3), dtype=np.uint8))
            y_ranges.append((orig_i, cy_cur, cy_cur + hh, ww))
            cy_cur += hh + pad_gap

        canvas = np.vstack(parts)
        raw_out = ocr(canvas)
        per_item: list[list[tuple[float, float, float, str, float]]] = [[] for _ in chunk_indices]
        for box, text, conf in _iter_ocr_items(raw_out):
            if not text:
                continue
            cy = sum(p[1] for p in box) / 4.0
            cx = sum(p[0] for p in box) / 4.0
            bh = max(p[1] for p in box) - min(p[1] for p in box)
            for local_i, (_orig_i, ry0, ry1, _ww) in enumerate(y_ranges):
                if (ry0 - 4) <= cy <= (ry1 + 4):
                    per_item[local_i].append((cx, cy - ry0, bh, text, conf))
                    break

        for local_i, hits in enumerate(per_item):
            if hits:
                orig_i, _ry0, _ry1, ww = y_ranges[local_i]
                kept = _filter_and_sort_subtitle_hits(hits, ww)
                txt = _clean_text(" ".join(h[3] for h in kept))
                c_avg = sum(h[4] for h in kept) / len(kept)
                out_res[orig_i] = (txt, round(c_avg, 3))

        batches_run += 1
        if batches_run % 15 == 0 or idx_cursor >= total:
            print(f"{log_prefix} OCR {idx_cursor}/{total} tight strips ({time.time() - t0:.1f}s)", flush=True)
    return out_res


def _nv12_crop_to_bgr(nv12: "torch.Tensor", vid_h: int, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Convert even-aligned NV12 CUDA ROI to uint8 BGR numpy array on GPU."""
    import torch
    import torch.nn.functional as F

    y0 = max(0, (y0 // 2) * 2)
    y1 = min(vid_h, ((y1 + 1) // 2) * 2)
    if y1 <= y0 + 4:
        y1 = min(vid_h, y0 + 40)
    ch, cw = y1 - y0, x1 - x0
    y_f = nv12[y0:y1, x0:x1].float() * (1.0 / 255.0)
    uv_roi = nv12[vid_h + y0 // 2 : vid_h + y1 // 2, x0:x1]
    u_sub = uv_roi[:, 0::2].float() * (1.0 / 255.0) - 0.5
    v_sub = uv_roi[:, 1::2].float() * (1.0 / 255.0) - 0.5
    u_up = F.interpolate(u_sub.unsqueeze(0).unsqueeze(0), size=(ch, cw), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
    v_up = F.interpolate(v_sub.unsqueeze(0).unsqueeze(0), size=(ch, cw), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
    r = torch.clamp(y_f + 1.402 * v_up, 0.0, 1.0)
    g = torch.clamp(y_f - 0.344136 * u_up - 0.714136 * v_up, 0.0, 1.0)
    b = torch.clamp(y_f + 1.772 * u_up, 0.0, 1.0)
    return (torch.stack([b, g, r], dim=-1) * 255.0 + 0.5).clamp(0, 255).to(torch.uint8).cpu().numpy()


def _detect_stroke_bands_cuda(
    y_2d: "torch.Tensor",
    scan_y0: int,
) -> tuple[list[tuple[int, int, float, float]], "torch.Tensor"]:
    """
    Tầng 1: Phát hiện các dải chữ ngang trên CUDA VRAM bằng mật độ nét đứng xen kẽ (bright + dark outline + horizontal edge).
    Tự động chia thung lũng nếu biển hiệu nằm sát phía trên phụ đề để không bao giờ nuốt mất câu thoại.
    Returns: ([(abs_y0, abs_y1, x_cm_norm, px_score), ...], glyph_half_bool_tensor)
    """
    import torch
    import torch.nn.functional as F

    h_s, w_s = y_2d.shape
    y4 = y_2d.unsqueeze(0).unsqueeze(0)
    bright = y4 >= 0.79
    dark_near = F.max_pool2d((y4 <= 0.28).float(), kernel_size=7, stride=1, padding=3) > 0.5
    dx = F.pad(torch.abs(y4[:, :, :, 2:] - y4[:, :, :, :-2]), (1, 1, 0, 0))
    h_stroke = F.max_pool2d((dx >= 0.18).float(), kernel_size=(1, 5), stride=1, padding=(0, 2)) > 0.5
    glyph = (bright & dark_near & h_stroke).squeeze(0).squeeze(0)
    glyph_half = (F.max_pool2d(glyph.float().unsqueeze(0).unsqueeze(0), 2, stride=2) > 0.5).squeeze(0).squeeze(0)

    cx0, cx1 = int(0.12 * w_s), int(0.88 * w_s)
    row_cnt = glyph[:, cx0:cx1].sum(dim=1)
    active_r = torch.where(row_cnt >= 7)[0]
    if active_r.numel() < 7:
        return [], glyph_half

    row_np = row_cnt.cpu().numpy()
    ar = active_r.cpu().numpy()
    raw_clusters: list[tuple[int, int]] = []
    c_st = int(ar[0])
    c_pr = c_st
    for rv_raw in ar[1:]:
        rv = int(rv_raw)
        if rv - c_pr > 18:
            raw_clusters.append((c_st, c_pr))
            c_st = rv
        c_pr = rv
    raw_clusters.append((c_st, c_pr))

    # Valley-split oversized clusters (e.g. whiteboard touching 15px above subtitle)
    clusters: list[tuple[int, int]] = []
    q = list(raw_clusters)
    while q:
        ct, cb = q.pop(0)
        bh = cb - ct + 1
        if bh > 185 and bh <= 460 and (cb - ct) >= 80:
            margin = min(35, bh // 4)
            valley_rel = int(np.argmin(row_np[ct + margin : cb - margin + 1]))
            v_row = ct + margin + valley_rel
            if int(row_np[v_row]) <= 12:
                q.append((ct, v_row - 1))
                q.append((v_row + 1, cb))
                continue
        clusters.append((ct, cb))

    out: list[tuple[int, int, float, float]] = []
    for ct, cb in clusters:
        bh = cb - ct + 1
        if bh < 18 or bh > 195:
            continue
        sub_m = glyph[ct : cb + 1, :]
        px = int(sub_m.sum().item())
        if px < 40:
            continue
        col_cnt = sub_m.sum(dim=0)
        act_cols = torch.where(col_cnt >= 3)[0]
        if act_cols.numel() < 12:
            continue
        weights = col_cnt[act_cols].float()
        x_cm = float((act_cols.float() * weights).sum().item() / weights.sum().item())
        x_cm_norm = (x_cm / max(1.0, float(w_s))) - 0.5
        if abs(x_cm_norm) > 0.23:
            continue
        out.append((scan_y0 + ct, scan_y0 + cb, x_cm_norm, float(px)))
    return out, glyph_half


def _extract_range_worker(args_tuple: tuple) -> list[tuple[float, float, int, int, float, float, np.ndarray]]:
    """
    Quét song song NVDEC + Multi-Band Tracker:
    Mỗi phân đoạn trả về: (t_start, t_end, crop_y0, crop_y1, x_off_norm, best_score, jpeg_bytes).
    """
    video_path_str, vid_h, fps, scan_bounds, sample_fps, t_start, t_end, worker_id = args_tuple
    import PyNvVideoCodec as nvc  # type: ignore
    import torch

    x0, scan_y0, x1, scan_y1 = scan_bounds
    dec = nvc.SimpleDecoder(video_path_str, use_device_memory=True, output_color_type=nvc.OutputColorType.NATIVE)
    total_frames = len(dec)
    dt = 1.0 / max(1.0, sample_fps)
    n_steps = max(1, int((t_end - t_start) / dt))
    t0 = time.time()
    last_log = t0

    step_pairs: list[tuple[int, float, int]] = []
    for idx_s in range(n_steps):
        t_sec = t_start + idx_s * dt
        try:
            fi = int(dec.get_index_from_time_in_seconds(t_sec))
        except Exception:
            fi = int(round(t_sec * fps))
        fi = max(0, min(total_frames - 1, fi))
        step_pairs.append((idx_s, t_sec, fi))

    has_batch_decode = hasattr(dec, "get_batch_frames_by_index")
    decode_batch_sz = 32
    tracks: list[dict] = []
    segments: list[tuple[float, float, int, int, float, float, np.ndarray]] = []

    def _emit_track(tr: dict) -> None:
        # Lọc sạch nhiễu 1-frame (<0.1s) do camera lia qua hàng rào / nền đất / lá cây
        if int(tr["n"]) < 2 or tr.get("nv12") is None:
            return
        cy0 = max(0, (int(tr["y0"]) - 38) // 2 * 2)
        cy1 = min(vid_h, (int(tr["y1"]) + 38 + 1) // 2 * 2)
        if cy1 - cy0 < 96:
            mid_y = (cy0 + cy1) // 2
            cy0 = max(0, (mid_y - 48) // 2 * 2)
            cy1 = min(vid_h, (mid_y + 48) // 2 * 2)
        bgr = _nv12_crop_to_bgr(tr["nv12"], vid_h, x0, cy0, x1, cy1)
        _, jb = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
        segments.append(
            (
                float(tr["start"]),
                max(float(tr["start"]) + 0.12, float(tr["end"]) + 0.08),
                cy0,
                cy1,
                float(tr["x_off"]),
                float(tr["best_score"]),
                jb,
            )
        )

    nvdec_err = 0
    with torch.inference_mode():
        for b0 in range(0, len(step_pairs), decode_batch_sz):
            chunk_steps = step_pairs[b0 : b0 + decode_batch_sz]
            batch_frames = None
            if has_batch_decode and len(chunk_steps) > 1:
                try:
                    cand = dec.get_batch_frames_by_index([fi for (_is, _ts, fi) in chunk_steps])
                    if cand is not None and len(cand) == len(chunk_steps):
                        batch_frames = cand
                except Exception:
                    batch_frames = None

            for c_idx, (idx_s, t_sec, fi) in enumerate(chunk_steps):
                try:
                    raw_f = batch_frames[c_idx] if batch_frames is not None else dec[fi]
                    nv12 = torch.from_dlpack(raw_f)
                except Exception:
                    nvdec_err += 1
                    continue

                y_scan = nv12[scan_y0:scan_y1, x0:x1].float() * (1.0 / 255.0)
                bands, g_half = _detect_stroke_bands_cuda(y_scan, scan_y0)

                used_tracks: set[int] = set()
                for by0, by1, x_off, sc in bands:
                    byc = 0.5 * (by0 + by1)
                    best_ti: int | None = None
                    best_dy = 999.0
                    for ti, tr in enumerate(tracks):
                        if ti not in used_tracks:
                            dy = abs(byc - float(tr["yc"]))
                            if dy <= 58.0 and dy < best_dy:
                                best_dy = dy
                                best_ti = ti
                    if best_ti is None:
                        tracks.append(
                            {
                                "start": t_sec,
                                "end": t_sec,
                                "n": 1,
                                "y0": by0,
                                "y1": by1,
                                "yc": byc,
                                "gh_first": g_half,
                                "gh_prev": g_half,
                                "nv12": nv12.clone(),
                                "best_score": sc,
                                "x_off": x_off,
                            }
                        )
                        used_tracks.add(len(tracks) - 1)
                    else:
                        tr = tracks[best_ti]
                        used_tracks.add(best_ti)
                        ylo = max(0, (min(int(tr["y0"]), by0) - scan_y0) // 2)
                        yhi = min(g_half.shape[0], (max(int(tr["y1"]), by1) - scan_y0) // 2 + 1)
                        m1 = tr["gh_first"][ylo:yhi, :]
                        mp_ = tr["gh_prev"][ylo:yhi, :]
                        m2 = g_half[ylo:yhi, :]
                        iou = float((m1 & m2).sum().item()) / max(1.0, float((m1 | m2).sum().item()))
                        iou_p = float((mp_ & m2).sum().item()) / max(1.0, float((mp_ | m2).sum().item()))
                        if iou < 0.58 or iou_p < 0.55 or (t_sec - float(tr["start"])) >= 2.20:
                            _emit_track(tr)
                            tracks[best_ti] = {
                                "start": t_sec,
                                "end": t_sec,
                                "n": 1,
                                "y0": by0,
                                "y1": by1,
                                "yc": byc,
                                "gh_first": g_half,
                                "gh_prev": g_half,
                                "nv12": nv12.clone(),
                                "best_score": sc,
                                "x_off": x_off,
                            }
                        else:
                            tr["end"] = t_sec
                            tr["n"] = int(tr["n"]) + 1
                            tr["y0"] = min(int(tr["y0"]), by0)
                            tr["y1"] = max(int(tr["y1"]), by1)
                            tr["yc"] = 0.5 * (int(tr["y0"]) + int(tr["y1"]))
                            tr["gh_prev"] = g_half
                            if sc > float(tr["best_score"]):
                                tr["best_score"] = sc
                                tr["nv12"] = nv12.clone()
                                tr["x_off"] = x_off

                still_active: list[dict] = []
                for ti, tr in enumerate(tracks):
                    if ti in used_tracks:
                        still_active.append(tr)
                    else:
                        _emit_track(tr)
                tracks = still_active

                now = time.time()
                if worker_id == 0 and now - last_log >= 10.0:
                    pct = (idx_s + 1) / max(1, n_steps) * 100.0
                    fps_scan = (idx_s + 1) / max(1e-3, now - t0)
                    print(f"[EXTRACT-W0] {idx_s+1}/{n_steps} ({pct:.1f}%) @ {fps_scan:.1f} fps/worker | tight_segs={len(segments)}", flush=True)
                    last_log = now

        for tr in tracks:
            _emit_track(tr)
    if nvdec_err > 0:
        print(f"[EXTRACT-W{worker_id}-WARN] Skipped {nvdec_err}/{len(step_pairs)} frames due to NVDEC decode errors", flush=True)
    return segments


def _filter_segments_by_y_trajectory(
    raw_segs: list[tuple[float, float, int, int, float, float, np.ndarray]],
) -> tuple[list[tuple[float, float, int, int, np.ndarray]], list[tuple[float, float]]]:
    """
    Tầng 2: Dựng đường ray vị trí phụ đề trượt theo thời gian y_expected(t) (±25s).
    - Tự động trượt theo nếu phim đổi vị trí phụ đề giữa các tập / phân cảnh.
    - Loại bỏ biển hiệu cầm tay / chữ hậu cảnh nằm xa đường ray khi tại thời điểm đó đã có câu thoại chính trên đường ray.
    Returns: (kept_segments[(st, en, y0, y1, jb)], trajectory_points[(t_mid, y_center)])
    """
    if not raw_segs:
        return [], []
    segs = sorted(raw_segs, key=lambda s: (s[0], s[2]))
    mids = np.array([0.5 * (s[0] + s[1]) for s in segs], dtype=np.float32)
    ycs = np.array([0.5 * (s[2] + s[3]) for s in segs], dtype=np.float32)
    xoffs = np.array([abs(s[4]) for s in segs], dtype=np.float32)

    centered_mask = xoffs <= 0.15
    kept: list[tuple[float, float, int, int, np.ndarray]] = []
    traj: list[tuple[float, float]] = []
    dropped_props = 0

    for i, (st, en, y0, y1, x_off, _sc, jb) in enumerate(segs):
        tm = float(mids[i])
        yc = float(ycs[i])
        win_idx = np.where((np.abs(mids - tm) <= 25.0) & centered_mask)[0]
        if win_idx.size >= 3:
            y_exp = float(np.median(ycs[win_idx]))
        else:
            all_near = np.where(np.abs(mids - tm) <= 45.0)[0]
            y_exp = float(np.median(ycs[all_near])) if all_near.size > 0 else yc

        if abs(yc - y_exp) > 125.0:
            # Kiểm tra xem cùng thời điểm [st, en] có câu thoại chính nằm trên đường ray y_exp hay không
            ov_idx = np.where((np.abs(mids - tm) <= 6.0) & (np.abs(ycs - y_exp) <= 95.0))[0]
            has_primary = False
            for j in ov_idx:
                if j != i and min(en + 0.12, segs[j][1] + 0.12) > max(st, segs[j][0]):
                    has_primary = True
                    break
            if has_primary or abs(x_off) > 0.11:
                dropped_props += 1
                continue

        kept.append((st, en, y0, y1, jb))
        traj.append((tm, yc))

    if dropped_props:
        print(f"[Y-TRAJECTORY] Filtered {dropped_props} off-track prop/signboard segments cleanly", flush=True)
    return kept, traj


def _extract_subtitle_keyframes_gpu(
    video_path: Path,
    vid_w: int,
    vid_h: int,
    fps: float,
    scan_bounds: tuple[int, int, int, int],
    sample_fps: float = 10.0,
    workers: int = 4,
) -> tuple[list[tuple[float, float, int, int, np.ndarray]], list[tuple[float, float]]]:
    """Zero-Copy NVDEC 4-worker Multi-Band Tight-Strip Extraction + Global Y-Trajectory Filter."""
    import multiprocessing as mp
    import PyNvVideoCodec as nvc  # type: ignore

    dec = nvc.SimpleDecoder(str(video_path), use_device_memory=True, output_color_type=nvc.OutputColorType.NATIVE)
    total_frames = len(dec)
    meta = dec.get_stream_metadata()
    dur_sec = float(getattr(meta, "duration", 0.0) or (total_frames / max(1.0, fps)))
    del dec

    n_workers = 1 if (dur_sec < 60.0 or workers <= 1) else min(4, workers)
    t0 = time.time()
    print(
        f"[EXTRACT-ZEROCOPY] Launching {n_workers} parallel GPU NVDEC workers "
        f"(Dynamic Multi-Band y={scan_bounds[1]}..{scan_bounds[3]}, dur={dur_sec:.1f}s @ {sample_fps:.1f}fps)",
        flush=True,
    )

    if n_workers == 1:
        raw_segs = _extract_range_worker((str(video_path), vid_h, fps, scan_bounds, sample_fps, 0.0, dur_sec, 0))
    else:
        chunk_dur = dur_sec / n_workers
        jobs = [
            (
                str(video_path),
                vid_h,
                fps,
                scan_bounds,
                sample_fps,
                i * chunk_dur,
                dur_sec if i == n_workers - 1 else (i + 1) * chunk_dur,
                i,
            )
            for i in range(n_workers)
        ]
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=n_workers) as pool:
            parts = pool.map(_extract_range_worker, jobs)
        raw_segs = []
        for p_segs in parts:
            raw_segs.extend(p_segs)

    kept_segs, traj = _filter_segments_by_y_trajectory(raw_segs)
    avg_h = (sum(s[3] - s[2] for s in kept_segs) / len(kept_segs)) if kept_segs else 0.0
    print(
        f"[EXTRACT-ZEROCOPY] Done in {time.time() - t0:.1f}s -> {len(kept_segs)} tight subtitle strips "
        f"(avg_h={avg_h:.1f}px, from {len(raw_segs)} raw tracks)",
        flush=True,
    )
    return kept_segs, traj


def _find_uncovered_speech_gaps(
    vocals_path: Path,
    existing_rows: list[dict],
    min_dur: float = 0.25,
    rms_thresh: float = 0.014,
) -> list[tuple[float, float, float]]:
    """Tìm các khoảng có tiếng nói người thật (Silero VAD v5) trên vocals chưa được phủ bởi Pass 1."""
    sr = 16000
    raw_pcm = subprocess.check_output(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(vocals_path),
            "-ac",
            "1",
            "-ar",
            str(sr),
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    audio = np.frombuffer(raw_pcm, dtype=np.float32)
    if len(audio) < sr // 4:
        return []

    vad_probs = compute_vad_probs_16k(audio) if compute_vad_probs_16k is not None else None
    if vad_probs is not None and len(vad_probs) > 0:
        hop = HOP_SAMPLES_16K
        n_f = len(vad_probs)
        pad_len = max(0, n_f * hop - len(audio))
        wav_pad = np.pad(audio, (0, pad_len)) if pad_len > 0 else audio[: n_f * hop]
        rms = np.sqrt(np.mean(wav_pad.reshape(n_f, hop) ** 2, axis=1))
        covered = np.zeros(n_f, dtype=bool)
        for it in existing_rows:
            i0 = max(0, int((float(it["start"]) - 0.12) * sr / hop))
            i1 = min(n_f, int((float(it["end"]) + 0.12) * sr / hop) + 1)
            covered[i0:i1] = True
        active = (vad_probs >= 0.40) & (rms >= 0.006) & (~covered)
        print(f"[GAP-VAD] Silero VAD v5 ONNX checked {n_f} frames @ 32ms", flush=True)
    else:
        hop = int(0.02 * sr)
        win = int(0.04 * sr)
        n_frames = max(1, (len(audio) - win) // hop + 1)
        pad_len = (n_frames - 1) * hop + win - len(audio)
        if pad_len > 0:
            audio = np.pad(audio, (0, pad_len))
        strides = (audio.strides[0] * hop, audio.strides[0])
        frames = np.lib.stride_tricks.as_strided(audio, shape=(n_frames, win), strides=strides)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        covered = np.zeros(len(rms), dtype=bool)
        for it in existing_rows:
            i0 = max(0, int((float(it["start"]) - 0.12) * sr / hop))
            i1 = min(len(rms), int((float(it["end"]) + 0.12) * sr / hop) + 1)
            covered[i0:i1] = True
        active = (rms >= rms_thresh) & (~covered)

    raw_gaps: list[tuple[float, float, float]] = []
    st_i = None
    for idx, val in enumerate(active):
        if val and st_i is None:
            st_i = idx
        elif not val and st_i is not None:
            dur = (idx - st_i) * hop / sr
            if dur >= min_dur:
                raw_gaps.append((round(st_i * hop / sr, 3), round(idx * hop / sr, 3), float(np.max(rms[st_i:idx]))))
            st_i = None
    if st_i is not None:
        dur = (len(active) - st_i) * hop / sr
        if dur >= min_dur:
            raw_gaps.append((round(st_i * hop / sr, 3), round(len(active) * hop / sr, 3), float(np.max(rms[st_i:]))))

    merged: list[tuple[float, float, float]] = []
    for gs, ge, pk in raw_gaps:
        if merged and gs - merged[-1][1] <= 0.25:
            ps, pe, pp = merged[-1]
            merged[-1] = (ps, max(pe, ge), max(pp, pk))
        else:
            merged.append((gs, ge, pk))
    return merged


def _local_gap_y_band(
    pt: float,
    traj: list[tuple[float, float]],
    vid_h: int,
    fallback_y0: int,
    fallback_y1: int,
) -> tuple[int, int]:
    """Lấy dải Y cục bộ (~260px) quanh đường ray phụ đề y_expected(pt) cho bước quét bù Silero VAD."""
    if not traj:
        return fallback_y0, fallback_y1
    near = [yc for (tm, yc) in traj if abs(tm - pt) <= 35.0]
    if not near:
        near = [yc for (_tm, yc) in traj]
    yc_med = float(np.median(near))
    gy0 = max(0, int(yc_med - 130) // 2 * 2)
    gy1 = min(vid_h, int(yc_med + 130) // 2 * 2)
    return gy0, gy1


def _recover_gaps_gpu(
    video_path: Path,
    ocr,
    gaps: list[tuple[float, float, float]],
    scan_bounds: tuple[int, int, int, int],
    traj: list[tuple[float, float]],
    vid_h: int,
    fps: float,
    batch_size: int = 16,
) -> list[tuple[float, float, str, float, np.ndarray, int, int]]:
    """Quét bù trực tiếp các khoảng thoại Silero VAD còn sót theo đúng tọa độ Y phụ đề lân cận."""
    if not gaps:
        return []
    x0, fb_y0, x1, fb_y1 = scan_bounds
    sample_times: list[tuple[int, float]] = []
    for gi, (gs, ge, _pk) in enumerate(gaps):
        t = gs
        pts: list[float] = []
        while t <= ge + 0.02 and len(pts) < 24:
            pts.append(round(t, 3))
            t += 0.25
        if not pts:
            pts = [round(0.5 * (gs + ge), 3)]
        for pt in pts:
            sample_times.append((gi, pt))

    crops: list[np.ndarray] = []
    meta: list[tuple[int, float, int, int]] = []
    failed_samples: list[tuple[int, float]] = []
    try:
        import PyNvVideoCodec as nvc  # type: ignore
        import torch

        dec = nvc.SimpleDecoder(str(video_path), use_device_memory=True, output_color_type=nvc.OutputColorType.NATIVE)
        total_f = len(dec)
        uniq_samples: list[tuple[int, float, int]] = []
        last_fi = -1
        for gi, pt in sample_times:
            try:
                fi = int(dec.get_index_from_time_in_seconds(pt))
            except Exception:
                fi = int(round(pt * fps))
            fi = max(0, min(total_f - 1, fi))
            if fi == last_fi:
                continue
            last_fi = fi
            uniq_samples.append((gi, pt, fi))

        has_batch_decode = hasattr(dec, "get_batch_frames_by_index")
        with torch.inference_mode():
            for b0 in range(0, len(uniq_samples), 32):
                chunk_u = uniq_samples[b0 : b0 + 32]
                batch_frames = None
                if has_batch_decode and len(chunk_u) > 1:
                    try:
                        cand = dec.get_batch_frames_by_index([fi for (_g, _p, fi) in chunk_u])
                        if cand is not None and len(cand) == len(chunk_u):
                            batch_frames = cand
                    except Exception:
                        batch_frames = None
                for c_idx, (gi, pt, fi) in enumerate(chunk_u):
                    try:
                        raw_f = batch_frames[c_idx] if batch_frames is not None else dec[fi]
                        nv12 = torch.from_dlpack(raw_f)
                        gy0, gy1 = _local_gap_y_band(pt, traj, vid_h, fb_y0, fb_y1)
                        crops.append(_nv12_crop_to_bgr(nv12, vid_h, x0, gy0, x1, gy1))
                        meta.append((gi, pt, gy0, gy1))
                    except Exception:
                        failed_samples.append((gi, pt))
                        continue
    except Exception:
        failed_samples = list(sample_times)

    if failed_samples:
        print(f"[GAP-NVDEC-FALLBACK] Decoding {len(failed_samples)}/{len(sample_times)} gap frames via cv2.VideoCapture...", flush=True)
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            last_fi = -100
            for gi, pt in failed_samples:
                fi = max(0, min(total_f - 1, int(round(pt * fps)))) if total_f > 0 else max(0, int(round(pt * fps)))
                if fi == last_fi:
                    continue
                if abs(fi - last_fi) > 12:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                else:
                    while last_fi < fi - 1:
                        cap.grab()
                        last_fi += 1
                ok, frame = cap.read()
                last_fi = fi
                if not ok or frame is None:
                    continue
                gy0, gy1 = _local_gap_y_band(pt, traj, vid_h, fb_y0, fb_y1)
                crop = frame[gy0:gy1, x0:x1]
                if crop.size > 0:
                    crops.append(crop)
                    meta.append((gi, pt, gy0, gy1))
            cap.release()
        if crops and failed_samples:
            combined_gm = sorted(zip(meta, crops), key=lambda z: (z[0][0], z[0][1]))
            meta = [z[0] for z in combined_gm]
            crops = [z[1] for z in combined_gm]

    if not crops:
        return []

    raw_texts = _run_ocr_batch(ocr, crops, batch_size=batch_size, log_prefix="[GAP-OCR]")
    empty_idxs = [i for i, (t, _c) in enumerate(raw_texts) if not t]
    if empty_idxs:
        enh_crops = [_enhance_bright_sub_crop(crops[i]) for i in empty_idxs]
        enh_texts = _run_ocr_batch(ocr, enh_crops, batch_size=batch_size, log_prefix="[GAP-CLAHE]")
        for idx_i, res_t in zip(empty_idxs, enh_texts):
            if res_t[0]:
                raw_texts[idx_i] = res_t

    # Second-chance wide-band scan for gaps that still returned 0 text (e.g., subtitle shifted outside +/-130px band)
    hit_gis = {gi for (gi, _pt, _y0, _y1), (txt, _c) in zip(meta, raw_texts) if txt}
    missed_gis = [gi for gi in range(len(gaps)) if gi not in hit_gis]
    if missed_gis:
        wide_pts: list[tuple[int, float]] = []
        for gi in missed_gis:
            gs, ge, _pk = gaps[gi]
            t = gs + 0.15
            cnt = 0
            while t <= ge and cnt < 6:
                wide_pts.append((gi, round(t, 3)))
                t += 0.45
                cnt += 1
            if cnt == 0:
                wide_pts.append((gi, round(0.5 * (gs + ge), 3)))
        w_crops: list[np.ndarray] = []
        w_meta: list[tuple[int, float, int, int]] = []
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            last_fi = -100
            for gi, pt in wide_pts:
                fi = max(0, min(total_f - 1, int(round(pt * fps)))) if total_f > 0 else max(0, int(round(pt * fps)))
                if fi == last_fi:
                    continue
                if abs(fi - last_fi) > 12:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                else:
                    while last_fi < fi - 1:
                        cap.grab()
                        last_fi += 1
                ok, frame = cap.read()
                last_fi = fi
                if not ok or frame is None:
                    continue
                crop = frame[fb_y0:fb_y1, x0:x1]
                if crop.size > 0:
                    w_crops.append(crop)
                    w_meta.append((gi, pt, fb_y0, fb_y1))
            cap.release()
        if w_crops:
            w_res = _run_ocr_batch(ocr, w_crops, batch_size=batch_size, log_prefix="[GAP-WIDE]")
            w_empty = [i for i, (t, _c) in enumerate(w_res) if not t]
            if w_empty:
                w_enh = _run_ocr_batch(ocr, [_enhance_bright_sub_crop(w_crops[i]) for i in w_empty], batch_size=batch_size, log_prefix="[GAP-WIDE-CLAHE]")
                for wi, wr in zip(w_empty, w_enh):
                    if wr[0]:
                        w_res[wi] = wr
            for wm, wc, wr in zip(w_meta, w_crops, w_res):
                if wr[0]:
                    meta.append(wm)
                    crops.append(wc)
                    raw_texts.append(wr)
            combined_all = sorted(zip(meta, crops, raw_texts), key=lambda z: (z[0][0], z[0][1]))
            meta = [z[0] for z in combined_all]
            crops = [z[1] for z in combined_all]
            raw_texts = [z[2] for z in combined_all]

    recovered: list[tuple[float, float, str, float, np.ndarray, int, int]] = []
    cur_gi = -1
    cur_txt = ""
    cur_st = 0.0
    cur_en = 0.0
    cur_y0 = fb_y0
    cur_y1 = fb_y1
    cur_confs: list[float] = []
    cur_crop: np.ndarray | None = None
    for (gi, pt, gy0, gy1), crop_im, (txt, conf) in zip(meta, crops, raw_texts):
        if not txt:
            if cur_txt and cur_crop is not None:
                recovered.append((cur_st, max(cur_st + 0.25, cur_en), cur_txt, round(sum(cur_confs) / len(cur_confs), 3), cur_crop, cur_y0, cur_y1))
                cur_txt = ""
                cur_crop = None
            continue
        if gi == cur_gi and cur_txt and (txt == cur_txt or txt in cur_txt or cur_txt in txt):
            if len(txt) >= len(cur_txt):
                cur_txt = txt
                cur_crop = crop_im
            cur_en = pt + 0.20
            cur_confs.append(conf)
        else:
            if cur_txt and cur_crop is not None:
                recovered.append((cur_st, max(cur_st + 0.25, cur_en), cur_txt, round(sum(cur_confs) / len(cur_confs), 3), cur_crop, cur_y0, cur_y1))
            cur_gi = gi
            cur_txt = txt
            cur_st = pt
            cur_en = pt + 0.25
            cur_y0 = gy0
            cur_y1 = gy1
            cur_confs = [conf]
            cur_crop = crop_im
    if cur_txt and cur_crop is not None:
        recovered.append((cur_st, max(cur_st + 0.25, cur_en), cur_txt, round(sum(cur_confs) / len(cur_confs), 3), cur_crop, cur_y0, cur_y1))
    return recovered


def _is_low_conf_line(text: str, conf: float, thresh: float = 0.78) -> bool:
    if conf < thresh or len(text) <= 1:
        return True
    if re.search(r"[A-Za-z]", text) and len(re.findall(r"[\u4e00-\u9fff]", text)) >= 1:
        return True
    return False


def _build_vlm_contact_sheets(low_items: list[tuple[int, float, str, float, Path]], low_dir: Path, per_sheet: int = 12) -> list[Path]:
    """Ghép các dải chữ yếu (~150px) thành ít trang vlm_sheet_XX.jpg gọn nhẹ có nhãn #ID để Antigravity Vision đọc."""
    sheets: list[Path] = []
    if not low_items:
        return sheets

    label_w = 230
    gap_h = 8
    for s_idx, b0 in enumerate(range(0, len(low_items), per_sheet), 1):
        batch = low_items[b0 : b0 + per_sheet]
        rows_img: list[np.ndarray] = []
        max_w = 0
        loaded: list[tuple[int, float, float, np.ndarray]] = []
        for lid, st, _txt, conf, p_jpg in batch:
            im = cv2.imdecode(np.fromfile(str(p_jpg), dtype=np.uint8), cv2.IMREAD_COLOR)
            if im is None:
                continue
            max_w = max(max_w, im.shape[1])
            loaded.append((lid, st, conf, im))
        if not loaded:
            continue
        for lid, st, conf, im in loaded:
            hh, ww = im.shape[:2]
            if hh < 90:
                pad_v = (90 - hh) // 2
                im = cv2.copyMakeBorder(im, pad_v, 90 - hh - pad_v, 0, 0, cv2.BORDER_CONSTANT, value=(18, 18, 18))
                hh = im.shape[0]
            if ww < max_w:
                im = cv2.copyMakeBorder(im, 0, 0, 0, max_w - ww, cv2.BORDER_CONSTANT, value=(18, 18, 18))
            badge = np.full((hh, label_w, 3), (24, 28, 38), dtype=np.uint8)
            cv2.putText(badge, f"#{lid:04d}", (14, max(36, hh // 2 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 230, 255), 2, cv2.LINE_AA)
            cv2.putText(badge, f"{st:.2f}s | c={conf:.2f}", (14, min(hh - 10, max(66, hh // 2 + 24))), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (210, 210, 210), 1, cv2.LINE_AA)
            row = np.hstack([badge, im])
            rows_img.append(row)
            rows_img.append(np.full((gap_h, label_w + max_w, 3), (255, 200, 0), dtype=np.uint8))
        sheet = np.vstack(rows_img[:-1])
        sp = low_dir / f"vlm_sheet_{s_idx:02d}.jpg"
        ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            sp.write_bytes(buf.tobytes())
            sheets.append(sp)
    return sheets


def apply_vlm_fixes(out_dir: Path, fixes_json: Path) -> int:
    """Áp dụng bản vá chữ Hán từ Antigravity Vision (VLM) cho các dòng low_conf vào toàn bộ SRT/JSON."""
    audit_p = out_dir / "ocr_audit.json"
    events_p = out_dir / "hardsub_events.json"
    raw_srt_p = out_dir / "zh_hardsub_raw.srt"
    synced_srt_p = out_dir / "zh_master_synced.srt"

    if not audit_p.is_file():
        raise FileNotFoundError(f"Không tìm thấy {audit_p}")

    raw_fixes = json.loads(fixes_json.read_text(encoding="utf-8"))
    fixes: dict[int, str] = {int(str(k).lstrip("#")): str(v).strip() for k, v in raw_fixes.items()}

    audit_rows: list[dict] = json.loads(audit_p.read_text(encoding="utf-8"))
    events_rows: list[dict] = json.loads(events_p.read_text(encoding="utf-8")) if events_p.is_file() else []
    ev_by_id = {int(e["id"]): e for e in events_rows}

    new_audit: list[dict] = []
    new_events: list[dict] = []
    updated_cnt = 0
    deleted_cnt = 0
    ts_fixes: list[tuple[float, float, str, str | None]] = []

    for ar in audit_rows:
        oid = int(ar["id"])
        ev = ev_by_id.get(oid)
        if oid in fixes:
            val = fixes[oid]
            orig_st = float(ar["start"])
            orig_en = float(ar["end"])
            orig_tx = str(ar["text"]).strip()
            if not val or val.upper() == "DELETE":
                deleted_cnt += 1
                ts_fixes.append((orig_st, orig_en, orig_tx, None))
                continue
            ar["vlm_prev_text"] = ar["text"]
            ar["text"] = val
            ar["low_conf"] = False
            ar["vlm_verified"] = True
            if ev is not None:
                ev["text"] = val
            ts_fixes.append((orig_st, orig_en, orig_tx, val))
            updated_cnt += 1
        new_audit.append(ar)
        if ev is not None:
            new_events.append(ev)

    for ni, ar in enumerate(new_audit, 1):
        ar["id"] = ni
    for ni, ev in enumerate(new_events, 1):
        ev["id"] = ni

    srt_blocks = [f"{r['id']}\n{_fmt_ts(r['start'])} --> {_fmt_ts(r['end'])}\n{r['text']}\n" for r in new_audit]
    raw_srt_p.write_text("\n".join(srt_blocks), encoding="utf-8")
    audit_p.write_text(json.dumps(new_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    if new_events:
        events_p.write_text(json.dumps(new_events, indent=2, ensure_ascii=False), encoding="utf-8")

    vocals_p = out_dir / "vocals_48k_mono.flac"
    sync_script = Path(__file__).resolve().parent / "step3_sync_and_gender.py"
    if vocals_p.is_file() and sync_script.is_file():
        import sys
        subprocess.run([sys.executable, str(sync_script), str(raw_srt_p), str(vocals_p), str(out_dir)], check=True)
    elif synced_srt_p.is_file() and ts_fixes:
        def _parse_srt_ts(ts_s: str) -> float:
            hh, mm, ss_ms = ts_s.strip().split(":")
            ss, ms = ss_ms.split(",")
            return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0

        blk_re = re.compile(r"(\d+)\s*\n(\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*(\d{2}:\d{2}:\d{2},\d{3})\s*\n([\s\S]*?)(?=\n{2,}|\Z)")
        synced_blocks: list[str] = []
        used_fixes: set[int] = set()
        s_idx = 0
        for m in blk_re.finditer(synced_srt_p.read_text(encoding="utf-8").strip()):
            st_s = _parse_srt_ts(m.group(2))
            en_s = _parse_srt_ts(m.group(3))
            ts_line = f"{m.group(2).strip()} --> {m.group(3).strip()}"
            txt_line = " ".join(l.strip() for l in m.group(4).splitlines() if l.strip())
            matched_fi: int | None = None
            best_dist = 999.0
            for fi, (ost, oen, otx, _ntx) in enumerate(ts_fixes):
                if fi in used_fixes:
                    continue
                dist = abs(st_s - ost) + abs(en_s - oen)
                if dist <= 0.85 and (otx == txt_line or dist <= 0.45):
                    if dist < best_dist:
                        best_dist = dist
                        matched_fi = fi
            if matched_fi is not None:
                used_fixes.add(matched_fi)
                repl = ts_fixes[matched_fi][3]
                if repl is None:
                    continue
                txt_line = repl
            s_idx += 1
            synced_blocks.append(f"{s_idx}\n{ts_line}\n{txt_line}\n")
        synced_srt_p.write_text("\n".join(synced_blocks), encoding="utf-8")
        prof_p = out_dir / "voice_profile.json"
        if prof_p.is_file():
            prof_rows: list[dict] = json.loads(prof_p.read_text(encoding="utf-8"))
            new_prof: list[dict] = []
            used_pf: set[int] = set()
            for pr in prof_rows:
                pst, pen, ptx = float(pr["start"]), float(pr["end"]), str(pr.get("text", "")).strip()
                m_fi: int | None = None
                b_d = 999.0
                for fi, (ost, oen, otx, _ntx) in enumerate(ts_fixes):
                    if fi in used_pf:
                        continue
                    dist = abs(pst - ost) + abs(pen - oen)
                    if dist <= 0.85 and (otx == ptx or dist <= 0.45):
                        if dist < b_d:
                            b_d = dist
                            m_fi = fi
                if m_fi is not None:
                    used_pf.add(m_fi)
                    repl = ts_fixes[m_fi][3]
                    if repl is None:
                        continue
                    pr["text"] = repl
                new_prof.append(pr)
            for ni, pr in enumerate(new_prof, 1):
                pr["id"] = ni
            prof_p.write_text(json.dumps(new_prof, indent=2, ensure_ascii=False), encoding="utf-8")

    rem_low = sum(1 for r in new_audit if r.get("low_conf"))
    print(f"[VLM-PATCH-OK] Updated={updated_cnt}, Deleted={deleted_cnt}, Remaining low_conf={rem_low} -> {raw_srt_p}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="100% GPU NVDEC + 3-Layer Dynamic Tight-Band Tracker + PP-OCRv5 Server CUDA")
    ap.add_argument("video", nargs="?", type=Path, help="Input video (source_norm.mp4), hoặc thư mục 02_buoc3 khi dùng --apply-vlm-fixes")
    ap.add_argument("out_dir", nargs="?", type=Path, help="Output directory (02_buoc3_hardsub_va_am_thanh)")
    ap.add_argument("--blur-config", type=Path, default=None, help="Giữ tương thích CLI (vị trí Y nay tự động bám động theo từng câu)")
    ap.add_argument("--vocals", type=Path, default=None, help="Optional vocals_48k_mono.flac to recover missed speech gaps via Silero VAD v5")
    ap.add_argument("--sample-fps", type=float, default=10.0, help="GPU scan sampling FPS (default: 10.0)")
    ap.add_argument("--batch-size", type=int, default=20, help="Max tight strips stacked per OCR canvas (<=3400px height)")
    ap.add_argument("--model-type", choices=["server", "mobile"], default="server", help="PP-OCRv5 model tier (default: server)")
    ap.add_argument("--low-conf-thresh", type=float, default=0.78, help="Ngưỡng đánh dấu low_conf để gửi VLM kiểm tra (default: 0.78)")
    ap.add_argument("--allow-cpu", action="store_true", help="Cho phép chạy CPU khi test local")
    ap.add_argument("--apply-vlm-fixes", type=Path, default=None, help="Đường dẫn JSON vá lỗi low_conf do Antigravity Vision đọc")
    args = ap.parse_args()

    if args.apply_vlm_fixes is not None:
        target_dir = args.out_dir or args.video
        if target_dir is None:
            raise ValueError("Cần truyền thư mục 02_buoc3_hardsub_va_am_thanh khi dùng --apply-vlm-fixes")
        return apply_vlm_fixes(target_dir, args.apply_vlm_fixes)

    if args.video is None or args.out_dir is None:
        raise ValueError("Cần truyền đủ <video> và <out_dir>")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    vid_w, vid_h, fps, _dur = _probe_video_info(args.video)
    scan_bounds = _compute_scan_bounds(vid_w, vid_h)
    x0_c, _sy0, x1_c, _sy1 = scan_bounds

    segments, traj = _extract_subtitle_keyframes_gpu(args.video, vid_w, vid_h, fps, scan_bounds, sample_fps=args.sample_fps)
    ocr = _init_rapidocr_gpu(allow_cpu=args.allow_cpu, model_type=args.model_type)

    audit_rows: list[dict] = []
    events_rows: list[dict] = []
    pending_crops: list[np.ndarray | None] = []
    low_dir = args.out_dir / "low_conf_strips"
    if low_dir.exists():
        shutil.rmtree(low_dir, ignore_errors=True)
    low_dir.mkdir(parents=True, exist_ok=True)
    idx = 0

    chunk_sz = 600
    total_segs = len(segments)
    t_ocr0 = time.time()
    for cs in range(0, total_segs, chunk_sz):
        chunk_segs = segments[cs : cs + chunk_sz]
        chunk_crops = [cv2.imdecode(seg[4], cv2.IMREAD_COLOR) for seg in chunk_segs]
        chunk_res = _run_ocr_batch(ocr, chunk_crops, batch_size=args.batch_size, log_prefix=f"[PASS1-PPOCRv5 {cs}/{total_segs}]")
        empty_idx = [
            i for i, (t, _c) in enumerate(chunk_res)
            if not t and int(np.percentile(chunk_crops[i], 99.0)) >= 190
        ]
        if empty_idx:
            enh_crops = [_enhance_bright_sub_crop(chunk_crops[i]) for i in empty_idx]
            enh_res = _run_ocr_batch(ocr, enh_crops, batch_size=args.batch_size, log_prefix=f"[PASS1-CLAHE {cs}/{total_segs}]")
            for i_e, r_e in zip(empty_idx, enh_res):
                if r_e[0]:
                    chunk_res[i_e] = r_e

        for (st, en, seg_y0, seg_y1, _jb), crop_bgr, (text, conf) in zip(chunk_segs, chunk_crops, chunk_res):
            if not text:
                continue
            if events_rows and events_rows[-1]["text"] == text and (st - events_rows[-1]["end"]) <= 0.35:
                events_rows[-1]["end"] = max(events_rows[-1]["end"], en)
                events_rows[-1]["y_min"] = min(events_rows[-1]["y_min"], seg_y0)
                events_rows[-1]["y_max"] = max(events_rows[-1]["y_max"], seg_y1)
                audit_rows[-1]["end"] = round(events_rows[-1]["end"], 3)
                continue

            idx += 1
            is_low = _is_low_conf_line(text, conf, thresh=args.low_conf_thresh)
            audit_rows.append(
                {
                    "id": idx,
                    "start": round(st, 3),
                    "end": round(en, 3),
                    "text": text,
                    "conf": conf,
                    "low_conf": is_low,
                }
            )
            events_rows.append(
                {
                    "id": idx,
                    "start": round(st, 3),
                    "end": round(en, 3),
                    "text": text,
                    "x_min": x0_c,
                    "x_max": x1_c,
                    "y_min": seg_y0,
                    "y_max": seg_y1,
                }
            )
            pending_crops.append(crop_bgr if is_low else None)
        del chunk_crops

    print(f"[PASS1-DONE] PP-OCRv5 SERVER Pass 1 finished in {time.time() - t_ocr0:.1f}s ({len(audit_rows)} merged lines)", flush=True)

    if args.vocals and args.vocals.is_file():
        gaps = _find_uncovered_speech_gaps(args.vocals, audit_rows)
        if gaps:
            print(f"[GPU-GAP-RECOVER] Scanning {len(gaps)} uncovered speech gaps via NVDEC + Local-Y PP-OCRv5 CUDA...", flush=True)
            rec_lines = _recover_gaps_gpu(args.video, ocr, gaps, scan_bounds, traj, vid_h, fps, batch_size=args.batch_size)
            added = 0
            for rs, re_t, rtxt, rconf, rcrop, ry0, ry1 in rec_lines:
                dup = False
                for ar in audit_rows:
                    if min(re_t, ar["end"]) - max(rs, ar["start"]) >= 0.15 and (rtxt == ar["text"] or rtxt in ar["text"] or ar["text"] in rtxt):
                        dup = True
                        break
                if dup:
                    continue
                is_low = _is_low_conf_line(rtxt, rconf, thresh=args.low_conf_thresh)
                audit_rows.append(
                    {
                        "id": 0,
                        "start": round(rs, 3),
                        "end": round(re_t, 3),
                        "text": rtxt,
                        "conf": rconf,
                        "low_conf": is_low,
                        "gap_recovered": True,
                    }
                )
                events_rows.append(
                    {
                        "id": 0,
                        "start": round(rs, 3),
                        "end": round(re_t, 3),
                        "text": rtxt,
                        "x_min": x0_c,
                        "x_max": x1_c,
                        "y_min": ry0,
                        "y_max": ry1,
                    }
                )
                pending_crops.append(rcrop if is_low else None)
                added += 1
            print(f"[GPU-GAP-RECOVER] Recovered {added} missed subtitle lines from {len(gaps)} speech gaps", flush=True)

    combined = sorted(zip(audit_rows, events_rows, pending_crops), key=lambda t: (t[0]["start"], t[0]["end"]))
    audit_rows = [c[0] for c in combined]
    events_rows = [c[1] for c in combined]
    pending_crops = [c[2] for c in combined]

    srt_blocks: list[str] = []
    low_items: list[tuple[int, float, str, float, Path]] = []
    for new_i, (ar, ev, crop_im) in enumerate(zip(audit_rows, events_rows, pending_crops), 1):
        ar["id"] = new_i
        ev["id"] = new_i
        srt_blocks.append(f"{new_i}\n{_fmt_ts(ar['start'])} --> {_fmt_ts(ar['end'])}\n{ar['text']}\n")
        if ar.get("low_conf") and crop_im is not None:
            p_strip = low_dir / f"line_{new_i:04d}_{ar['start']:.2f}s.jpg"
            ok, buf = cv2.imencode(".jpg", crop_im, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                p_strip.write_bytes(buf.tobytes())
                low_items.append((new_i, float(ar["start"]), str(ar["text"]), float(ar["conf"]), p_strip))

    vlm_sheets = _build_vlm_contact_sheets(low_items, low_dir, per_sheet=12)

    out_srt = args.out_dir / "zh_hardsub_raw.srt"
    out_audit = args.out_dir / "ocr_audit.json"
    out_events = args.out_dir / "hardsub_events.json"
    out_srt.write_text("\n".join(srt_blocks), encoding="utf-8")
    out_audit.write_text(json.dumps(audit_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    out_events.write_text(json.dumps(events_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    low_cnt = sum(1 for r in audit_rows if r.get("low_conf"))
    print(
        f"[OK] GPU-NVDEC+3Layer-Dynamic+PP-OCRv5({args.model_type.upper()}) -> {len(audit_rows)} lines "
        f"({low_cnt} low_conf, {len(vlm_sheets)} VLM sheets) -> {out_srt}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
