"""
Bước 4.5 Helper — Chia lô 500–600 dòng (gối đầu 40–50 dòng) & dựng 1 ảnh lưới overlap_grid
(~12 khung hình 3x4) tại mỗi điểm nối lô cho subagent `pronoun-auditor` (`Model="inherit"`).

Cách dùng:
  1. Từ role_lines.json (tại máy local):
     python scripts/prepare_step45_batches.py <part_dir>/03_buoc4_ban_dich_da_ngon_ngu/role_lines.json
  2. Từ zh_master_synced.srt (tự động cuối Bước 3 prep trên GPU Vast.ai):
     python scripts/prepare_step45_batches.py <zh_master_synced.srt> --video <source_norm.mp4> --grid-dir <overlap_grids>
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np


SRT_TS_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")
_ZH_FAMILY_RE = re.compile(r"(?:爸|妈|爹|娘|媳妇|老婆|老公|妻子|丈夫)")
_FAMILY_VOCATIVE_RE = re.compile(
    r"(?:^|[,;:.!?]\s*)(?:bố|mẹ|ba|má|cha|bố mẹ|cha mẹ|ba mẹ|vợ|chồng|ông xã|bà xã)\s*(?:ơi|à|ạ|nhé|nha|này|hả|dạ)\b",
    re.IGNORECASE,
)
_PRONOUN_ERR_CODES = {
    "VI_PAIR_PRONOUN_ERR",
    "FAMILY_SPOUSE_PRONOUN_ERR",
    "VOCATIVE_PRONOUN_CONFLICT",
    "SCENE_PRONOUN_FLIP",
}


def _ts_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def _sec_to_hms(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _as_sec(val: Any) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val or "").strip()
    if ":" in s:
        p = re.split(r"[:,.]", s)
        return _ts_to_sec(p[0], p[1], p[2], p[3] if len(p) > 3 else "0")
    return float(s) if s else 0.0


def _load_lines(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "lines" in data:
            return list(data["lines"])
        if isinstance(data, list):
            return data
        raise ValueError(f"Khong nhan dien duoc cau truc JSON: {path}")

    # Parse .srt
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\r?\n+", text.strip())
    items: list[dict[str, Any]] = []
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts_idx = 1 if (lines[0].isdigit() and len(lines) >= 3) else 0
        m = SRT_TS_RE.search(lines[ts_idx])
        if not m:
            continue
        lid = int(lines[0]) if (ts_idx == 1 and lines[0].isdigit()) else (len(items) + 1)
        st = _ts_to_sec(*m.groups()[:4])
        en = _ts_to_sec(*m.groups()[4:])
        body = " ".join(lines[ts_idx + 1 :]).strip()
        items.append({"id": lid, "start": round(st, 3), "end": round(en, 3), "zh": body})
    return items


def _build_overlap_grid(
    cap: cv2.VideoCapture,
    overlap_items: list[dict[str, Any]],
    out_jpg: Path,
    num_frames: int = 12,
    cols: int = 3,
    target_w: int = 1920,
) -> bool:
    if not overlap_items:
        return False
    n = min(num_frames, len(overlap_items))
    idxs = np.linspace(0, len(overlap_items) - 1, n, dtype=int)
    rows = int(np.ceil(n / cols))
    cell_w = target_w // cols

    vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1080)
    vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1920)
    cell_h = max(180, int(round(cell_w * (vid_h / max(1, vid_w)))))
    # Gioi han chieu cao moi o de anh grid doc khong qua dai
    if cell_h > 480:
        cell_h = 480

    canvas = np.zeros((rows * cell_h, cols * cell_w, 3), dtype=np.uint8)
    for k, item_idx in enumerate(idxs):
        it = overlap_items[int(item_idx)]
        st = _as_sec(it.get("start", 0.0))
        en = _as_sec(it.get("end", st))
        mid = (st + en) / 2.0
        cap.set(cv2.CAP_PROP_POS_MSEC, mid * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        # Fit giu ty le trong o (cell_w x cell_h)
        fh, fw = frame.shape[:2]
        scale = min(cell_w / fw, cell_h / fh)
        nw, nh = max(1, int(round(fw * scale))), max(1, int(round(fh * scale)))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)

        r_idx, c_idx = divmod(k, cols)
        y0, x0 = r_idx * cell_h, c_idx * cell_w
        oy = y0 + (cell_h - nh) // 2
        ox = x0 + (cell_w - nw) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized

        label = f"#{it.get('id', item_idx + 1)} {_sec_to_hms(st)}"
        cv2.rectangle(canvas, (x0 + 6, y0 + 6), (x0 + 230, y0 + 36), (0, 0, 0), -1)
        cv2.putText(canvas, label, (x0 + 12, y0 + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 235, 255), 2, cv2.LINE_AA)

    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_jpg), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Chia lo Buoc 4.5 (500-600 dong, goi dau 40-50 dong) & tao overlap_grid")
    ap.add_argument("input_path", type=Path, help="Duong dan role_lines.json hoac zh_master_synced.srt")
    ap.add_argument("--video", type=Path, default=None, help="Duong dan source_norm.mp4 (tu dong do neu bo trong)")
    ap.add_argument("--out-dir", type=Path, default=None, help="Thu muc xuat batches.json & batch_*.json")
    ap.add_argument("--grid-dir", type=Path, default=None, help="Thu muc luu overlap_grid_XX.jpg")
    ap.add_argument("--batch-size", type=int, default=550, help="So dong moi lo (mac dinh: 550, chuan 500-600)")
    ap.add_argument("--overlap", type=int, default=45, help="So dong goi dau giua cac lo (mac dinh: 45, chuan 40-50)")
    ap.add_argument("--grid-frames", type=int, default=12, help="So khung hinh moi anh luoi overlap_grid (mac dinh: 12)")
    ap.add_argument("--audit-report", type=Path, default=None, help="Optional step4_audit_report.json de nhung suspect_pronouns")
    args = ap.parse_args()

    inp = args.input_path.resolve()
    items = _load_lines(inp)
    total = len(items)
    if total == 0:
        raise ValueError(f"Khong doc duoc dong nao tu {inp}")

    part_dir = inp.parent.parent if inp.parent.name in ("02_buoc3_hardsub_va_am_thanh", "03_buoc4_ban_dich_da_ngon_ngu") else inp.parent
    out_dir = (args.out_dir or (inp.parent / "audit_batches")).resolve()
    grid_dir = (args.grid_dir or (part_dir / "01_buoc2_nhan_vat_va_khung_blur" / "overlap_grids")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    video_path = args.video
    if video_path is None:
        cand_vid = part_dir / "00_buoc1_chuan_hoa" / "source_norm.mp4"
        if cand_vid.is_file():
            video_path = cand_vid

    cap = None
    if video_path is not None and video_path.is_file():
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap = None

    batch_size = max(100, args.batch_size)
    overlap = max(0, min(args.overlap, batch_size // 2))

    report_path = args.audit_report or (inp.parent / "step4_audit_report.json")
    suspect_by_id: dict[Any, dict[str, Any]] = {}
    errors_by_id: dict[Any, list[dict[str, Any]]] = {}
    if report_path and report_path.is_file():
        rep = json.loads(report_path.read_text(encoding="utf-8"))
        for sp in rep.get("suspect_pronouns") or []:
            suspect_by_id[sp.get("id")] = sp
        for er in rep.get("errors") or []:
            if er.get("code") in _PRONOUN_ERR_CODES:
                errors_by_id.setdefault(er.get("id"), []).append(er)

    glos_path = part_dir.parent / "character_glossary.json"
    pair_pronouns: dict[str, Any] = {}
    if glos_path.is_file():
        glos = json.loads(glos_path.read_text(encoding="utf-8"))
        pair_pronouns = glos.get("pair_pronouns") or {}

    batches_meta: list[dict[str, Any]] = []
    start_idx = 0
    b_num = 1
    while start_idx < total:
        end_idx = min(total, start_idx + batch_size)
        ov_start = max(0, start_idx - overlap) if b_num > 1 else start_idx
        ov_items = items[ov_start:start_idx] if b_num > 1 else []
        new_items = items[start_idx:end_idx]

        grid_file: str | None = None
        if b_num > 1 and ov_items and cap is not None:
            gpath = grid_dir / f"overlap_grid_{b_num:02d}.jpg"
            if _build_overlap_grid(cap, ov_items, gpath, num_frames=args.grid_frames):
                grid_file = str(gpath)
        elif b_num > 1 and ov_items:
            cand_grid = grid_dir / f"overlap_grid_{b_num:02d}.jpg"
            if cand_grid.is_file():
                grid_file = str(cand_grid)

        batch_suspects: list[dict[str, Any]] = []
        batch_errors: list[dict[str, Any]] = []
        for it in new_items:
            lid = it.get("id")
            if lid in errors_by_id:
                batch_errors.extend(errors_by_id[lid])
            if lid in suspect_by_id:
                batch_suspects.append(suspect_by_id[lid])
            elif not suspect_by_id:
                vi_s = str(it.get("vi", ""))
                zh_s = str(it.get("zh", ""))
                if re.search(r"\btôi\b", vi_s, re.IGNORECASE) and (_ZH_FAMILY_RE.search(zh_s) or _FAMILY_VOCATIVE_RE.search(vi_s)):
                    batch_suspects.append({
                        "id": lid,
                        "start": it.get("start"),
                        "speaker": it.get("speaker", ""),
                        "listener": it.get("listener", ""),
                        "zh": zh_s,
                        "vi": vi_s,
                    })

        b_payload = {
            "batch_index": b_num,
            "recommended_model": "inherit",
            "overlap_count": len(ov_items),
            "new_count": len(new_items),
            "overlap_grid": grid_file,
            "pronoun_errors_count": len(batch_errors),
            "pronoun_errors": batch_errors,
            "suspect_pronouns_count": len(batch_suspects),
            "suspect_pronouns": batch_suspects,
            "overlap_lines": ov_items,
            "audit_lines": new_items,
        }
        b_path = out_dir / f"batch_{b_num:02d}.json"
        b_path.write_text(json.dumps(b_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        batches_meta.append({
            "batch_index": b_num,
            "file": str(b_path),
            "recommended_model": "inherit",
            "overlap_lines": len(ov_items),
            "audit_lines": len(new_items),
            "pronoun_errors": len(batch_errors),
            "suspect_pronouns": len(batch_suspects),
            "id_range": f"{new_items[0].get('id')}..{new_items[-1].get('id')}",
            "overlap_grid": grid_file,
        })
        start_idx = end_idx
        b_num += 1

    if cap is not None:
        cap.release()

    manifest = {
        "source": str(inp),
        "total_lines": total,
        "batch_size": batch_size,
        "overlap": overlap,
        "audit_model": "inherit",
        "translation_model": "flash",
        "pair_pronouns": pair_pronouns,
        "num_batches": len(batches_meta),
        "batches": batches_meta,
    }
    (out_dir / "batches.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[STEP4.5-BATCHES] total={total} -> {len(batches_meta)} batches (size={batch_size}, overlap={overlap}, model=inherit) -> {out_dir}")
    for bm in batches_meta:
        print(
            f"  Batch {bm['batch_index']:02d}: ids {bm['id_range']} (+{bm['overlap_lines']} overlap) "
            f"| err={bm['pronoun_errors']} suspect={bm['suspect_pronouns']} | grid={bm['overlap_grid'] or 'N/A'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
