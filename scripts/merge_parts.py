"""Gộp nhiều phần phim đã hoàn tất (P1, P2, ...) thành 1 video Full lossless (0đ GPU).

- Tự dùng file local nếu có, thiếu sẽ kéo từ gdrive:MT-Video/projects/<series>/<P>/04_buoc5_thanh_pham_youtube/
- Nối .mp4 bằng `ffmpeg -f concat -safe 0 -c copy -movflags +faststart`
- Nối .vi.srt kèm tự động cộng dồn offset thời lượng từng phần
- Xuất chapters.txt (mốc thời gian YouTube) và merge_report.json
- Tùy chọn --upload-drive để đẩy thành phẩm lên gdrive:MT-Video/projects/<series>/FULL_<parts>/
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

ROOT_DIR = Path(__file__).resolve().parent.parent
PROJECTS_DIR = ROOT_DIR / "projects"
GDRIVE_ROOT = "gdrive:MT-Video/projects"
_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _fmt_chapter(sec: float) -> str:
    total = max(0, int(round(sec)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _parse_srt_time(ts: str) -> float:
    m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)", ts.strip())
    if not m:
        return 0.0
    h, mi, s, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    return h * 3600 + mi * 60 + s + ms / 1000.0


def _fmt_srt_time(sec: float) -> str:
    sec = max(0.0, sec)
    ms_total = int(round(sec * 1000))
    h, rem = divmod(ms_total, 3600_000)
    mi, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{mi:02d}:{s:02d},{ms:03d}"


def _probe_duration(video_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
        ],
        text=True,
        timeout=30,
        creationflags=_NO_WIN,
    ).strip()
    return float(out)


def _expand_parts(raw: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for tok in re.split(r"[,;\s]+", str(raw or "").strip()):
        t = tok.strip()
        if not t:
            continue
        m_rng = re.fullmatch(r"P?(\d{1,2})\s*(?:-|\.\.)\s*P?(\d{1,2})", t, re.IGNORECASE)
        if m_rng:
            a, b = int(m_rng.group(1)), int(m_rng.group(2))
            step = 1 if b >= a else -1
            for k in range(a, b + step, step):
                p = f"P{k}"
                if p not in seen:
                    seen.add(p)
                    out.append(p)
            continue
        m_one = re.fullmatch(r"P?(\d{1,2})", t, re.IGNORECASE)
        p = f"P{int(m_one.group(1))}" if m_one else t.upper()
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _find_part_media(series_name: str, part: str, log: Callable[[str], None], review_mode: bool = False) -> tuple[Path, Path | None]:
    if review_mode:
        local_dir = PROJECTS_DIR / series_name / f"REVIEW_{part}"
        local_dir.mkdir(parents=True, exist_ok=True)
        mp4s = sorted(p for p in local_dir.glob("*.mp4") if not p.name.startswith(("tmp_", "_remux")))
        srts = sorted(local_dir.glob("*.vi.srt"))
        if mp4s:
            log(f"[{part}] Dùng video Review local: {mp4s[0].name}")
            return mp4s[0], (srts[0] if srts else None)

        remote_dir = f"{GDRIVE_ROOT}/{series_name}/REVIEW_{part}"
        log(f"[{part}] Chưa có video Review local, kiểm tra Drive: {remote_dir}")
        ls_out = subprocess.check_output(["rclone", "lsf", remote_dir, "--files-only"], text=True, timeout=60, creationflags=_NO_WIN)
        remote_mp4s = sorted(
            ln.strip() for ln in ls_out.splitlines()
            if ln.strip().lower().endswith(".mp4") and not ln.strip().startswith(("tmp_", "_remux"))
        )
        if not remote_mp4s:
            raise FileNotFoundError(f"Không tìm thấy video Review .mp4 của {series_name}/REVIEW_{part} trên local lẫn Drive!")
        target_mp4 = remote_mp4s[0]
        local_mp4 = local_dir / target_mp4
        log(f"[{part}] Đang tải {target_mp4} từ Drive (đa luồng)...")
        subprocess.run(
            [
                "rclone", "copyto", f"{remote_dir}/{target_mp4}", str(local_mp4),
                "--multi-thread-streams=8", "--multi-thread-cutoff=64M",
                "--multi-thread-chunk-size=64M", "--buffer-size=64M", "--stats=10s",
            ],
            check=True,
            creationflags=_NO_WIN,
        )
        if not srts:
            try:
                subprocess.run(
                    ["rclone", "copy", remote_dir, str(local_dir), "--include", "*.vi.srt"],
                    check=False, timeout=120, creationflags=_NO_WIN,
                )
                srts = sorted(local_dir.glob("*.vi.srt"))
            except Exception:
                pass
        return local_mp4, (srts[0] if srts else None)

    local_dir = PROJECTS_DIR / series_name / part / "04_buoc5_thanh_pham_youtube"
    local_dir.mkdir(parents=True, exist_ok=True)
    mp4s = sorted(p for p in local_dir.glob("*.mp4") if not p.name.startswith("tmp_"))
    srts = sorted((local_dir / "subtitles").glob("*.vi.srt")) if (local_dir / "subtitles").is_dir() else []
    if not srts:
        alt_srt = PROJECTS_DIR / series_name / part / "03_buoc4_ban_dich_da_ngon_ngu" / "vi.srt"
        if alt_srt.is_file():
            srts = [alt_srt]

    if mp4s:
        log(f"[{part}] Dùng video local: {mp4s[0].name}")
        return mp4s[0], (srts[0] if srts else None)

    remote_dir = f"{GDRIVE_ROOT}/{series_name}/{part}/04_buoc5_thanh_pham_youtube"
    log(f"[{part}] Chưa có video local, kiểm tra Drive: {remote_dir}")
    ls_out = subprocess.check_output(["rclone", "lsf", remote_dir, "--files-only"], text=True, timeout=60, creationflags=_NO_WIN)
    remote_mp4s = sorted(ln.strip() for ln in ls_out.splitlines() if ln.strip().lower().endswith(".mp4"))
    if not remote_mp4s:
        raise FileNotFoundError(f"Không tìm thấy file .mp4 của {series_name}/{part} trên local lẫn Drive!")
    target_mp4 = remote_mp4s[0]
    local_mp4 = local_dir / target_mp4
    log(f"[{part}] Đang tải {target_mp4} từ Drive (đa luồng)...")
    subprocess.run(
        [
            "rclone", "copyto", f"{remote_dir}/{target_mp4}", str(local_mp4),
            "--multi-thread-streams=8", "--multi-thread-cutoff=64M",
            "--multi-thread-chunk-size=64M", "--buffer-size=64M", "--stats=10s",
        ],
        check=True,
        creationflags=_NO_WIN,
    )
    if not srts:
        sub_dir = local_dir / "subtitles"
        sub_dir.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(
                ["rclone", "copy", f"{remote_dir}/subtitles", str(sub_dir), "--include", "*.vi.srt"],
                check=False,
                timeout=120,
                creationflags=_NO_WIN,
            )
            srts = sorted(sub_dir.glob("*.vi.srt"))
        except Exception:
            pass
    return local_mp4, (srts[0] if srts else None)


def _merge_srts(entries: list[tuple[str, Path | None, float]], out_srt: Path) -> int:
    idx = 1
    out_blocks: list[str] = []
    for _part, srt_path, offset in entries:
        if not srt_path or not srt_path.is_file():
            continue
        raw = srt_path.read_text(encoding="utf-8-sig", errors="ignore").replace("\r\n", "\n")
        for block in re.split(r"\n{2,}", raw.strip()):
            lines = [ln for ln in block.splitlines() if ln.strip()]
            if len(lines) < 2:
                continue
            time_line_idx = 1 if "-->" in lines[1] else (0 if "-->" in lines[0] else -1)
            if time_line_idx < 0:
                continue
            parts_ts = lines[time_line_idx].split("-->")
            if len(parts_ts) != 2:
                continue
            t0 = _parse_srt_time(parts_ts[0]) + offset
            t1 = _parse_srt_time(parts_ts[1]) + offset
            text_lines = lines[time_line_idx + 1 :]
            if not text_lines:
                continue
            out_blocks.append(f"{idx}\n{_fmt_srt_time(t0)} --> {_fmt_srt_time(t1)}\n" + "\n".join(text_lines))
            idx += 1
    if out_blocks:
        out_srt.write_text("\n\n".join(out_blocks) + "\n", encoding="utf-8", newline="\n")
    return idx - 1


def merge_parts(
    series_name: str,
    parts: list[str],
    out_slug: str = "",
    upload_drive: bool = False,
    log: Callable[[str], None] = print,
    review_mode: bool = False,
    sync_meta_only: bool = False,
    bg_upload: bool = False,
) -> dict[str, Any]:
    clean_parts = [p.strip().upper() for p in parts if p.strip()]
    if len(clean_parts) < 2:
        raise ValueError("Cần ít nhất 2 phần để gộp (vd: P7,P8 hoặc P1-P12).")

    tag = f"{clean_parts[0]}_to_{clean_parts[-1]}" if len(clean_parts) > 4 else "_".join(clean_parts)
    folder_name = f"REVIEW_FULL_{tag}" if review_mode else f"FULL_{tag}"
    out_dir = PROJECTS_DIR / series_name / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_tail = re.sub(r"^(?:K\d+_)?\d+_", "", series_name, flags=re.IGNORECASE)
    ascii_tail = re.sub(r"[^A-Za-z0-9]+", "", raw_tail)
    slug = out_slug.strip() or ascii_tail or raw_tail
    out_mp4 = out_dir / (f"{slug}_{tag}_Review_Full.mp4" if review_mode else f"{slug}_{tag}_Full.mp4")
    out_srt = out_dir / (f"{slug}_{tag}_Review_Full.vi.srt" if review_mode else f"{slug}_{tag}_Full.vi.srt")
    concat_file = out_dir / "concat_list.txt"

    resolved: list[tuple[str, Path, Path | None, float]] = []
    for p in clean_parts:
        mp4_path, srt_path = _find_part_media(series_name, p, log, review_mode=review_mode)
        dur = _probe_duration(mp4_path)
        log(f"[{p}] Thời lượng: {_fmt_chapter(dur)} ({dur:.2f}s)")
        resolved.append((p, mp4_path, srt_path, dur))

    concat_lines = [f"file '{str(mp4).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for _, mp4, _, _ in resolved]
    concat_file.write_text("\n".join(concat_lines) + "\n", encoding="utf-8", newline="\n")

    log(f"Đang nối lossless {len(resolved)} phần -> {out_mp4.name} ...")
    subprocess.run(
        [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", str(concat_file), "-c", "copy", "-movflags", "+faststart", str(out_mp4),
        ],
        check=True,
        creationflags=_NO_WIN,
    )

    chapters: list[str] = []
    srt_entries: list[tuple[str, Path | None, float]] = []
    offset = 0.0
    for p, _mp4, srt_path, dur in resolved:
        p_label = p.replace("P", "Phần ")
        chapters.append(f"{_fmt_chapter(offset)} {p_label}")
        srt_entries.append((p, srt_path, offset))
        offset += dur

    srt_count = _merge_srts(srt_entries, out_srt)
    chapters_path = out_dir / "chapters.txt"
    chapters_path.write_text("\n".join(chapters) + "\n", encoding="utf-8", newline="\n")

    seo_txt_path = out_dir / "youtube_review_vi.txt"
    if review_mode and seo_txt_path.is_file():
        chap_map: dict[str, str] = {}
        for ch_line in chapters:
            m_ch = re.match(r"^(\d{1,2}:\d{2}(?::\d{2})?)\s+(Phần\s+\d+)\s*$", ch_line)
            if m_ch:
                chap_map[m_ch.group(2)] = m_ch.group(1)
        if chap_map:
            seo_lines = seo_txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            updated_count = 0
            new_seo_lines: list[str] = []
            for ln in seo_lines:
                m_ln = re.match(r"^(\s*)\d{1,2}:\d{2}(?::\d{2})?\s+(Phần\s+\d+)\b(.*)$", ln)
                if m_ln and m_ln.group(2) in chap_map:
                    new_seo_lines.append(f"{m_ln.group(1)}{chap_map[m_ln.group(2)]} {m_ln.group(2)}{m_ln.group(3)}")
                    updated_count += 1
                else:
                    new_seo_lines.append(ln)
            if updated_count > 0:
                seo_txt_path.write_text("\n".join(new_seo_lines) + "\n", encoding="utf-8", newline="\n")
                log(f"Đã cập nhật {updated_count} mốc thời gian trong youtube_review_vi.txt")

    report = {
        "series": series_name,
        "parts": clean_parts,
        "output_mp4": str(out_mp4),
        "output_srt": str(out_srt) if srt_count > 0 else "",
        "srt_lines": srt_count,
        "total_duration_sec": round(offset, 2),
        "total_duration_text": _fmt_chapter(offset),
        "size_bytes": out_mp4.stat().st_size,
        "chapters": chapters,
        "uploaded_drive": False,
    }

    if upload_drive:
        remote_out = f"{GDRIVE_ROOT}/{series_name}/{folder_name}"
        if sync_meta_only:
            log(f"Đang đồng bộ riêng file nhẹ (SRT/TXT/JSON) lên {remote_out} (bỏ qua .mp4) ...")
            report["uploaded_drive"] = False
            (out_dir / "merge_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
            )
            subprocess.run(
                [
                    "rclone", "copy", str(out_dir), remote_out,
                    "--exclude", "*.mp4", "--exclude", "concat_list.txt",
                ],
                check=True,
                creationflags=_NO_WIN,
            )
        elif bg_upload:
            log(f"Đang tách luồng chạy ngầm backup Drive -> {remote_out} (trả file local ngay lập tức)...")
            report["uploaded_drive"] = "background"
            (out_dir / "merge_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
            )
            subprocess.Popen(
                [
                    "rclone", "copy", str(out_dir), remote_out,
                    "--exclude", "concat_list.txt",
                    "--drive-chunk-size", "128M", "--buffer-size", "64M", "--transfers", "4",
                ],
                creationflags=_NO_WIN,
            )
        else:
            log(f"Đang đồng bộ thành phẩm gộp lên {remote_out} ...")
            subprocess.run(
                [
                    "rclone", "copy", str(out_dir), remote_out,
                    "--exclude", "concat_list.txt",
                    "--drive-chunk-size", "128M", "--buffer-size", "64M", "--transfers", "4",
                ],
                check=True,
                creationflags=_NO_WIN,
            )
            report["uploaded_drive"] = True

    (out_dir / "merge_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n"
    )
    log(f"HOÀN TẤT GỘP: {out_mp4.name} ({report['size_bytes'] / (1024**3):.2f} GiB · {report['total_duration_text']} · {srt_count} dòng phụ đề)")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Gộp nhiều phần phim đã render thành 1 video Full lossless")
    ap.add_argument("--series", required=True, help="Tên thư mục dự án trong projects/")
    ap.add_argument("--parts", required=True, help="Danh sách phần (vd: P7,P8 hoặc P1-P12)")
    ap.add_argument("--slug", default="", help="Slug tên file thành phẩm")
    ap.add_argument("--upload-drive", action="store_true", help="Tự đồng bộ kết quả lên Google Drive")
    ap.add_argument("--sync-meta-only", action="store_true", help="Chỉ đồng bộ file nhẹ (.vi.srt, chapters.txt, youtube_review_vi.txt, merge_report.json) lên Drive, bỏ qua .mp4")
    ap.add_argument("--bg-upload", action="store_true", help="Tách chạy ngầm upload Drive để trả file local ngay lập tức (~1-2 phút)")
    ap.add_argument("--review", action="store_true", help="Gộp các phần Review (REVIEW_P1 .. REVIEW_P12 -> REVIEW_FULL_*)")
    args = ap.parse_args()

    parts = _expand_parts(args.parts)
    merge_parts(
        args.series.strip(),
        parts,
        out_slug=args.slug,
        upload_drive=args.upload_drive,
        review_mode=args.review,
        sync_meta_only=args.sync_meta_only,
        bg_upload=args.bg_upload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
