#!/usr/bin/env python3
"""
audit_final_video.py — Kiểm tra toàn diện video thành phẩm (Bước 5.5) trước khi upload YouTube.

Mục tiêu: Chặn 100% các lỗi trước khi up lên YouTube:
  1. Lệch timestamp video / audio / hardsub gốc / .vi.srt (ffprobe + so khớp từng dòng).
  2. Mất tiếng TTS giữa chừng (ffmpeg silencedetect đối chiếu lịch thoại).
  3. Lặp từ trong câu, lặp câu liên tiếp (exact & fuzzy SequenceMatcher).
  4. Lỗi xưng hô trộn cặp đại từ, nhảy xưng hô, sai giới tính, sót chữ Hán.
  5. Kiểm tra đầy đủ role_lines.json (tái sử dụng audit_step4.py) nếu có.
  6. Kiểm tra SEO metadata (youtube_vi.txt) & Thumbnail (1280x720, < 2 MB).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

# Ensure scripts/ is importable
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

try:
    import audit_step4
except ImportError:
    audit_step4 = None

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
KANA_HANGUL_RE = re.compile(r"[\u3040-\u30ff\uac00-\ud7af]")
SRT_TS_RE = re.compile(
    r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})"
)
CHAPTER_TS_RE = re.compile(r"(?m)^(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\s+(.+)$")

ANCIENT_ONLY_PRONOUNS = {
    "tại hạ", "bổn tọa", "bổn vương", "bổn cung", "bản tọa", "bản vương",
    "bản cung", "trẫm", "ái khanh", "vi thần", "thần thiếp", "tiểu nhân",
    "nô tỳ", "huynh đài", "sư huynh", "sư tỷ", "sư muội", "sư đệ",
    "phụ thân", "mẫu thân", "phu quân", "nương tử", "công tử",
}
MODERN_ONLY_SLANG = {"ok", "okay", "wifi", "online", "smartphone", "inbox", "livestream"}

NATURAL_2X_WORDS = {
    "không không", "vâng vâng", "dạ dạ", "thôi thôi", "được được",
    "nhanh nhanh", "từ từ", "nhè nhẹ", "nhỏ nhỏ", "xinh xinh",
    "đẹp đẹp", "hay hay", "chậm chậm", "gần gần", "xa xa",
    "sao sao", "ơi ơi", "nào nào", "kìa kìa", "ừ ừ", "à à",
    "ô ô", "hả hả", "chứ chứ", "nhỉ nhỉ", "đấy đấy", "kia kia",
}
NATURAL_2X_WORDS_EN = {
    "no no", "wait wait", "bye bye", "ha ha", "so so", "very very",
    "please please", "okay okay", "yeah yeah", "well well", "hey hey",
    "oh oh", "come on", "go go", "shh shh",
}


def ts_to_sec(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def sec_to_ts(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - int(sec)) * 1000))
    if ms == 1000:
        s += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def parse_srt(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\r?\n+", text.strip())
    items: list[dict[str, Any]] = []
    for blk in blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts_idx = 0
        idx_num = None
        if lines[0].isdigit() and len(lines) >= 3:
            idx_num = int(lines[0])
            ts_idx = 1
        m = SRT_TS_RE.search(lines[ts_idx])
        if not m:
            continue
        st = ts_to_sec(*m.groups()[:4])
        en = ts_to_sec(*m.groups()[4:])
        body = " ".join(lines[ts_idx + 1 :]).strip()
        items.append({"idx": idx_num or (len(items) + 1), "start": st, "end": en, "text": body})
    return items


def run_ffprobe_json(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "quiet", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"ffprobe failed on {path}: {res.stderr.strip()}")
    return json.loads(res.stdout)


def run_ffmpeg_audio_stats(path: Path, check_silence: bool = True) -> dict[str, Any]:
    af = "volumedetect"
    if check_silence:
        af = "volumedetect,silencedetect=noise=-45dB:d=15"
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats", "-vn", "-i", str(path),
        "-af", af, "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = res.stderr or ""
    mean_m = re.search(r"mean_volume:\s*(-?[\d.]+)\s*dB", log)
    max_m = re.search(r"max_volume:\s*(-?[\d.]+)\s*dB", log)
    silences: list[tuple[float, float]] = []
    cur_start: float | None = None
    for line in log.splitlines():
        ms = re.search(r"silence_start:\s*([\d.]+)", line)
        if ms:
            cur_start = float(ms.group(1))
        me = re.search(r"silence_end:\s*([\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)", line)
        if me:
            end_t = float(me.group(1))
            dur_t = float(me.group(2))
            st_t = cur_start if cur_start is not None else max(0.0, end_t - dur_t)
            silences.append((st_t, end_t))
            cur_start = None
    return {
        "mean_volume_db": float(mean_m.group(1)) if mean_m else None,
        "max_volume_db": float(max_m.group(1)) if max_m else None,
        "silences": silences,
    }


def find_word_repeats(text: str, lang: str = "vi") -> list[tuple[str, int]]:
    words = re.findall(r"[0-9a-zA-ZÀ-ỹà-ỹ]+", text.lower())
    hits: list[tuple[str, int]] = []
    n = len(words)
    allowed_2x = NATURAL_2X_WORDS_EN if lang == "en" else NATURAL_2X_WORDS
    # 1. Exact adjacent single-word repeat (e.g. "nhớ nhớ", "tôi tôi")
    for i in range(n - 1):
        if words[i] == words[i + 1] and len(words[i]) >= 2:
            pair = f"{words[i]} {words[i + 1]}"
            if pair not in allowed_2x and not words[i].isdigit():
                hits.append((pair, 2))
    # 2. Adjacent n-gram phrase repeats (2..6 words)
    for gram in range(2, 7):
        i = 0
        while i + gram * 2 <= n:
            chunk = words[i : i + gram]
            cnt = 1
            while i + gram * (cnt + 1) <= n and words[i + gram * cnt : i + gram * (cnt + 1)] == chunk:
                cnt += 1
            if cnt >= 2:
                hits.append((" ".join(chunk), cnt))
                i += gram * cnt
            else:
                i += 1
    return hits


def find_part_files(part_dir: Path, lang: str = "auto") -> dict[str, Any]:
    if part_dir.name.startswith("04_buoc5_thanh_pham_youtube") and (part_dir.parent / "00_buoc1_chuan_hoa").is_dir():
        out_dir = part_dir
        base_part_dir = part_dir.parent
    else:
        base_part_dir = part_dir
        if lang == "en":
            cand_en = base_part_dir / "04_buoc5_thanh_pham_youtube_en"
            out_dir = cand_en if cand_en.is_dir() else (base_part_dir / "04_buoc5_thanh_pham_youtube")
        else:
            out_dir = base_part_dir / "04_buoc5_thanh_pham_youtube"
        if not out_dir.is_dir():
            out_dir = part_dir

    if lang == "auto":
        if out_dir.name.endswith("_en"):
            eff_lang = "en"
        elif list(out_dir.glob("*.vi.m4a")) or list((out_dir / "subtitles").glob("*.vi.srt")):
            eff_lang = "vi"
        elif list(out_dir.glob("*.en.m4a")) or list((out_dir / "subtitles").glob("*.en.srt")):
            eff_lang = "en"
        else:
            eff_lang = "vi"
    else:
        eff_lang = lang

    mp4_candidates = sorted(
        [p for p in out_dir.glob("*.mp4") if not p.name.endswith("_xoay_ngang.mp4")],
        key=lambda p: p.stat().st_size if p.exists() else 0,
        reverse=True,
    )
    main_mp4 = mp4_candidates[0] if mp4_candidates else None
    rot_mp4 = None
    if main_mp4:
        cand_rot = out_dir / f"{main_mp4.stem}_xoay_ngang.mp4"
        if cand_rot.is_file():
            rot_mp4 = cand_rot

    stem = main_mp4.stem if main_mp4 else None
    audio_m4a = (out_dir / f"{stem}.{eff_lang}.m4a") if stem else None
    if audio_m4a and not audio_m4a.is_file():
        m4as = sorted(out_dir.glob(f"*.{eff_lang}.m4a"), key=lambda p: p.stat().st_size, reverse=True)
        audio_m4a = m4as[0] if m4as else None

    sub_srt = None
    cands: list[Path | None] = [
        out_dir / "subtitles" / f"{stem}.{eff_lang}.srt" if stem else None,
        out_dir / f"{stem}.{eff_lang}.srt" if stem else None,
    ]
    if eff_lang == "vi":
        cands.append(base_part_dir / "03_buoc4_ban_dich_da_ngon_ngu" / "vi.srt")
    for cand in cands:
        if cand and cand.is_file():
            sub_srt = cand
            break
    if sub_srt is None:
        srts = list((out_dir / "subtitles").glob(f"*.{eff_lang}.srt")) if (out_dir / "subtitles").is_dir() else []
        if not srts:
            srts = list(out_dir.glob(f"*.{eff_lang}.srt"))
        srts.sort(key=lambda p: p.stat().st_size, reverse=True)
        if srts:
            sub_srt = srts[0]

    seo_dir = out_dir / "youtube_seo"
    yt_name = f"youtube_{eff_lang}.txt"
    youtube_txt = seo_dir / yt_name if (seo_dir / yt_name).is_file() else None
    thumbs = []
    if seo_dir.is_dir():
        thumbs = [p for p in seo_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp")]

    role_lines = base_part_dir / "03_buoc4_ban_dich_da_ngon_ngu" / "role_lines.json"
    glossary = base_part_dir.parent / "character_glossary.json"
    zh_raw_srt = base_part_dir / "02_buoc3_hardsub_va_am_thanh" / "zh_hardsub_raw.srt"
    norm_report = base_part_dir / "00_buoc1_chuan_hoa" / "norm_report.json"

    return {
        "lang": eff_lang,
        "part_dir": base_part_dir,
        "out_dir": out_dir,
        "main_mp4": main_mp4,
        "rot_mp4": rot_mp4,
        "audio_m4a": audio_m4a,
        "sub_srt": sub_srt,
        "youtube_txt": youtube_txt,
        "thumbs": thumbs,
        "role_lines": role_lines if role_lines.is_file() else None,
        "glossary": glossary if glossary.is_file() else None,
        "zh_raw_srt": zh_raw_srt if zh_raw_srt.is_file() else None,
        "norm_report": norm_report if norm_report.is_file() else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Audit video thanh pham truoc khi upload YouTube (Buoc 5.5).")
    ap.add_argument("part_dir", help="Duong dan thu muc phan (vd: projects/<series>/P1) hoac 04_buoc5_thanh_pham_youtube[_en]")
    ap.add_argument("--lang", choices=["auto", "vi", "en"], default="auto", help="Ngon ngu thanh pham can audit (mac dinh: auto)")
    ap.add_argument("--strict", action="store_true", help="Tra ve exit code 1 neu co bat ky ERROR nao")
    ap.add_argument("--skip-audio-scan", action="store_true", help="Bo qua ffmpeg volumedetect/silencedetect (nhanh hon)")
    ap.add_argument("--out-json", default="", help="Ghi bao cao JSON ra duong dan chi dinh")
    args = ap.parse_args()

    part_dir = Path(args.part_dir).resolve()
    if not part_dir.exists():
        print(f"[FATAL] Path not found: {part_dir}", file=sys.stderr)
        return 2

    files = find_part_files(part_dir, lang=args.lang)
    eff_lang: str = files["lang"]
    issues: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {"lang": eff_lang}

    def add(sev: str, code: str, msg: str, ts: str = "-", detail: str = "") -> None:
        issues.append({"severity": sev, "code": code, "ts": ts, "message": msg, "detail": detail})

    # 1. Presence & ffprobe checks on main_mp4 / rot_mp4 / vi_m4a
    main_mp4: Path | None = files["main_mp4"]
    if not main_mp4 or not main_mp4.is_file():
        add("ERROR", "MISSING_MAIN_MP4", f"Khong tim thay file .mp4 thanh pham trong {files['out_dir']}")
        main_dur = None
    else:
        metrics["main_mp4"] = str(main_mp4)
        metrics["main_mp4_mb"] = round(main_mp4.stat().st_size / (1024 * 1024), 2)
        if main_mp4.stat().st_size < 1024 * 1024:
            add("ERROR", "TINY_MAIN_MP4", f"File {main_mp4.name} qua nho ({metrics['main_mp4_mb']} MB)")
        info = run_ffprobe_json(main_mp4)
        v_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "video"]
        a_streams = [s for s in info.get("streams", []) if s.get("codec_type") == "audio"]
        if not v_streams:
            add("ERROR", "NO_VIDEO_STREAM", f"{main_mp4.name} khong co video stream")
            main_dur = None
        else:
            vs = v_streams[0]
            v_dur = float(vs.get("duration") or info.get("format", {}).get("duration") or 0.0)
            main_dur = v_dur
            metrics["video_duration_s"] = round(v_dur, 3)
            metrics["video_codec"] = vs.get("codec_name")
            metrics["video_res"] = f"{vs.get('width')}x{vs.get('height')}"
            metrics["video_fps"] = vs.get("r_frame_rate")
        if not a_streams:
            add("ERROR", "NO_AUDIO_STREAM", f"{main_mp4.name} khong co audio stream")
        else:
            aus = a_streams[0]
            a_dur = float(aus.get("duration") or info.get("format", {}).get("duration") or 0.0)
            metrics["audio_duration_s"] = round(a_dur, 3)
            metrics["audio_codec"] = aus.get("codec_name")
            metrics["audio_sample_rate"] = aus.get("sample_rate")
            if main_dur is not None:
                av_diff = abs(main_dur - a_dur)
                metrics["av_diff_s"] = round(av_diff, 3)
                if av_diff > 0.15:
                    add("ERROR", "FINAL_AV_DESYNC", f"Lech video vs audio trong {main_mp4.name}: {av_diff:.3f}s (> 0.15s)")

    # Check norm_report duration match
    if main_dur is not None and files["norm_report"]:
        try:
            nr = json.loads(files["norm_report"].read_text(encoding="utf-8"))
            norm_dur = float(nr.get("duration_s") or 0.0)
            if norm_dur > 0:
                diff_norm = abs(main_dur - norm_dur)
                metrics["norm_duration_s"] = round(norm_dur, 3)
                metrics["diff_vs_norm_s"] = round(diff_norm, 3)
                if diff_norm > 0.25:
                    add("ERROR", "DURATION_DRIFT_VS_SOURCE", f"Thoi luong thanh pham ({main_dur:.3f}s) lech source_norm ({norm_dur:.3f}s): {diff_norm:.3f}s")
        except Exception as exc:
            add("WARN", "NORM_REPORT_READ_FAIL", f"Khong doc duoc norm_report.json: {exc}")

    # Check rotated copy if present
    rot_mp4: Path | None = files["rot_mp4"]
    if rot_mp4:
        rinfo = run_ffprobe_json(rot_mp4)
        rv = [s for s in rinfo.get("streams", []) if s.get("codec_type") == "video"]
        ra = [s for s in rinfo.get("streams", []) if s.get("codec_type") == "audio"]
        if not rv or not ra:
            add("ERROR", "ROTATED_STREAM_MISSING", f"{rot_mp4.name} thieu video hoac audio stream")
        else:
            r_dur = float(rv[0].get("duration") or rinfo.get("format", {}).get("duration") or 0.0)
            metrics["rot_mp4"] = rot_mp4.name
            metrics["rot_duration_s"] = round(r_dur, 3)
            if main_dur is not None and abs(r_dur - main_dur) > 0.15:
                add("ERROR", "ROTATED_DURATION_MISMATCH", f"{rot_mp4.name} lech thoi luong voi ban chinh: {abs(r_dur - main_dur):.3f}s")
            side_data = rv[0].get("side_data_list", [])
            rot_val = None
            for sd in side_data:
                if "rotation" in sd:
                    rot_val = sd["rotation"]
            if rot_val is None:
                rot_val = rv[0].get("tags", {}).get("rotate")
            metrics["rot_display_rotation"] = rot_val
            if rot_val is None:
                add("WARN", "ROTATED_METADATA_MISSING", f"{rot_mp4.name} khong thay metadata display_rotation")

    # Check external .{lang}.m4a
    audio_m4a: Path | None = files["audio_m4a"]
    if not audio_m4a or not audio_m4a.is_file():
        add("WARN", f"MISSING_{eff_lang.upper()}_M4A", f"Khong tim thay file .{eff_lang}.m4a cung cap voi .mp4")
    else:
        minfo = run_ffprobe_json(audio_m4a)
        ma = [s for s in minfo.get("streams", []) if s.get("codec_type") == "audio"]
        if ma:
            m_dur = float(ma[0].get("duration") or minfo.get("format", {}).get("duration") or 0.0)
            metrics[f"{eff_lang}_m4a_duration_s"] = round(m_dur, 3)
            if main_dur is not None and abs(m_dur - main_dur) > 0.15:
                add("ERROR", "M4A_DURATION_MISMATCH", f"{audio_m4a.name} lech thoi luong voi .mp4: {abs(m_dur - main_dur):.3f}s")

    # 2. Check .{lang}.srt
    sub_srt: Path | None = files["sub_srt"]
    srt_items: list[dict[str, Any]] = []
    if not sub_srt or not sub_srt.is_file():
        add("ERROR", f"MISSING_{eff_lang.upper()}_SRT", f"Khong tim thay file phu de .{eff_lang}.srt thanh pham")
    else:
        srt_items = parse_srt(sub_srt)
        metrics[f"{eff_lang}_srt"] = str(sub_srt)
        metrics[f"{eff_lang}_srt_lines"] = len(srt_items)
        if not srt_items:
            add("ERROR", f"EMPTY_{eff_lang.upper()}_SRT", f"File {sub_srt.name} rong hoac sai dinh dang SRT")

        prev_end = -1.0
        prev_txt = ""
        for item in srt_items:
            st, en, txt = item["start"], item["end"], item["text"]
            ts_str = sec_to_ts(st)
            if en <= st:
                add("ERROR", "SRT_BAD_DURATION", f"Dong #{item['idx']} co end <= start", ts_str, txt)
            if st < prev_end - 0.005:
                add("ERROR", "SRT_OVERLAP", f"Dong #{item['idx']} bi chong lap thoi gian voi dong truoc ({st:.3f} < {prev_end:.3f})", ts_str, txt)
            if main_dur is not None and en > main_dur + 0.5:
                add("ERROR", "SRT_PAST_VIDEO_END", f"Dong #{item['idx']} vuot qua thoi luong video ({en:.2f}s > {main_dur:.2f}s)", ts_str, txt)
            if CJK_RE.search(txt) or KANA_HANGUL_RE.search(txt):
                add("ERROR", "SRT_FOREIGN_CHAR", f"Dong #{item['idx']} con sot chu Han/Kana/Hangul", ts_str, txt)

            # Intra-line repeats
            for ph, cnt in find_word_repeats(txt, eff_lang):
                if cnt >= 3 or len(ph.split()) >= 5:
                    add("ERROR", "SRT_INTRA_REPEAT", f"Lap cum tu '{ph}' ({cnt}x) trong .{eff_lang}.srt #{item['idx']}", ts_str, txt)
                else:
                    add("WARN", "SRT_WORD_REPEAT_CHECK", f"Tu/cum '{ph}' lap {cnt}x trong .{eff_lang}.srt #{item['idx']} (kiem tra lai)", ts_str, txt)

            # Consecutive fuzzy/exact duplicate in final .{lang}.srt
            gap = st - prev_end
            if prev_txt and gap <= 0.80:
                a = re.sub(r"[^\w\sÀ-ỹà-ỹ]+", " ", prev_txt.lower()).strip()
                b = re.sub(r"[^\w\sÀ-ỹà-ỹ]+", " ", txt.lower()).strip()
                if a and b:
                    if a == b and len(a.split()) >= 2:
                        sev_dup = "ERROR" if len(a.split()) >= 3 else "WARN"
                        add(sev_dup, "SRT_CONSEC_DUPLICATE", f"Lap nguyen cau lien tiep #{item['idx']} (gap={gap:.2f}s)", ts_str, f"{prev_txt} || {txt}")
                    elif len(a.split()) >= 4 and len(b.split()) >= 4:
                        sim = SequenceMatcher(None, a, b).ratio()
                        if sim >= 0.78:
                            is_qa_reply = (prev_txt.rstrip().endswith("?") and not txt.rstrip().endswith("?")) or bool(re.match(r"^(?:đúng|ai|không|phải|yes|no|right|really)\b", b))
                            sev_fuzzy = "ERROR" if (gap <= 0.15 and sim >= 0.88 and not is_qa_reply) else "WARN"
                            add(sev_fuzzy, "SRT_CONSEC_FUZZY_DUPLICATE", f"Hai dong lien tiep gan giong nhau (sim={sim:.2f}, gap={gap:.2f}s) #{item['idx']}", ts_str, f"{prev_txt} || {txt}")

            if eff_lang == "vi":
                # Pronoun clash check in SRT line
                toks = set(re.findall(r"[a-zA-ZÀ-ỹà-ỹ]+", txt.lower()))
                if "tôi" in toks and ({"mày", "bọn mày", "chúng mày", "tụi mày"} & toks):
                    add("ERROR", "SRT_PRONOUN_CLASH_TOI_MAY", f"Tron 'toi' voi 'may' trong #{item['idx']}", ts_str, txt)
                if "tao" in toks and ({"ngài", "quý vị", "dạ", "thưa ông", "thưa bà", "chủ tịch"} & toks):
                    add("ERROR", "SRT_PRONOUN_CLASH_TAO_POLITE", f"Tron 'tao' voi xung ho kinh trong trong #{item['idx']}", ts_str, txt)
                if "ngươi" in toks and ({"tôi", "mình", "cậu", "anh", "chị"} & toks):
                    add("WARN", "SRT_PRONOUN_MIX_NGUOI", f"Lan 'nguoi' voi dai tu hien dai trong #{item['idx']}", ts_str, txt)

            prev_end = en
            prev_txt = txt

    # 2b. Setting-era pronoun check & role-aware scene pronoun shift check
    setting_era = ""
    if files["glossary"]:
        try:
            gdata = json.loads(files["glossary"].read_text(encoding="utf-8"))
            setting_era = str(gdata.get("setting_era", "")).lower()
        except Exception:
            pass

    role_items: list[dict[str, Any]] = []
    if files["role_lines"]:
        try:
            rdata = json.loads(files["role_lines"].read_text(encoding="utf-8"))
            role_items = rdata if isinstance(rdata, list) else rdata.get("lines", [])
        except Exception:
            role_items = []

    if eff_lang == "vi" and setting_era and setting_era not in ("co_trang", "huyen_huyen", "xuyen_khong_co_dai"):
        for item in srt_items:
            tl = item["text"].lower()
            for ap in ANCIENT_ONLY_PRONOUNS:
                if re.search(rf"\b{re.escape(ap)}\b", tl):
                    add("ERROR", "ERA_PRONOUN_MISMATCH", f"Phim '{setting_era}' nhung lot xung ho co trang '{ap}' o #{item['idx']}", sec_to_ts(item["start"]), item["text"])
                    break

    # Scene-level pronoun shift check across consecutive lines of same voice_role
    if eff_lang == "vi" and role_items:
        last_by_role: dict[str, tuple[float, str, str, int]] = {}
        for idx_r, r in enumerate(role_items):
            vi_r = str(r.get("vi") or "").strip()
            vr = str(r.get("voice_role") or "UNKNOWN")
            if not vi_r or vr == "CHU_THICH_CAM":
                continue
            def _to_sec(val: object, default: float = 0.0) -> float:
                if isinstance(val, (int, float)):
                    return float(val)
                s = str(val or "").strip()
                if not s:
                    return default
                if ":" in s:
                    parts = re.split(r"[:,.]", s)
                    return ts_to_sec(parts[0], parts[1], parts[2], parts[3] if len(parts) > 3 else "0")
                return float(s)

            st_r = _to_sec(r.get("start", 0.0))
            en_r = _to_sec(r.get("end", st_r), st_r)
            rtoks = set(re.findall(r"[a-zA-ZÀ-ỹà-ỹ]+", vi_r.lower()))
            reg = ""
            if "tôi" in rtoks and ({"cô", "anh", "ông", "bà", "chị", "em"} & rtoks):
                reg = "formal_toi"
            elif "tao" in rtoks or ({"mày", "bọn mày", "tụi mày"} & rtoks):
                reg = "casual_tao_may"
            elif "con" in rtoks and ({"bố", "ba", "mẹ", "má", "ông", "bà"} & rtoks):
                reg = "family_con"
            elif "anh" in rtoks and "em" in rtoks:
                reg = "couple_anh_em"

            if reg and vr in last_by_role:
                prev_en_r, prev_reg, prev_vi_r, prev_id_r = last_by_role[vr]
                if prev_reg != reg and (st_r - prev_en_r) <= 12.0:
                    # Flag sharp register jump within same scene for same speaker gender
                    if {prev_reg, reg} in (
                        {"formal_toi", "casual_tao_may"},
                        {"formal_toi", "family_con"},
                        {"formal_toi", "couple_anh_em"},
                    ):
                        add(
                            "WARN",
                            "SCENE_PRONOUN_SHIFT",
                            f"[{vr}] Nhay xung ho trong cung canh ({prev_reg} -> {reg}) giua #{prev_id_r} va #{r.get('id', idx_r+1)}",
                            sec_to_ts(st_r),
                            f"{prev_vi_r} || {vi_r}",
                        )
            if reg:
                last_by_role[vr] = (en_r, reg, vi_r, int(r.get("id", idx_r + 1)))

    # 3. Audio volume & silence-vs-dialogue check
    audio_target = main_mp4 if (main_mp4 and main_mp4.is_file()) else audio_m4a
    if audio_target and not args.skip_audio_scan:
        astats = run_ffmpeg_audio_stats(audio_target, check_silence=True)
        metrics["audio_mean_db"] = astats["mean_volume_db"]
        metrics["audio_max_db"] = astats["max_volume_db"]
        if astats["max_volume_db"] is not None and astats["max_volume_db"] < -35.0:
            add("ERROR", "AUDIO_NEAR_SILENT", f"Am luong toi da qua nho ({astats['max_volume_db']} dB), nghi ngo mat tieng")
        if astats["mean_volume_db"] is not None and astats["mean_volume_db"] < -32.0:
            add("WARN", "AUDIO_TOO_QUIET", f"Am luong trung binh hoi nho ({astats['mean_volume_db']} dB)")

        # Check long silences against SRT dialogue lines
        for s_st, s_en in astats["silences"]:
            missed = [
                it for it in srt_items
                if it["start"] >= s_st + 1.0 and it["end"] <= s_en - 1.0 and (it["end"] - it["start"]) >= 0.8
            ]
            if len(missed) >= 2:
                add(
                    "ERROR",
                    "SILENCE_DURING_DIALOGUE",
                    f"Khoang cam hoan toan {sec_to_ts(s_st)} -> {sec_to_ts(s_en)} ({s_en - s_st:.1f}s) nhung co {len(missed)} cau thoai trong .{eff_lang}.srt! Nghi ngo mat tieng TTS.",
                    sec_to_ts(s_st),
                    missed[0]["text"],
                )

    # 4. Run full audit_step4.py on role_lines.json (if available)
    if files["role_lines"] and audit_step4 is not None and hasattr(audit_step4, "audit_records"):
        rdata_s4 = json.loads(files["role_lines"].read_text(encoding="utf-8"))
        glos_s4 = json.loads(files["glossary"].read_text(encoding="utf-8")) if files["glossary"] else None
        raw_starts_s4 = audit_step4._load_raw_srt_starts(files["zh_raw_srt"]) if files["zh_raw_srt"] else None
        step4_rep = audit_step4.audit_records(
            rdata_s4,
            glossary=glos_s4,
            langs={eff_lang},
            raw_srt_starts=raw_starts_s4,
        )
        metrics["step4_errors"] = step4_rep["error_count"]
        metrics["step4_warnings"] = step4_rep["warning_count"]
        metrics["ts_sync"] = step4_rep.get("ts_sync")
        for it in step4_rep["errors"]:
            add("ERROR", f"STEP4_{it['code']}", f"Line #{it['id']}: {it['detail']}", it["start"], f"{it.get('zh','')} || {it.get('vi','')}")
        for it in step4_rep["warnings"]:
            add("WARN", f"STEP4_{it['code']}", f"Line #{it['id']}: {it['detail']}", it["start"], it.get("vi", ""))

    # 5. Check YouTube SEO & Thumbnail
    if not files["youtube_txt"]:
        add("WARN", "MISSING_YOUTUBE_SEO", f"Khong tim thay youtube_seo/youtube_{eff_lang}.txt")
    else:
        yt_txt = files["youtube_txt"].read_text(encoding="utf-8", errors="replace")
        if CJK_RE.search(yt_txt):
            add("ERROR", "SEO_CONTAINS_CJK", f"youtube_{eff_lang}.txt con sot ky tu Trung Quoc")
        yt_lower = yt_txt.lower()
        if eff_lang == "vi":
            if "Thuyết minh: Tiếng Việt" not in yt_txt:
                add("WARN", "SEO_MISSING_FIRST_LINE", "youtube_vi.txt thieu dong chuan 'Thuyết minh: Tiếng Việt'")
            for bad_tag in ("review phim", "tóm tắt phim"):
                if bad_tag in yt_lower:
                    add("WARN", "SEO_MISLEADING_TAG", f"youtube_vi.txt chua tag de gay hieu lam '{bad_tag}' (chuan #15)")
            for bad_kw in ("chết", "giết", "tự tử", "máu me", "đầu thai", "phân thối", "chết đói"):
                if bad_kw in yt_lower:
                    add("WARN", "SEO_SENSITIVE_WORD", f"youtube_vi.txt chua tu nhay cam '{bad_kw}' de vang tien/tut de xuat")
        else:
            for vi_leak in ("thuyết minh", "phụ đề", "tiếng việt"):
                if vi_leak in yt_lower:
                    add("WARN", "SEO_VI_LEAK_IN_EN", f"youtube_en.txt con lot chu Viet '{vi_leak}'")
            for bad_kw in ("murder", "suicide", "gore", "kill yourself"):
                if bad_kw in yt_lower:
                    add("WARN", "SEO_SENSITIVE_WORD", f"youtube_en.txt chua tu nhay cam '{bad_kw}' de vang tien/tut de xuat")
        if main_dur is not None:
            for cm in CHAPTER_TS_RE.finditer(yt_txt):
                h = int(cm.group(1) or 0)
                m = int(cm.group(2))
                s = int(cm.group(3))
                csec = h * 3600 + m * 60 + s
                if csec > main_dur:
                    add("ERROR", "SEO_CHAPTER_PAST_END", f"Chapter '{cm.group(0).strip()}' vuot qua thoi luong video ({csec}s > {main_dur:.0f}s)")

    if not files["thumbs"]:
        add("WARN", "MISSING_THUMBNAIL", "Khong tim thay anh thumbnail trong youtube_seo/")
    else:
        for th in files["thumbs"]:
            sz_mb = th.stat().st_size / (1024 * 1024)
            if sz_mb >= 2.0:
                add("ERROR", "THUMB_TOO_LARGE", f"Thumbnail {th.name} nang {sz_mb:.2f} MB (>= 2 MB gioi han YouTube)")
            try:
                tinfo = run_ffprobe_json(th)
                tv = [s for s in tinfo.get("streams", []) if s.get("codec_type") == "video"]
                if tv:
                    w, h = tv[0].get("width"), tv[0].get("height")
                    metrics["thumbnail"] = f"{th.name} ({w}x{h}, {sz_mb:.2f} MB)"
                    if (w, h) != (1280, 720):
                        add("WARN", "THUMB_NON_1280x720", f"Thumbnail {th.name} co kich thuoc {w}x{h} (chuan 1280x720)")
            except Exception:
                pass

    err_cnt = sum(1 for i in issues if i["severity"] == "ERROR")
    warn_cnt = sum(1 for i in issues if i["severity"] == "WARN")
    report = {
        "summary": {"errors": err_cnt, "warnings": warn_cnt, "passed": err_cnt == 0},
        "metrics": metrics,
        "issues": issues,
    }

    out_json = Path(args.out_json) if args.out_json else (files["out_dir"] / "final_audit_report.json")
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export human/AI review sheet with evenly spaced dialogue windows for pronoun & context check
    review_path = out_json.parent / "final_audit_review.txt"
    rev_lines = [
        f"=== FINAL AUDIT REVIEW SHEET | ERRORS={err_cnt} | WARNINGS={warn_cnt} ===",
        "",
        "--- 1. ISSUES (ERRORS & WARNINGS) ---",
    ]
    for i in issues[:80]:
        rev_lines.append(f"[{i['severity']}] [{i['code']}] ({i['ts']}) {i['message']}" + (f" | {i['detail']}" if i["detail"] else ""))
    rev_lines.append("")
    rev_lines.append("--- 2. EVENLY SPACED DIALOGUE SAMPLES (CHECK XUNG HO & NGU CANH) ---")
    sample_src = role_items if role_items else [
        {"id": it["idx"], "start": it["start"], "voice_role": "?", "zh": "", eff_lang: it["text"]}
        for it in srt_items
    ]
    if sample_src:
        total_n = len(sample_src)
        num_windows = min(12, max(3, total_n // 500 + 3))
        for w_idx in range(num_windows):
            center = int((w_idx + 0.5) * total_n / num_windows)
            lo = max(0, center - 4)
            hi = min(total_n, center + 4)
            def _as_sec(v: object) -> float:
                if isinstance(v, (int, float)):
                    return float(v)
                s = str(v or "").strip()
                if ":" in s:
                    p = re.split(r"[:,.]", s)
                    return ts_to_sec(p[0], p[1], p[2], p[3] if len(p) > 3 else "0")
                return float(s) if s else 0.0

            st0 = _as_sec(sample_src[lo].get("start", 0.0))
            rev_lines.append(f"\n[SAMPLE {w_idx + 1}/{num_windows} @ {sec_to_ts(st0)}]")
            for r in sample_src[lo:hi]:
                rid = r.get("id", "?")
                vr = r.get("voice_role", "?")
                zh_s = str(r.get("zh") or "").strip()
                tr_s = str(r.get(eff_lang) or r.get("vi") or "").strip()
                rev_lines.append(f"  #{rid} [{vr}] ({sec_to_ts(_as_sec(r.get('start', 0.0)))}) {eff_lang.upper()}: {tr_s}" + (f"  || ZH: {zh_s}" if zh_s else ""))
    review_path.write_text("\n".join(rev_lines), encoding="utf-8")

    print("=== FINAL VIDEO AUDIT (BUOC 5.5) ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"ERRORS: {err_cnt} | WARNINGS: {warn_cnt}")
    for i in issues[:40]:
        print(f"[{i['severity']}] [{i['code']}] ({i['ts']}) {i['message']}" + (f" | {i['detail'][:120]}" if i["detail"] else ""))
    if len(issues) > 40:
        print(f"... and {len(issues) - 40} more issues (see {out_json})")
    print(f"Report saved: {out_json}")

    if args.strict and err_cnt > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
