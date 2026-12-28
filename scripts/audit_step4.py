"""Kiểm tra chất lượng toàn diện Bước 4 cho ĐẦY ĐỦ 4 NGÔN NGỮ (vi, en, ja, ko) — 100% cục bộ (KHÔNG dùng Gemini API):
1. Kiểm tra rỗng, lọt chữ Hán vào VI/EN/KO, dấu toàn giác CJK lạc vào VI/EN, ký tự lạ.
2. Kiểm tra lỗi OCR gốc (chuỗi low_conf/gemini_fixed liên tiếp, dãy số Hán vô nghĩa, ký tự rác, lặp câu zh).
3. Kiểm tra lỗi lặp từ / lặp cụm từ / lặp nguyên câu ở cả 4 ngôn ngữ (VI/EN/JA/KO).
4. Kiểm tra lỗi chính tả, dấu câu (!, ?, ...), khoảng trắng trước/sau dấu, ngoặc, viết hoa đầu câu cho cả VI, EN, JA, KO.
5. Kiểm tra lỗi xưng hô: lệch cặp đại từ (tôi-mày, tao-ngài...), nhảy xưng hô bất thường, lệch giới tính (他/她).
6. Kiểm tra ĐỘ DÀI & NHỊP NÓI LỒNG TIẾNG (pacing/duration ratio) cho CẢ 4 NGÔN NGỮ so với câu gốc `zh` và `dur_s`:
   - Cảnh báo/chặn câu dịch quá dài (bị tua tốc độ cao mất tự nhiên khi TTS) hoặc quá ngắn/cụt ý so với `zh` gốc.
7. Kiểm tra khớp Glossary tên nhân vật (VI/EN/JA/KO) và `--compare-part` đồng nhất giữa các phần (P1, P2, P3...).
"""
from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
import re
import sys
from pathlib import Path

CJK_RE = re.compile(r"[\u4e00-\u9fff]")

_FAMILY_ELDER_LST_RE = re.compile(
    r"^(?:bố|mẹ|ba|má|cha|bố mẹ|cha mẹ|ba mẹ|ba má|mẹ đẻ|bố đẻ|bố chồng|mẹ chồng|bố vợ|mẹ vợ|"
    r"ông nội|bà nội|ông ngoại|bà ngoại|bố mẹ chồng|bố mẹ vợ|gia đình|cả nhà)(?:\s+(?:ruột|đẻ|chồng|vợ|mình))?$",
    re.IGNORECASE,
)
_SPOUSE_LST_RE = re.compile(
    r"(?:^(?:vợ|chồng|bà xã|ông xã|vợ cả|vợ hai|phu nhân|nương tử|phu quân)(?:\s+[\w]+){0,3}$|"
    r"\((?:vợ|chồng|bố|mẹ|ba|má)\))",
    re.IGNORECASE,
)
_FAMILY_VOCATIVE_RE = re.compile(
    r"(?:(?:^|[,;:.!?]\s*)(?:bố|mẹ|ba|má|cha|bố mẹ|cha mẹ|ba mẹ|vợ|chồng|ông xã|bà xã)\s*(?:ơi|à|ạ|nhé|nha|này|hả|dạ)\b|"
    r",\s*(?:bố|mẹ|ba|má|vợ|chồng|ông xã|bà xã)\s*(?:ơi|à|ạ)[.!?]?$)",
    re.IGNORECASE,
)
_ZH_FAMILY_RE = re.compile(r"(?:爸|妈|爹|娘|媳妇|老婆|老公|妻子|丈夫)")
_META_TAG_VI_RE = re.compile(r"^\s*\[[^\]]+\]\s*\.?\s*$")
_KIN_SELF_RE = re.compile(
    r"(?<!các\s)(?<!mấy\s)(?<!hai\s)(?<!ba\s)(?<!đứa\s)(?<!những\s)(?<!nhóc\s)(?<!thằng\s)(?<!vợ\s)(?<!cho\s)(?<!vì\s)(?<!gả\s)(?<!nuôi\s)"
    r"\b(?:con|cháu)\s+(?:sẽ|đã|đang|vẫn|cũng|mới|không|chẳng|chả|chưa|phải|muốn|biết|thấy|xin|cảm ơn|về|đi|làm|nói|nghe|hứa|nhớ|sợ|lo|có|cần)\b",
    re.IGNORECASE,
)


def _build_pronoun_helpers(glossary: dict | None):
    alias_map: dict[str, str] = {}
    pair_rules: dict[str, dict] = {}
    if not glossary:
        return alias_map, pair_rules

    raw_chars = glossary.get("characters", [])
    if isinstance(raw_chars, list):
        for ch in raw_chars:
            if not isinstance(ch, dict):
                continue
            canon = re.sub(r"\s*\([^)]*\)", "", str(ch.get("name_vi", ""))).strip()
            if not canon:
                continue
            alias_map[canon.lower()] = canon
            for av in ch.get("aliases_vi") or []:
                av_s = str(av).strip()
                if av_s:
                    alias_map[av_s.lower()] = canon

    for k, v in (glossary.get("speaker_aliases") or {}).items():
        if str(k).strip() and str(v).strip():
            alias_map[str(k).strip().lower()] = str(v).strip()

    raw_pairs = glossary.get("pair_pronouns") or {}
    if isinstance(raw_pairs, dict):
        for pkey, rule in raw_pairs.items():
            if not isinstance(rule, dict):
                continue
            pair_rules[pkey] = rule
            if "->" in pkey:
                sp, ls = [p.strip() for p in pkey.split("->", 1)]
                for asp in rule.get("aliases_speaker") or []:
                    alias_map[str(asp).strip().lower()] = sp
                for als in rule.get("aliases_listener") or rule.get("listener_aliases") or []:
                    alias_map[str(als).strip().lower()] = ls
    return alias_map, pair_rules
KANA_RE = re.compile(r"[\u3040-\u30ff]")
HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
FULLWIDTH_PUNCT_RE = re.compile(r"[\u3000\uff0c\u3002\uff1f\uff01\uff1a\uff1b\u3001]")
GARBAGE_ZH_RE = re.compile(r"^[@#￥%*&·.()（）0-9\s?!？！]+$")
DIGIT_ZH_RUN_RE = re.compile(r"^[零一二三四五六七八九心\s]{6,}$|([零一二三四五六七八九])\1{2,}")

BAD_MULTI_PUNCT_RE = re.compile(r"(\?\?+|!!+|\?!\.|!\?\.|,,+|\.{4,}|(?<!\.)\.\.(?!\.))")
SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+[,!?;:]|\s+\.(?!\.\.)")
MISSING_SPACE_AFTER_PUNCT_RE = re.compile(r"(?<=[,!?;:])(?=[A-Za-zÀ-ỹ])|(?<![A-Z0-9]\.[A-Z0-9])(?<!\.\.)\.(?=[A-Za-zÀ-ỹ])")
TERMINAL_PUNCT_RE = re.compile(r'[.!?…"\'”’)\]]$|^\.\.\.$')
JA_TERMINAL_RE = re.compile(r'[。？！…．!?"\'」』）\)]$')
KO_TERMINAL_RE = re.compile(r'[.!?…"\'”’)\]]$|^\.\.\.$')

NATURAL_2X_VI = {
    "được rồi", "không sao", "từ từ", "nhanh lên", "chờ đã", "đợi đã", "khoan đã",
    "đúng vậy", "đúng rồi", "thôi đi", "vâng ạ", "dạ vâng", "bình tĩnh", "cố lên",
    "xin lỗi", "cảm ơn", "cứu với", "bởi vì", "cô ấy", "anh ấy", "chỉ là",
}
_ADJACENT_REPEAT_LOWER_RE = re.compile(r"(?<![0-9a-zA-ZÀ-ỹ])([a-zà-ỹ]{2,})\s+\1(?![0-9a-zA-ZÀ-ỹ])")
_VALID_VI_DOUBLE_WORDS = {
    "từ từ", "hơi hơi", "sơ sơ", "nhè nhẹ", "nhỏ nhỏ", "xinh xinh", "đẹp đẹp",
    "hay hay", "chậm chậm", "gần gần", "xa xa", "nhanh nhanh", "vội vội",
    "ngày ngày", "đâu đâu", "lần lần", "nào nào", "sao sao", "ơi ơi", "kìa kìa",
    "khụ khụ", "ha ha", "hì hì", "hi hi", "hô hô", "rần rần", "chằm chằm",
    "ngố ngố", "ngốc ngốc", "khư khư", "khăng khăng", "rành rành", "sờ sờ",
    "đường đường", "mãi mãi", "năm năm", "chín chín", "tám tám", "bảy bảy",
    "trời trời", "đất đất", "gia gia", "học học", "quen quen", "cút cút",
    "biến biến", "vâng vâng", "dạ dạ", "rồi rồi", "đi đi", "ừm ừm", "à à",
    "thôi thôi", "không không", "đúng đúng", "nói nói", "người người", "cười cười",
    "kền kền", "lâng lâng", "lờ mờ", "bần bật", "nơm nớp", "ăm ắp",
}


def parse_ts(ts: str | float | int) -> float:
    if isinstance(ts, (int, float)):
        return float(ts)
    s_raw = str(ts).strip()
    if ":" not in s_raw:
        return float(s_raw)
    h, m, s_ms = s_raw.split(":")
    s, ms = s_ms.replace(".", ",").split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def find_intra_repeats(text: str) -> tuple[str | None, int]:
    tokens = re.findall(r"[A-Za-zÀ-ỹ0-9']+", text.lower())
    n = len(tokens)
    for k in range(min(8, n // 2), 1, -1):
        for i in range(n - 2 * k + 1):
            chunk = tokens[i : i + k]
            if chunk == tokens[i + k : i + 2 * k]:
                cnt = 2
                pos = i + 2 * k
                while pos + k <= n and tokens[pos : pos + k] == chunk:
                    cnt += 1
                    pos += k
                return " ".join(chunk), cnt
    return None, 0


def find_cjk_like_repeats(text: str) -> tuple[str | None, int]:
    """Detect repeated phrases in ZH / JA / KO."""
    s = re.sub(r"[，。？！、,.?!\s]+", "", text)
    n = len(s)
    for k in range(min(10, n // 2), 2, -1):
        for i in range(n - 2 * k + 1):
            chunk = s[i : i + k]
            cnt = 1
            pos = i + k
            while pos + k <= n and s[pos : pos + k] == chunk:
                cnt += 1
                pos += k
            if (cnt >= 3 and k >= 3) or (cnt >= 2 and k >= 6):
                return chunk, cnt
    return None, 0


def check_balanced_pairs(text: str) -> str | None:
    if text.count("(") != text.count(")") or text.count("（") != text.count("）"):
        return "unbalanced_parens"
    if text.count('"') % 2 != 0:
        return "unbalanced_double_quotes"
    if text.count("「") != text.count("」"):
        return "unbalanced_ja_quotes"
    return None


def _vi_tokens(vi: str) -> set[str]:
    clean = re.sub(r"[,.;!?\"'()…\-]+", " ", vi.lower())
    words = clean.split()
    toks = set(words)
    for i in range(len(words) - 1):
        toks.add(words[i] + " " + words[i + 1])
    return toks


def _load_raw_srt_starts(raw_srt_path: Path | None) -> list[float]:
    if not raw_srt_path or not raw_srt_path.is_file():
        return []
    txt = raw_srt_path.read_text(encoding="utf-8", errors="ignore")
    starts: list[float] = []
    for blk in re.split(r"\r?\n\r?\n", txt.strip()):
        ls = blk.splitlines()
        if len(ls) >= 2 and "-->" in ls[1]:
            st_s = ls[1].split("-->", 1)[0].strip()
            starts.append(parse_ts(st_s))
    return sorted(starts)


def audit_records(
    data: list[dict],
    ocr_audit: list[dict] | None = None,
    glossary: dict | None = None,
    other_part_data: list[dict] | None = None,
    langs: set[str] | None = None,
    raw_srt_starts: list[float] | None = None,
) -> dict:
    active_langs = langs or {"vi", "en", "ja", "ko"}
    errors: list[dict] = []
    warnings: list[dict] = []
    roles: dict[str, int] = {}

    def add(level: str, line_id: int | str, ts: str, code: str, detail: str, zh: str = "", vi: str = ""):
        item = {"level": level, "id": line_id, "start": ts, "code": code, "detail": detail}
        if zh:
            item["zh"] = zh
        if vi:
            item["vi"] = vi
        (errors if level == "ERROR" else warnings).append(item)

    if ocr_audit:
        run: list[dict] = []
        for x in ocr_audit:
            if (x.get("gemini_fixed") or x.get("low_conf")) and (x.get("text") or "").strip():
                run.append(x)
            else:
                if len(run) >= 3:
                    add(
                        "ERROR",
                        run[0]["id"],
                        f"{run[0]['start']:.1f}s->{run[-1]['end']:.1f}s",
                        "OCR_LOW_CONF_RUN",
                        f"{len(run)} consecutive low-conf/unverified OCR lines (possible shifted hardsub box): {[r['text'] for r in run[:4]]}",
                    )
                run = []
        if len(run) >= 3:
            add(
                "ERROR",
                run[0]["id"],
                f"{run[0]['start']:.1f}s->{run[-1]['end']:.1f}s",
                "OCR_LOW_CONF_RUN",
                f"{len(run)} consecutive low-conf/unverified OCR lines: {[r['text'] for r in run[:4]]}",
            )

    char_rules = []
    if glossary:
        raw_chars = glossary.get("characters", [])
        if isinstance(raw_chars, dict):
            iter_chars = [
                {
                    "name_zh": k,
                    "name_vi": v.get("vi", ""),
                    "name_en": v.get("en", ""),
                    "name_ja": v.get("ja", ""),
                    "name_ko": v.get("ko", ""),
                }
                for k, v in raw_chars.items()
                if isinstance(v, dict)
            ]
        else:
            iter_chars = raw_chars
        for ch in iter_chars:
            names_zh = [ch["name_zh"]] + [a for a in ch.get("aliases_zh", []) if len(a) >= 2]
            nvi_clean = re.sub(r"\s*\([^)]*\)", "", ch.get("name_vi", "")).strip()
            nen_clean = re.sub(r"\s*\([^)]*\)", "", ch.get("name_en", "")).strip()
            nja_clean = re.sub(r"\s*[（(][^）)]*[）)]", "", ch.get("name_ja", "")).strip()
            nko_clean = re.sub(r"\s*[（(][^）)]*[）)]", "", ch.get("name_ko", "")).strip()
            char_rules.append((names_zh, nvi_clean, nen_clean, nja_clean, nko_clean))

    alias_map, pair_rules = _build_pronoun_helpers(glossary)
    if glossary and len(data) >= 50 and not pair_rules:
        add(
            "ERROR",
            "GLOBAL",
            "00:00:00,000",
            "MISSING_PAIR_PRONOUNS",
            "character_glossary.json lacks structured 'pair_pronouns' rules (free-text 'pronoun_rules' alone cannot block wrong pronouns)",
        )
    pair_recent_pronouns: dict[tuple[str, str], tuple[int, str, str]] = {}
    suspect_pronouns: list[dict] = []

    prev_zh = ""
    prev_vi = ""
    prev_en = ""
    prev_ja = ""
    prev_ko = ""
    prev_vr = ""
    prev_end_s = -10.0
    prev_vi_ended_open = False

    ts_diffs: list[float] = []
    raw_idx = 0
    raw_n = len(raw_srt_starts) if raw_srt_starts else 0

    for idx, x in enumerate(data):
        lid = x.get("id", idx + 1)
        ts = x.get("start", "00:00:00,000")
        st_s = parse_ts(ts) if "start" in x else 0.0
        en_s = parse_ts(x["end"]) if "end" in x else st_s + 1.0
        dur = max(0.05, en_s - st_s)
        if prev_end_s > 0 and st_s < prev_end_s - 0.002:
            add("ERROR", lid, ts, "TS_OVERLAP", f"Line starts at {st_s:.3f}s before previous end {prev_end_s:.3f}s", str(x.get("zh", "")), str(x.get("vi", "")))
        if raw_n:
            while raw_idx + 1 < raw_n and abs(raw_srt_starts[raw_idx + 1] - st_s) <= abs(raw_srt_starts[raw_idx] - st_s):
                raw_idx += 1
            d_raw = st_s - raw_srt_starts[raw_idx]
            ts_diffs.append(d_raw)
            if d_raw > 0.25:
                add(
                    "ERROR",
                    lid,
                    ts,
                    "TS_LATE_VS_HARDSUB",
                    f"Start {st_s:.3f}s is {d_raw:+.3f}s late vs zh_hardsub_raw.srt ({raw_srt_starts[raw_idx]:.3f}s)",
                    str(x.get("zh", "")),
                    str(x.get("vi", "")),
                )
            elif d_raw < -0.35:
                add(
                    "WARN",
                    lid,
                    ts,
                    "TS_EARLY_VS_HARDSUB",
                    f"Start {st_s:.3f}s is {d_raw:+.3f}s early vs zh_hardsub_raw.srt ({raw_srt_starts[raw_idx]:.3f}s)",
                    str(x.get("zh", "")),
                    str(x.get("vi", "")),
                )
        vr = x.get("voice_role", "")
        roles[vr] = roles.get(vr, 0) + 1

        zh = str(x.get("zh", "")).strip()
        vi = str(x.get("vi", "")).strip()
        en = str(x.get("en", "")).strip()
        ja = str(x.get("ja", "")).strip()
        ko = str(x.get("ko", "")).strip()
        es = str(x.get("es", "")).strip() if "es" in x else None

        # 1. Empty, CJK leaks, script sanity
        for lang, val in (("zh", zh), ("vi", vi), ("en", en), ("ja", ja), ("ko", ko)):
            if lang == "zh" or lang in active_langs:
                if not val:
                    add("ERROR", lid, ts, f"EMPTY_{lang.upper()}", f"Empty {lang} text", zh, vi)
        if es is not None and "es" in active_langs and not es:
            add("ERROR", lid, ts, "EMPTY_ES", "Empty es text", zh, vi)
        for lang, val in (("vi", vi), ("en", en), ("ko", ko)):
            if val and CJK_RE.search(val):
                add("ERROR", lid, ts, f"CJK_LEAK_{lang.upper()}", f"Chinese characters leaked into {lang}: {val}", zh, vi)
        if es and CJK_RE.search(es):
            add("ERROR", lid, ts, "CJK_LEAK_ES", f"Chinese characters leaked into es: {es}", zh, es)
        if ko and KANA_RE.search(ko):
            add("ERROR", lid, ts, "KANA_LEAK_KO", f"Japanese Kana leaked into KO: {ko}", zh, ko)
        if ja and HANGUL_RE.search(ja):
            add("ERROR", lid, ts, "HANGUL_LEAK_JA", f"Korean Hangul leaked into JA: {ja}", zh, ja)
        for lang, val in (("vi", vi), ("en", en)):
            if val and FULLWIDTH_PUNCT_RE.search(val):
                add("ERROR", lid, ts, f"FULLWIDTH_PUNCT_{lang.upper()}", f"Full-width CJK punctuation/space in {lang}: {val}", zh, vi)
        if es and FULLWIDTH_PUNCT_RE.search(es):
            add("ERROR", lid, ts, "FULLWIDTH_PUNCT_ES", f"Full-width CJK punctuation/space in es: {es}", zh, es)

        # 2. Source ZH checks
        if zh:
            if DIGIT_ZH_RUN_RE.match(zh):
                add("ERROR", lid, ts, "ZH_DIGIT_HALLUCINATION", f"Suspected OCR digit-run hallucination: {zh}", zh, vi)
            if GARBAGE_ZH_RE.match(zh):
                add("ERROR", lid, ts, "ZH_GARBAGE_CHARS", f"Garbage symbols in ZH OCR: {zh}", zh, vi)
            z_rep, z_cnt = find_cjk_like_repeats(zh)
            if z_rep:
                add("ERROR", lid, ts, "ZH_INTRA_REPEAT", f"ZH phrase '{z_rep}' repeated {z_cnt}x", zh, vi)
            if zh == prev_zh and len(re.sub(r"[\W_]+", "", zh)) >= 7:
                if "无法接通" in zh or len(re.sub(r"[\W_]+", "", zh)) <= 7:
                    add("WARN", lid, ts, "ZH_CONSEC_DUPLICATE_CHECK", f"Consecutive identical ZH line: {zh}", zh, vi)
                else:
                    add("ERROR", lid, ts, "ZH_CONSEC_DUPLICATE", f"Consecutive identical ZH line: {zh}", zh, vi)
            elif prev_zh and (st_s - prev_end_s) <= 0.30:
                cjk_cur = "".join(CJK_RE.findall(zh))
                cjk_prv = "".join(CJK_RE.findall(prev_zh))
                if len(cjk_cur) >= 4 and len(cjk_prv) >= 4:
                    sim = SequenceMatcher(None, cjk_prv, cjk_cur).ratio()
                    if sim >= 0.74:
                        add("ERROR", lid, ts, "ZH_CONSEC_FUZZY_DUPLICATE", f"Consecutive fuzzy-duplicate OCR split (sim={sim:.2f}, gap={st_s - prev_end_s:.2f}s): '{prev_zh}' -> '{zh}'", zh, vi)
            if prev_end_s > 0 and (st_s - prev_end_s) > 120.0:
                gap_s = st_s - prev_end_s
                add(
                    "ERROR",
                    lid,
                    ts,
                    "MISSING_DIALOGUE_GAP",
                    f"Gap of {gap_s:.1f}s ({gap_s/60:.1f}m) without dialogue ({prev_end_s:.1f}s -> {st_s:.1f}s) — check shifted hardsub box vs vocals!",
                    zh,
                    vi,
                )

        # 3. Repetition checks across all 4 languages
        if vi:
            ph, cnt = find_intra_repeats(vi)
            if ph:
                zh_has_2x = bool(re.search(r"(.{2,8})[，,\s]*\1", zh))
                if cnt >= 3 or (cnt == 2 and ph not in NATURAL_2X_VI and len(ph.split()) >= 5 and not zh_has_2x):
                    add("ERROR", lid, ts, "VI_INTRA_REPEAT", f"Repeated phrase '{ph}' ({cnt}x) in VI", zh, vi)
                elif cnt == 2 and ph not in NATURAL_2X_VI:
                    add("WARN", lid, ts, "VI_REPEAT_CHECK", f"Phrase '{ph}' repeats 2x in VI (verify if intentional)", zh, vi)
            if vi.lower() == prev_vi.lower() and len(vi.split()) >= 3 and "không liên lạc được" not in vi.lower():
                if len(re.sub(r"[\W_]+", "", zh)) <= 6 and (st_s - prev_end_s) >= 2.0:
                    add("WARN", lid, ts, "VI_CONSEC_DUPLICATE_ECHO", "Repeated short line after pause (verify if dramatic echo)", zh, vi)
                else:
                    add("ERROR", lid, ts, "VI_CONSEC_DUPLICATE", "Consecutive identical VI sentence", zh, vi)
            elif prev_vi:
                v_core = re.sub(r"[^\w\s]+", " ", vi.lower()).strip()
                pv_core = re.sub(r"[^\w\s]+", " ", prev_vi.lower()).strip()
                if len(v_core.split()) >= 4 and len(pv_core.split()) >= 4 and (v_core in pv_core or pv_core in v_core):
                    add("ERROR", lid, ts, "VI_CONSEC_SWALLOWED", f"Consecutive VI clause overlap/swallow | prev='{prev_vi}'", zh, vi)

            # Pronoun pair & gender checks
            toks = _vi_tokens(vi)
            has_toi = "tôi" in toks
            has_tao = "tao" in toks
            has_may = bool({"mày", "chúng mày", "bọn mày", "tụi mày"} & toks)
            has_polite_2nd = bool({"ngài", "quý vị", "dạ", "vâng", "thưa ông", "thưa bà", "thưa cô", "chủ tịch"} & toks)
            if has_toi and has_may:
                add("ERROR", lid, ts, "VI_PRONOUN_CLASH_TOI_MAY", "Mixed 'tôi' with 'mày' in same line", zh, vi)
            if has_tao and has_polite_2nd:
                add("ERROR", lid, ts, "VI_PRONOUN_CLASH_TAO_POLITE", "Mixed 'tao' with polite address in same line", zh, vi)
            if has_toi and has_tao:
                add("WARN", lid, ts, "VI_PRONOUN_BOTH_TOI_TAO", "Both 'tôi' and 'tao' appear in same line", zh, vi)
            if prev_vi and vr == prev_vr and (st_s - prev_end_s) <= 1.5:
                ptoks = _vi_tokens(prev_vi)
                if ("tôi" in ptoks and ("tao" in toks or "mày" in toks)) or ("tao" in ptoks and "tôi" in toks) or ("mày" in ptoks and "tôi" in toks):
                    add("WARN", lid, ts, "VI_PRONOUN_SHIFT_CONSEC", f"Speaker ({vr}) shifted tôi<->tao/mày across consecutive lines | prev='{prev_vi}'", zh, vi)

            if "她" in zh and not any(m in zh for m in ("他", "哥", "弟", "爸", "爷", "叔", "先生", "男", "总", "少爷")):
                if {"anh ấy", "anh ta", "hắn ta", "ông ấy", "ông ta"} & toks:
                    add("WARN", lid, ts, "GENDER_MISMATCH_SHE_TO_HE", "ZH has '她' (female) but VI uses male 3rd-person pronoun", zh, vi)
            if "他" in zh and not any(f in zh for f in ("她", "姐", "妹", "妈", "奶", "阿姨", "女", "小姐", "夫人", "太太", "总")):
                if {"cô ấy", "cô ta", "chị ấy", "bà ấy", "bà ta"} & toks:
                    add("WARN", lid, ts, "GENDER_MISMATCH_HE_TO_SHE", "ZH has '他' (male) but VI uses female 3rd-person pronoun", zh, vi)

        if en:
            ph_en, cnt_en = find_intra_repeats(en)
            if ph_en and (cnt_en >= 3 or len(ph_en.split()) >= 5):
                add("ERROR", lid, ts, "EN_INTRA_REPEAT", f"Repeated phrase '{ph_en}' ({cnt_en}x) in EN: {en}", zh, vi)
            if en.lower() == prev_en.lower() and len(en.split()) >= 6 and "temporarily unavailable" not in en.lower():
                if len(re.sub(r"[\W_]+", "", zh)) <= 6 and (st_s - prev_end_s) >= 2.0:
                    add("WARN", lid, ts, "EN_CONSEC_DUPLICATE_ECHO", f"Repeated short EN line after pause: {en}", zh, en)
                else:
                    add("ERROR", lid, ts, "EN_CONSEC_DUPLICATE", f"Consecutive identical EN sentence: {en}", zh, en)

        if ja:
            j_rep, j_cnt = find_cjk_like_repeats(ja)
            zh_has_2x = bool(re.search(r"(.{2,8})[，,\s]*\1", zh))
            if j_rep and not (j_cnt == 2 and zh_has_2x):
                add("ERROR", lid, ts, "JA_INTRA_REPEAT", f"JA phrase '{j_rep}' repeated {j_cnt}x: {ja}", zh, ja)
            if ja == prev_ja and len(re.sub(r"[\W_]+", "", ja)) >= 8 and "おかけになった" not in ja:
                if len(re.sub(r"[\W_]+", "", zh)) <= 6 and (st_s - prev_end_s) >= 2.0:
                    add("WARN", lid, ts, "JA_CONSEC_DUPLICATE_ECHO", f"Repeated short JA line: {ja}", zh, ja)
                else:
                    add("ERROR", lid, ts, "JA_CONSEC_DUPLICATE", f"Consecutive identical JA line: {ja}", zh, ja)

        if ko:
            k_rep, k_cnt = find_cjk_like_repeats(ko)
            zh_has_2x = bool(re.search(r"(.{2,8})[，,\s]*\1", zh))
            if k_rep and not (k_cnt == 2 and zh_has_2x):
                add("ERROR", lid, ts, "KO_INTRA_REPEAT", f"KO phrase '{k_rep}' repeated {k_cnt}x: {ko}", zh, ko)
            if ko == prev_ko and len(re.sub(r"[\W_]+", "", ko)) >= 8 and "연결할 수" not in ko and "연결이 되지" not in ko:
                if len(re.sub(r"[\W_]+", "", zh)) <= 6 and (st_s - prev_end_s) >= 2.0:
                    add("WARN", lid, ts, "KO_CONSEC_DUPLICATE_ECHO", f"Repeated short KO line: {ko}", zh, ko)
                else:
                    add("ERROR", lid, ts, "KO_CONSEC_DUPLICATE", f"Consecutive identical KO line: {ko}", zh, ko)

        # 4. Punctuation, spacing, brackets across VI / EN / JA / KO
        for lang, val in (("VI", vi), ("EN", en), ("JA", ja), ("KO", ko)):
            if not val:
                continue
            if BAD_MULTI_PUNCT_RE.search(val):
                add("ERROR", lid, ts, f"{lang}_BAD_MULTI_PUNCT", f"Malformed punctuation in {lang}: {val}", zh, val)
            bal = check_balanced_pairs(val)
            if bal:
                add("ERROR", lid, ts, f"{lang}_{bal.upper()}", f"Unbalanced quote/bracket in {lang}: {val}", zh, val)
            if val in ("...", "…", ".", "?", "!", "。", "？", "！"):
                add("ERROR", lid, ts, f"{lang}_PUNCT_ONLY", f"{lang} contains punctuation only: {val}", zh, val)

        for lang, val in (("VI", vi), ("EN", en)):
            if not val:
                continue
            if SPACE_BEFORE_PUNCT_RE.search(val):
                add("WARN", lid, ts, f"{lang}_SPACE_BEFORE_PUNCT", f"Extra space before punctuation in {lang}: {val}", zh, val)
            if MISSING_SPACE_AFTER_PUNCT_RE.search(val):
                add("ERROR", lid, ts, f"{lang}_NO_SPACE_AFTER_PUNCT", f"Missing space after punctuation in {lang}: {val}", zh, val)
            if not TERMINAL_PUNCT_RE.search(val):
                add("WARN", lid, ts, f"{lang}_NO_TERMINAL_PUNCT", f"Missing terminal punctuation in {lang}: {val}", zh, val)

        if ja and not JA_TERMINAL_RE.search(ja):
            add("WARN", lid, ts, "JA_NO_TERMINAL_PUNCT", f"Missing terminal punctuation in JA: {ja}", zh, ja)
        if ko and not KO_TERMINAL_RE.search(ko):
            add("WARN", lid, ts, "KO_NO_TERMINAL_PUNCT", f"Missing terminal punctuation in KO: {ko}", zh, ko)

        # 5. Length & dubbing pacing checks across ALL 4 languages vs ZH and duration
        # Effective ZH units: 1 per CJK char + 1 per Latin word (avoids over-counting ASCII words like "Excuse me")
        zh_cjk_cnt = len(CJK_RE.findall(zh))
        zh_latin_words = len(re.findall(r"[A-Za-z0-9]+", zh))
        zh_clean_len = zh_cjk_cnt + zh_latin_words
        if vi and _META_TAG_VI_RE.match(vi):
            add("ERROR", lid, ts, "VI_META_TAG_LEAK", f"Meta/signboard placeholder '{vi}' must be removed instead of kept in subtitles", zh, vi)
        if vr == "CHU_THICH_CAM":
            if zh_clean_len <= 2:
                add("ERROR", lid, ts, "SIGNBOARD_NOISE_LEAK", f"Short silent signboard OCR fragment (zh='{zh}') should be removed", zh, vi)
            else:
                spk_low = str(x.get("speaker", "")).strip().lower()
                is_silent_card = bool(
                    re.match(r"^(?:第.{1,4}[集季部幕回]|剧终|全剧终|本集完|大结局|第.{1,3}季完|未完待续|敬请期待.*)$", zh.strip())
                )
                is_sfx_or_sign = spk_low in {"chú thích", "biển hiệu", "tiêu đề", "tiếng cười", "âm thanh", "khán giả", ""}
                has_dialogue_cues = bool(re.search(r"[你我他她吗呢谁咋啥别快跑救爸妈]", zh))
                if (not is_silent_card) and ((not is_sfx_or_sign) or has_dialogue_cues):
                    add(
                        "ERROR",
                        lid,
                        ts,
                        "MISLABELED_CHU_THICH_CAM",
                        f"Spoken dialogue by '{x.get('speaker', '')}' tagged CHU_THICH_CAM (would be muted & dropped in Step 5)",
                        zh,
                        vi,
                    )
        if vr != "CHU_THICH_CAM":
            # Vietnamese pacing & length vs ZH
            if vi:
                first_alpha = next((c for c in vi if c.isalpha()), "")
                if first_alpha and first_alpha.islower() and not prev_vi_ended_open:
                    add("WARN", lid, ts, "VI_LOWERCASE_START", "Line starts lowercase after closed previous sentence", zh, vi)
                prev_vi_ended_open = vi.endswith((",", "...", "…", "-")) or not TERMINAL_PUNCT_RE.search(vi)

                if zh.endswith(("？", "?")) and "?" not in vi:
                    add("WARN", lid, ts, "PUNCT_MISMATCH_Q_ZH_TO_VI", "ZH ends with '?' but VI has no '?'", zh, vi)
                if zh.endswith(("！", "!")) and "!" not in vi and "?" not in vi:
                    add("WARN", lid, ts, "PUNCT_MISMATCH_EX_ZH_TO_VI", "ZH ends with '!' but VI lacks '!'/'?'", zh, vi)
                if "?" in vi and not zh.endswith(("？", "?")) and not re.search(r"(吗|呢|么|谁|哪|几|多少|什么|怎么|为什么|难道|是否|对吧|行吗|好吗|是吧)", zh):
                    add("WARN", lid, ts, "PUNCT_MISMATCH_Q_VI_ONLY", "VI has '?' while ZH appears declarative", zh, vi)

                vi_words = len(vi.split())
                if zh_clean_len >= 8 and vi_words <= 1:
                    add("ERROR", lid, ts, "VI_TOO_SHORT_VS_ZH", f"ZH={zh_clean_len} units -> VI only {vi_words} word", zh, vi)
                elif zh_clean_len >= 12 and vi_words <= 4:
                    add("WARN", lid, ts, "VI_SHORT_VS_ZH", f"ZH={zh_clean_len} units -> VI only {vi_words} words (check missing meaning)", zh, vi)
                if zh_clean_len <= 3 and vi_words >= 12:
                    add("WARN", lid, ts, "VI_TOO_LONG_VS_ZH", f"ZH={zh_clean_len} units -> VI {vi_words} words (too wordy)", zh, vi)
                if dur >= 0.8 and vi_words / dur > 7.2:
                    add("ERROR", lid, ts, "VI_TOO_FAST_FOR_DUB", f"{vi_words} words in {dur:.2f}s ({vi_words/dur:.1f} w/s) -> exceeds 7.2 w/s, extend 'end' or shorten text", zh, vi)
                elif dur >= 0.8 and vi_words / dur > 5.8:
                    add("WARN", lid, ts, "VI_TOO_FAST_FOR_DUB", f"{vi_words} words in {dur:.2f}s ({vi_words/dur:.1f} w/s) -> speeds up VieNeu TTS", zh, vi)
                for rm in _ADJACENT_REPEAT_LOWER_RE.finditer(vi):
                    if rm.group(1)[0].isupper():
                        continue
                    pair_w = f"{rm.group(1)} {rm.group(1)}"
                    if pair_w not in _VALID_VI_DOUBLE_WORDS:
                        add("ERROR", lid, ts, "VI_WORD_REPEAT_TYPO", f"Adjacent repeated lowercase word '{pair_w}' in VI", zh, vi)

                # 5b. Era & pair-pronoun consistency checks from character_glossary.json
                if glossary:
                    era = str(glossary.get("setting_era", "")).strip().lower()
                    vi_low = vi.lower()
                    banned = [str(w).strip().lower() for w in (glossary.get("banned_vi_terms") or []) if str(w).strip()]
                    if not banned:
                        if era in ("co_trang", "huyen_huyen", "xuyen_khong_co_dai"):
                            banned = ["bố", "sếp", "ông chủ", "anh yêu", "em yêu"]
                        elif era in ("hien_dai", "mat_the", "thap_nien_70_80_90"):
                            banned = ["tại hạ", "bổn tọa", "phu quân", "nương tử", "thiếp", "chàng"]
                    for bw in banned:
                        if re.search(rf"(?<!\w){re.escape(bw)}(?!\w)", vi_low):
                            add("ERROR", lid, ts, "VI_ERA_TERM_LEAK", f"Term '{bw}' violates setting_era='{era}'", zh, vi)
                    if era in ("hien_dai", "mat_the", "thap_nien_70_80_90", "1985", ""):
                        if re.search(r"\bta\b", vi_low) and not re.search(
                            r"\b(?:chúng|người|anh|cô|ông|bà|hắn|nó|cậu|chú|bác|chị|em|bọn|tụi|phe|bên)\s+ta\b",
                            vi_low,
                        ):
                            add("WARN", lid, ts, "VI_LONE_TA_MODERN", "Lone 'ta' in modern/1985 dialogue (prefer tôi/mình/nhà mình)", zh, vi)
                        for bad_p in ("anh chồng ơi", "đại cưu gia"):
                            if bad_p in vi_low:
                                add("ERROR", lid, ts, "VI_BAD_MACHINE_PHRASE", f"Bad machine-translation phrase '{bad_p}'", zh, vi)

                    spk = str(x.get("speaker", "")).strip()
                    lst = str(x.get("listener", "")).strip()
                    stg = str(x.get("stage", "")).strip()
                    spk_canon = alias_map.get(spk.lower(), spk)
                    lst_canon = alias_map.get(lst.lower(), lst)
                    matched_rule = None
                    for cand_key in (f"{spk}->{lst}", f"{spk_canon}->{lst_canon}", f"{spk}->{lst_canon}", f"{spk_canon}->{lst}"):
                        if cand_key in pair_rules:
                            matched_rule = pair_rules[cand_key]
                            break

                    allow_toi = False
                    if matched_rule:
                        allow_toi = bool(matched_rule.get("allow_toi", False))
                        forb_list = list(matched_rule.get("forbidden_global") or matched_rule.get("forbidden") or [])
                        stages_map = matched_rule.get("stages") or {}
                        if stg and stg in stages_map:
                            st_rule = stages_map[stg]
                            if "allow_toi" in st_rule:
                                allow_toi = bool(st_rule["allow_toi"])
                            forb_list.extend(st_rule.get("forbidden") or [])
                        for fw in forb_list:
                            fw_l = str(fw).strip().lower()
                            if fw_l and re.search(rf"(?<!\w){re.escape(fw_l)}(?!\w)", vi_low):
                                add("ERROR", lid, ts, "VI_PAIR_PRONOUN_ERR", f"Forbidden term '{fw}' for {spk}->{lst} (stage={stg or 'global'})", zh, vi)

                    has_toi = bool(re.search(r"\btôi\b", vi_low))
                    if has_toi and not allow_toi:
                        rel = str(matched_rule.get("relationship", "")).lower() if matched_rule else ""
                        is_fam_lst = bool(_FAMILY_ELDER_LST_RE.match(lst) or _SPOUSE_LST_RE.search(lst) or rel in ("parent", "parents", "elder", "spouse", "wife", "husband"))
                        if is_fam_lst:
                            add("ERROR", lid, ts, "FAMILY_SPOUSE_PRONOUN_ERR", f"Used 'tôi' when {spk} speaks to family/spouse '{lst}'", zh, vi)
                        elif _FAMILY_VOCATIVE_RE.search(vi_low):
                            add("ERROR", lid, ts, "VOCATIVE_PRONOUN_CONFLICT", f"Direct family/spouse vocative combined with 'tôi' ({spk}->{lst})", zh, vi)

                    if spk_canon and lst_canon:
                        cur_p = "toi" if has_toi else ("kin" if _KIN_SELF_RE.search(vi_low) else "")
                        if cur_p:
                            prev_rec = pair_recent_pronouns.get((spk_canon, lst_canon))
                            if prev_rec and (idx - prev_rec[0]) <= 8 and prev_rec[2] == stg and prev_rec[1] != cur_p:
                                add(
                                    "ERROR",
                                    lid,
                                    ts,
                                    "SCENE_PRONOUN_FLIP",
                                    f"Pronoun flipped '{prev_rec[1]}' -> '{cur_p}' within {idx - prev_rec[0]} lines for {spk}->{lst}",
                                    zh,
                                    vi,
                                )
                            pair_recent_pronouns[(spk_canon, lst_canon)] = (idx, cur_p, stg)

                    if has_toi and (_ZH_FAMILY_RE.search(zh) or _FAMILY_VOCATIVE_RE.search(vi_low)):
                        suspect_pronouns.append({"id": lid, "start": ts, "speaker": spk, "listener": lst, "zh": zh, "vi": vi})

            # English pacing & length vs ZH (critical for NeuTTS-2E emily dubbing!)
            if en:
                en_words = len(en.split())
                if zh_clean_len >= 8 and en_words <= 1:
                    add("ERROR", lid, ts, "EN_TOO_SHORT_VS_ZH", f"ZH={zh_clean_len} units -> EN only {en_words} word: {en}", zh, en)
                if zh_clean_len <= 3 and en_words >= 11:
                    add("WARN", lid, ts, "EN_TOO_LONG_VS_ZH", f"ZH={zh_clean_len} units -> EN {en_words} words: {en}", zh, en)
                if en_words / dur > 5.8 and dur >= 0.8:
                    add("WARN", lid, ts, "EN_TOO_FAST_FOR_DUB", f"{en_words} EN words in {dur:.2f}s ({en_words/dur:.1f} w/s) -> speeds up NeuTTS-2E", zh, en)
                if zh.endswith(("？", "?")) and "?" not in en:
                    add("WARN", lid, ts, "PUNCT_MISMATCH_Q_ZH_TO_EN", f"ZH ends with '?' but EN has no '?': {en}", zh, en)

            # Japanese length & pacing vs ZH
            if ja:
                ja_clean_len = len(re.sub(r"[\W_]+", "", ja))
                if zh_clean_len >= 8 and ja_clean_len <= 2:
                    add("ERROR", lid, ts, "JA_TOO_SHORT_VS_ZH", f"ZH={zh_clean_len} units -> JA only {ja_clean_len} chars: {ja}", zh, ja)
                if zh_clean_len <= 3 and ja_clean_len >= 22:
                    add("WARN", lid, ts, "JA_TOO_LONG_VS_ZH", f"ZH={zh_clean_len} units -> JA {ja_clean_len} chars: {ja}", zh, ja)
                if ja_clean_len / dur > 15.0 and dur >= 0.8:
                    add("WARN", lid, ts, "JA_TOO_DENSE", f"{ja_clean_len} JA chars in {dur:.2f}s ({ja_clean_len/dur:.1f} c/s): {ja}", zh, ja)

            # Korean length & pacing vs ZH
            if ko:
                ko_clean_len = len(re.sub(r"[\W_]+", "", ko))
                if zh_clean_len >= 8 and ko_clean_len <= 2:
                    add("ERROR", lid, ts, "KO_TOO_SHORT_VS_ZH", f"ZH={zh_clean_len} units -> KO only {ko_clean_len} chars: {ko}", zh, ko)
                if zh_clean_len <= 3 and ko_clean_len >= 20:
                    add("WARN", lid, ts, "KO_TOO_LONG_VS_ZH", f"ZH={zh_clean_len} units -> KO {ko_clean_len} chars: {ko}", zh, ko)
                if ko_clean_len / dur > 14.0 and dur >= 0.8:
                    add("WARN", lid, ts, "KO_TOO_DENSE", f"{ko_clean_len} KO chars in {dur:.2f}s ({ko_clean_len/dur:.1f} c/s): {ko}", zh, ko)

            # Spanish length & pacing vs ZH
            if es:
                es_words = len(re.findall(r"[^\W_]+", es))
                if zh_clean_len >= 8 and es_words <= 1:
                    add("ERROR", lid, ts, "ES_TOO_SHORT_VS_ZH", f"ZH={zh_clean_len} units -> ES only {es_words} word: {es}", zh, es)
                if es_words / dur > 5.0 and dur >= 0.8:
                    add("WARN", lid, ts, "ES_TOO_DENSE", f"{es_words} ES words in {dur:.2f}s ({es_words/dur:.1f} w/s): {es}", zh, es)

        # 6. Glossary consistency across VI & EN (plus JA/KO check)
        if char_rules and zh and vi:
            for names_zh, name_vi, name_en, name_ja, name_ko in char_rules:
                if name_vi and names_zh[0] in zh:
                    last_part = name_vi.split()[-1]
                    if name_vi.lower() not in vi.lower() and last_part.lower() not in vi.lower():
                        add("WARN", lid, ts, "GLOSSARY_NAME_VI_MISMATCH", f"ZH contains '{names_zh[0]}' -> expected '{name_vi}' in VI", zh, vi)
                    if name_en and name_en.split()[-1].lower() not in en.lower():
                        add("WARN", lid, ts, "GLOSSARY_NAME_EN_MISMATCH", f"ZH contains '{names_zh[0]}' -> expected '{name_en}' in EN", zh, en)

        prev_zh, prev_vi, prev_en, prev_ja, prev_ko, prev_vr, prev_end_s = zh, vi, en, ja, ko, vr, en_s

    cross_part_notes: list[str] = []
    if other_part_data and char_rules:
        for names_zh, nvi, _, _, _ in char_rules:
            nz = names_zh[0]
            if not nvi:
                continue
            cur_hits = sum(1 for r in data if nz in r.get("zh", "") and nvi.lower() in r.get("vi", "").lower())
            cur_total = sum(1 for r in data if nz in r.get("zh", ""))
            oth_hits = sum(1 for r in other_part_data if nz in r.get("zh", "") and nvi.lower() in r.get("vi", "").lower())
            oth_total = sum(1 for r in other_part_data if nz in r.get("zh", ""))
            if cur_total > 0 or oth_total > 0:
                cross_part_notes.append(f"{nz} ({nvi}): cur={cur_hits}/{cur_total}, other={oth_hits}/{oth_total}")

    ts_sync = None
    if ts_diffs:
        abs_sorted = sorted(abs(d) for d in ts_diffs)
        med_d = sorted(ts_diffs)[len(ts_diffs) // 2]
        p95_abs = abs_sorted[min(len(abs_sorted) - 1, int(0.95 * len(abs_sorted)))]
        max_late = max(ts_diffs)
        late_cnt = sum(1 for d in ts_diffs if d > 0.25)
        ts_sync = {
            "matched": len(ts_diffs),
            "median_diff_s": round(med_d, 3),
            "p95_abs_diff_s": round(p95_abs, 3),
            "max_late_s": round(max_late, 3),
            "late_gt_025s_count": late_cnt,
        }
        if abs(med_d) > 0.10:
            add("ERROR", "GLOBAL", "00:00:00,000", "TS_MEDIAN_DRIFT", f"Median drift vs zh_hardsub_raw.srt is {med_d:+.3f}s (>0.10s)")
        if p95_abs > 0.25:
            add("ERROR", "GLOBAL", "00:00:00,000", "TS_P95_DRIFT", f"P95 abs drift vs zh_hardsub_raw.srt is {p95_abs:.3f}s (>0.25s)")

    return {
        "total_lines": len(data),
        "span": f"{data[0]['start']} -> {data[-1]['end']}" if data else "",
        "roles": roles,
        "ts_sync": ts_sync,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors,
        "warnings": warnings,
        "cross_part_consistency": cross_part_notes,
        "suspect_pronouns_count": len(suspect_pronouns),
        "suspect_pronouns": suspect_pronouns,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Local 4-language QA, dubbing pacing & cross-part check for Step 4 (no Gemini API).")
    ap.add_argument("role_lines", type=Path, help="Path to role_lines.json")
    ap.add_argument("--ocr-audit", type=Path, default=None, help="Optional ocr_audit.json (auto-detected if omitted)")
    ap.add_argument("--glossary", type=Path, default=None, help="Optional character_glossary.json (auto-detected if omitted)")
    ap.add_argument("--compare-part", type=Path, default=None, help="Optional other part's role_lines.json for cross-part consistency check")
    ap.add_argument("--raw-srt", type=Path, default=None, help="Optional zh_hardsub_raw.srt (auto-detected if omitted)")
    ap.add_argument("--report", type=Path, default=None, help="Save JSON report (default: step4_audit_report.json next to role_lines)")
    ap.add_argument("--langs", default="vi,en,ja,ko", help="Comma-separated languages to require non-empty (default: vi,en,ja,ko)")
    ap.add_argument("--strict", action="store_true", help="Exit with code 1 if any ERROR is found (blocks Step 5)")
    args = ap.parse_args()
    req_langs = {x.strip().lower() for x in args.langs.split(",") if x.strip()}

    data = json.loads(args.role_lines.read_text(encoding="utf-8"))

    ocr_p = args.ocr_audit
    if ocr_p is None:
        cand = args.role_lines.parent.parent / "02_buoc3_hardsub_va_am_thanh" / "ocr_audit.json"
        if cand.exists():
            ocr_p = cand
    glos_p = args.glossary
    if glos_p is None:
        cand = args.role_lines.parent.parent.parent / "character_glossary.json"
        if cand.exists():
            glos_p = cand

    raw_p = args.raw_srt
    if raw_p is None:
        cand = args.role_lines.parent.parent / "02_buoc3_hardsub_va_am_thanh" / "zh_hardsub_raw.srt"
        if cand.exists():
            raw_p = cand
    raw_starts = _load_raw_srt_starts(raw_p)

    ocr_data = json.loads(ocr_p.read_text(encoding="utf-8")) if ocr_p and ocr_p.exists() else None
    glos_data = json.loads(glos_p.read_text(encoding="utf-8")) if glos_p and glos_p.exists() else None
    other_data = json.loads(args.compare_part.read_text(encoding="utf-8")) if args.compare_part and args.compare_part.exists() else None

    report = audit_records(data, ocr_audit=ocr_data, glossary=glos_data, other_part_data=other_data, langs=req_langs, raw_srt_starts=raw_starts)
    rep_path = args.report or (args.role_lines.parent / "step4_audit_report.json")
    rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"TOTAL_LINES: {report['total_lines']} | SPAN: {report['span']}")
    print(f"ROLES: {report['roles']}")
    if report.get("ts_sync"):
        ts_m = report["ts_sync"]
        print(f"TS_SYNC: matched={ts_m['matched']} | med={ts_m['median_diff_s']:+.3f}s | p95={ts_m['p95_abs_diff_s']:.3f}s | max_late={ts_m['max_late_s']:+.3f}s | >0.25s={ts_m['late_gt_025s_count']}")
    print(f"ERRORS: {report['error_count']} | WARNINGS: {report['warning_count']}")
    for e in report["errors"][:30]:
        print(f"  [ERROR] #{e['id']} ({e['start']}) {e['code']}: {e['detail']} | ZH={e.get('zh','')} | TEXT={e.get('vi','')}")
    if report["error_count"] > 30:
        print(f"  ... ({report['error_count'] - 30} more errors in {rep_path.name})")

    w_counts: dict[str, int] = {}
    for w in report["warnings"]:
        w_counts[w["code"]] = w_counts.get(w["code"], 0) + 1
    if w_counts:
        print(f"WARNING SUMMARY: {w_counts}")
    if report.get("suspect_pronouns_count"):
        print(f"SUSPECT_PRONOUNS (toi + family/spouse cues): {report['suspect_pronouns_count']} lines -> check in Step 4.5")
    if report["cross_part_consistency"]:
        print("CROSS_PART_CONSISTENCY:", " | ".join(report["cross_part_consistency"]))
    print(f"REPORT_SAVED: {rep_path}")

    if args.strict and report["error_count"] > 0:
        print("[BLOCKED] Step 4 QA failed with ERRORs. Fix subtitles before Step 5 dubbing!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
