"""Cấu hình tập trung cho quy trình Review & Phê Bình Phim (MT Review — Chuẩn YPP & Anti-CID v3.2) trong MT-Reel Auto Tool."""
from __future__ import annotations

from pathlib import Path
from typing import Any

REVIEW_RATIO_RULES: dict[str, Any] = {
    "threshold_minutes": 180.0,
    "under_3h_ratio": "1:3",
    "under_3h_divisor": 3.0,
    "over_or_equal_3h_ratio": "1:4",
    "over_or_equal_3h_divisor": 4.0,
}

REVIEW_DEFAULTS: dict[str, Any] = {
    "brand": "MT Review",
    "tts_brand": "Em Ti Rì viu",
    "vi_voice": "Ngọc Huyền",
    "layout_mode": "Cách 2 (648x1080 giữa 1920x1080, giữ nguyên chữ Trung sắc nét, watermark trong khung)",
    "crop_y": 0,
    "crop_top_h": 1800,
    "center_w": 648,
    "center_x": 636,
    "watermark_path": "branding/MT_Review_Watermark.png",
    "bgm_path": "branding/bgm/Morning_KevinMacLeod.mp3",
    "max_dph": 0.20,
    "workers": 0,
    "max_sentence_words": 25,
    "max_sentence_chars": 135,
    "ratio_under_3h": "1:3",
    "ratio_over_3h": "1:4",
    "bgm_mode": "auto",
}

REVIEW_BGM_LIBRARY: list[dict[str, str]] = [
    {
        "mood": "chill",
        "path": "branding/bgm/Morning_KevinMacLeod.mp3",
        "title": "Morning (Kevin MacLeod)",
        "genre_vi": "Đời thường · Kể chuyện · Khởi nghiệp nhẹ nhàng",
        "credit": "CC BY 4.0",
    },
    {
        "mood": "tension",
        "path": "branding/bgm/Biz Baz Studio - Apprehensive at Best.mp3",
        "title": "Apprehensive at Best (Biz Baz Studio)",
        "genre_vi": "Đấu trí · Bí ẩn · Trinh thám · Gài bẫy (YT Audio Library)",
        "credit": "0% Content ID · No attribution",
    },
    {
        "mood": "action",
        "path": "branding/bgm/French Fuse - Rain Fuse.mp3",
        "title": "Rain Fuse (French Fuse)",
        "genre_vi": "Vượt khó · Bứt phá · Cao trào cảm xúc điện ảnh (YT Audio Library)",
        "credit": "0% Content ID · No attribution",
    },
    {
        "mood": "emotional",
        "path": "branding/bgm/Heartbreaking_KevinMacLeod.mp3",
        "title": "Heartbreaking (Kevin MacLeod)",
        "genre_vi": "Cảm động · Bi thương sâu · Gia đình · Piano",
        "credit": "CC BY 4.0",
    },
    {
        "mood": "comedy",
        "path": "branding/bgm/Wayne Jones - Retro.mp3",
        "title": "Retro (Wayne Jones)",
        "genre_vi": "Cà khịa · Thông minh · Phản đòn duyên dáng (YT Audio Library)",
        "credit": "0% Content ID · No attribution",
    },
    {
        "mood": "fun",
        "path": "branding/bgm/Kevin MacLeod - Local Elevator.mp3",
        "title": "Local Elevator (Kevin MacLeod)",
        "genre_vi": "Hài vui nhộn · Đời thường nhẹ nhàng (YT Audio Library)",
        "credit": "0% Content ID · No attribution",
    },
    {
        "mood": "epic",
        "path": "branding/bgm/DOVA_YoshinoriTanaka - Scipio Africanus.mp3",
        "title": "Scipio Africanus (Yoshinori Tanaka)",
        "genre_vi": "Hào hùng sử thi · Chiến thần · Lật kèo đỉnh điểm (DOVA-SYNDROME)",
        "credit": "0% Content ID · OpenTracks License",
    },
    {
        "mood": "epic_modern",
        "path": "branding/bgm/DOVA_KK - Orchestral Mission.mp3",
        "title": "Orchestral Mission (KK)",
        "genre_vi": "Hành động hiện đại · Điệp vụ · Thương chiến gấp gáp (DOVA-SYNDROME)",
        "credit": "0% Content ID · OpenTracks License",
    },
    {
        "mood": "oriental",
        "path": "branding/bgm/DOVA_AguilaJata - Former Kowloon Walled City site.mp3",
        "title": "Former Kowloon Walled City site (Aguila Jata)",
        "genre_vi": "Cổ trang · Dân quốc · Niên đại bi tráng · Đàn nhị & Piano (DOVA-SYNDROME)",
        "credit": "0% Content ID · OpenTracks License",
    },
    {
        "mood": "oriental_calm",
        "path": "branding/bgm/DOVA_MerryBadEnding - Chinese Tea.mp3",
        "title": "Chinese Tea (Merry bad ending)",
        "genre_vi": "Cổ trang đời thường · Mở đầu êm ái · Sáo trúc & Đàn tranh (DOVA-SYNDROME)",
        "credit": "0% Content ID · OpenTracks License",
    },
]

SHARED_SCRIPTS: list[dict[str, str]] = [
    {
        "path": "scripts/step1_normalize.py",
        "role": "Chuẩn hóa các tập gốc thành source_norm.mp4 (1080x1920, 30fps)",
        "stage": "R1 / C1",
    },
    {
        "path": "scripts/step2_prepare_blur_and_grids.py",
        "role": "Xuất lưới ảnh grids/grid_*.jpg để AI đối chiếu bối cảnh & nhân vật",
        "stage": "R1 / C1",
    },
    {
        "path": "scripts/step3_vsf_ocr.py",
        "role": "Bóc hardsub gốc lấy thoại & mốc timestamp chính xác từng phân cảnh",
        "stage": "R1 / C1",
    },
    {
        "path": "scripts/vast_guard.py",
        "role": "Tìm, thuê, giám sát & tự hủy GPU Vast.ai (<= $0.20/h, Whitelist/Blacklist)",
        "stage": "R3 / C1,C3",
    },
    {
        "path": "scripts/youtube_trend_scan.py",
        "role": "Quét từ khóa xu hướng YouTube VN viết SEO youtube_review_vi.txt",
        "stage": "R4 / C4",
    },
    {
        "path": "scripts/merge_parts.py",
        "role": "Gộp nhiều phần video lossless (khi cần gộp nguồn hoặc gộp bản review)",
        "stage": "Hậu kỳ",
    },
    {
        "path": "scripts/sync_youtube_seo_all.py",
        "role": "Kiểm tra SEO & trùng lặp tiêu đề chỉ-đọc (--dry-run; cấm ghi API hàng loạt)",
        "stage": "R4 / C4",
    },
]

REVIEW_SCRIPTS: list[dict[str, str]] = [
    {
        "path": "scripts/render_review_video.py",
        "role": "Lõi dựng 16:9 v3.2 (Anti-CID <=2.10s + Dynamic Ken Burns, giữ chữ Trung, chuẩn hóa phát âm TTS & Cold Open Hook)",
        "stage": "R2, R3",
    },
    {
        "path": "scripts/youtube_apply_review_meta.py",
        "role": "survey Hot Search & package kiểm định YPP/Studio 2026 xuất MANUAL_STUDIO_UPLOAD.txt (0% API ghi, [BLOCKED-STUDIO-ONLY])",
        "stage": "R4",
    },
    {
        "path": "scripts/run_review_gpu.py",
        "role": "Thuê GPU Vast.ai 3 bậc <= $0.20/h, kéo source_norm từ Drive, render & tự hủy",
        "stage": "R3",
    },
    {
        "path": "scripts/pack_upload_seasons.py",
        "role": "Đóng gói từng phần thành P<k>.tar không nén (ASCII sạch) và đẩy cuốn chiếu lên Drive",
        "stage": "R1",
    },
    {
        "path": "scripts/run_review_batch_r1.py",
        "role": "Thuê GPU Vast.ai chạy cuốn chiếu R1 (Norm + Grids + OCR, bỏ BandIt) cho nhiều phần",
        "stage": "R1",
    },
    {
        "path": "tool/review_prompt.py",
        "role": "Sinh prompt điều phối 4 chặng Review (R1 -> R2 -> R3 -> R4) cho agy CLI",
        "stage": "R1..R4",
    },
    {
        "path": "tool/review_config.py",
        "role": "Cấu hình quy tắc tỷ lệ 1:3 / 1:4, danh mục script chung/riêng & thông số v3",
        "stage": "Hệ thống",
    },
]

REVIEW_ASSETS: list[dict[str, str]] = [
    {
        "path": "branding/MT_Review_Watermark.png",
        "role": "Watermark vé rạp MT REVIEW (mờ 15%, đặt trong khung phim trên phụ đề)",
        "stage": "R3",
    },
    {
        "path": "branding/bgm/Morning_KevinMacLeod.mp3",
        "role": "BGM [chill] Đời thường · Kể chuyện (Morning · Kevin MacLeod · CC BY 4.0)",
        "stage": "R3",
    },
    {
        "path": "branding/bgm/Biz Baz Studio - Apprehensive at Best.mp3",
        "role": "BGM [tension] Đấu trí · Bí ẩn · Trinh thám (Apprehensive at Best · YT Audio Library)",
        "stage": "R3",
    },
    {
        "path": "branding/bgm/French Fuse - Rain Fuse.mp3",
        "role": "BGM [action] Vượt khó · Bứt phá · Cảm xúc điện ảnh (Rain Fuse · YT Audio Library)",
        "stage": "R3",
    },
    {
        "path": "branding/bgm/Heartbreaking_KevinMacLeod.mp3",
        "role": "BGM [emotional] Cảm động · Bi thương sâu · Piano (Heartbreaking · Kevin MacLeod · CC BY 4.0)",
        "stage": "R3",
    },
    {
        "path": "branding/bgm/Wayne Jones - Retro.mp3",
        "role": "BGM [comedy] Cà khịa · Thông minh · Phản đòn (Retro · YT Audio Library)",
        "stage": "R3",
    },
    {
        "path": "branding/bgm/Kevin MacLeod - Local Elevator.mp3",
        "role": "BGM [fun] Hài vui nhộn · Đời thường nhẹ (Local Elevator · YT Audio Library)",
        "stage": "R3",
    },
    {
        "path": "branding/bgm/DOVA_YoshinoriTanaka - Scipio Africanus.mp3",
        "role": "BGM [epic] Hào hùng sử thi · Chiến thần · Lật kèo đỉnh (Scipio Africanus · DOVA-SYNDROME)",
        "stage": "R3",
    },
    {
        "path": "branding/bgm/DOVA_KK - Orchestral Mission.mp3",
        "role": "BGM [epic_modern] Hành động hiện đại · Điệp vụ · Thương chiến (Orchestral Mission · DOVA-SYNDROME)",
        "stage": "R3",
    },
    {
        "path": "branding/bgm/DOVA_AguilaJata - Former Kowloon Walled City site.mp3",
        "role": "BGM [oriental] Cổ trang · Dân quốc · Niên đại bi tráng (Former Kowloon Walled City site · DOVA-SYNDROME)",
        "stage": "R3",
    },
    {
        "path": "branding/bgm/DOVA_MerryBadEnding - Chinese Tea.mp3",
        "role": "BGM [oriental_calm] Cổ trang đời thường · Mở đầu êm (Chinese Tea · DOVA-SYNDROME)",
        "stage": "R3",
    },
]

FULL_ONLY_SCRIPTS: list[dict[str, str]] = [
    {"path": "scripts/bandit_v2_dnr.py", "reason": "Không cần tách giọng/nhạc phim gốc (Review tắt 100% audio gốc)"},
    {"path": "scripts/vast_step3_separate.py", "reason": "Bỏ qua tách stem BandIt để tiết kiệm tiền GPU"},
    {"path": "scripts/step3_sync_and_gender.py", "reason": "Không gán giọng từng vai lồng tiếng"},
    {"path": "scripts/audit_step4.py", "reason": "Không kiểm toán kịch bản lồng tiếng đa vai"},
    {"path": "scripts/vast_step5_dub_and_render.py", "reason": "Thay bằng render_review_video.py"},
    {"path": "scripts/gpu_sharpen_blur_render.py", "reason": "Không làm mờ vùng phụ đề Trung ở bản Review Cách 2"},
    {"path": "scripts/make_glyph_mask.py", "reason": "Không delogo từng khung lồng tiếng full"},
]


def expand_parts_spec(parts_str: str) -> list[str]:
    """Mở rộng chuỗi phần ('P1', 'P1,P2', 'P1-P12', 'P1..P12') thành danh sách ['P1', ..., 'P12'] không trùng."""
    import re
    raw = str(parts_str or "").strip()
    if not raw:
        return ["P1"]
    out: list[str] = []
    seen: set[str] = set()
    for tok in re.split(r"[,;\s]+", raw):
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
    return out or ["P1"]


def calc_review_target(source_minutes: float, force_ratio: str = "") -> dict[str, Any]:
    """Tính tỷ lệ & chỉ tiêu kịch bản Review theo quy tắc: < 3h -> 1:3, >= 3h -> 1:4 (hoặc ép 1:4 / 1:3)."""
    src_m = max(0.0, float(source_minutes or 0.0))
    threshold = float(REVIEW_RATIO_RULES["threshold_minutes"])
    fr = str(force_ratio or "").strip()
    if fr == "1:4":
        ratio_label = "1:4"
        divisor = 4.0
    elif fr == "1:3":
        ratio_label = "1:3"
        divisor = 3.0
    elif src_m >= threshold:
        ratio_label = str(REVIEW_RATIO_RULES["over_or_equal_3h_ratio"])
        divisor = float(REVIEW_RATIO_RULES["over_or_equal_3h_divisor"])
    else:
        ratio_label = str(REVIEW_RATIO_RULES["under_3h_ratio"])
        divisor = float(REVIEW_RATIO_RULES["under_3h_divisor"])

    target_minutes = round(src_m / divisor, 1) if src_m > 0 else 0.0
    # Tốc độ đọc Ngọc Huyền ~4.5 từ/giây, trừ ~7% khoảng nghỉ chuyển câu/hồi
    target_words = int(round(target_minutes * 60.0 * 4.5 * 0.93)) if target_minutes > 0 else 0
    target_segments = max(1, int(round(target_words / 21.0))) if target_words > 0 else 0
    highlight_count = max(3, min(14, int(round(target_minutes / 3.0)))) if target_minutes > 0 else 0

    return {
        "source_minutes": round(src_m, 1),
        "threshold_minutes": threshold,
        "ratio_label": ratio_label,
        "divisor": divisor,
        "target_minutes": target_minutes,
        "target_words": target_words,
        "target_segments": target_segments,
        "highlight_count": highlight_count,
    }


def _enrich_items(root_dir: Path, items: list[dict[str, str]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for it in items:
        rel = it["path"]
        exists = (root_dir / rel).is_file()
        out.append({**it, "exists": exists})
    return out


def get_review_config_payload(root_dir: Path) -> dict[str, Any]:
    """Trả payload cấu hình đầy đủ + kiểm tra tồn tại thực tế các scripts/assets trên ổ đĩa."""
    return {
        "ratio_rules": REVIEW_RATIO_RULES,
        "defaults": REVIEW_DEFAULTS,
        "bgm_library": _enrich_items(root_dir, REVIEW_BGM_LIBRARY),
        "shared_scripts": _enrich_items(root_dir, SHARED_SCRIPTS),
        "review_scripts": _enrich_items(root_dir, REVIEW_SCRIPTS),
        "review_assets": _enrich_items(root_dir, REVIEW_ASSETS),
        "full_only_scripts": _enrich_items(root_dir, FULL_ONLY_SCRIPTS),
    }
