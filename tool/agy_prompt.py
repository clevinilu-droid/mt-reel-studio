"""Sinh prompt chuẩn cho agy CLI điều phối trọn bộ 4 chặng Kênh 1 — MT Reel."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

_DEFAULT_PROJECTS_DIR = Path(__file__).resolve().parent.parent / "projects"


def _parse_part_num(label: str) -> int | None:
    """Trích số thứ tự phần đầu tiên từ nhãn như 'P1', 'P02', 'P3~4'."""
    m = re.match(r"^P(\d+)", (label or "").strip(), re.IGNORECASE)
    return int(m.group(1)) if m else None


def detect_series_continuity(
    series_name: str,
    parts: str = "P1",
    projects_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Phát hiện tự động hồ sơ nhân vật, glossary và các phần trước trên local."""
    root = Path(projects_dir) if projects_dir else _DEFAULT_PROJECTS_DIR
    series_dir = root / series_name.strip()
    target_num = _parse_part_num(parts)

    ho_so_path = series_dir / "HO_SO_NHAN_VAT.md"
    glossary_path = series_dir / "character_glossary.json"

    prev_parts: list[tuple[int, str, Path | None]] = []
    if series_dir.is_dir():
        for child in series_dir.iterdir():
            if not child.is_dir():
                continue
            m = re.match(r"^P(\d+)$", child.name, re.IGNORECASE)
            if not m:
                continue
            pnum = int(m.group(1))
            if target_num is not None and pnum >= target_num:
                continue
            rl = child / "03_buoc4_ban_dich_da_ngon_ngu" / "role_lines.json"
            prev_parts.append((pnum, child.name, rl if rl.is_file() else None))

    prev_parts.sort(key=lambda item: item[0])
    compare_candidates = [item for item in prev_parts if item[2] is not None]
    latest_compare = compare_candidates[-1] if compare_candidates else None

    return {
        "series_dir": series_dir,
        "target_num": target_num,
        "has_ho_so": ho_so_path.is_file(),
        "ho_so_path": ho_so_path,
        "has_glossary": glossary_path.is_file(),
        "glossary_path": glossary_path,
        "prev_parts": [name for _, name, _ in prev_parts],
        "compare_part_name": latest_compare[1] if latest_compare else None,
        "compare_role_lines": latest_compare[2] if latest_compare else None,
    }


def _build_continuity_block(series_name: str, parts: str, projects_dir: str | Path | None = None) -> tuple[str, str]:
    info = detect_series_continuity(series_name, parts, projects_dir)
    is_followup = info["target_num"] is not None and info["target_num"] >= 2
    lines: list[str] = []

    if info["has_ho_so"] or info["has_glossary"] or info["compare_role_lines"]:
        lines.append("ĐÃ PHÁT HIỆN DỮ LIỆU PHẦN TRƯỚC TRÊN LOCAL — **BẮT BUỘC KẾ THỪA, KHÔNG TẠO MỚI TỪ ĐẦU**:")
        if info["has_ho_so"]:
            lines.append(
                f"  - Đọc & giữ nguyên tên/xưng hô trong `projects/{series_name}/HO_SO_NHAN_VAT.md` "
                "(chỉ bổ sung nhân vật mới xuất hiện ở phần này)."
            )
        if info["has_glossary"]:
            lines.append(
                f"  - Đọc & kế thừa `projects/{series_name}/character_glossary.json` "
                "(`setting_era`, `pair_pronouns`, `banned_vi_terms`, chỉ thêm mục mới — không đổi tên/xưng hô cũ)."
            )
        if info["compare_role_lines"] and info["compare_part_name"]:
            prev_p = info["compare_part_name"]
            rel_rl = f"projects/{series_name}/{prev_p}/03_buoc4_ban_dich_da_ngon_ngu/role_lines.json"
            lines.append(
                f"  - Đọc ~80 dòng cuối của `{rel_rl}` để nối đúng mạch truyện & xưng hô từ `{prev_p}`."
            )
            audit_compare_flag = f'--compare-part "{rel_rl}"'
        else:
            audit_compare_flag = ""
        if is_followup and (not info["has_ho_so"] or not info["has_glossary"] or not info["compare_role_lines"]):
            lines.append(
                f"  - Kiểm tra thêm `gdrive:MT-Video/projects/{series_name}/` bằng `rclone lsf` để kéo bổ sung file hồ sơ/glossary/phần trước nếu còn thiếu trên local."
            )
        return "\n".join(lines), audit_compare_flag

    if is_followup:
        return (
            f"Đây là phần nối tiếp (`{parts}`) nhưng local chưa thấy hồ sơ phần trước — "
            f"**BẮT BUỘC kiểm tra `gdrive:MT-Video/projects/{series_name}/` bằng `rclone lsf` trước khi dịch**:\n"
            f"  - Nếu có trên Drive, tải về `HO_SO_NHAN_VAT.md`, `character_glossary.json` và `03_buoc4_ban_dich_da_ngon_ngu/role_lines.json` của phần liền trước gần nhất.\n"
            f"  - Đọc nối mạch truyện ~80 dòng cuối của phần trước và truyền `--compare-part <prev_role_lines.json>` khi chạy `audit_step4.py`.\n"
            f"  - Chỉ tạo mới `HO_SO_NHAN_VAT.md` & `character_glossary.json` nếu trên Drive cũng chưa có.",
            "",
        )

    return (
        f"Phim mới / phần đầu (`{parts}`): Chưa thấy hồ sơ cũ trên local "
        f"(nếu nghi có sẵn trên `gdrive:MT-Video/projects/{series_name}/` thì kiểm tra nhanh trước khi tạo mới). "
        f"Lập mới `HO_SO_NHAN_VAT.md` & `character_glossary.json` đầy đủ (`setting_era`, `pair_pronouns`, `banned_vi_terms`).",
        "",
    )


def build_pipeline_prompt(
    *,
    source_folder: str,
    series_name: str,
    slug: str,
    parts: str = "P1",
    skip_ch0: bool = True,
    delogo_top_left: bool = False,
    delogo_box: tuple[int, int, int, int] = (0, 0, 430, 115),
    cut_shorts: bool = False,
    auto_shutdown: bool = False,
    auto_identify: bool = False,
    start_stage: str = "C1",
    projects_dir: str | Path | None = None,
) -> str:
    x, y, w, h = delogo_box
    st_start = (start_stage or "C1").strip().upper()
    if st_start not in ("C1", "C2", "C3", "C4"):
        st_start = "C1"
    continuity_block, audit_compare_flag = _build_continuity_block(series_name, parts, projects_dir)
    audit_cmd = (
        f"scripts/audit_step4.py projects/{series_name}/{parts}/03_buoc4_ban_dich_da_ngon_ngu/role_lines.json "
        f"--langs vi {audit_compare_flag} --strict"
    ).replace("  ", " ")
    start_stage_block = (
        "Bắt đầu từ **Chặng 1 (`C1`)** (chạy đầy đủ `C1 → C2 → C3 → C4`)."
        if st_start == "C1"
        else (
            f"**BẮT ĐẦU TRỰC TIẾP TỪ `{st_start}` (BỎ QUA các chặng trước `{st_start}` — "
            f"TUYỆT ĐỐI KHÔNG chạy lại Prep GPU / thuê GPU lặp lại cho chặng đã xong).** "
            f"Trước khi chạy `{st_start}`, kiểm tra nhanh các file đầu vào cần thiết trong "
            f"`projects/{series_name}/{parts}/` (nếu thiếu trên local thì kéo nhẹ từ `gdrive:MT-Video/projects/{series_name}/{parts}/`). "
            f"In ngay `[STAGE:{st_start}]` khi bắt đầu."
        )
    )
    auto_id_block = (
        f"""Tắt — tiếp tục từ `{st_start}` với `series={series_name}`, `slug={slug}`, `parts={parts}`."""
        if st_start != "C1"
        else (
            f"""BẬT — **TRƯỚC KHI CHẠY CHẶNG 1**, tự động kiểm tra thư mục nguồn `{source_folder}`:
  - Đọc các file `.txt` (nếu có, vd `简介.txt`, mô tả tập) và xem ảnh poster/cover (`.jpg`/`.png`/`.webp` trong thư mục nguồn, nếu không có thì trích nhanh 1 khung đầu tiên) để xác định đúng **tên phim gốc** và **đang là phần mấy (`P1/P2/...`)**.
  - Đối chiếu với danh sách dự án trong `projects/` **VÀ** `rclone lsd gdrive:MT-Video/projects/` (xem `HO_SO_NHAN_VAT.md` / `character_glossary.json` / `P*` đã có).
  - Nếu khớp phim cũ: dùng lại **đúng `<series_name>` cũ** + số phần tiếp theo (tuyệt đối KHÔNG tạo mã số mới làm mất `HO_SO_NHAN_VAT.md`), đồng thời kế thừa `HO_SO_NHAN_VAT.md`, `character_glossary.json` và chạy `--compare-part` với `role_lines.json` của phần liền trước.
  - Nếu chắc chắn là phim mới: dùng `{series_name}` và `{parts}` gợi ý ở trên. Tự quyết định và chạy tiếp luôn, **KHÔNG hỏi lại người dùng**."""
            if auto_identify
            else f"Tắt — dùng trực tiếp `series={series_name}`, `slug={slug}`, `parts={parts}`."
        )
    )
    ch0_block = (
        "BỎ QUA Chặng 0 (người dùng đã xác nhận bản quyền OK)."
        if skip_ch0
        else (
            "CHẠY Chặng 0: Ghép nhanh 1 clip test 10-15 phút (`ffmpeg -c copy` đầu+giữa+cuối) "
            f"vào `projects/{series_name}/test_ban_quyen_12m.mp4` rồi DỪNG LẠI báo người dùng up Unlisted kiểm tra bản quyền."
        )
    )
    delogo_block = (
        f"XÓA LOGO GÓC TRÊN TRÁI BẮT BUỘC: Sau Chặng 1 (hoặc trên `test_ban_quyen_12m.mp4` / mẫu tập), "
        f"chạy `.venv\\Scripts\\python.exe scripts\\make_glyph_mask.py <video_mau> --x {x} --y {y} --w {w} --h {h} "
        f"--samples 40 --dilate auto --out projects/{series_name}/{parts}/01_buoc2_nhan_vat_va_khung_blur/logo_glyph_mask.png "
        f"--update-blur-config projects/{series_name}/{parts}/01_buoc2_nhan_vat_va_khung_blur/blur_config.json` trước Chặng 3."
        if delogo_top_left
        else "Không cần xóa logo góc (người dùng không bật delogo)."
    )
    shorts_block = (
        f"Có cắt Shorts (`32-42s`) & TikTok/Reels (`50-85s`) bằng `scripts/cut_vertical.py --targets both`."
        if cut_shorts
        else "KHÔNG cắt Shorts / TikTok (bỏ qua `cut_vertical.py`)."
    )
    shutdown_block = (
        "SAU KHI xác nhận `0` GPU Vast.ai đang chạy (`vast_guard.list_instances() == []`), "
        "audit xong & đồng bộ Drive đủ, chạy: `shutdown /s /t 30 /c \"MT-Reel Tool hoan tat\"`."
        if auto_shutdown
        else "KHÔNG tự tắt máy tính sau khi xong."
    )

    return f"""Bạn là Tổng chỉ huy sản xuất video tại `D:\\MT-Box\\MT-Video` (lưu ý: từ `29/12/2026`, **Kênh 1 `MT-Review` chỉ sản xuất qua pipeline Review & Phê Bình Phim `tool/review_prompt.py`** để chống lỗi YPP `Sử dụng lại nội dung` — tuyệt đối không đăng bản thuyết minh 1:1 lên Kênh 1).
Hãy đọc nhanh `QUY_TRINH_CHUAN.md` và `vast_gpu_notes.md`, sau đó **tự động điều phối chạy trọn bộ từ đầu đến cuối (KHÔNG hỏi lại người dùng)** cho nguồn:
- **Thư mục tập gốc:** `{source_folder}`
- **Tên dự án (`series`):** `{series_name}`
- **Slug thành phẩm:** `{slug}`
- **Phần (`parts`):** `{parts}`

YÊU CẦU TÙY CHỌN CỦA PHIÊN NÀY:
- **Điểm bắt đầu:** {start_stage_block}
0. **Tự nhận diện phim & phần (`poster + .txt`):** {auto_id_block}
1. **Chặng 0:** {ch0_block}
2. **Logo góc:** {delogo_block}
3. **Shorts/TikTok:** {shorts_block}
4. **Sau khi xong:** {shutdown_block}
5. **Khóa cứng `[BLOCKED-STUDIO-ONLY]` (`100% Human Studio Workflow`):** Tuyệt đối KHÔNG gọi bất kỳ API ghi nào lên YouTube (`videos.insert`, `videos.update`, `captions.insert`, `playlistItems.insert`, `thumbnails.set`). Mọi đóng gói video + SEO chỉ lưu local & Drive để chủ kênh tự thao tác tay trên trình duyệt YouTube Studio (`Private` → `Schedule`).

QUY TẮC BẮT BUỘC KHI CHẠY & TỰ CỨU LỖI:
- Luôn in rõ mốc `[STAGE:C0]`, `[STAGE:C1]`, `[STAGE:C2]`, `[STAGE:C3]`, `[STAGE:C4]`, `[STAGE:DONE]` khi chuyển chặng để UI cập nhật tiến độ.
- **An toàn ảnh (tránh lỗi `INVALID_ARGUMENT 400`):** Bỏ qua mọi file `.corrupt`. Trước khi gọi `read_file` trên bất kỳ ảnh `poster`/`grids` nào chưa kiểm chứng, đảm bảo file > 0 byte và `PIL.Image.open(...).verify()` đọc được (không phải HEIC/HTML giả đuôi `.jpg`); nếu ảnh lỗi thì bỏ qua hoặc đổi tên `.corrupt`, KHÔNG nạp vào ngữ cảnh.
- **Chuẩn bị nguồn:** Nếu `Download/{series_name}/{parts}` chưa có `.mp4`, tạo NTFS junction `mklink /J` tới `{source_folder}` (giữ nguyên gốc).
- **Chặng 1 (`--mode prep`):** BẮT BUỘC ưu tiên **bất kỳ GPU `>= 2x NVENC` nào** trong trần `dph <= 0.20` (không nhất thiết `4070`: chấp nhận `4070 Ti / 4070S Ti / 4080 / 4080S / 4090 / RTX 4500–6000 Ada / L40 / L40S`) bằng lệnh `scripts/vast_guard.py find-gpu --min-disk 60 --min-dlperf 25 --prefer-dual-nvenc` *(chỉ fallback về `1x NVENC` khi thực sự không có máy `>= 2x NVENC` nào đạt trần giá)*. Thuê máy kèm `--image nvidia/cuda:13.2.1-cudnn-runtime-ubuntu24.04 --env "-e NVIDIA_DRIVER_CAPABILITIES=all"`, chạy `scripts/run_p1_p2_gpu.py --series {series_name} --parts {parts} --mode prep --destroy-mode always`. *(Mẹo cuốn chiếu cho nhiều phần `P1,P2` / `P1-P4`: truyền `--destroy-mode on-error` ở Chặng 1 để giữ ấm instance + `/workspace/cache_norm/`, dịch `C2` (`role_lines.json` + `audit_step4.py --strict`) gối đầu song song ngay khi từng phần xong `C1`, rồi gọi tiếp `--mode step5` ngay trên cùng GPU ấm đó theo dòng `[KEEP-GPU-ENDPOINT]` để ăn thẳng `[NVME-CACHE-HIT]` `0.0s`, chỉ đặt `--destroy-mode always` ở phần cuối cùng để hủy sạch về `0` GPU!)*
  - **Nếu GPU lỗi (SSH/NVENC/host treo):** Hủy ngay GPU lỗi (`vast_guard.destroy_instance`), ghi `Offer ID` + lỗi vào `vast_gpu_notes.md` (Blacklist), chọn máy khác chạy lại (tối đa 2 lần retry).
- **Chặng 2 (`0đ` GPU):** Vá VLM `low_conf` qua `step3_vsf_ocr.py --apply-vlm-fixes` (nếu có lỗi OCR rõ ràng).
  - **Kế thừa dữ liệu các phần trước:**
{continuity_block}
  - Dịch `--langs vi` bằng subagent `Model="inherit"` (nhất quán 100% tên nhân vật, `setting_era`, `pair_pronouns` với hồ sơ chung).
  - Chạy `{audit_cmd}` (`ERRORS: 0`) + Bước 4.5 `pronoun-auditor` (`Model="inherit"`).
- **Chặng 3 (`--mode step5 --langs vi`):** BẮT BUỘC ưu tiên **bất kỳ GPU `>= 2x NVENC` nào** trong trần `dph <= 0.20` (không nhất thiết `4070`: chấp nhận `4070 Ti / 4070S Ti / 4080 / 4080S / 4090 / RTX 4500–6000 Ada / L40 / L40S`) bằng lệnh `scripts/vast_guard.py find-gpu --min-disk 60 --min-dlperf 25 --prefer-dual-nvenc` *(chỉ fallback về `1x NVENC` khi thực sự không có máy `>= 2x NVENC` nào đạt trần giá)*; chạy `scripts/run_p1_p2_gpu.py --series {series_name} --parts {parts} --slug {slug} --mode step5 --langs vi --destroy-mode always` (mặc định Drive-First, giữ nguyên `--no-pull` nếu ổ `D:` còn `< 6 GB` trống; nếu GPU lỗi thì tự hủy + ghi Blacklist + đổi máy retry).
- **Chặng 4:** Chạy `scripts/audit_final_video.py projects/{series_name}/{parts} --strict`, chạy `scripts/youtube_trend_scan.py --days 7 --region VN` + `--topic` để xuất `youtube_vi.txt`, đồng bộ `youtube_seo/` + `subtitles/` + `03_buoc4...` + `HO_SO_NHAN_VAT.md` lên `gdrive:MT-Video/projects/{series_name}/`. Kiểm tra `vast_guard.list_instances()` = `[]`.
- Cuối cùng in `[STAGE:DONE]` và tóm tắt ngắn gọn đường dẫn thành phẩm.
""".strip()
