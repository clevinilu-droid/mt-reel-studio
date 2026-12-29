"""Sinh prompt chuẩn điều phối trọn bộ 4 chặng Review & Phê Bình Phim (Kênh 1 — MT Review, chuẩn YPP & Anti-CID v3.2), hỗ trợ cả đơn lẻ và cuốn chiếu đa phần."""
from __future__ import annotations

from pathlib import Path
import re

from tool.agy_prompt import _build_continuity_block
from tool.review_config import calc_review_target, expand_parts_spec


def build_review_prompt(
    *,
    series_name: str,
    parts: str = "P1",
    source_folder: str = "",
    review_dir_name: str = "",
    output_name: str = "",
    source_minutes: float = 0.0,
    duration_mode: str = "auto",
    custom_minutes: float = 10.0,
    vi_voice: str = "Ngọc Huyền",
    clone_ref_wav: str = "",
    bgm_mode: str = "auto",
    crop_y: int = 0,
    crop_top_h: int = 1800,
    workers: int = 0,
    max_dph: float = 0.20,
    keep_gpu: bool = False,
    auto_shutdown: bool = False,
    start_stage: str = "R1",
    stop_after_stage: str = "",
    merge_all: bool = False,
    auto_crop_detect: bool = True,
) -> str:
    st_start = (start_stage or "R1").strip().upper()
    if st_start not in ("R1", "R2", "R3", "R4"):
        st_start = "R1"
    st_stop = (stop_after_stage or "").strip().upper()
    if st_stop not in ("R1", "R2", "R3"):
        st_stop = ""

    parts_clean = (parts or "P1").strip() or "P1"
    parts_list = expand_parts_spec(parts_clean)
    is_multi = len(parts_list) >= 2
    p_tag = f"{parts_list[0]}_to_{parts_list[-1]}" if len(parts_list) > 4 else "_".join(parts_list)

    rev_dir = (review_dir_name or (f"REVIEW_FULL_{p_tag}" if is_multi else f"REVIEW_{p_tag}")).strip()
    base_slug = re.sub(r"^(?:K\d+_)?\d+_", "", series_name, flags=re.IGNORECASE)
    base_slug = re.sub(r"[^A-Za-z0-9]+", "", base_slug) or "Review"
    out_mp4_name = (
        output_name
        or (f"{base_slug}_{p_tag}_Review_Full.mp4" if is_multi else f"{base_slug}_{p_tag}_Review.mp4")
    ).strip()
    out_dir_rel = f"projects/{series_name}/{rev_dir}"

    dmode = (duration_mode or "auto").strip().lower()
    force_ratio = "1:4" if dmode == "ratio_1_4" else ("1:3" if dmode == "ratio_1_3" else "")
    calc = calc_review_target(source_minutes, force_ratio=force_ratio)
    eff_target_words = int(calc["target_words"] or 0)
    eff_target_segs = int(calc["target_segments"] or 0)
    if dmode == "test_5m":
        target_desc = "Chế độ Test nhanh 5 phút đầu (~5.0 phút · ~1,250–1,350 từ · ~55–62 câu đơn)"
        eff_target_words, eff_target_segs = 1300, 58
    elif dmode == "custom" and float(custom_minutes or 0.0) > 0:
        target_min = round(float(custom_minutes), 1)
        target_words = int(round(target_min * 60.0 * 4.5 * 0.93))
        target_segs = max(1, int(round(target_words / 21.0)))
        eff_target_words, eff_target_segs = target_words, target_segs
        target_desc = f"Chế độ Tùy chỉnh: {target_min} phút (~{target_words} từ · ~{target_segs} câu đơn)"
    elif force_ratio:
        if calc["source_minutes"] > 0:
            target_desc = (
                f"Ép cố định tỷ lệ {force_ratio} "
                f"(tổng phim gốc {calc['source_minutes']} phút -> mục tiêu {calc['target_minutes']} phút · "
                f"~{calc['target_words']} từ · ~{calc['target_segments']} câu đơn)"
            )
        else:
            target_desc = f"Ép cố định tỷ lệ {force_ratio} cho từng phần (thời lượng review = thời lượng phim gốc / {int(calc['divisor'])})"
    else:
        if calc["source_minutes"] > 0:
            target_desc = (
                f"Tự động theo tỷ lệ chuẩn {calc['ratio_label']} "
                f"(phim gốc {calc['source_minutes']} phút -> mục tiêu {calc['target_minutes']} phút · "
                f"~{calc['target_words']} từ · ~{calc['target_segments']} câu đơn)"
            )
        else:
            target_desc = (
                "Tự động đo thời lượng phim gốc ở R1 rồi áp đúng quy tắc cứng: "
                "dưới 3 tiếng (< 180 phút) dùng tỷ lệ 1:3; từ 3 tiếng trở lên (>= 180 phút) dùng tỷ lệ 1:4"
            )

    voice_arg = f'--clone-ref-wav "{clone_ref_wav}"' if clone_ref_wav.strip() else f'--vi-voice "{vi_voice}"'
    keep_flag = " --keep-gpu" if keep_gpu else ""
    shutdown_block = (
        'SAU KHI xác nhận `0` GPU Vast.ai đang chạy (`vast_guard.list_instances() == []`), QC xong & đồng bộ Drive đủ, chạy: `shutdown /s /t 30 /c "MT Review hoan tat"`.'
        if auto_shutdown
        else "KHÔNG tự tắt máy tính sau khi xong."
    )
    src_hint = f"- **Thư mục nguồn mới (nếu chưa chuẩn hóa):** `{source_folder}`\n" if source_folder.strip() else ""
    continuity_block, _ = _build_continuity_block(series_name, parts_list[0])
    crop_box_desc = "608x1080 (Full 1920px sạch đáy)" if int(crop_top_h) >= 1900 else "648x1080 (Cách 2 cắt dải AI đáy 1800px)"
    crop_auto_note = (
        " (mặc định tham chiếu; nếu `SERIES_BRIEF.md` chưa khóa sẵn thì **Bước 0** tự soi ảnh để chốt `1920` hay `1800`)"
        if auto_crop_detect
        else ""
    )
    start_block = (
        f"Bắt đầu từ **Chặng {st_start}**."
        if st_start == "R1"
        else f"**BẮT ĐẦU TRỰC TIẾP TỪ `{st_start}` (BỎ QUA các chặng trước `{st_start}`).** In ngay `[STAGE:{st_start}]` khi bắt đầu."
    )
    stop_stage_names = {"R1": "R2, R3, R4", "R2": "R3 (lồng tiếng TTS / render GPU), R4", "R3": "R4"}
    stop_banner = ""
    stop_bullet = ""
    stop_tail_rule = ""
    if st_stop:
        stop_banner = (
            f"\n- **KHÓA CỨNG ĐIỂM DỪNG (`stop_after_stage={st_stop}`):** CHỈ chạy đến hết **Chặng `{st_stop}`**. "
            f"**TUYỆT ĐỐI KHÔNG** chạy các chặng sau: `{stop_stage_names[st_stop]}`! "
            f"Sau khi hoàn tất `{st_stop}`, đồng bộ file nhẹ lên Google Drive, xác nhận `vast_guard.list_instances() == []`, "
            f"in báo cáo tóm tắt số liệu thực tế + `[STAGE:DONE]` rồi **DỪNG NGAY** chờ chủ kênh duyệt."
        )
        stop_bullet = f"- **Điểm dừng cứng:** `stop_after_stage={st_stop}` (CHỈ chạy đến hết `{st_stop}`, CẤM chạy `{stop_stage_names[st_stop]}`)."
        stop_tail_rule = (
            f"\n\n### DỪNG CỨNG SAU `{st_stop}` (`stop_after_stage={st_stop}`)\n"
            f"- Sau khi hoàn tất toàn bộ yêu cầu của **Chặng `{st_stop}`** "
            f"(với `R2`: đã xuất `review_script.json` + `bgm_plan.json` + pass `--dry-run-hud` + báo rõ tổng số từ, tổng số câu/segment, thời lượng ước tính), "
            f"đồng bộ các file nhẹ (`review_script.json`, `bgm_plan.json`, `clean_overlay_preview.png`, `HO_SO_NHAN_VAT.md`, `character_glossary.json`, `zh_hardsub_raw.srt`) lên `gdrive:MT-Video/projects/{series_name}/`.\n"
            f"- Kiểm tra bắt buộc `vast_guard.list_instances() == []` (`0` GPU đang chạy).\n"
            f"- **TUYỆT ĐỐI KHÔNG** thuê GPU cho `R3`, **KHÔNG** chạy TTS/lồng tiếng/render, **KHÔNG** chạy `R4` SEO/gộp file.\n"
            f"- In `[STAGE:DONE]` và dừng ngay chờ chủ kênh xem kịch bản duyệt sang `R3`."
        )

    long_r2_chunk_note = ""
    if eff_target_segs >= 450:
        n_chunks = 4 if eff_target_segs >= 800 else 3
        per_chunk = int(round(eff_target_segs / n_chunks))
        long_r2_chunk_note = (
            f"\n   - **Kịch bản dài (`~{eff_target_segs}` câu / `~{eff_target_words}` từ) — BẮT BUỘC chia khối viết nối tiếp (`{n_chunks}` phần):**\n"
            f"     - Chia mốc thời gian của `zh_hardsub_raw.srt` thành `{n_chunks}` đoạn tuần tự cân đều (mỗi đoạn `~{per_chunk}` câu đơn, ghi ra `{out_dir_rel}/_chunks/part_a.json .. part_{chr(96 + n_chunks)}.json`).\n"
            f"     - `part_a` mở đầu bằng Siêu Hook `20–30s` (nếu là `P1`) hoặc câu dẫn chuyển mượt nối tiếp cuối phần trước (nếu là `P2+`). Các đoạn tiếp theo nối mạch liền lạc, **TUYỆT ĐỐI không chồng lấn timestamp shot** ở ranh giới giữa các đoạn.\n"
            f"     - Có thể gọi song song `2–3` subagent `self` (`Model=\"inherit\"`) viết riêng từng `part_*.json` (mỗi subagent BẮT BUỘC tự trích bảng mốc thoại thực `zh_hardsub_raw.srt` trong khung `[T_start, T_end]` của chunk mình trước khi gắn `shots`, tuyệt đối cấm nội suy đều, chỉ ghi file chunk của mình) rồi gộp tuần tự thành `{out_dir_rel}/review_script.json` đạt **`90%–105%` mục tiêu `~{eff_target_words}` từ**.\n"
            f"     - Sau khi gộp xong, rà lại đồng bộ tên nhân vật/xưng hô, hậu kiểm **`12` điểm `text_vi ↔ zh_hardsub_raw.srt @ shots[0][0]`**, dọn hoặc giữ gọn `_chunks/` và chạy `--dry-run-hud` trên bản gộp `{out_dir_rel}/review_script.json`."
        )

    survey_step0_block = f"""BƯỚC 0 — TỰ ĐỘNG KHẢO SÁT FOLDER GỐC & CHỐT CẤU HÌNH TỐI ƯU (`0đ` GPU — CHẠY NGAY KHI NHẬN LỆNH):
1. **Ánh xạ & kiểm tra hiện trạng (Resume-safe):**
   - Thư mục nguồn đầu vào: `{source_folder or "(tìm theo tên/chữ Hán của dự án trong Download/)"}`.
   - Tự quét cấu trúc mùa/tập thực tế (`第1季..第N季` hoặc tập rời) khớp với `projects/{series_name}/P1..PN`, đồng thời kiểm tra các file đã có trên local & `gdrive:MT-Video/projects/{series_name}/` (`SERIES_BRIEF.md`, `HO_SO_NHAN_VAT.md`, `character_glossary.json`, `REVIEW_P1_TEST5M`, các phần đã xong R1/R2/R3) để kế thừa tối đa, KHÔNG làm lại từ đầu.
2. **Tự soi khung hình gốc chọn vùng Crop chuẩn (`ffmpeg` + `read_file`):**
   - Nếu `SERIES_BRIEF.md` chưa chốt cứng `crop_top_h`, trích nhanh `3–4` ảnh mẫu ngẫu nhiên (đầu, giữa, cuối từ thư mục gốc bằng `ffmpeg -ss 00:00:15 -i <sample.mp4> -vframes 1`) và mở xem bằng `read_file` vùng đáy (`y=1800..1920`):
     - Đáy sạch, không dính dải chữ *"Nội dung do AI tạo"* -> tự chốt **`--crop-top-h 1920`** (`608x1080`, giữ 100% hình).
     - Dính dải chữ/logo AI dưới đáy -> tự chốt **`--crop-top-h 1800`** (`648x1080`, cắt sạch dải AI đáy).
3. **Nghiên cứu thông tin phim & từ khóa SEO trước khi viết kịch bản:**
   - Nếu `SERIES_BRIEF.md` hoặc `HO_SO_NHAN_VAT.md` chưa đủ thông tin: dùng `search_web` và `scripts/youtube_trend_scan.py --mode review` / `scripts/yt_lookup.py` tra tên phim tiếng Việt, hệ thống nhân vật chuẩn, và từ khóa Hot Search YouTube để khóa nhất quán ngay từ đầu.
4. **Chốt tỷ lệ thời lượng & nhạc nền sạch:**
   - Kiểm tra/đo tổng thời lượng gốc (`source_minutes`), khóa tỷ lệ (`< 180 phút` -> **`1:3`**; `>= 180 phút` -> **`1:4`**, trừ khi user đã ép khác) và chọn `2–3` bản nhạc hợp tông nhất trong kho `10` bài `0% Content ID`."""

    self_healing_block = f"""CƠ CHẾ GIÁM SÁT & TỰ CHỮA LỖI GPU TOÀN TRÌNH (SELF-HEALING — KHÔNG HỎI NGƯỜI DÙNG):
- Ngay bước đầu tiên, LUÔN đọc: `projects/{series_name}/SERIES_BRIEF.md` (nếu có), `projects/{series_name}/HO_SO_NHAN_VAT.md`, `projects/{series_name}/character_glossary.json`, `docs/QUY_TRINH_REVIEW_PHIM_AI.md` và `vast_gpu_notes.md`.
- Mọi tác vụ thuê GPU (`scripts/run_review_batch_r1.py`, `scripts/run_review_gpu.py`) mặc định ưu tiên card desktop **`2x NVENC`** nhanh nhất (`vast_guard.py` lọc `net <= $0.004/GB`, `rel >= 0.98`, loại GPU laptop, chấm điểm theo tốc độ trước rồi chi phí hiệu dụng `eff_dph`); `run_review_gpu.py` chạy tách phiên `setsid` chống rớt SSH, OCR Review quét `5.0 fps`, render `h264_nvenc -preset p4` tự giới hạn worker theo VRAM (`4` với 12GB / `6` với 16GB+). Khi chạy nền đều đặt `NotificationTimeoutSeconds=600` để `agy` kiểm tra tiến độ thực tế qua `manage_task` kết hợp `vast_guard.list_instances()`.
- Nếu phát hiện BẤT KỲ GPU Vast.ai nào bị:
  (a) treo trạng thái `loading > 270s` chưa mở được SSH,
  (b) rớt kết nối SSH liên tục,
  (c) báo lỗi thiếu `libnvidia-encode.so.1` hoặc `CUDA unavailable`,
  (d) log đứng im không nhúc nhích `> 10 phút`,
  thì `agy` CHỦ ĐỘNG: hủy task bị kẹt -> gọi `vast_guard.destroy_instance(id)` xóa ngay máy lỗi -> ghi `Offer ID` vừa lỗi vào bảng **Danh Sách Đen (Blacklist)** trong `vast_gpu_notes.md` -> tự thuê GPU mới (`<= ${max_dph:.2f}/h`) chạy tiếp từ đúng phần đang dở (tuyệt đối không chạy lại những phần đã hoàn tất trên local/Drive)."""

    script_rules_block = f"""QUY TẮC VIẾT KỊCH BẢN & ÂM THANH CHUẨN v3 (`0% Content ID`):
- **Đồng bộ nhân vật, thực thể & cách xưng hô:**
{continuity_block}
  (Nếu `projects/{series_name}/SERIES_BRIEF.md` có quy định riêng về tỷ lệ, văn phong, Siêu Hook 30s, câu dẫn chuyển phần hoặc kết mở đón phần tiếp theo thì TUÂN THỦ 100%.)
- Văn phong `mình – anh em` hài hước, cà khịa mặn đời thực; rải `3–4` lần `"mấy ní"`, `1–2` lần `"các con vợ"` (CHỈ đặt sau giây `40` ở video đầu, `30s` đầu giữ sạch 100% cho quảng cáo), kèm câu cửa miệng dấu ấn cá nhân.
- **Tam Giác Vàng YouTube Search (`20 giây đầu` = `seg #1..#4`):** Bắt buộc lời thoại trong `20s` đầu đọc vang tự nhiên **cụm từ khóa tìm kiếm chính / tên gợi nhớ của bộ phim** để AI ASR YouTube đóng dấu chủ đề.
- **Khung Phê Bình vượt kiểm duyệt YPP `Sử dụng lại nội dung` (`60s đầu` – `40% Bình luận` – `60s cuối`):** Ngay sau Hook `15–20s` đầu (ở `P1` hoặc tập độc lập), phải có `2–3` câu đặt góc nhìn phân tích/phê bình sâu sắc hoặc hài hước đời thực của `MT Review` (không chỉ tóm tắt tình tiết khô); giữ xuyên suốt tỷ lệ `60% kể chọn lọc / 40% bình luận phản biện`; `60s` cuối tổng kết đánh giá điểm đắt giá hoặc phi lý của phần phim rồi đặt câu hỏi tranh luận. *(Validator tự cho phép duy nhất `1` cú nhảy từ Cold Open Hook quay về đầu phim trong `10` câu đầu.)*
- Thương hiệu đọc là **`MT Review`** (`render_review_video.py` tự chuyển thành `"Em Ti Rì viu"` khi tổng hợp giọng, giữ nguyên chữ đẹp `MT Review` trong `.vi.srt`).
- **Luật viết câu tự nhiên, liền hơi cho TTS:** Mỗi segment `<= 27` từ / `<= 135` ký tự (nên giữ nhịp `10–22` từ xen kẽ câu phản ứng ngắn & câu kể), **BẮT BUỘC đặt dấu phẩy `,` đúng ranh giới mệnh đề** cho mọi câu từ `15` từ trở lên (mỗi vế giữa các dấu phẩy dài `5–12` từ; cấm tuyệt đối viết câu `>= 18` từ không có dấu phẩy khiến TTS tự ngắt ngang giữa cụm từ), cấm dấu `; : —` giữa câu (cho phép tối đa `1` dấu ngắt câu ngắn `. ! ?` khi tách 1 câu cảm thán + 1 câu kể trong cùng segment; các số như 2.000 viết thành chữ). Đặt `pause_after_s` linh hoạt: `0.12–0.18s` cho mạch kể liền hơi (tự động ghép cụm 2 câu đọc liền mạch), `0.26–0.38s` khi chuyển cảnh/đổi ý.
- **Luật Hồi vs Phần:** CẤM TUYỆT ĐỐI viết các cụm *"Hồi 1, Hồi 2..."* hay *"Chương 1..."* vào lời đọc `text_vi`; trường `"chapter"` trong JSON chỉ làm nhãn ẩn chia mốc phân cảnh YouTube & gom nhạc. Khi chuyển giữa các phần (`P1 -> P2 -> ...`) thì BẮT BUỘC có câu dẫn chuyển phần mượt mà.
- **Luật khớp 1:1 timestamp & Chống Visual Content ID (4 lớp v3.2):** Mọi segment gắn `1–2` shot thực tế khớp chính xác cảnh đang kể (dựa theo bảng mốc thoại thực trong `zh_hardsub_raw.srt` & `grids/`), **CẤM TUYỆT ĐỐI rải `shots` bằng công thức cộng đều cơ học (`t_start + i * step`)** (`--dry-run-hud` chặn cứng `linear_step_windows`, `backtrack_jumps > 45s`, `huge_plot_gaps > 7 phút`, `timeline_end_shortfall < 88%`, `dead_zone_quotes < 80%`). **MỌI cặp shot (cả nội câu lẫn nối câu) BẮT BUỘC giãn cách `>= 4.0s`** (mục tiêu `6–15s`; `--dry-run-hud` chặn cứng `close_shot_gaps < 3.8s` và `dense_shot_chains` `< 4.6s × 3 shots / >= 11.5s`), mỗi cú cắt B-roll `<= 2.10s`, mọi `Highlight Quote` có cửa sổ shot `<= 6.0s` (khóa cứng `<= 6.5s`, nên chia `2` shot cách `>= 4.0s`; engine tự cắt nhỏ mọi đoạn `<= 2.15s`, đảo pha cục bộ, tốc độ `1.09–1.16x` và Ken Burns `9–15%` + nghiêng `±1.2°` + vignette mềm + lệch ấm/lạnh nhẹ). Kẹp `Highlight Quote` theo công thức Bánh Mì Kẹp (`90/10`).
- **Luật Hậu Kiểm Bắt Buộc sau R2 (tránh lỗi lệch hình kiểu `K1_021`):** Sau khi gộp xong các chunk `review_script.json`, bắt buộc trích kiểm tra **`12` điểm đều khắp phim `text_vi ↔ zh_hardsub_raw.srt @ shots[0][0]`** xác nhận 100% đúng tình tiết/nhân vật tại đúng giây đó rồi mới chạy `--dry-run-hud`.
- **Kho 10 nhạc nền sạch `0% Content ID` (chỉ chọn 2–3 bài hợp tông nhất cho mỗi phần, chạy khối lớn `>= 5 phút/bài`, crossfade `4.5s`):**
  `"chill"` (Morning), `"tension"` (Apprehensive at Best — đấu trí/bí ẩn), `"action"` (Rain Fuse — vượt khó/cảm xúc), `"emotional"` (Heartbreaking — bi thương sâu), `"comedy"` (Retro — cà khịa/phản đòn), `"fun"` (Local Elevator — hài vui nhộn), `"epic"` (Scipio Africanus — sử thi hào hùng/lật kèo), `"epic_modern"` (Orchestral Mission — hành động hiện đại), `"oriental"` (Former Kowloon Walled City site — cổ trang/dân quốc đàn nhị & piano), `"oriental_calm"` (Chinese Tea — cổ trang êm ái sáo trúc & đàn tranh). Có thể tạo `bgm_plan.json` riêng cho từng phần và truyền `--bgm-plan-json`."""

    if is_multi:
        parts_space = " ".join(parts_list)
        parts_comma = ",".join(parts_list)
        merge_step = (
            f'Chạy `scripts/merge_parts.py --review --series "{series_name}" --parts "{parts_comma}" --slug "{base_slug}" --upload-drive --sync-meta-only` '
            f'CHỈ SAU KHI cả {len(parts_list)} phần lẻ đã render & đạt QC xong xuôi — xuất bản Full lossless vào `{out_dir_rel}/{out_mp4_name}` + `.vi.srt` + `chapters.txt` và đồng bộ riêng file nhẹ (`.vi.srt`, `chapters.txt`, `youtube_review_vi.txt`, `merge_report.json`) lên Google Drive trong vài giây (giữ `.mp4` gộp trên `D:` để up tay Studio, KHÔNG upload ngược cục `8–16 GB` từ mạng nhà trừ khi `SERIES_BRIEF.md` yêu cầu rõ; TUYỆT ĐỐI GIỮ NGUYÊN toàn bộ thư mục/video `REVIEW_<P>` lẻ).'
            if merge_all
            else f'DỪNG ở bước hoàn tất & đồng bộ đủ {len(parts_list)} phần lẻ (`REVIEW_<P>`); KHÔNG chạy gộp ngay để người dùng tự kiểm tra từng phần rồi bấm **Gộp Review Full** trên giao diện làm bước sau cùng.'
        )
        merge_summary_line = (
            f"CHỈ chạy sau khi cả {len(parts_list)} phần lẻ đã xong & đạt QC -> `{out_dir_rel}/{out_mp4_name}`"
            if merge_all
            else f"TẮT tự gộp (dừng sau khi hoàn tất & đồng bộ đủ {len(parts_list)} phần lẻ để người dùng kiểm tra rồi bấm Gộp Full thủ công)"
        )
        part_isolation_block = f"""NGUYÊN TẮC TÁCH ĐỘC LẬP TỪNG PHẦN — BƯỚC GỘP LÀ BƯỚC CUỐI CÙNG (DỄ SỬA LẺ TỪNG PHẦN):
- TUYỆT ĐỐI KHÔNG gộp video gốc (`{parts_comma}`) trước khi làm và KHÔNG render gộp nhiều phần trong 1 lần chạy.
- Từng phần `P` (`{parts_comma}`) phải được tạo kịch bản, render, nghiệm thu QC và đồng bộ lên `gdrive:MT-Video/projects/{series_name}/REVIEW_<P>/` hoàn toàn độc lập.
- Nếu bất kỳ phần `<P>` nào lỗi QC (`AV_DIFF > 0.05s`, khoảng lặng `>= 4.5s`, thiếu shot, ngắt câu, sai xưng hô): sửa và render lại **CHỈ RIÊNG phần `<P>` đó** cho tới khi đạt QC trước khi sang bước gộp.
- TUYỆT ĐỐI KHÔNG xóa các thư mục/video lẻ `REVIEW_P1 .. REVIEW_P{len(parts_list)}` sau khi gộp, để nếu cần chỉnh sửa bất kỳ phần nào về sau chỉ cần render lại đúng 1 phần đó rồi gộp lại lossless trong ~15 giây (`0đ GPU`).
- **Ngoại lệ quản lý dung lượng ổ `D:` theo `SERIES_BRIEF.md`:** Nếu `SERIES_BRIEF.md` quy định chia nhiều đợt phát hành & dọn ổ `D:` (ví dụ Đợt A `P5–P8` → gộp → đối chiếu `rclone lsjson` xác nhận đủ 5 file `.mp4` khớp kích thước trên Drive → xóa riêng 5 `.mp4` đó trên ổ `D:`, GIỮ NGUYÊN toàn bộ `.json`, `.srt`, `.txt`, `.png` trên `D:` và giữ nguyên 100% trên Drive → rồi mới chạy Đợt B `P9–P12`), thì **TUÂN THỦ 100% `SERIES_BRIEF.md`** để ổ `D:` không bao giờ tràn dung lượng."""
        return f"""Bạn là Tổng đạo diễn & Điều phối tự động toàn trình cho **MT Review (`UC5MJ--587cNVpTbcAf0ykLw`)** tại `D:\\MT-Box\\MT-Video`.
Hãy tự động chạy **CUỐN CHIẾU 4 LÀN SONG SONG** cho nhiều phần phim dưới đây (tự kiểm soát từ đầu đến cuối, KHÔNG hỏi lại người dùng):
- **Dự án (`series`):** `{series_name}`
- **Danh sách phần (`{len(parts_list)}` phần):** `{parts_comma}`
{src_hint}- **Lưu trữ độc lập từng phần (BẮT BUỘC giữ nguyên 100%):** `projects/{series_name}/REVIEW_<P>/{base_slug}_<P>_Review.mp4` (`+ .vi.srt, review_script.json, bgm_plan.json`)
- **Bước gộp cuối cùng (`0đ` GPU, lossless):** {merge_summary_line}
- **Chỉ tiêu thời lượng:** {target_desc}
- **Khung hình:** `crop_y={crop_y}, crop_top_h={crop_top_h}` ({crop_box_desc}, `SAR 1:1`, `DAR 16:9`, giữ nguyên chữ Trung sắc nét, watermark `MT REVIEW` 15% trượt liên tục){crop_auto_note}
- **Giọng đọc:** {f'Voice Clone `{clone_ref_wav}`' if clone_ref_wav.strip() else f'Preset `{vi_voice}` (VieNeu-TTS v3 Turbo 1.00x)'}
- **Điểm bắt đầu:** {start_block}{stop_banner}
- **Sau khi xong:** {shutdown_block}
- **Khóa cứng `[BLOCKED-STUDIO-ONLY]` (`100% Human Studio Workflow`):** Tuyệt đối KHÔNG gọi bất kỳ API ghi nào lên YouTube (`videos.insert`, `videos.update`, `captions.insert`, `playlistItems.insert`, `thumbnails.set`). Chỉ đóng gói video + SEO + `MANUAL_STUDIO_UPLOAD.txt` trên local & Drive để chủ kênh tự tải lên trình duyệt YouTube Studio (`Private` → `Schedule`).

{survey_step0_block}

{self_healing_block}

{script_rules_block}

{part_isolation_block}

QUY TRÌNH CUỐN CHIẾU 4 LÀN SONG SONG (`[STAGE:R1]` → `[STAGE:R2]` → `[STAGE:R3]` → `[STAGE:R4]` → `[STAGE:DONE]`):

1. **Kiểm tra hiện trạng trước khi chạy (Resume-safe):**
   - Quét từng phần `P` trong `[{parts_comma}]`:
     - Phần nào ĐÃ có `projects/{series_name}/<P>/02_buoc3_hardsub_va_am_thanh/zh_hardsub_raw.srt` và `grids/` (ví dụ `P1` nếu đã làm trước) → **BỎ QUA R1** cho phần đó để dùng ngay!
     - Phần nào ĐÃ có `projects/{series_name}/REVIEW_<P>/review_script.json` + `clean_overlay_preview.png` → **BỎ QUA R2** cho phần đó và đưa ngay vào hàng đợi **Làn 4 (`GPU #2` R3)** chạy **song song ngay lập tức** với **Làn 2 (`GPU #1` R1)**!
     - Phần nào ĐÃ có `projects/{series_name}/REVIEW_<P>/*_Review.mp4` đạt chuẩn QC (`ffprobe 1920x1080`, `SAR=1:1`, khớp độ dài mục tiêu) → **BỎ QUA R2 & R3** cho phần đó!

2. **`[STAGE:R1]` — Làn 1 (Đóng gói `.tar` & Upload Drive) + Làn 2 (`GPU #1` OCR cuốn chiếu):**
   - Xác định thư mục nguồn trong `Download/` (theo `source_folder` nếu có, hoặc tự tìm theo cụm chữ Hán trong `{series_name}`).
   - Nếu các file `.tar` cho `missing_r1` ĐÃ có sẵn trên `gdrive:MT-Video/Download/{series_name}/`, bỏ qua `pack_upload_seasons.py` và chạy thẳng `run_review_batch_r1.py` ngay trên **GPU #1**; nếu chưa có thì chạy nền **Làn 1**:
     `.venv\\Scripts\\python.exe -u scripts\\pack_upload_seasons.py --download-dir "<download_dir>" --series "{series_name}" --start <first_missing_num> --end <last_missing_num> --skip-existing`
   - Ngay khi phần thiếu đầu tiên đã có `.tar` trên `gdrive:MT-Video/Download/{series_name}/` (hoặc chạy ngay nếu đã có sẵn), chạy nền **Làn 2 (`NotificationTimeoutSeconds=600`)**:
     `.venv\\Scripts\\python.exe -u scripts\\run_review_batch_r1.py --series "{series_name}" --parts <missing_r1_space> --max-dph {max_dph} --wait-drive-tar 1800 --destroy-mode always`
   - Luôn đặt lịch `schedule` định kỳ (`300–600s`) kiểm tra log & `vast_guard.list_instances()` để `agy` không bị treo chờ thụ động trong lúc GPU #1 đang chạy nền.

3. **`[STAGE:R2]` — Làn 3 (Viết kịch bản cuốn chiếu song song qua Fan-out `2–3` subagent `self`):**
   - **Tối ưu chống đói việc cho `GPU #2` (`R3`):** Làm `P1` trước để khóa cứng `HO_SO_NHAN_VAT.md` & `character_glossary.json`. Ngay sau khi `P1` xong Glossary và Làn 2 (`R1`) đã bóc xong nhiều phần tiếp theo, **gọi song song `2–3` subagent `self` (`Model="inherit"`)** viết đồng thời `review_script.json` + `bgm_plan.json` + `--dry-run-hud` vào từng thư mục độc lập `projects/{series_name}/REVIEW_<P>/` (mỗi subagent chỉ ghi riêng thư mục của phần mình, trả danh sách nhân vật/địa danh mới về Tổng đạo diễn gộp tuần tự vào `HO_SO_NHAN_VAT.md` & `character_glossary.json`; sau khi các phần liền kề xong, rà khớp câu dẫn chuyển phần `~10s` trước khi đưa vào hàng đợi `R3` để `GPU #2` luôn chạy 1 mạch không bị hủy `180s`).
   - Với MỖI phần `P` ngay khi đã có `zh_hardsub_raw.srt` + `grids/`:
     - Subagent **`self`** đọc `SERIES_BRIEF.md`, `HO_SO_NHAN_VAT.md`, `character_glossary.json`, toàn bộ `zh_hardsub_raw.srt` và `grids/` của phần `P`.
     - Nếu là `P1` và đã có `projects/{series_name}/REVIEW_P1_TEST5M/review_script.json`, phải **kế thừa nguyên vẹn toàn bộ các câu mở đầu đã duyệt đó** (giữ nguyên Siêu Hook 30s đầu & đoạn mở mạch) rồi viết nối tiếp từ mốc timestamp cuối của bản test đến hết `P1`!
     - Từ `P2` trở đi: KHÔNG chào đầu hay tạm biệt lặp lại, nhưng **BẮT BUỘC mở đầu bằng 1 câu dẫn chuyển phần mượt mà** nối tiếp diễn biến cuối phần trước. Phần cuối cùng làm theo đúng chỉ dẫn trong `SERIES_BRIEF.md` (nếu `P12` chưa hết truyện mà đang ra `P13` thì kết mở đón `Phần 13`).
     - Subagent tạo `projects/{series_name}/REVIEW_<P>/review_script.json` + `bgm_plan.json`, và chạy bắt buộc:
       `.venv\\Scripts\\python.exe scripts\\render_review_video.py --script-json "projects/{series_name}/REVIEW_<P>/review_script.json" --watermark "branding/MT_Review_Watermark.png" --crop-y {crop_y} --crop-top-h {crop_top_h} --out-dir "projects/{series_name}/REVIEW_<P>" --dry-run-hud`
     - Chỉ công nhận phần `P` đạt R2 khi `close_shot_gaps == []`, `long_highlight_segs == []`, `dense_shot_chains == []`, `short_coverage_segs == []` và `meta_act_ref_segs == []`.

4. **`[STAGE:R3]` — Làn 4 (`GPU #2` Render cuốn chiếu song song + Tự kiểm tra QC):**
   - Hễ có ít nhất 1 phần đã pass R2 + có `source_norm.mp4` trên Drive (kể cả khi **GPU #1** vẫn đang chạy R1 các phần sau — đảm bảo tối đa `2` GPU song song, mỗi GPU `<= ${max_dph:.2f}/h`), chạy ngay trên **GPU #2**:
     - **Ưu tiên dùng `scripts/run_review_batch_r3.py`** chạy liền **1 GPU `2x NVENC`** cho trọn cả đợt nhiều phần khi dung lượng ổ `D:` cho phép (tự bật **Làn 3.5 gối đầu** tiền tổng hợp `gemini-3.8-flash-tts` đa luồng cho `P(k+1)` ngay lúc GPU render `P(k)`, và tự dự phòng chuyển trọn phần sang `VieNeu-TTS Ngọc Huyền` khi cạn quota RPD Gemini):
       `.venv\\Scripts\\python.exe -u scripts\\run_review_batch_r3.py --series "{series_name}" --parts <batch_parts_space> --slug "{base_slug}" --crop-y {crop_y} --crop-top-h {crop_top_h} --workers {workers} --max-dph {max_dph} --vi-voice "{vi_voice}" --tts-engine gemini --gemini-voice auto --tts-fallback vieneu --idle-keep-max-sec 180`
     - Nếu dùng `scripts/run_review_gpu.py` cho phần lẻ (`NotificationTimeoutSeconds=600`, mặc định `--tts-engine gemini --gemini-voice auto` luân phiên 3 giọng nữ `Sulafat / Despina / Aoede` tổng hợp local `0đ` GPU trước khi thuê máy Vast):
       `.venv\\Scripts\\python.exe -u scripts\\run_review_gpu.py --drive-source "gdrive:MT-Video/projects/{series_name}/<P>/00_buoc1_chuan_hoa/source_norm.mp4" --drive-out "gdrive:MT-Video/projects/{series_name}/REVIEW_<P>" --script-json "projects/{series_name}/REVIEW_<P>/review_script.json" --bgm-plan-json "projects/{series_name}/REVIEW_<P>/bgm_plan.json" --local-out "projects/{series_name}/REVIEW_<P>" --name "{base_slug}_<P>_Review.mp4" --bgm-dir "branding/bgm" --bgm-mode "{bgm_mode}" --watermark "branding/MT_Review_Watermark.png" --crop-y {crop_y} --crop-top-h {crop_top_h} --workers {workers} --max-dph {max_dph} --tts-engine gemini --gemini-voice auto {voice_arg}{keep_flag}`
   - *(Nếu phần kế tiếp ĐÃ xong R2 sẵn trên đĩa thì truyền `--keep-gpu` để giữ GPU #2 render nối luôn phần kế tiếp qua `--reuse-instance`, tránh tốn thời gian cài lại môi trường; nếu chưa có phần kế tiếp chờ sẵn thì KHÔNG truyền `--keep-gpu` để tự hủy GPU ngay!)*
   - Khi mỗi phần render xong: chạy nhanh `ffprobe` (`1920x1080, SAR 1:1, DAR 16:9, AV_DIFF <= 0.05s`), `silencedetect (-35dB, d=4.5) == NONE`, **và kiểm tra RGB chống xanh nền** trên `2` khung mẫu (`t=30s`, `t=600s`: vùng cánh phải `x=1370:` phải có `G - R < 15`).

5. **`[STAGE:R4]` — Xác nhận đủ từng phần lẻ đạt QC, Ghép Full Lossless (bước sau cùng) & Tạo SEO:**
   - Kiểm tra chắc chắn TOÀN BỘ `{len(parts_list)}` file lẻ `projects/{series_name}/REVIEW_<P>/{base_slug}_<P>_Review.mp4` (`{parts_space}`) đều đã tồn tại trên local/Drive và đạt QC (hoặc từng đợt theo quy định của `SERIES_BRIEF.md`).
   - Khi đủ phần của đợt (hoặc toàn bộ `{len(parts_list)}` phần) đã hoàn tất & đạt QC:
     - Nếu `SERIES_BRIEF.md` quy định tách gộp theo nhiều đợt (ví dụ `REVIEW_FULL_P5_P6_P7_P8` và `REVIEW_FULL_P9_P10_P11_P12`) thì chạy `scripts/merge_parts.py --review` + tạo `youtube_review_vi.txt` riêng theo chuẩn SEO người thật (`0` icon/emoji, `0` dấu `—`, `0` bullet `•`, `0` `#Hashtags` rác, `0` chữ `AI`/`Phim AI`/`Thuyết minh`/`MT Reel`) cho từng đợt đúng như `SERIES_BRIEF.md` (kèm dọn `.mp4` Đợt A sau khi khớp Drive nếu cần); nếu không tách đợt thì thực hiện: {merge_step} *(Lưu ý chống chặn chùm với phim `>= 6` phần của nhà phát hành mới: ưu tiên chia **`3–4` phần/video (`1h45–2h45`)** hoặc test `Private/Unlisted` quét sạch bản quyền từng đợt trước khi gộp mega-video `5+` tiếng.)*
     - **Bắt buộc khảo sát Hot Search & đóng gói tay `100% Human Studio Workflow` (`seo_survey.json` + `MANUAL_STUDIO_UPLOAD.txt`):**
       1. Chạy `.venv\\Scripts\\python.exe scripts\\youtube_apply_review_meta.py survey --queries "<3-6 cụm tên phim Việt/Hán + vũ khí/tình tiết cốt lõi + ngách>" --out "{out_dir_rel if merge_all else f'projects/{series_name}'}/seo_survey.json"` để quét YouTube Autocomplete VN + Top đối thủ + toàn bộ tiêu đề cũ trên kênh.
       2. Viết `{out_dir_rel if merge_all else f'projects/{series_name}'}/youtube_review_vi.txt` theo chuẩn **Mô tả người thật 2–3 câu gài kèo** (`2 dòng đầu` chứa tự nhiên cụm từ khóa Search, bỏ ngỏ kèo tranh luận **không lộ kết cục cuối**, **CẤM** dấu `—`, bullet `•`, icon/emoji, chữ `AI`/`Phim AI`/`Thuyết minh`/`MT Reel`, **CẤM** chùm `#Hashtags` rác; mốc chương ngắn gọn không lộ kết; ghi credit Kevin MacLeod CC BY 4.0 nếu có dùng `Morning`/`Heartbreaking`; thêm mục `PINNED COMMENT:` gài kèo ở cuối file).
       3. Chạy bắt buộc `.venv\\Scripts\\python.exe scripts\\youtube_apply_review_meta.py package --seo-file "{out_dir_rel if merge_all else f'projects/{series_name}'}/youtube_review_vi.txt"` để kiểm định cứng (`rc=0`) và xuất **`MANUAL_STUDIO_UPLOAD.txt`** cho chủ kênh tự tải lên trình duyệt YouTube Studio ở chế độ **`Riêng tư (Private)`**, bật `Test & Compare` tối đa 3 Thumbnail, gắn `.vi.srt`, Playlist, End Screen và `Schedule` `11:00` hoặc `18:00` giờ VN (giãn cách `>= 24h`). Tuyệt đối **KHÔNG** gọi API ghi (`videos.update` / `captions.insert` / `playlistItems.insert` / `thumbnails.set`).
     - Đồng bộ `SERIES_BRIEF.md`, `HO_SO_NHAN_VAT.md`, `character_glossary.json`, `youtube_review_vi.txt`, `MANUAL_STUDIO_UPLOAD.txt` lên `gdrive:MT-Video/projects/{series_name}/`.
     - Chạy kiểm tra cuối cùng bắt buộc `vast_guard.list_instances() == []` (trừ khi user yêu cầu giữ GPU).
   - In `[STAGE:DONE]` và tóm tắt đường dẫn từng phần lẻ + file gộp Full (nếu bật gộp).{stop_tail_rule}
""".strip()

    return f"""Bạn là Tổng đạo diễn & sản xuất video **Review & Phê Bình Phim (MT Review — Chuẩn YPP & Anti-CID v3.2, kênh `UC5MJ--587cNVpTbcAf0ykLw`)** tại `D:\\MT-Box\\MT-Video`.
Hãy tự động thực hiện trọn quy trình Review (KHÔNG hỏi lại người dùng) cho dự án:
- **Dự án (`series`):** `{series_name}`
- **Phần (`parts`):** `{parts_clean}`
{src_hint}- **Thư mục đầu ra Review:** `{out_dir_rel}`
- **Tên file thành phẩm:** `{out_mp4_name}`
- **Chỉ tiêu thời lượng:** {target_desc}
- **Khung hình:** `crop_y={crop_y}, crop_top_h={crop_top_h}` ({crop_box_desc}, `SAR 1:1`, `DAR 16:9`, giữ nguyên chữ Trung sắc nét, watermark `MT REVIEW` 15% trượt liên tục){crop_auto_note}
- **Giọng đọc:** {f'Voice Clone `{clone_ref_wav}`' if clone_ref_wav.strip() else f'Preset `{vi_voice}` (VieNeu-TTS v3 Turbo 1.00x)'}
- **Điểm bắt đầu:** {start_block}{stop_banner}
- **Sau khi xong:** {shutdown_block}
- **Khóa cứng `[BLOCKED-STUDIO-ONLY]` (`100% Human Studio Workflow`):** Tuyệt đối KHÔNG gọi bất kỳ API ghi nào lên YouTube (`videos.insert`, `videos.update`, `captions.insert`, `playlistItems.insert`, `thumbnails.set`); chỉ xuất video + `MANUAL_STUDIO_UPLOAD.txt` lên local + Drive để chủ kênh tự đăng tay trên YouTube Studio (`Private` → `Schedule`).

QUY TẮC BẮT BUỘC KHI CHẠY:
{stop_bullet + chr(10) if stop_bullet else ""}- Luôn in rõ mốc `[STAGE:R1]`, `[STAGE:R2]`, `[STAGE:R3]`, `[STAGE:R4]`, `[STAGE:DONE]` để giao diện web theo dõi chính xác.
- Tuyệt đối tuân thủ quy tắc tỷ lệ thời lượng (trừ khi user ép tỷ lệ hoặc chọn Test 5m / Tùy chỉnh):
  - Tổng phim gốc **dưới 3 tiếng (`< 180 phút`)** → tỷ lệ Review **`1:3`**.
  - Tổng phim gốc **từ 3 tiếng trở lên (`>= 180 phút`)** → tỷ lệ Review **`1:4`**.

{survey_step0_block}

{self_healing_block}

{script_rules_block}

CHI TIẾT 4 CHẶNG:
1. **`[STAGE:R1]` — Chuẩn bị nguồn & Transcript (Tái sử dụng script chung):**
   - Kiểm tra xem `projects/{series_name}/{parts_clean}/` (hoặc trên `gdrive:MT-Video/projects/{series_name}/`) đã có sẵn `source_norm.mp4`, `zh_hardsub_raw.srt` / `hardsub_events.json`, và `grids/` chưa.
   - Nếu ĐÃ CÓ: dùng trực tiếp (`0đ` GPU), đo tổng thời lượng `source_minutes` từ `source_norm.mp4` hoặc `norm_report.json`.
   - Nếu CHƯA CÓ: đóng `.tar` nếu nhiều tập rồi chạy `scripts/run_review_batch_r1.py --series "{series_name}" --parts {parts_clean} --max-dph {max_dph} --destroy-mode always` (`NotificationTimeoutSeconds=600`, bỏ qua hoàn toàn tách âm BandIt).

2. **`[STAGE:R2]` — Viết Kịch bản `review_script.json` & Dry-run (`0đ` GPU):**
   - **Nếu đang sửa/chạy lẻ 1 phần `{parts_clean}` thuộc bộ nhiều phần (từ `P2` trở lên hoặc `projects/{series_name}/` đã có sẵn `REVIEW_P*` khác):**
     - Bắt buộc đọc `SERIES_BRIEF.md`, `HO_SO_NHAN_VAT.md`, `character_glossary.json` và phần cuối `review_script.json` của phần liền trước (nếu có) để nối tiếp mạch truyện mượt mà bằng 1 câu dẫn chuyển phần, đồng bộ 100% cách xưng hô, KHÔNG chào đầu như tập 1.
     - Xuất thành phẩm RIÊNG vào `{out_dir_rel}/{out_mp4_name}` và **TUYỆT ĐỐI KHÔNG tự ghi đè `REVIEW_FULL_*`** (sau khi xong, người dùng chỉ cần bấm `🎬 Gộp Review Full (Bước cuối)` trên giao diện để gộp lại lossless trong ~15s).
   - Đọc toàn bộ thoại `vi.srt` / `zh_hardsub_raw.srt` và đối chiếu `grids/grid_*.jpg` để viết `{out_dir_rel}/review_script.json` đúng chuẩn v3 (nếu là `P1` mở đầu bằng Hook 20–30s cháy nhất, kể liền mạch không nhắc Hồi 1/2/3, khớp 1:1 timestamp, câu đơn 14–25 từ, `<= 27` từ / `135` ký tự, 0 dấu ngắt giữa câu). Có thể xuất thêm `{out_dir_rel}/bgm_plan.json` nếu muốn cố định lộ trình nhạc.{long_r2_chunk_note}
   - Chạy kiểm định khô bắt buộc:
     `.venv\\Scripts\\python.exe scripts\\render_review_video.py --script-json {out_dir_rel}/review_script.json --watermark branding/MT_Review_Watermark.png --crop-y {crop_y} --crop-top-h {crop_top_h} --out-dir {out_dir_rel} --dry-run-hud`
   - Xác nhận `close_shot_gaps == []`, `long_highlight_segs == []`, `dense_shot_chains == []`, `short_coverage_segs == []`, `meta_act_ref_segs == []` và thời lượng ước tính khớp mục tiêu.{stop_tail_rule if st_stop == "R2" else ""}

3. **`[STAGE:R3]` — Tiền tổng hợp `gemini-3.8-flash-tts` local (`0đ` GPU) + Thuê GPU Vast.ai (`<= ${max_dph:.2f}/h`) & Render chuẩn (`1920x1080`):**
   - Chạy `scripts/run_review_gpu.py` (`NotificationTimeoutSeconds=600`, mặc định `--tts-engine gemini --gemini-voice auto` tự luân phiên 3 giọng nữ `Sulafat / Despina / Aoede` trên máy Windows trước khi thuê Vast.ai, kèm `--bgm-plan-json {out_dir_rel}/bgm_plan.json` nếu file tồn tại):
     `.venv\\Scripts\\python.exe -u scripts\\run_review_gpu.py --drive-source "gdrive:MT-Video/projects/{series_name}/{parts_clean}/00_buoc1_chuan_hoa/source_norm.mp4" --drive-out "gdrive:MT-Video/{out_dir_rel}" --script-json {out_dir_rel}/review_script.json --local-out {out_dir_rel} --name "{out_mp4_name}" --bgm-dir branding/bgm --bgm-mode "{bgm_mode}" --watermark branding/MT_Review_Watermark.png --crop-y {crop_y} --crop-top-h {crop_top_h} --workers {workers} --max-dph {max_dph} --tts-engine gemini --gemini-voice auto {voice_arg}{keep_flag}`

4. **`[STAGE:R4]` — Nghiệm thu QC, Viết SEO & Dual-Sync Drive:**
   - Kiểm tra `{out_dir_rel}/{out_mp4_name}`: `ffprobe` (`1920x1080, SAR=1:1, DAR=16:9, AV_DIFF <= 0.05s`), `silencedetect (-35dB, d=4.5)` = `NONE`, trích `3` khung PNG kiểm tra hình ảnh & vị trí watermark.
   - **Bắt buộc khảo sát Hot Search & đóng gói tay `100% Human Studio Workflow` (`seo_survey.json` + `MANUAL_STUDIO_UPLOAD.txt`):**
     1. Chạy `.venv\\Scripts\\python.exe scripts\\youtube_apply_review_meta.py survey --queries "<3-6 cụm tên phim Việt/Hán + vũ khí/tình tiết cốt lõi + ngách>" --out "{out_dir_rel}/seo_survey.json"` để quét YouTube Autocomplete VN + Top đối thủ + toàn bộ tiêu đề cũ trên kênh.
     2. Viết `{out_dir_rel}/youtube_review_vi.txt` theo chuẩn **Mô tả người thật 2–3 câu gài kèo** (`2 dòng đầu` chứa tự nhiên cụm từ khóa Search, bỏ ngỏ kèo tranh luận **không lộ kết cục cuối**, **CẤM** dấu `—`, bullet `•`, icon/emoji, chữ `AI`/`Phim AI`/`Thuyết minh`/`MT Reel`, **CẤM** chùm `#Hashtags` rác; mốc chương ngắn gọn không lộ kết; ghi credit Kevin MacLeod CC BY 4.0 nếu dùng `Morning`/`Heartbreaking`; thêm mục `PINNED COMMENT:` gài kèo ở cuối file).
     3. Chạy bắt buộc `.venv\\Scripts\\python.exe scripts\\youtube_apply_review_meta.py package --seo-file "{out_dir_rel}/youtube_review_vi.txt"` để kiểm định cứng (`rc=0`) và xuất **`MANUAL_STUDIO_UPLOAD.txt`** cho chủ kênh tự tải lên trình duyệt YouTube Studio ở chế độ **`Riêng tư (Private)`**, bật `Test & Compare` tối đa 3 Thumbnail, gắn `.vi.srt`, Playlist, End Screen và `Schedule` `11:00` hoặc `18:00` giờ VN (giãn cách `>= 24h`). Tuyệt đối **KHÔNG** gọi API ghi (`videos.update` / `captions.insert` / `playlistItems.insert` / `thumbnails.set`).
   - Đồng bộ toàn bộ `review_script.json`, `youtube_review_vi.txt`, `MANUAL_STUDIO_UPLOAD.txt`, `review_report.json` lên `gdrive:MT-Video/{out_dir_rel}/`.
   - Kiểm tra `vast_guard.list_instances()` = `[]` (trừ khi người dùng bật `--keep-gpu`).
   - In `[STAGE:DONE]` và tóm tắt ngắn gọn đường dẫn thành phẩm.
""".strip()
