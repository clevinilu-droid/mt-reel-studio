"""Script CLI hợp nhất cắt & render video dọc 9:16 cho YouTube Shorts, TikTok & Facebook Reels.

Thay thế cut_shorts.py, cut_tiktok.py và render_tiktok_9x16.py:
- Tự nhận diện nguồn 9:16 (dọc) hoặc 16:9 (ngang, tự làm mờ nền tốc độ cao, giữ 100% nét khung chính).
- Hỗ trợ "1 Cảnh -> 2 Bản Xuất" (--targets both):
    + YouTube Shorts (32-42s): Cold-Open giây 0.0s, cắt lửng cao trào, sạch từ nhạy cảm, không thanh CTA đỏ.
    + TikTok + Facebook Reels (50-85s, <90s): hỗ trợ ghép --hook-start/--hook-end (3-5s) lên đầu.
- Hỗ trợ render Full tập (--targets full / --mode full) với [BANNER-GUARD] tự gắn/gỡ chữ FULL.
- Hỗ trợ --batch-json để chạy hàng loạt nhiều clip mà không sửa code.
- Hỗ trợ encoder phần cứng (auto: h264_nvenc -> h264_qsv Intel Iris Xe -> libx264 fast) + bỏ -loop 1.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

SENSITIVE_KEYWORDS = (
    "chết",
    "giết",
    "tự tử",
    "máu me",
    "đầu thai",
    "hiếp",
    "ma túy",
    "xác chết",
)

DEFAULT_FONT_CANDIDATES = (
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\segoeui.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def pick_font_path(preferred: Path | None = None) -> Path:
    if preferred and preferred.is_file():
        return preferred
    for cand in DEFAULT_FONT_CANDIDATES:
        p = Path(cand)
        if p.is_file():
            return p
    raise FileNotFoundError("Không tìm thấy font TTF hợp lệ trên hệ thống.")


def probe_video(video_path: Path) -> dict[str, Any]:
    """Đọc kích thước thực (sau rotation) và thời lượng từ ffprobe."""
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:stream_tags=rotate:format=duration",
            "-show_entries",
            "stream_side_data=rotation",
            "-of",
            "json",
            str(video_path),
        ],
        text=True,
        encoding="utf-8",
    )
    data = json.loads(out)
    stream = (data.get("streams") or [{}])[0]
    w = int(stream.get("width") or 1080)
    h = int(stream.get("height") or 1920)
    rot = stream.get("tags", {}).get("rotate")
    if rot is None:
        for sd in stream.get("side_data_list") or []:
            if "rotation" in sd:
                rot = sd["rotation"]
                break
    if rot is not None and abs(int(float(rot))) in (90, 270):
        w, h = h, w
    dur = float((data.get("format") or {}).get("duration") or 0.0)
    return {"width": w, "height": h, "duration": dur, "is_landscape": w > h}


def detect_encoder(choice: str = "auto") -> tuple[str, list[str], str]:
    """Chọn encoder nhanh nhất khả dụng (trả về tên, flags encode, pix_fmt)."""
    qsv_args = [
        "-c:v", "h264_qsv",
        "-preset", "medium",
        "-global_quality", "18",
        "-b:v", "6500k",
        "-maxrate", "9500k",
        "-bufsize", "13000k",
    ]
    nvenc_args = [
        "-c:v", "h264_nvenc",
        "-preset", "p5",
        "-rc", "vbr",
        "-cq", "18",
        "-b:v", "6500k",
        "-maxrate", "9500k",
    ]
    x264_args = [
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "16",
        "-profile:v", "high",
        "-level", "4.2",
    ]

    if choice == "nvenc":
        return "h264_nvenc", nvenc_args, "yuv420p"
    if choice == "qsv":
        return "h264_qsv", qsv_args, "nv12"
    if choice == "x264":
        return "libx264", x264_args, "yuv420p"

    # Auto probe encoder thật sự chạy được
    for name, args, pix in (
        ("h264_nvenc", nvenc_args, "yuv420p"),
        ("h264_qsv", qsv_args, "nv12"),
    ):
        probe = subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=black:s=128x128:r=30:d=0.1",
                *args, "-pix_fmt", pix, "-f", "null", "-",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if probe.returncode == 0:
            return name, args, pix

    return "libx264", x264_args, "yuv420p"


def parse_srt(srt_path: Path) -> list[tuple[float, float, str]]:
    txt = srt_path.read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\r?\n\s*\r?\n", txt.strip())
    out: list[tuple[float, float, str]] = []

    def to_sec(ts: str) -> float:
        h, m, s = ts.strip().replace(",", ".").split(":")
        return int(h) * 3600 + int(m) * 60 + float(s)

    for b in blocks:
        lines = [ln.strip() for ln in b.splitlines() if ln.strip()]
        if len(lines) >= 3 and "-->" in lines[1]:
            a, c = lines[1].split("-->", 1)
            body = " ".join(lines[2:]).replace("{", "(").replace("}", ")")
            out.append((to_sec(a), to_sec(c), body))
    return out


def fmt_ass_ts(sec: float) -> str:
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = sec % 60
    cs = min(99, int(round((s - int(s)) * 100)))
    return f"{h}:{m:02d}:{int(s):02d}.{cs:02d}"


def _collect_ass_events(
    srt_items: list[tuple[float, float, str]],
    start: float,
    end: float,
    offset: float,
    speed: float,
) -> list[str]:
    events: list[str] = []
    for ts_a, ts_c, txt in srt_items:
        if ts_c <= start or ts_a >= end:
            continue
        sa = max(0.0, ts_a - start) / speed + offset
        sc = min(end - start, ts_c - start) / speed + offset
        if sc - sa < 0.12:
            continue
        events.append(f"Dialogue: 0,{fmt_ass_ts(sa)},{fmt_ass_ts(sc)},Default,,0,0,0,,{txt}")
    return events


def build_ass_file(
    srt_items: list[tuple[float, float, str]],
    out_ass: Path,
    start: float,
    end: float,
    hook_start: float | None = None,
    hook_end: float | None = None,
    speed: float = 1.0,
    fontsize: int = 58,
    margin_v: int = 430,
) -> None:
    events: list[str] = []
    offset = 0.0
    if hook_start is not None and hook_end is not None and hook_end > hook_start:
        events.extend(_collect_ass_events(srt_items, hook_start, hook_end, 0.0, speed))
        offset = (hook_end - hook_start) / speed
    events.extend(_collect_ass_events(srt_items, start, end, offset, speed))

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 1

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,{fontsize},&H0000F2FF,&H000000FF,&H00000000,&H99000000,-1,0,0,0,100,100,0,0,1,5,2,2,60,60,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    out_ass.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def apply_banner_guard(title1: str, mode: str, dur: float, out_name: str) -> str:
    """Ép hậu tố FULL đúng chuẩn cho tập Full vs trích đoạn ngắn."""
    out_low = out_name.lower()
    if mode == "full":
        is_full = True
    elif mode == "excerpt":
        is_full = False
    else:
        is_full = ("full" in out_low) or ("reel_9x16" in out_low) or (dur >= 120.0)

    t1 = re.sub(r"\s+", " ", title1.strip())
    if is_full:
        if not re.search(r"\b(FULL|TRỌN\s*BỘ)\s*$", t1, flags=re.IGNORECASE):
            t1 = f"{t1} FULL"
    else:
        t1 = re.sub(r"\s+\bFULL\b\s*$", "", t1, flags=re.IGNORECASE).strip()
    return t1


def check_sensitive_text(texts: list[str], allow_sensitive: bool) -> None:
    joined = " | ".join(texts).lower()
    hits = [kw for kw in SENSITIVE_KEYWORDS if re.search(rf"\b{re.escape(kw)}\b", joined)]
    if hits:
        msg = f"Phát hiện từ nhạy cảm dễ làm Shorts bị bóp 0 view: {', '.join(hits)}"
        if not allow_sensitive:
            raise ValueError(f"{msg}. Hãy đổi chữ mềm hơn hoặc truyền --allow-sensitive nếu cố ý.")
        print(f"[WARN] {msg}", flush=True)


def build_banner_png(
    out_png: Path,
    title1: str,
    title2: str,
    font_path: Path,
    is_landscape: bool,
) -> None:
    """Vẽ Hook Banner gọn nét với _fit_font (không thanh CTA đỏ đáy)."""
    img = Image.new("RGBA", (1080, 1920), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    def _fit_font(text: str, base_sz: int, min_sz: int, max_w: int = 930) -> ImageFont.FreeTypeFont:
        sz = base_sz
        while sz >= min_sz:
            f = ImageFont.truetype(str(font_path), sz)
            bb = draw.textbbox((0, 0), text, font=f)
            if (bb[2] - bb[0]) <= max_w:
                return f
            sz -= 2
        return ImageFont.truetype(str(font_path), min_sz)

    y_top, y_bot = (345, 505) if is_landscape else (110, 265)
    draw.rounded_rectangle(
        [40, y_top, 1040, y_bot],
        radius=22,
        fill=(10, 14, 24, 222),
        outline=(255, 215, 0, 245),
        width=4,
    )

    lines = [ln.strip() for ln in (title1, title2) if ln and ln.strip()]
    if len(lines) == 1:
        f1 = _fit_font(lines[0], 46, 24)
        bb = draw.textbbox((0, 0), lines[0], font=f1)
        y_mid = (y_top + y_bot) // 2 - (bb[3] - bb[1]) // 2 - bb[1]
        draw.text(((1080 - (bb[2] - bb[0])) // 2, y_mid), lines[0], font=f1, fill=(255, 230, 60, 255))
    elif len(lines) >= 2:
        f1 = _fit_font(lines[0], 46, 24)
        f2 = _fit_font(lines[1], 34, 20)
        b1 = draw.textbbox((0, 0), lines[0], font=f1)
        b2 = draw.textbbox((0, 0), lines[1], font=f2)
        y1 = y_top + 22 - b1[1]
        y2 = y_top + 86 - b2[1]
        draw.text(((1080 - (b1[2] - b1[0])) // 2, y1), lines[0], font=f1, fill=(255, 230, 60, 255))
        draw.text(((1080 - (b2[2] - b2[0])) // 2, y2), lines[1], font=f2, fill=(255, 255, 255, 255))

    img.save(out_png)


def _ff_esc(path: Path) -> str:
    return str(path).replace("\\", "/").replace(":", "\\:")


_DUAL_NVENC_TOKENS = (
    "4070 TI", "4070S TI", "4070TI", "4080", "4090",
    "4500 ADA", "5000 ADA", "6000 ADA", "PRO 4500", "PRO 5000", "PRO 6000", "L40",
)


def _is_dual_nvenc() -> bool:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True, timeout=4, stderr=subprocess.DEVNULL,
        ).upper()
        return any(tok in out for tok in _DUAL_NVENC_TOKENS)
    except Exception:
        return False


def _render_chunk_ffmpeg(
    video: Path,
    srt_items: list[tuple[float, float, str]],
    png_path: Path,
    out_chunk: Path,
    tmp_dir: Path,
    chunk_idx: int,
    c_start: float,
    c_end: float,
    font_path: Path,
    vid_info: dict[str, Any],
    enc_args: list[str],
    pix_fmt: str,
    use_fs: int,
    use_mv: int,
    audio_path: Path | None = None,
    speed: float = 1.0,
    anti_id: bool = False,
    cuda_decode: bool = False,
) -> None:
    is_landscape = vid_info["is_landscape"]
    dur = max(0.1, c_end - c_start)
    ass_path = tmp_dir / f"sub_{chunk_idx:02d}.ass"
    build_ass_file(
        srt_items=srt_items,
        out_ass=ass_path,
        start=c_start,
        end=c_end,
        speed=speed,
        fontsize=use_fs,
        margin_v=use_mv,
    )
    hw = ["-hwaccel", "cuda"] if cuda_decode else []
    inputs: list[str] = [*hw, "-ss", f"{c_start:.3f}", "-t", f"{dur:.3f}", "-i", str(video)]
    if audio_path is not None:
        inputs.extend(["-ss", f"{c_start:.3f}", "-t", f"{dur:.3f}", "-i", str(audio_path)])
        inputs.extend(["-i", str(png_path)])
        png_idx = 2
        a_in = "1:a:0"
    else:
        inputs.extend(["-i", str(png_path)])
        png_idx = 1
        a_in = "0:a:0"

    v_ops: list[str] = []
    if anti_id:
        v_ops.append("hflip,scale=iw*1.08:ih*1.08:flags=lanczos,crop=iw/1.08:ih/1.08,eq=contrast=1.04:brightness=0.015:saturation=1.08")
    if abs(speed - 1.0) > 1e-3:
        v_ops.append(f"setpts=PTS/{speed:.5f}")
        a_chain = f"[{a_in}]atempo={speed:.5f}[aout];"
        a_map = "[aout]"
    else:
        a_chain = ""
        a_map = a_in

    v_prep = (",".join(v_ops) if v_ops else "null")
    if is_landscape:
        frame_chain = (
            f"[0:v]{v_prep},split[bg][fg];"
            "[bg]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=6:2,scale=1080:1920:flags=bilinear,eq=brightness=-0.15[blurred];"
            "[fg]scale=1080:608:flags=lanczos[main];"
            "[blurred][main]overlay=0:656[vcanvas];"
        )
    else:
        scale_part = "" if (vid_info["width"] == 1080 and vid_info["height"] == 1920) else ",scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
        frame_chain = f"[0:v]{v_prep}{scale_part}[vcanvas];"

    ass_esc = _ff_esc(ass_path)
    fdir_esc = _ff_esc(font_path.parent)
    fc = (
        f"{a_chain}{frame_chain}"
        f"[vcanvas]ass='{ass_esc}':fontsdir='{fdir_esc}'[vsub];"
        f"[vsub][{png_idx}:v]overlay=0:0:eof_action=repeat,cas=0.25,format={pix_fmt}[vout]"
    )
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        *inputs,
        "-filter_complex", fc,
        "-map", "[vout]", "-map", a_map,
        *enc_args,
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-video_track_timescale", "30000",
        "-avoid_negative_ts", "make_zero",
        str(out_chunk),
    ]
    subprocess.run(cmd, check=True)


def render_clip(
    video: Path,
    srt_items: list[tuple[float, float, str]],
    out_mp4: Path,
    title1: str,
    title2: str,
    start: float,
    end: float,
    font_path: Path,
    vid_info: dict[str, Any],
    enc_name: str,
    enc_args: list[str],
    pix_fmt: str,
    audio_path: Path | None = None,
    hook_start: float | None = None,
    hook_end: float | None = None,
    mode: str = "auto",
    speed: float = 1.0,
    anti_id: bool = False,
    fontsize: int | None = None,
    margin_v: int | None = None,
    allow_sensitive: bool = False,
) -> None:
    is_landscape = vid_info["is_landscape"]
    body_dur = max(0.1, end - start)
    hook_dur = max(0.0, (hook_end - hook_start)) if (hook_start is not None and hook_end is not None and hook_end > hook_start) else 0.0
    total_out_dur = (body_dur + hook_dur) / speed

    final_t1 = apply_banner_guard(title1, mode, total_out_dur, out_mp4.stem)
    check_sensitive_text([final_t1, title2], allow_sensitive=allow_sensitive)

    use_fs = fontsize if fontsize is not None else (46 if is_landscape else 58)
    use_mv = margin_v if margin_v is not None else (560 if is_landscape else 430)

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        ass_path = tmp_dir / "sub.ass"
        png_path = tmp_dir / "banner.png"

        build_ass_file(
            srt_items=srt_items,
            out_ass=ass_path,
            start=start,
            end=end,
            hook_start=hook_start,
            hook_end=hook_end,
            speed=speed,
            fontsize=use_fs,
            margin_v=use_mv,
        )
        build_banner_png(png_path, final_t1, title2, font_path, is_landscape=is_landscape)

        inputs: list[str] = []
        if hook_dur > 0:
            if audio_path is None:
                inputs.extend(["-ss", f"{hook_start:.3f}", "-t", f"{hook_dur:.3f}", "-i", str(video)])
                inputs.extend(["-ss", f"{start:.3f}", "-t", f"{body_dur:.3f}", "-i", str(video)])
                inputs.extend(["-i", str(png_path)])
                png_idx = 2
                prep_chain = (
                    "[0:v]setpts=PTS-STARTPTS[vh];[0:a:0]asetpts=PTS-STARTPTS[ah];"
                    "[1:v]setpts=PTS-STARTPTS[vb];[1:a:0]asetpts=PTS-STARTPTS[ab];"
                    "[vh][ah][vb][ab]concat=n=2:v=1:a=1[vsrc][asrc];"
                )
            else:
                inputs.extend(["-ss", f"{hook_start:.3f}", "-t", f"{hook_dur:.3f}", "-i", str(video)])
                inputs.extend(["-ss", f"{hook_start:.3f}", "-t", f"{hook_dur:.3f}", "-i", str(audio_path)])
                inputs.extend(["-ss", f"{start:.3f}", "-t", f"{body_dur:.3f}", "-i", str(video)])
                inputs.extend(["-ss", f"{start:.3f}", "-t", f"{body_dur:.3f}", "-i", str(audio_path)])
                inputs.extend(["-i", str(png_path)])
                png_idx = 4
                prep_chain = (
                    "[0:v]setpts=PTS-STARTPTS[vh];[1:a:0]asetpts=PTS-STARTPTS[ah];"
                    "[2:v]setpts=PTS-STARTPTS[vb];[3:a:0]asetpts=PTS-STARTPTS[ab];"
                    "[vh][ah][vb][ab]concat=n=2:v=1:a=1[vsrc][asrc];"
                )
            a_in = "[asrc]"
        else:
            seek_args = ["-ss", f"{start:.3f}", "-t", f"{body_dur:.3f}"] if (start > 0 or end < vid_info["duration"] - 0.5) else []
            inputs.extend([*seek_args, "-i", str(video)])
            if audio_path is not None:
                inputs.extend([*seek_args, "-i", str(audio_path)])
                inputs.extend(["-i", str(png_path)])
                png_idx = 2
                a_in = "1:a:0"
            else:
                inputs.extend(["-i", str(png_path)])
                png_idx = 1
                a_in = "0:a:0"
            prep_chain = "[0:v]null[vsrc];"

        # Biến đổi hình chống Content ID (an toàn cho cả 9:16 và 16:9) hoặc chuẩn hóa khung
        v_ops: list[str] = []
        if anti_id:
            v_ops.append("hflip,scale=iw*1.08:ih*1.08:flags=lanczos,crop=iw/1.08:ih/1.08,eq=contrast=1.04:brightness=0.015:saturation=1.08")
        if abs(speed - 1.0) > 1e-3:
            v_ops.append(f"setpts=PTS/{speed:.5f}")
            a_chain = f"[{a_in.strip('[]')}]atempo={speed:.5f}[aout];"
            a_map = "[aout]"
        else:
            a_chain = ""
            a_map = a_in

        v_prep = (",".join(v_ops) if v_ops else "null")
        if is_landscape:
            # 16:9 -> nền blur hạ độ phân giải trước để render nhanh 5-8x + khung chính 1080x608 nét 100%
            frame_chain = (
                f"[vsrc]{v_prep},split[bg][fg];"
                "[bg]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=6:2,scale=1080:1920:flags=bilinear,eq=brightness=-0.15[blurred];"
                "[fg]scale=1080:608:flags=lanczos[main];"
                "[blurred][main]overlay=0:656[vcanvas];"
            )
        else:
            scale_part = "" if (vid_info["width"] == 1080 and vid_info["height"] == 1920) else ",scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920"
            frame_chain = f"[vsrc]{v_prep}{scale_part}[vcanvas];"

        ass_esc = _ff_esc(ass_path)
        fdir_esc = _ff_esc(font_path.parent)
        fc = (
            f"{prep_chain}{a_chain}{frame_chain}"
            f"[vcanvas]ass='{ass_esc}':fontsdir='{fdir_esc}'[vsub];"
            f"[vsub][{png_idx}:v]overlay=0:0:eof_action=repeat,cas=0.25,format={pix_fmt}[vout]"
        )

        cmd = [
            "ffmpeg", "-y", "-v", "error",
            *inputs,
            "-filter_complex", fc,
            "-map", "[vout]", "-map", a_map,
            *enc_args,
            "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        # Tự động phân luồng: clip ngắn (<5 phút) giữ 1 luồng CPU filter;
        # video dài (>=5 phút) dùng NVENC sẽ chạy song song 3-4 chunk + decode CUDA
        if enc_name == "h264_nvenc" and body_dur >= 300.0 and hook_dur <= 0:
            from concurrent.futures import ThreadPoolExecutor

            dual = _is_dual_nvenc()
            workers = 4 if dual else 3
            seg = body_dur / workers
            # Chuẩn nén gọn cho video dọc dài (>= 5 phút): ~3.5-4 GB cho phim 4h+ thay vì ~12 GB
            compact_enc_args = [
                "-c:v", "h264_nvenc",
                "-preset", "p5",
                "-rc", "vbr",
                "-cq", "24",
                "-b:v", "2000k",
                "-maxrate", "3000k",
                "-bufsize", "6000k",
            ]
            print(
                f"[CUT-VERTICAL-GPU-PARALLEL] {out_mp4.name} | {total_out_dur:.1f}s | "
                f"{workers} chunks (dual_nvenc={dual}, cuda_decode=True, compact_2000k) | {enc_name}",
                flush=True,
            )
            chunks: list[Path] = [tmp_dir / f"chunk_{i:02d}.mp4" for i in range(workers)]
            tasks = [
                (i, start + i * seg, (end if i == workers - 1 else start + (i + 1) * seg), chunks[i])
                for i in range(workers)
            ]

            def _run_c(t: tuple[int, float, float, Path]) -> None:
                ci, cs, ce, cp = t
                print(f"  [CHUNK {ci+1}/{workers}] {cs:.1f}s -> {ce:.1f}s", flush=True)
                _render_chunk_ffmpeg(
                    video=video, srt_items=srt_items, png_path=png_path, out_chunk=cp,
                    tmp_dir=tmp_dir, chunk_idx=ci, c_start=cs, c_end=ce,
                    font_path=font_path, vid_info=vid_info, enc_args=compact_enc_args, pix_fmt=pix_fmt,
                    use_fs=use_fs, use_mv=use_mv, audio_path=audio_path,
                    speed=speed, anti_id=anti_id, cuda_decode=True,
                )

            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(_run_c, tasks))

            concat_txt = tmp_dir / "concat.txt"
            concat_txt.write_text(
                "\n".join(f"file '{c.resolve().as_posix()}'" for c in chunks),
                encoding="utf-8",
            )
            subprocess.run([
                "ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0",
                "-i", str(concat_txt), "-c", "copy", "-movflags", "+faststart", str(out_mp4),
            ], check=True)
            print(f"[OK] {out_mp4} ({out_mp4.stat().st_size / 1024 / 1024:.2f} MiB)", flush=True)
            return

        print(
            f"[CUT-VERTICAL-CPU] {out_mp4.name} | {total_out_dur:.1f}s | {'16:9->9:16' if is_landscape else '9:16'} | {enc_name}",
            flush=True,
        )
        subprocess.run(cmd, check=True)
        print(f"[OK] {out_mp4} ({out_mp4.stat().st_size / 1024 / 1024:.2f} MiB)", flush=True)


def run_job(job: dict[str, Any], enc_name: str, enc_args: list[str], pix_fmt: str, font_path: Path) -> None:
    video = Path(job["video"])
    srt = Path(job["srt"])
    if not video.is_file():
        raise FileNotFoundError(f"Không tìm thấy video: {video}")
    if not srt.is_file():
        raise FileNotFoundError(f"Không tìm thấy phụ đề: {srt}")

    vid_info = probe_video(video)
    srt_items = parse_srt(srt)
    audio_path = Path(job["audio"]) if job.get("audio") else None

    start = float(job.get("start") or 0.0)
    end = float(job.get("end") or vid_info["duration"])
    targets = job.get("targets", "tiktok")
    out_dir = Path(job.get("out_dir") or (video.parent / "vertical_out"))
    clip_id = job.get("id") or video.stem
    title1 = str(job["title1"])
    title2 = str(job.get("title2") or "")
    speed = float(job.get("speed") or 1.0)
    anti_id = bool(job.get("anti_id", False))
    allow_sensitive = bool(job.get("allow_sensitive", False))

    if targets in ("both", "short"):
        s_start = float(job.get("short_start") if job.get("short_start") is not None else start)
        if job.get("short_end") is not None:
            s_end = float(job["short_end"])
        elif targets == "short":
            s_end = end
        else:
            s_end = min(end, s_start + 38.0)

        s_dur = int(round((s_end - s_start) / speed))
        if s_dur >= 60:
            raise ValueError(f"Short '{clip_id}' dài {s_dur}s >= 60s! Chuẩn Shorts tối ưu là 32-42s (<60s).")
        short_out = Path(job["out"]) if (job.get("out") and targets == "short") else (out_dir / f"{clip_id}_Short_{s_dur}s.mp4")
        render_clip(
            video=video,
            srt_items=srt_items,
            out_mp4=short_out,
            title1=job.get("short_title1") or title1,
            title2=job.get("short_title2") or title2,
            start=s_start,
            end=s_end,
            font_path=font_path,
            vid_info=vid_info,
            enc_name=enc_name,
            enc_args=enc_args,
            pix_fmt=pix_fmt,
            audio_path=audio_path,
            mode="excerpt",
            speed=speed,
            anti_id=anti_id,
            fontsize=job.get("fontsize"),
            margin_v=job.get("margin_v"),
            allow_sensitive=allow_sensitive,
        )

    if targets in ("both", "tiktok", "full"):
        hook_start = float(job["hook_start"]) if job.get("hook_start") is not None else None
        hook_end = float(job["hook_end"]) if job.get("hook_end") is not None else None
        hook_dur = (hook_end - hook_start) if (hook_start is not None and hook_end is not None and hook_end > hook_start) else 0.0
        t_dur = int(round(((end - start) + hook_dur) / speed))
        mode = "full" if targets == "full" else job.get("mode", "auto")
        if targets in ("both", "tiktok") and t_dur > 90 and mode != "full":
            print(f"[WARN] Clip TikTok/Reels '{clip_id}' dài {t_dur}s > 90s (vượt giới hạn FB Reels 90s).", flush=True)

        if job.get("out") and targets in ("tiktok", "full"):
            tk_out = Path(job["out"])
        elif targets == "full":
            tk_out = out_dir / f"{clip_id}_Full_9x16.mp4"
        else:
            tk_out = out_dir / f"{clip_id}_TikTokReels_{t_dur}s.mp4"

        render_clip(
            video=video,
            srt_items=srt_items,
            out_mp4=tk_out,
            title1=title1,
            title2=title2,
            start=start,
            end=end,
            font_path=font_path,
            vid_info=vid_info,
            enc_name=enc_name,
            enc_args=enc_args,
            pix_fmt=pix_fmt,
            audio_path=audio_path,
            hook_start=hook_start,
            hook_end=hook_end,
            mode=mode,
            speed=speed,
            anti_id=anti_id,
            fontsize=job.get("fontsize"),
            margin_v=job.get("margin_v"),
            allow_sensitive=allow_sensitive,
        )


def main() -> int:
    ap = argparse.ArgumentParser(description="CLI hợp nhất cắt/render video dọc 9:16 (Shorts + TikTok + FB Reels).")
    ap.add_argument("--batch-json", type=Path, help="File JSON chứa danh sách các job để cắt hàng loạt")
    ap.add_argument("--video", type=Path, help="Video nguồn (.mp4, tự nhận diện 9:16 hoặc 16:9)")
    ap.add_argument("--srt", type=Path, help="Phụ đề Tiếng Việt (.srt)")
    ap.add_argument("--audio", type=Path, default=None, help="Audio thuyết minh rời (.m4a/.wav) nếu video chưa có tiếng")
    ap.add_argument("--out-dir", type=Path, default=None, help="Thư mục lưu đầu ra (khi dùng --targets both hoặc đặt tên tự động)")
    ap.add_argument("--out", type=Path, default=None, help="Đường dẫn file .mp4 đầu ra cụ thể (khi chỉ xuất 1 bản)")
    ap.add_argument("--id", default="", help="Tên gốc file output (VD: 017_VuonRau_Tap01)")
    ap.add_argument("--targets", choices=["both", "short", "tiktok", "full"], default="both", help="'both'=xuất cả Short (32-42s) + TikTok/Reels (50-85s); 'full'=xuất trọn tập")
    ap.add_argument("--mode", choices=["auto", "full", "excerpt"], default="auto", help="Điều khiển [BANNER-GUARD] gắn chữ FULL")
    ap.add_argument("--start", type=float, default=None, help="Giây bắt đầu cảnh chính")
    ap.add_argument("--end", type=float, default=None, help="Giây kết thúc cảnh chính")
    ap.add_argument("--short-start", type=float, default=None, help="Giây bắt đầu bản Short (mặc định = --start)")
    ap.add_argument("--short-end", type=float, default=None, help="Giây kết thúc bản Short (mặc định = --start + 38s)")
    ap.add_argument("--hook-start", type=float, default=None, help="Giây bắt đầu đoạn hook 3-5s ghép lên đầu TikTok/Reels")
    ap.add_argument("--hook-end", type=float, default=None, help="Giây kết thúc đoạn hook 3-5s ghép lên đầu TikTok/Reels")
    ap.add_argument("--title1", default="", help="Dòng 1 vàng trên Hook Banner")
    ap.add_argument("--title2", default="", help="Dòng 2 trắng trên Hook Banner")
    ap.add_argument("--short-title1", default="", help="Dòng 1 riêng cho bản Short (nếu khác TikTok/Reels)")
    ap.add_argument("--short-title2", default="", help="Dòng 2 riêng cho bản Short (nếu khác TikTok/Reels)")
    ap.add_argument("--speed", type=float, default=1.0, help="Tốc độ phát (VD: 1.03)")
    ap.add_argument("--anti-id", action="store_true", help="Bật lật ngang + zoom 8%% + chỉnh nhẹ màu")
    ap.add_argument("--fontsize", type=int, default=None, help="Ép cỡ chữ phụ đề ASS")
    ap.add_argument("--margin-v", type=int, default=None, help="Ép MarginV phụ đề ASS")
    ap.add_argument("--font", type=Path, default=None, help="Đường dẫn font TTF tùy chọn")
    ap.add_argument("--encoder", choices=["auto", "qsv", "nvenc", "x264"], default="auto", help="Bộ mã hóa H.264")
    ap.add_argument("--allow-sensitive", action="store_true", help="Cho phép từ nhạy cảm trên Banner (không khuyến khích cho Shorts)")
    args = ap.parse_args()

    font_path = pick_font_path(args.font)
    enc_name, enc_args, pix_fmt = detect_encoder(args.encoder)
    print(f"[ENV] Encoder={enc_name} | Font={font_path.name}", flush=True)

    if args.batch_json:
        jobs = json.loads(args.batch_json.read_text(encoding="utf-8-sig"))
        if not isinstance(jobs, list):
            raise ValueError("--batch-json phải chứa một mảng JSON các job.")
        for job in jobs:
            run_job(job, enc_name, enc_args, pix_fmt, font_path)
        return 0

    if not args.video or not args.srt or not args.title1:
        ap.error("Cần truyền --batch-json HOẶC đủ (--video, --srt, --title1).")

    job = {
        "video": str(args.video),
        "srt": str(args.srt),
        "audio": str(args.audio) if args.audio else None,
        "out_dir": str(args.out_dir) if args.out_dir else None,
        "out": str(args.out) if args.out else None,
        "id": args.id or args.video.stem,
        "targets": args.targets,
        "mode": args.mode,
        "start": args.start,
        "end": args.end,
        "short_start": args.short_start,
        "short_end": args.short_end,
        "hook_start": args.hook_start,
        "hook_end": args.hook_end,
        "title1": args.title1,
        "title2": args.title2,
        "short_title1": args.short_title1 or None,
        "short_title2": args.short_title2 or None,
        "speed": args.speed,
        "anti_id": args.anti_id,
        "fontsize": args.fontsize,
        "margin_v": args.margin_v,
        "allow_sensitive": args.allow_sensitive,
    }
    run_job(job, enc_name, enc_args, pix_fmt, font_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
