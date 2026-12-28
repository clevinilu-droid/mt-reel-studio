"""Điều phối chạy cuốn chiếu R3 (TTS Ngọc Huyền + Render 16:9) trên 1 GPU Vast.ai 2x NVENC giữ ấm qua nhiều phần."""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

from vast_guard import destroy_instance

ROOT = Path(__file__).resolve().parent.parent
_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _spawn_bg_pull(drive_out: str, local_out: Path, name: str) -> subprocess.Popen:
    """Chạy nền ẩn quá trình kéo MP4 từ Drive về Local để GPU nhảy ngay sang phần kế tiếp."""
    code = (
        "import sys; from pathlib import Path; "
        f"sys.path.insert(0, {repr(str(ROOT / 'scripts'))}); "
        "from run_review_gpu import _pull_from_drive; "
        f"_pull_from_drive({repr(drive_out)}, Path({repr(str(local_out))}), {repr(name)})"
    )
    return subprocess.Popen([sys.executable, "-u", "-c", code], cwd=str(ROOT), creationflags=_NO_WIN)


def _spawn_bg_pre_tts(
    rdir: Path,
    drive_out: str,
    out_name: str,
    bgm_mode: str,
    gemini_voice: str,
    batch_segs: int,
) -> subprocess.Popen:
    """Làn 3.5 gối đầu: tiền tổng hợp Gemini 3.8 TTS local + đẩy Drive cho phần kế tiếp lúc GPU đang render."""
    stem = Path(out_name).stem
    bgm_plan = rdir / "bgm_plan.json"
    code = (
        "import subprocess, sys; from pathlib import Path; "
        f"root = Path({repr(str(ROOT))}); rdir = Path({repr(str(rdir))}); "
        f"cmd = [sys.executable, '-u', str(root / 'scripts' / 'render_review_video.py'), "
        f"'--script-json', str(rdir / 'review_script.json'), '--out-dir', str(rdir), "
        f"'--name', {repr(out_name)}, '--bgm-dir', str(root / 'branding' / 'bgm'), "
        f"'--bgm-mode', {repr(bgm_mode)}, '--tts-engine', 'gemini', "
        f"'--gemini-voice', {repr(gemini_voice)}, '--gemini-batch-segs', {repr(str(int(batch_segs)))}, '--tts-only']; "
        f"bp = Path({repr(str(bgm_plan))}); "
        "cmd += (['--bgm-plan-json', str(bp)] if bp.is_file() else []); "
        "r = subprocess.run(cmd, cwd=str(root), creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)); "
        "sys.exit(0) if r.returncode == 42 else None; "
        "sys.exit(r.returncode) if r.returncode != 0 else None; "
        f"subprocess.run(['rclone', 'copy', str(rdir), {repr(drive_out)}, "
        f"'--include', '{stem}.vi.m4a', '--include', '{stem}.vi.srt', '--include', '{stem}.voice.m4a', "
        "'--include', 'tts_only_report.json', '--transfers', '4', '--drive-chunk-size', '64M', '--retries', '5'], "
        "check=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))"
    )
    print(f"[LOOKAHEAD-PRE-TTS] Starting background Gemini TTS for {rdir.name} ({out_name}) ...", flush=True)
    return subprocess.Popen([sys.executable, "-u", "-c", code], cwd=str(ROOT), creationflags=_NO_WIN)


def _part_ready(sdir: Path, series: str, pt: str) -> bool:
    rdir = sdir / f"REVIEW_{pt}"
    if not (rdir / "review_script.json").is_file() or not (rdir / "clean_overlay_preview.png").is_file():
        return False
    try:
        res = subprocess.run(
            ["rclone", "lsf", f"gdrive:MT-Video/projects/{series}/{pt}/00_buoc1_chuan_hoa/source_norm.mp4"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=25,
            creationflags=_NO_WIN,
        )
        return res.returncode == 0 and "source_norm.mp4" in (res.stdout or "")
    except Exception:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="Chạy cuốn chiếu R3 nhiều phần trên 1 GPU 2x NVENC giữ ấm")
    ap.add_argument("--series", required=True)
    ap.add_argument("--parts", nargs="+", default=["P1", "P2", "P3", "P4"])
    ap.add_argument("--slug", required=True)
    ap.add_argument("--crop-y", type=int, default=0)
    ap.add_argument("--crop-top-h", type=int, default=1920)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--render-backend", choices=["auto", "cuda_zerocopy", "ffmpeg"], default="auto")
    ap.add_argument("--docker-image", default="")
    ap.add_argument("--max-dph", type=float, default=0.20)
    ap.add_argument("--vi-voice", default="Ngọc Huyền")
    ap.add_argument("--tts-engine", choices=["gemini", "vieneu"], default="gemini")
    ap.add_argument("--gemini-voice", default="auto")
    ap.add_argument("--gemini-batch-segs", type=int, default=15)
    ap.add_argument("--tts-fallback", choices=["vieneu", "error"], default="vieneu")
    ap.add_argument("--bgm-mode", default="auto")
    ap.add_argument("--idle-keep-max-sec", type=int, default=180)
    ap.add_argument("--reuse-instance", type=int, default=0)
    ap.add_argument("--host", default="")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--alt-host", default="")
    ap.add_argument("--alt-port", type=int, default=0)
    ap.add_argument("--max-cut-s", type=float, default=2.10)
    ap.add_argument("--no-anti-cid", action="store_true")
    args = ap.parse_args()

    sdir = ROOT / "projects" / args.series
    inst_id = int(args.reuse_instance or 0)
    host = str(args.host or "")
    port = int(args.port or 0)
    alt_host = str(args.alt_host or "")
    alt_port = int(args.alt_port or 0)
    bg_pulls: list[tuple[str, Path, subprocess.Popen]] = []
    pre_tts_proc: tuple[str, subprocess.Popen] | None = None

    try:
        for idx, pt in enumerate(args.parts):
            rdir = sdir / f"REVIEW_{pt}"
            out_name = f"{args.slug}_{pt}_Review.mp4"
            out_mp4 = rdir / out_name
            if out_mp4.is_file() and out_mp4.stat().st_size > 5_000_000:
                print(f"[BATCH-R3-SKIP] {pt} already done: {out_mp4}", flush=True)
                continue

            if pre_tts_proc is not None and pre_tts_proc[0] == pt:
                if pre_tts_proc[1].poll() is None:
                    print(f"[LOOKAHEAD-PRE-TTS] Waiting for {pt} local TTS to finish ...", flush=True)
                pre_tts_proc[1].wait()
                pre_tts_proc = None

            t_wait = time.time()
            while not _part_ready(sdir, args.series, pt):
                waited = int(time.time() - t_wait)
                if inst_id and waited >= args.idle_keep_max_sec:
                    print(f"[BATCH-R3-IDLE-DESTROY] {pt} not ready after {waited}s -> destroying idle GPU #{inst_id} to save cost", flush=True)
                    destroy_instance(inst_id)
                    inst_id, host, port, alt_host, alt_port = 0, "", 0, "", 0
                if waited > 5400:
                    raise TimeoutError(f"Timeout waiting for {pt} R1/R2 readiness after {waited}s")
                print(f"[BATCH-R3-WAIT] Waiting for {pt} (R2 script + Drive source_norm.mp4)... ({waited}s)", flush=True)
                time.sleep(10)

            any_remaining = any(
                not ((sdir / f"REVIEW_{np}" / f"{args.slug}_{np}_Review.mp4").is_file()
                     and (sdir / f"REVIEW_{np}" / f"{args.slug}_{np}_Review.mp4").stat().st_size > 5_000_000)
                for np in args.parts[idx + 1:]
            )
            keep_gpu = bool(any_remaining)

            cmd = [
                sys.executable, "-u", str(ROOT / "scripts" / "run_review_gpu.py"),
                "--drive-source", f"gdrive:MT-Video/projects/{args.series}/{pt}/00_buoc1_chuan_hoa/source_norm.mp4",
                "--drive-out", f"gdrive:MT-Video/projects/{args.series}/REVIEW_{pt}",
                "--script-json", str(rdir / "review_script.json"),
                "--local-out", str(rdir),
                "--name", out_name,
                "--vi-voice", args.vi_voice,
                "--tts-engine", args.tts_engine,
                "--gemini-voice", args.gemini_voice,
                "--gemini-batch-segs", str(int(args.gemini_batch_segs)),
                "--tts-fallback", args.tts_fallback,
                "--bgm-dir", str(ROOT / "branding" / "bgm"),
                "--bgm-mode", args.bgm_mode,
                "--watermark", str(ROOT / "branding" / "MT_Review_Watermark.png"),
                "--crop-y", str(int(args.crop_y)),
                "--crop-top-h", str(int(args.crop_top_h)),
                "--workers", str(int(args.workers)),
                "--render-backend", args.render_backend,
                "--max-cut-s", f"{float(args.max_cut_s):.2f}",
                "--max-dph", str(float(args.max_dph)),
            ]
            if args.no_anti_cid:
                cmd.append("--no-anti-cid")
            if args.docker_image.strip():
                cmd += ["--docker-image", args.docker_image.strip()]
            bgm_plan = rdir / "bgm_plan.json"
            if bgm_plan.is_file():
                cmd += ["--bgm-plan-json", str(bgm_plan)]
            if keep_gpu:
                cmd.extend(["--keep-gpu", "--defer-pull"])
            if inst_id and host and port:
                cmd += ["--reuse-instance", str(inst_id), "--host", host, "--port", str(port)]
                if alt_host and alt_port:
                    cmd += ["--alt-host", alt_host, "--alt-port", str(alt_port)]

            print(f"[BATCH-R3-START] {pt} | keep_gpu={keep_gpu} | reuse={inst_id or 'NEW'} | workers={args.workers}", flush=True)
            proc = subprocess.Popen(
                cmd,
                cwd=str(ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=_NO_WIN,
            )
            def _maybe_start_lookahead() -> None:
                nonlocal pre_tts_proc
                if args.tts_engine != "gemini" or pre_tts_proc is not None or idx + 1 >= len(args.parts):
                    return
                nxt = args.parts[idx + 1]
                nrdir = sdir / f"REVIEW_{nxt}"
                nname = f"{args.slug}_{nxt}_Review.mp4"
                nstem = Path(nname).stem
                if (nrdir / nname).is_file() and (nrdir / nname).stat().st_size > 5_000_000:
                    return
                if (nrdir / f"{nstem}.vi.m4a").is_file() and (nrdir / f"{nstem}.vi.m4a").stat().st_size > 100_000:
                    return
                if (nrdir / "review_script.json").is_file():
                    pre_tts_proc = (
                        nxt,
                        _spawn_bg_pre_tts(
                            nrdir,
                            f"gdrive:MT-Video/projects/{args.series}/REVIEW_{nxt}",
                            nname,
                            args.bgm_mode,
                            args.gemini_voice,
                            int(args.gemini_batch_segs),
                        ),
                    )

            stem_cur = Path(out_name).stem
            if (rdir / f"{stem_cur}.vi.m4a").is_file() and (rdir / f"{stem_cur}.vi.m4a").stat().st_size > 100_000:
                _maybe_start_lookahead()

            assert proc.stdout is not None
            new_ep: tuple[int, str, int, str, int] | None = None
            for line in proc.stdout:
                ln = line.rstrip("\r\n")
                print(ln, flush=True)
                if any(tag in ln for tag in ("[LOCAL->DRIVE-AUDIO]", "[RUN-REVIEW]", "[TTS-FALLBACK]")):
                    _maybe_start_lookahead()
                m = re.search(
                    r"\[KEEP-GPU-ENDPOINT\]\s+instance=(\d+)\s+host=(\S+)\s+port=(\d+)(?:\s+alt_host=(\S+)\s+alt_port=(\d+))?",
                    ln,
                )
                if m:
                    new_ep = (
                        int(m.group(1)), m.group(2), int(m.group(3)),
                        str(m.group(4) or ""), int(m.group(5) or 0),
                    )
            rc = proc.wait()
            if rc != 0:
                if not keep_gpu:
                    inst_id, host, port, alt_host, alt_port = 0, "", 0, "", 0
                raise RuntimeError(f"R3 failed on {pt} (rc={rc})")

            if keep_gpu and new_ep is not None:
                inst_id, host, port, alt_host, alt_port = new_ep
            else:
                inst_id, host, port, alt_host, alt_port = 0, "", 0, "", 0

            if keep_gpu:
                bg_pulls.append((
                    pt,
                    out_mp4,
                    _spawn_bg_pull(f"gdrive:MT-Video/projects/{args.series}/REVIEW_{pt}", rdir, out_name),
                ))

        pull_errs: list[str] = []
        while bg_pulls:
            pt, out_mp4, p_pull = bg_pulls.pop(0)
            p_rc = p_pull.wait()
            if p_rc != 0 or not out_mp4.is_file() or out_mp4.stat().st_size <= 5_000_000:
                pull_errs.append(f"{pt} (rc={p_rc}, file={out_mp4.name})")
        if pull_errs:
            raise RuntimeError(f"Background Drive->Local pull failed: {', '.join(pull_errs)}")

        print("[BATCH-R3-ALL-DONE] Completed all requested parts!", flush=True)
        return 0
    finally:
        if inst_id:
            try:
                print(f"[BATCH-R3-CLEANUP] Destroying GPU #{inst_id} on exit...", flush=True)
                destroy_instance(inst_id)
            except Exception as exc:
                print(f"[BATCH-R3-CLEANUP-WARN] {exc}", flush=True)
        for pt, _, p_pull in bg_pulls:
            try:
                if p_pull.poll() is None:
                    print(f"[BATCH-R3-WAIT-PULL] Waiting background pull for {pt}...", flush=True)
                    p_pull.wait(timeout=1800)
            except Exception as exc:
                print(f"[BATCH-R3-PULL-WARN] {pt}: {exc}", flush=True)
        if pre_tts_proc is not None and pre_tts_proc[1].poll() is None:
            try:
                pre_tts_proc[1].terminate()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
