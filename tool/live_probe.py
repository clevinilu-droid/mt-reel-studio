"""Bộ dò tiến độ trực tiếp từ ổ đĩa, tiến trình máy & SSH Vast.ai (không phụ thuộc log text của agy CLI)."""
from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from tool.review_config import expand_parts_spec
from tool.telemetry import PipelineTelemetry

_NO_WIN = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class LiveProgressProbe:
    """Đọc trạng thái thực tế của dự án (có cache ngắn để /api/status luôn mượt)."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir
        self._last_proc_ts = 0.0
        self._proc_info: dict[str, Any] = {}
        self._last_rev_proc_ts = 0.0
        self._rev_proc_info: dict[str, Any] = {}
        self._ssh_cache: dict[str, tuple[float, dict[str, str]]] = {}
        self._ssh_lines_seen: set[str] = set()
        self._last_disk_sig = ""
        self._script_seg_cache: dict[str, tuple[float, int]] = {}

    def reset(self) -> None:
        self._last_proc_ts = 0.0
        self._proc_info = {}
        self._last_rev_proc_ts = 0.0
        self._rev_proc_info = {}
        self._ssh_cache.clear()
        self._ssh_lines_seen.clear()
        self._last_disk_sig = ""
        self._script_seg_cache.clear()

    def _probe_disk_stage2_and_4(self, tel: PipelineTelemetry) -> None:
        if not tel.series_name:
            return
        sdir = self.root_dir / "projects" / tel.series_name
        pdir = sdir / (tel.parts or "P1")
        if not sdir.is_dir():
            return

        c2 = tel.stages.get("C2")
        c4 = tel.stages.get("C4")
        step4_dir = pdir / "03_buoc4_ban_dich_da_ngon_ngu"
        chunks_dir = step4_dir / "chunks"

        has_ho_so = (sdir / "HO_SO_NHAN_VAT.md").is_file()
        has_glossary = (sdir / "character_glossary.json").is_file()
        in_chunks = 0
        out_chunks = 0
        if chunks_dir.is_dir():
            for f in chunks_dir.iterdir():
                if not f.is_file() or f.suffix.lower() != ".json":
                    continue
                if re.fullmatch(r"chunk_\d+_vi\.json", f.name, re.IGNORECASE):
                    out_chunks += 1
                elif re.fullmatch(r"chunk_\d+\.json", f.name, re.IGNORECASE):
                    in_chunks += 1

        has_rl = (step4_dir / "role_lines.json").is_file()
        has_vi_srt = (step4_dir / "vi.srt").is_file()
        audit_file = step4_dir / "step4_audit_report.json"
        audit_err: int | None = None
        if audit_file.is_file():
            try:
                raw = json.loads(audit_file.read_text(encoding="utf-8", errors="ignore"))
                audit_err = int((raw.get("summary") or {}).get("errors", 0))
            except Exception:
                audit_err = None

        if c2 and c2["status"] != "skipped":
            pct = c2["percent"]
            sub = c2["substage"]
            if has_ho_so or has_glossary:
                pct = max(pct, 15)
                sub = "Đã cập nhật hồ sơ & glossary"
            if in_chunks > 0:
                ratio = out_chunks / max(in_chunks, 1)
                pct = max(pct, 18 + int(ratio * 52))
                sub = f"Dịch song song: {out_chunks}/{in_chunks} chunk"
            if has_rl and has_vi_srt:
                pct = max(pct, 80)
                sub = "Đã ghép role_lines.json & vi.srt"
            if audit_err is not None:
                if audit_err == 0:
                    pct = 100
                    c2["status"] = "done"
                    sub = "Xong Dịch & Audit (0 ERROR)"
                else:
                    pct = max(pct, 88)
                    sub = f"Audit Bước 4: còn {audit_err} ERROR"
            c2["percent"] = pct
            c2["substage"] = sub
            c2["speed_text"] = f"{out_chunks}/{in_chunks} chunk" if in_chunks > 0 else ("Sẵn sàng" if audit_err == 0 else "agy CLI")
            c2["baseline_text"] = "0 ERROR" if audit_err == 0 else ("Song song" if in_chunks > 0 else "Tự động")
            c2["verdict"] = "fast" if audit_err == 0 else "normal"

            sig = f"{has_ho_so}|{has_glossary}|{out_chunks}/{in_chunks}|{has_rl}|{audit_err}"
            if sig != self._last_disk_sig:
                self._last_disk_sig = sig
                if tel.current_stage == "C2":
                    tel.current_action = sub
                    tel._add_timeline("C2", sub)

        step5_dir = pdir / "04_buoc5_thanh_pham_youtube"
        if c4 and step5_dir.is_dir():
            has_final_audit = (step5_dir / "final_audit_report.json").is_file()
            has_yt = (step5_dir / "youtube_seo" / "youtube_vi.txt").is_file() or (step5_dir / "youtube_vi.txt").is_file()
            if has_final_audit:
                c4["percent"] = max(c4["percent"], 50)
                c4["substage"] = "Đã kiểm toán thành phẩm"
            if has_yt:
                c4["percent"] = max(c4["percent"], 90)
                c4["substage"] = "Đã xuất youtube_vi.txt"

    def _probe_local_gpu_runner(self) -> dict[str, Any]:
        now = time.time()
        if now - self._last_proc_ts < 5.0:
            return self._proc_info
        self._last_proc_ts = now
        ps = (
            "Get-CimInstance Win32_Process | "
            "Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -match 'run_p1_p2_gpu\\.py' } | "
            "Select-Object -First 1 -ExpandProperty CommandLine"
        )
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps],
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4,
                creationflags=_NO_WIN,
            ).strip()
        except Exception:
            out = ""
        info: dict[str, Any] = {}
        if out:
            m_mode = re.search(r"--mode\s+(\S+)", out)
            m_host = re.search(r"--host\s+(\S+)", out)
            m_port = re.search(r"--port\s+(\d+)", out)
            m_inst = re.search(r"--instance\s+(\d+)", out)
            info = {
                "cmd": out,
                "mode": m_mode.group(1) if m_mode else "",
                "host": m_host.group(1) if m_host else "",
                "port": int(m_port.group(1)) if m_port else 22,
                "instance_id": int(m_inst.group(1)) if m_inst else 0,
            }
        self._proc_info = info
        return info

    def _probe_local_review_procs(self) -> dict[str, Any]:
        """Dò đồng thời các tiến trình Review đang chạy cục bộ (cache 5s)."""
        now = time.time()
        if now - self._last_rev_proc_ts < 5.0:
            return self._rev_proc_info
        self._last_rev_proc_ts = now
        ps = (
            "Get-CimInstance Win32_Process | "
            "Where-Object { $_.Name -match '^(python|agy)\\.exe$' } | "
            "ForEach-Object { \"$($_.Name)`t$($_.CommandLine)\" }"
        )
        lines: list[str] = []
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", ps],
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=5,
                creationflags=_NO_WIN,
            )
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        except Exception:
            lines = []

        pack_upload: dict[str, Any] = {"active": False, "parts_hint": ""}
        batch_r1: dict[str, Any] = {"active": False, "parts": [], "host": "", "port": 22, "instance_id": 0}
        render_r3: dict[str, Any] = {"active": False, "part": "", "name": "", "cmd": "", "host": "", "port": 22, "instance_id": 0}
        merge_r4 = False
        agy_workers = 0

        for ln in lines:
            if "\t" not in ln:
                continue
            pname, cmd = ln.split("\t", 1)
            pl = pname.lower()
            if pl == "agy.exe":
                if "-p /usage" not in cmd:
                    agy_workers += 1
                continue

            if "pack_upload_seasons.py" in cmd:
                pack_upload["active"] = True
                m_s = re.search(r"--start\s+(\d+)", cmd)
                m_e = re.search(r"--end\s+(\d+)", cmd)
                if m_s and m_e:
                    pack_upload["parts_hint"] = f"P{m_s.group(1)}-P{m_e.group(1)}"
            elif "run_review_batch_r1.py" in cmd:
                batch_r1["active"] = True
                m_pts = re.search(r"--parts\s+([^-].*?)(?=\s--|$)", cmd)
                if m_pts:
                    batch_r1["parts"] = [t.upper() for t in re.findall(r"P\d+", m_pts.group(1), re.IGNORECASE)]
            elif "run_p1_p2_gpu.py" in cmd and "--review-prep" in cmd:
                batch_r1["active"] = True
                m_pts = re.search(r"--parts\s+([^-].*?)(?=\s--|$)", cmd)
                if m_pts:
                    batch_r1["parts"] = [t.upper() for t in re.findall(r"P\d+", m_pts.group(1), re.IGNORECASE)]
                m_host = re.search(r"--host\s+(\S+)", cmd)
                m_port = re.search(r"--port\s+(\d+)", cmd)
                m_inst = re.search(r"--instance\s+(\d+)", cmd)
                if m_host:
                    batch_r1["host"] = m_host.group(1)
                if m_port:
                    batch_r1["port"] = int(m_port.group(1))
                if m_inst:
                    batch_r1["instance_id"] = int(m_inst.group(1))
            elif "run_review_gpu.py" in cmd:
                render_r3["active"] = True
                render_r3["cmd"] = cmd
                m_name = re.search(r"--name\s+\"?([^\"\s]+)\"?", cmd)
                if m_name:
                    render_r3["name"] = m_name.group(1)
                m_inst = re.search(r"--reuse-instance\s+(\d+)", cmd)
                m_host = re.search(r"--host\s+(\S+)", cmd)
                m_port = re.search(r"--port\s+(\d+)", cmd)
                if m_inst:
                    render_r3["instance_id"] = int(m_inst.group(1))
                if m_host:
                    render_r3["host"] = m_host.group(1)
                if m_port:
                    render_r3["port"] = int(m_port.group(1))
                part_found = ""
                for flag in ("--name", "--local-out", "--script-json", "--drive-source"):
                    m_fl = re.search(rf"{flag}\s+\"?([^\"]+?)\"?(?=\s+--|$)", cmd)
                    if m_fl:
                        mp = re.search(r"(?:^|[\\/_\-])(P\d+)(?:[\\/_\-\.]|$)", m_fl.group(1), re.IGNORECASE)
                        if mp:
                            part_found = mp.group(1).upper()
                            break
                render_r3["part"] = part_found
            elif "run_review_batch_r3.py" in cmd:
                if not render_r3["active"]:
                    render_r3["active"] = True
                    render_r3["cmd"] = cmd
                    m_inst = re.search(r"--reuse-instance\s+(\d+)", cmd)
                    m_host = re.search(r"--host\s+(\S+)", cmd)
                    m_port = re.search(r"--port\s+(\d+)", cmd)
                    if m_inst:
                        render_r3["instance_id"] = int(m_inst.group(1))
                    if m_host:
                        render_r3["host"] = m_host.group(1)
                    if m_port:
                        render_r3["port"] = int(m_port.group(1))
            elif "merge_parts.py" in cmd:
                merge_r4 = True

        info = {
            "pack_upload": pack_upload,
            "batch_r1": batch_r1,
            "render_r3": render_r3,
            "merge_r4": merge_r4,
            "agy_workers": agy_workers,
        }
        self._rev_proc_info = info
        return info

    def _probe_remote_ssh(
        self,
        tel: PipelineTelemetry,
        host: str,
        port: int,
        *,
        allow_feed_logs: bool = True,
    ) -> dict[str, str]:
        now = time.time()
        ep_key = f"{host}:{port}"
        cached = self._ssh_cache.get(ep_key)
        if not host:
            return {"desc": "", "active_part": ""}
        if cached and (now - cached[0] < 12.0):
            return cached[1]
        remote_cmd = (
            "ps -eo pcpu,args --sort=-pcpu | grep -E 'apt-get|uv pip|pip3 install|tar |rclone|ffmpeg|step1_normalize|step2_prepare|vast_step3|step3_vsf_ocr|step3_sync|vast_step5|gpu_sharpen|render_review_video|vieneu' | grep -v grep | head -n 6; "
            "echo '___PART___'; "
            "ls -td /workspace/P* /workspace/projects/*/P* 2>/dev/null | head -n 1; "
            "echo '___LOGS___'; "
            "tail -n 20 /workspace/*.log /workspace/run/*.log 2>/dev/null | tr '\\r' '\\n' | tail -n 18"
        )
        try:
            res = subprocess.run(
                [
                    "ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no",
                    "-o", "ConnectTimeout=4", "-p", str(port), f"root@{host}", remote_cmd,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                creationflags=_NO_WIN,
            )
            raw = res.stdout or ""
        except Exception:
            return cached[1] if cached else {"desc": "", "active_part": ""}

        proc_part = raw
        part_part = ""
        log_part = ""
        if "___PART___" in raw:
            proc_part, rest = raw.split("___PART___", 1)
            if "___LOGS___" in rest:
                part_part, log_part = rest.split("___LOGS___", 1)
            else:
                part_part = rest
        elif "___LOGS___" in raw:
            proc_part, log_part = raw.split("___LOGS___", 1)

        active_part = ""
        m_ap = re.search(r"/(P\d+)\b", part_part, re.IGNORECASE)
        if m_ap:
            active_part = m_ap.group(1).upper()

        desc = ""
        st = tel.stages.get(tel.current_stage)
        if proc_part.strip():
            pl = proc_part.lower()
            if "apt-get" in pl:
                desc = "Cài gói hệ thống (ffmpeg, rclone) trên GPU..."
                if st:
                    st["percent"] = max(st["percent"], 6)
            elif "uv pip install" in pl or "pip3 install" in pl:
                desc = "Cài gói Python / PyTorch trên GPU..."
                if st:
                    st["percent"] = max(st["percent"], 12)
            elif re.search(r"\btar\s+", pl):
                desc = "Giải nén gói nguồn .tar trên GPU..."
                if st:
                    st["percent"] = max(st["percent"], 15)
            elif "rclone" in pl:
                m_rc = re.search(r"rclone\s+\S+\s+(\S+)\s+(\S+)", proc_part)
                if m_rc:
                    src_p, dst_p = m_rc.group(1), m_rc.group(2)
                    direction = "Drive → Vast" if src_p.startswith("gdrive:") else "Vast → Drive"
                    fname = (src_p if src_p.startswith("gdrive:") else dst_p).rstrip("/").split("/")[-1]
                    tel._set_transfer(active=True, direction=direction, file=fname)
                    desc = f"{direction}: {fname}"
                    mp = re.search(r"\b(P\d+)\b", src_p + " " + dst_p, re.IGNORECASE)
                    if mp and not active_part:
                        active_part = mp.group(1).upper()
                else:
                    desc = "Đang đồng bộ file qua rclone..."
            elif "render_review_video" in pl or "[RENDER-PROG]" in log_part:
                progs = re.findall(r"\[RENDER-PROG\]\s*(\d+)/(\d+)\s+cuts", log_part)
                if progs:
                    done_c, tot_c = progs[-1]
                    pct = int(int(done_c) * 100 / max(int(tot_c), 1))
                    desc = f"R3 · Render {done_c}/{tot_c} cuts ({pct}%)"
                elif "vieneu" in pl or "[TTS" in log_part or "VieNeu" in log_part:
                    desc = "R3 · Tổng hợp giọng Ngọc Huyền"
                else:
                    desc = "R3 · TTS Ngọc Huyền & Render 16:9 GPU"
            elif "step1_normalize" in pl:
                desc = "Bước 1 · Chuẩn hóa video (NVENC)"
            elif "step2_prepare" in pl:
                desc = "Bước 2 · Dựng lưới ảnh & đo ROI sub"
            elif "vast_step3_separate" in pl:
                desc = "Bước 3.1 · Tách âm BandIt v2 (3-stem)"
            elif "step3_vsf_ocr" in pl:
                desc = "Bước 3.2 · Quét khung & OCR PP-OCRv5"
            elif "step3_sync_and_gender" in pl:
                desc = "Bước 3.3 · Audio-Snap & phân vai Nam/Nữ"
            elif "vast_step5_dub_and_render" in pl:
                desc = "Chặng 3 · Lồng tiếng Ngọc Huyền & trộn âm"
            elif "gpu_sharpen_blur_render" in pl:
                desc = "Chặng 3 · Render 1080p Zero-Copy GPU"

            if desc and st and tel.mode != "review":
                st["substage"] = desc
                tel.current_action = desc
                tel._add_timeline(tel.current_stage, desc)

        if allow_feed_logs:
            for ln in log_part.splitlines():
                s = ln.strip()
                if not s or s in self._ssh_lines_seen:
                    continue
                self._ssh_lines_seen.add(s)
                if len(self._ssh_lines_seen) > 400:
                    self._ssh_lines_seen.clear()
                tel.feed_line(s)

        info = {"desc": desc, "active_part": active_part}
        if desc or active_part:
            self._ssh_cache[ep_key] = (now, info)
            return info
        prev = cached[1] if cached else info
        self._ssh_cache[ep_key] = (now, prev)
        return prev

    @staticmethod
    def _probe_r3_batch_log(sdir: Path) -> str:
        cands = [
            p for p in sdir.glob("r3_batch*.log")
            if p.is_file() and (time.time() - p.stat().st_mtime <= 1200)
        ] if sdir.is_dir() else []
        if not cands:
            return ""
        log_f = max(cands, key=lambda p: p.stat().st_mtime)
        try:
            sz = log_f.stat().st_size
            with log_f.open("rb") as f:
                if sz > 8192:
                    f.seek(sz - 8192)
                tail = f.read().decode("utf-8", errors="replace")
        except Exception:
            return ""
        for raw_ln in reversed(tail.splitlines()):
            ln = raw_ln.strip()
            if not ln:
                continue
            m_prog = re.search(r"\[RENDER-PROG\]\s*(\d+)/(\d+)\s+cuts", ln)
            if m_prog:
                done_c, tot_c = m_prog.group(1), m_prog.group(2)
                pct = int(int(done_c) * 100 / max(int(tot_c), 1))
                return f"R3 · Render {done_c}/{tot_c} cuts ({pct}%)"
            if "[RENDER-DONE]" in ln or "[REVIEW-COMPLETE]" in ln:
                return "R3 · Đóng gói & chuẩn bị đẩy Drive..."
            if "[GPU->DRIVE]" in ln:
                return "Vast → Drive: thành phẩm Review"
            if "[DRIVE->LOCAL]" in ln:
                return "Drive → Local: tải MP4 về máy"
            if "[DRIVE->GPU]" in ln:
                return "Drive → Vast: source_norm.mp4"
            if "[RUN-REVIEW]" in ln:
                return "R3 · TTS Ngọc Huyền & Render 16:9 GPU"
            if "[PUSH]" in ln:
                return "Đẩy kịch bản & BGM lên GPU..."
            if "[SETUP-PY]" in ln:
                return "Cài PyTorch & VieNeu-TTS trên GPU..."
            if "[SETUP-SYS]" in ln:
                return "Cài ffmpeg / rclone trên GPU..."
            if "[WAIT-GPU]" in ln or "[SSH-READY]" in ln or "[TRY-OFFER" in ln:
                return "Đang khởi tạo GPU 2x NVENC..."
            if "[BATCH-R3-WAIT]" in ln:
                return "Đang chờ R1/R2 hoàn tất..."
        return ""

    @staticmethod
    def _gpu_endpoint(gpu: dict[str, Any] | None, proc_info: dict[str, Any]) -> tuple[str, int]:
        h = str(proc_info.get("host") or "")
        if h:
            return h, int(proc_info.get("port") or 22)
        if gpu:
            ip_port = str(gpu.get("ip_port") or "")
            if ":" in ip_port:
                gh, gp = ip_port.rsplit(":", 1)
                if gh and gp.isdigit():
                    return gh, int(gp)
        return "", 22

    @staticmethod
    def _select_review_gpus(
        vast_gpus: list[dict[str, Any]],
        batch_r1: dict[str, Any],
        render_r3: dict[str, Any],
        r1_active: bool,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        running = [g for g in vast_gpus if g.get("status") == "running"] or list(vast_gpus)
        if not running:
            return None, None

        def _match(inst_id: int, host: str) -> dict[str, Any] | None:
            for g in running:
                if inst_id and int(g.get("id") or 0) == inst_id:
                    return g
                if host:
                    ip_port = str(g.get("ip_port") or "")
                    ssh_alt = str(g.get("ssh_alt") or "")
                    if ip_port.startswith(f"{host}:") or ssh_alt.startswith(f"{host}:"):
                        return g
            return None

        r3_active = bool(render_r3.get("active"))
        r1_gpu = _match(int(batch_r1.get("instance_id") or 0), str(batch_r1.get("host") or "")) if r1_active else None
        r3_gpu = _match(int(render_r3.get("instance_id") or 0), str(render_r3.get("host") or "")) if r3_active else None

        if r1_active and r1_gpu is None:
            taken = int(r3_gpu.get("id") or 0) if r3_gpu else -1
            r1_gpu = next((g for g in running if int(g.get("id") or 0) != taken), None)
        if r3_active and r3_gpu is None:
            taken = int(r1_gpu.get("id") or 0) if r1_gpu else -1
            r3_gpu = next((g for g in running if int(g.get("id") or 0) != taken), None)
        return r1_gpu, r3_gpu

    def _count_script_segments(self, script_path: Path) -> int:
        try:
            st = script_path.stat()
            key = str(script_path)
            cached = self._script_seg_cache.get(key)
            if cached and cached[0] == st.st_mtime:
                return cached[1]
            data = json.loads(script_path.read_text(encoding="utf-8", errors="ignore"))
            segs = data.get("segments") if isinstance(data, dict) else (data if isinstance(data, list) else [])
            cnt = len(segs) if isinstance(segs, list) else 0
            self._script_seg_cache[key] = (st.st_mtime, cnt)
            return cnt
        except Exception:
            return 0

    def _refresh_review(self, tel: PipelineTelemetry, vast_gpus: list[dict[str, Any]]) -> None:
        if not tel.series_name:
            return
        sdir = self.root_dir / "projects" / tel.series_name
        pinfo = self._probe_local_review_procs()
        pack_up = pinfo["pack_upload"]
        batch_r1 = pinfo["batch_r1"]
        render_r3 = pinfo["render_r3"]
        merge_r4 = bool(pinfo["merge_r4"])
        agy_workers = int(pinfo["agy_workers"])

        parts_list = expand_parts_spec(tel.parts or "P1")
        total = max(len(parts_list), 1)

        # Kiểm tra trước tình trạng R1 xong hay chưa để xác định phần đầu tiên đang chạy R1 trên GPU
        r1_done_map: dict[str, bool] = {}
        for pt in parts_list:
            pdir = sdir / pt
            has_srt = (
                (pdir / "02_buoc3_hardsub_va_am_thanh" / "zh_hardsub_raw.srt").is_file()
                or (pdir / "02_buoc3_ocr" / "hardsub_events.json").is_file()
                or (pdir / "02_buoc3_hardsub_va_am_thanh" / "hardsub_events.json").is_file()
            )
            gd = pdir / "01_buoc2_nhan_vat_va_khung_blur" / "grids"
            has_grids = gd.is_dir() and any(gd.glob("grid_*.jpg"))
            r1_done_map[pt] = bool(has_srt and has_grids)

        r1_candidates = batch_r1.get("parts") or [pt for pt in parts_list if not r1_done_map.get(pt)]
        first_r1_target = next((pt for pt in r1_candidates if not r1_done_map.get(pt)), "")
        r1_gpu_active = bool(batch_r1.get("active")) or (bool(vast_gpus) and not render_r3.get("active") and bool(first_r1_target))

        r1_gpu, r3_gpu = self._select_review_gpus(vast_gpus, batch_r1, render_r3, r1_gpu_active)
        r1_remote = {"desc": "", "active_part": ""}
        if r1_gpu_active:
            r1_h, r1_p = self._gpu_endpoint(r1_gpu, batch_r1)
            if r1_h:
                r1_remote = self._probe_remote_ssh(tel, r1_h, r1_p)

        r3_remote = {"desc": "", "active_part": ""}
        r3_log_desc = ""
        if render_r3.get("active"):
            r3_h, r3_p = self._gpu_endpoint(r3_gpu, render_r3)
            if r3_h:
                r3_remote = self._probe_remote_ssh(tel, r3_h, r3_p)
            r3_log_desc = self._probe_r3_batch_log(sdir)
        r3_ssh_desc = r3_remote.get("desc", "")
        if "cuts (" in r3_ssh_desc:
            r3_desc = r3_ssh_desc
        elif "cuts (" in r3_log_desc:
            r3_desc = r3_log_desc
        else:
            r3_desc = r3_ssh_desc or r3_log_desc or "GPU đang render R3..."

        # Kiểm tra R4 Full merge nếu có nhiều phần
        full_mp4_done = False
        full_seo_done = False
        if total >= 2 and sdir.is_dir():
            for d in sdir.glob("REVIEW_FULL*"):
                if not d.is_dir():
                    continue
                has_full_mp4 = any(
                    f.is_file() and f.suffix.lower() == ".mp4" and f.stat().st_size > 1_000_000
                    and not f.name.startswith(("tmp_", "_remux"))
                    for f in d.iterdir()
                )
                if has_full_mp4:
                    full_mp4_done = True
                    if (d / "youtube_review_vi.txt").is_file():
                        full_seo_done = True
                    break

        rows: list[dict[str, Any]] = []
        for pt in parts_list:
            # --- R1 ---
            if r1_done_map[pt]:
                r1_cell = {"status": "done", "text": "Xong OCR & Grids"}
            elif r1_gpu_active and (
                r1_remote.get("active_part") == pt
                or (not r1_remote.get("active_part") and pt == first_r1_target)
            ):
                r1_cell = {"status": "running", "text": r1_remote.get("desc") or "GPU đang chạy R1..."}
            elif r1_gpu_active and pt in r1_candidates:
                r1_cell = {"status": "pending", "text": "Xếp hàng GPU R1"}
            elif pack_up.get("active"):
                r1_cell = {"status": "running", "text": "Đóng gói .tar → Drive"}
            else:
                r1_cell = {"status": "pending", "text": "Chờ R1"}

            # --- R2 ---
            rdir = sdir / f"REVIEW_{pt}"
            script_f = rdir / "review_script.json"
            overlay_f = rdir / "clean_overlay_preview.png"
            if script_f.is_file():
                n_segs = self._count_script_segments(script_f)
                if overlay_f.is_file():
                    r2_cell = {"status": "done", "text": f"Đạt Dry-run ({n_segs} câu)"}
                else:
                    r2_cell = {"status": "running", "text": f"Đã viết ({n_segs} câu), chờ Dry-run"}
            elif r1_cell["status"] == "done" and tel.status == "running":
                r2_cell = {"status": "running", "text": "AI đang viết kịch bản..."}
            else:
                r2_cell = {"status": "pending", "text": "Chờ dữ liệu R1"}

            # --- R3 ---
            mp4_files = [
                f for f in rdir.iterdir()
                if f.is_file() and f.suffix.lower() == ".mp4" and f.stat().st_size > 1_000_000
                and not f.name.startswith(("tmp_", "_remux"))
            ] if rdir.is_dir() else []
            if mp4_files:
                sz_mb = mp4_files[0].stat().st_size / (1024 * 1024)
                r3_cell = {"status": "done", "text": f"Xong MP4 ({sz_mb:.0f} MB)"}
            elif rdir.is_dir() and (rdir / "review_report.json").is_file() and any(rdir.glob("*.vi.srt")):
                r3_cell = {"status": "done", "text": "Xong R3 (lưu Drive)"}
            elif render_r3.get("active") and (not render_r3.get("part") or render_r3.get("part") == pt):
                r3_cell = {"status": "running", "text": r3_desc}
            elif r2_cell["status"] == "done":
                r3_cell = {"status": "pending", "text": "Sẵn sàng render R3"}
            else:
                r3_cell = {"status": "pending", "text": "Chờ kịch bản R2"}

            # --- R4 ---
            if total >= 2:
                if full_mp4_done and full_seo_done:
                    r4_cell = {"status": "done", "text": "Xong Gộp & SEO"}
                elif merge_r4:
                    r4_cell = {"status": "running", "text": "Đang gộp lossless..."}
                elif r3_cell["status"] == "done":
                    r4_cell = {"status": "pending", "text": "Chờ gộp & SEO"}
                else:
                    r4_cell = {"status": "pending", "text": "Chờ render R3"}
            else:
                seo_single = (rdir / "youtube_review_vi.txt").is_file()
                if r3_cell["status"] == "done" and seo_single:
                    r4_cell = {"status": "done", "text": "Xong Gộp & SEO"}
                elif r3_cell["status"] == "done":
                    r4_cell = {"status": "pending", "text": "Chờ QC & SEO"}
                else:
                    r4_cell = {"status": "pending", "text": "Chờ render R3"}

            rows.append({"part": pt, "r1": r1_cell, "r2": r2_cell, "r3": r3_cell, "r4": r4_cell})

        tel.review_parts = rows

        # Tổng hợp các làn đang chạy song song
        lanes: list[dict[str, str]] = []
        if pack_up.get("active"):
            hint = f" ({pack_up['parts_hint']})" if pack_up.get("parts_hint") else ""
            lanes.append({
                "lane": "Làn 1 · Đóng gói .tar",
                "status": "running",
                "detail": f"Đang nén & upload nguồn lên Drive{hint}",
            })
        if r1_gpu_active:
            gpu_tag = f"GPU #{r1_gpu['id']} ({r1_gpu['gpu']})" if r1_gpu else "GPU Vast.ai"
            pt_tag = r1_remote.get("active_part") or first_r1_target or ", ".join(r1_candidates)
            detail_r1 = r1_remote.get("desc") or f"Đang thuê / khởi tạo cho {', '.join(r1_candidates)}"
            lanes.append({
                "lane": f"Làn 2 · GPU R1 ({pt_tag})",
                "status": "running",
                "detail": f"{gpu_tag} · {detail_r1}",
            })
        r2_running_pts = [r["part"] for r in rows if r["r2"]["status"] == "running"]
        if r2_running_pts:
            lanes.append({
                "lane": "Làn 3 · AI Kịch bản R2",
                "status": "running",
                "detail": f"Đang viết kịch bản: {', '.join(r2_running_pts)}",
            })
        if render_r3.get("active"):
            gpu_tag = f"GPU #{r3_gpu['id']} ({r3_gpu['gpu']})" if r3_gpu else "GPU Vast.ai"
            pt_tag = render_r3.get("part") or "Review"
            lanes.append({
                "lane": f"Làn 4 · GPU R3 ({pt_tag})",
                "status": "running",
                "detail": f"{gpu_tag} · {r3_desc}",
            })
        if merge_r4:
            lanes.append({
                "lane": "R4 · Gộp Lossless & SEO",
                "status": "running",
                "detail": "Đang gộp Full lossless & tạo SEO",
            })
        if not lanes and agy_workers > 0:
            lanes.append({
                "lane": "Điều phối AI (agy)",
                "status": "running",
                "detail": "Đang khảo sát dự án & khởi động các làn song song...",
            })
        tel.active_lanes = lanes

        # Cập nhật 4 thẻ chặng R1..R4 theo trạng thái thực tế từng phần
        stage_keys = (("R1", "r1"), ("R2", "r2"), ("R3", "r3"), ("R4", "r4"))
        cur_running_stage = ""
        for sk, rk in stage_keys:
            st = tel.stages.get(sk)
            if not st:
                continue
            done_cnt = sum(1 for r in rows if r[rk]["status"] == "done")
            run_rows = [r for r in rows if r[rk]["status"] == "running"]
            run_parts = [r["part"] for r in run_rows]

            if done_cnt == total:
                st["status"] = "done"
                st["percent"] = 100
                st["substage"] = f"Hoàn tất {done_cnt}/{total} phần"
                st["baseline_text"] = "Hoàn tất"
                st["verdict"] = "fast"
            elif run_parts:
                st["status"] = "running"
                base_pct = int((done_cnt / total) * 100)
                st["percent"] = min(99, max(st["percent"], base_pct + max(5, int(100 / total * 0.25))))
                st["substage"] = (
                    f"Xong {done_cnt}/{total} · {run_parts[0]}: {run_rows[0][rk]['text']}"
                    if len(run_parts) == 1
                    else f"Xong {done_cnt}/{total} · Đang chạy: {', '.join(run_parts)}"
                )
                st["baseline_text"] = "Song song"
                st["verdict"] = "normal"
                if not cur_running_stage:
                    cur_running_stage = sk
            else:
                st["status"] = "pending"
                st["percent"] = int((done_cnt / total) * 100)
                st["substage"] = f"Xong {done_cnt}/{total} · Chờ" if done_cnt > 0 else "Chờ"
                st["baseline_text"] = "Chờ"
                st["verdict"] = "normal"

            if st["speed_text"] in ("--", "") or re.fullmatch(r"\d+/\d+\s+phần", str(st["speed_text"])):
                st["speed_text"] = f"{done_cnt}/{total} phần"

        if cur_running_stage:
            tel.current_stage = cur_running_stage

        if lanes:
            tel.current_action = " | ".join(f"{l['lane']}: {l['detail']}" for l in lanes[:2])

        sig = "|".join(f"{r['part']}:{r['r1']['status']}:{r['r2']['status']}:{r['r3']['status']}:{r['r4']['status']}" for r in rows)
        sig += f"||{r1_remote.get('desc', '')}||{r3_desc if render_r3.get('active') else ''}"
        if sig != self._last_disk_sig:
            self._last_disk_sig = sig
            if lanes:
                tel._add_timeline(tel.current_stage, f"{lanes[0]['lane']} · {lanes[0]['detail']}")

    def refresh(self, tel: PipelineTelemetry, vast_gpus: list[dict[str, Any]]) -> None:
        if tel.status != "running":
            return
        if tel.mode == "review":
            self._refresh_review(tel, vast_gpus)
            return

        self._probe_disk_stage2_and_4(tel)

        pinfo = self._probe_local_gpu_runner()
        if pinfo:
            mode = pinfo.get("mode", "")
            if mode == "prep" and tel.current_stage != "C1":
                tel._set_stage("C1")
                tel._add_timeline("C1", f"Đang chạy Prep GPU #{pinfo.get('instance_id') or ''}".strip())
            elif mode == "step5" and tel.current_stage != "C3":
                tel._set_stage("C3")
                tel._add_timeline("C3", f"Đang chạy Dub & Render GPU #{pinfo.get('instance_id') or ''}".strip())
            if pinfo.get("host"):
                self._probe_remote_ssh(tel, pinfo["host"], int(pinfo.get("port") or 22))
        elif vast_gpus:
            ip_port = str(vast_gpus[0].get("ip_port") or "")
            if ":" in ip_port:
                h, p = ip_port.rsplit(":", 1)
                if h and p.isdigit():
                    self._probe_remote_ssh(tel, h, int(p))
