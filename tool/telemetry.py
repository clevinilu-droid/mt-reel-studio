"""Bộ phân tích tiến độ từng bước & đo tốc độ so với chuẩn (Telemetry)."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

STAGE_ORDER = ["C0", "C1", "C2", "C3", "C4"]
STAGE_LABELS = {
    "C0": "Test bản quyền",
    "C1": "Prep GPU (Norm · Tách âm · OCR)",
    "C2": "AI Dịch & Audit (agy)",
    "C3": "Dub Ngọc Huyền & Render 1080p",
    "C4": "Kiểm toán & SEO Drive",
}

REVIEW_STAGE_ORDER = ["R1", "R2", "R3", "R4"]
REVIEW_STAGE_LABELS = {
    "R1": "Chuẩn bị nguồn & Transcript",
    "R2": "Kịch bản (1:3 / 1:4) & Dry-run",
    "R3": "TTS Ngọc Huyền & Render 16:9 GPU",
    "R4": "QC Video · SEO & Drive Sync",
}

# Ngưỡng tốc độ chuẩn bình thường để tính % nhanh/chậm hơn
BASELINES = {
    "norm_fps": 300.0,       # step1_normalize hevc_nvenc 1080p
    "bandit_s": 45.0,        # BandIt v2 ~45s / 30m chunk trên RTX 4070S Ti
    "ocr_extract_fps": 170.0,# PyNvVideoCodec 4 workers (~170 fps/worker)
    "render_fps": 95.0,      # gpu_sharpen_blur_render hevc_nvenc p6+AQ per-worker fps (~380 fps tổng 4 luồng)
    "rclone_mbs": 25.0,      # Drive-First / datacenter MB/s
}


def _cmp_baseline(cur: float, base: float, higher_is_faster: bool = True) -> dict[str, Any]:
    if cur <= 0 or base <= 0:
        return {"pct_diff": 0, "verdict": "normal", "text": "Bình thường"}
    ratio = (cur - base) / base if higher_is_faster else (base - cur) / base
    pct = round(ratio * 100)
    if pct >= 8:
        return {"pct_diff": pct, "verdict": "fast", "text": f"+{pct}% nhanh hơn"}
    if pct <= -15:
        return {"pct_diff": pct, "verdict": "slow", "text": f"{pct}% chậm hơn"}
    sign = "+" if pct > 0 else ""
    return {"pct_diff": pct, "verdict": "normal", "text": f"{sign}{pct}% (chuẩn)"}


@dataclass
class PipelineTelemetry:
    status: str = "idle"  # idle | running | done | error | aborted
    mode: str = "full"    # full | review
    current_stage: str = "C0"
    series_name: str = ""
    slug: str = ""
    source_folder: str = ""
    parts: str = "P1"
    started_at: float = 0.0
    finished_at: float = 0.0
    current_action: str = "Sẵn sàng"
    error_message: str = ""
    session_tokens: int = 0
    stages: dict[str, dict[str, Any]] = field(default_factory=dict)
    logs: list[str] = field(default_factory=list)
    timeline: list[dict[str, str]] = field(default_factory=list)
    transfer: dict[str, Any] = field(default_factory=dict)
    review_parts: list[dict[str, Any]] = field(default_factory=list)
    active_lanes: list[dict[str, str]] = field(default_factory=list)
    _bandit_t0: float = 0.0
    _last_transfer_dir: str = ""
    _last_transfer_file: str = ""

    def _stage_meta(self) -> tuple[list[str], dict[str, str]]:
        if self.mode == "review":
            return REVIEW_STAGE_ORDER, REVIEW_STAGE_LABELS
        return STAGE_ORDER, STAGE_LABELS

    def reset(
        self,
        series_name: str,
        slug: str,
        skip_ch0: bool,
        source_folder: str = "",
        parts: str = "P1",
        start_stage: str = "C1",
        mode: str = "full",
    ) -> None:
        self.status = "running"
        self.mode = "review" if mode == "review" else "full"
        self.series_name = series_name
        self.slug = slug
        self.source_folder = source_folder
        self.parts = parts
        self.started_at = time.time()
        self.finished_at = 0.0
        self.error_message = ""
        self.session_tokens = 0
        self.logs = []
        self.timeline = []
        self.review_parts = []
        self.active_lanes = []
        self.transfer = {
            "active": False,
            "direction": "",
            "file": "",
            "progress_pct": 0,
            "transferred": "",
            "total": "",
            "speed": "",
            "eta": "",
            "updated_at": 0.0,
        }
        self._bandit_t0 = 0.0
        self._last_transfer_dir = ""
        self._last_transfer_file = ""
        order, labels = self._stage_meta()
        st_start = (start_stage or order[0]).strip().upper()
        if st_start not in order:
            st_start = "R1" if self.mode == "review" else "C1"
        if self.mode == "review":
            self.current_stage = st_start
        else:
            self.current_stage = st_start if (skip_ch0 or st_start != "C1") else "C0"
        start_idx = order.index(self.current_stage)
        self.current_action = "Đang khởi động..."
        self.stages = {}
        for idx, st in enumerate(order):
            is_skipped = idx < start_idx
            is_cur = idx == start_idx
            self.stages[st] = {
                "id": st,
                "label": labels[st],
                "status": "skipped" if is_skipped else ("running" if is_cur else "pending"),
                "percent": 100 if is_skipped else 0,
                "substage": "Bỏ qua" if is_skipped else "Chờ",
                "speed_text": "--",
                "baseline_text": "--",
                "verdict": "normal",
                "details": [],
            }
        self._add_timeline(self.current_stage, f"Bắt đầu từ chặng {self.current_stage}")

    def _add_timeline(self, stage: str, text: str) -> None:
        msg = text.strip()
        if not msg:
            return
        if self.timeline and self.timeline[-1]["text"] == msg:
            return
        self.timeline.append({
            "time": time.strftime("%H:%M:%S"),
            "stage": stage,
            "text": msg[:140],
        })
        if len(self.timeline) > 10:
            self.timeline = self.timeline[-10:]

    def _set_transfer(
        self,
        *,
        active: bool = True,
        direction: str = "",
        file: str = "",
        progress_pct: int | None = None,
        transferred: str = "",
        total: str = "",
        speed: str = "",
        eta: str = "",
    ) -> None:
        if direction:
            self._last_transfer_dir = direction
        if file:
            self._last_transfer_file = file
        self.transfer = {
            "active": active,
            "direction": direction or self._last_transfer_dir or "Truyền file",
            "file": file or self._last_transfer_file or "--",
            "progress_pct": progress_pct if progress_pct is not None else self.transfer.get("progress_pct", 0),
            "transferred": transferred or self.transfer.get("transferred", ""),
            "total": total or self.transfer.get("total", ""),
            "speed": speed or self.transfer.get("speed", ""),
            "eta": eta or self.transfer.get("eta", ""),
            "updated_at": time.time(),
        }

    def _speed_to_mbs(self, val: float, unit: str) -> float:
        u = unit.lower()
        if "gib" in u or "gb" in u:
            return val * 1024.0
        if "kib" in u or "kb" in u:
            return val / 1024.0
        if "b/s" in u and "mib" not in u and "mb" not in u:
            return val / (1024.0 * 1024.0)
        return val

    def _set_stage(self, st: str) -> None:
        order, _ = self._stage_meta()
        if st not in order:
            return
        idx = order.index(st)
        for i, k in enumerate(order):
            if i < idx and k in self.stages and self.stages[k]["status"] not in ("done", "skipped"):
                self.stages[k]["status"] = "done"
                self.stages[k]["percent"] = 100
        self.current_stage = st
        if st in self.stages and self.stages[st]["status"] in ("pending", "skipped"):
            self.stages[st]["status"] = "running"

    def _push_detail(self, st: dict[str, Any], msg: str) -> None:
        m = msg.strip()
        if not m:
            return
        details = st.setdefault("details", [])
        if not details or details[-1] != m:
            details.append(m[:110])
            if len(details) > 4:
                del details[:-4]

    def feed_line(self, line: str) -> None:
        s = line.strip()
        if not s:
            return
        self.logs.append(s[-260:])
        if len(self.logs) > 200:
            self.logs = self.logs[-200:]

        # Explicit stage markers from agy
        m_st = re.search(r"\[STAGE:(C[0-4]|R[1-4]|DONE)\]", s)
        if m_st:
            tag = m_st.group(1)
            order, _ = self._stage_meta()
            if tag == "DONE":
                for k in order:
                    if k in self.stages and self.stages[k]["status"] != "skipped":
                        self.stages[k]["status"] = "done"
                        self.stages[k]["percent"] = 100
                self.status = "done"
                self.finished_at = time.time()
                self.current_action = "Hoàn tất toàn bộ quy trình!"
                return
            self._set_stage(tag)

        # Auto-detect stage & substage from script logs
        if self.mode == "review":
            if "--dry-run-hud" in s or "[VALIDATE-SCRIPT]" in s:
                self._set_stage("R2")
            elif any(k in s for k in ("run_review_gpu.py", "[TTS-PRESET]", "[TTS-CLONE]", "[RENDER]", "[RENDER-PROG]", "[RENDER-DONE]")):
                self._set_stage("R3")
            elif any(k in s for k in ("youtube_review_vi.txt", "silencedetect", "[REVIEW-COMPLETE]")):
                if "youtube_review_vi" in s or "silencedetect" in s:
                    self._set_stage("R4")
        else:
            if "--mode prep" in s or "p1_prep" in s or "[3.1-BANDIT]" in s or "[EXTRACT-W" in s:
                self._set_stage("C1")
            elif "audit_step4.py" in s or "HO_SO_NHAN_VAT" in s or "pronoun-auditor" in s:
                self._set_stage("C2")
            elif "--mode step5" in s or "_step5" in s or "[GPU-W" in s or "VieNeu" in s:
                self._set_stage("C3")
            elif "audit_final_video.py" in s or "youtube_trend_scan.py" in s or "youtube_vi.txt" in s:
                self._set_stage("C4")

        st = self.stages.get(self.current_stage)
        if not st:
            return

        if s.startswith("[TOOL]") or s.startswith("[AGY-ERROR]") or "[GPU:" in s or "[GPU-" in s or "[OK]" in s or "[PUSH-OK]" in s or "[PULL-OK]" in s or "ERRORS:" in s:
            self._push_detail(st, s)
            if s.startswith("[TOOL]"):
                self.current_action = s[:120]
                self._add_timeline(self.current_stage, s[7:].strip()[:120])
            elif s.startswith("[AGY-ERROR]"):
                self._add_timeline(self.current_stage, s[:120])
            elif "[PUSH-OK]" in s or "[PULL-OK]" in s or "[GPU->DRIVE-OK]" in s:
                self._add_timeline(self.current_stage, s[:120])

        # 0. Nhận diện hướng truyền file & tên file từ log rclone / bridge / scp
        low_s = s.lower()
        if "rclone " in low_s and ("copy" in low_s or "sync" in low_s or "move" in low_s):
            m_rc_cmd = re.search(r"rclone\s+(?:copyto|copy|sync|move)\s+(?:-\S+\s+)*\"?([^\"\s]+)\"?\s+\"?([^\"\s]+)\"?", s, re.IGNORECASE)
            if m_rc_cmd:
                src_p, dst_p = m_rc_cmd.group(1), m_rc_cmd.group(2)
                src_is_drive = src_p.startswith("gdrive:")
                dst_is_drive = dst_p.startswith("gdrive:")
                if src_is_drive and not dst_is_drive:
                    direction = "Drive → Vast" if self.current_stage in ("C1", "C3", "R1", "R3") else "Drive → Local"
                    fname = src_p.rstrip("/").split("/")[-1]
                elif dst_is_drive and not src_is_drive:
                    direction = "Vast → Drive" if self.current_stage in ("C1", "C3", "R1", "R3") else "Local → Drive"
                    fname = src_p.rstrip("/\\").split("/")[-1].split("\\")[-1]
                else:
                    direction = "Đồng bộ file"
                    fname = dst_p.rstrip("/").split("/")[-1]
                self._set_transfer(active=True, direction=direction, file=fname, progress_pct=0, speed="", eta="")
                self.current_action = f"{direction}: {fname}"
                self._add_timeline(self.current_stage, f"{direction} · {fname}")

        if "[DRIVE->GPU]" in s or "DRIVE->GPU" in s:
            m_f = re.search(r"DRIVE->GPU\]?\s*[:\-]?\s*([^\s]+)", s)
            fname = m_f.group(1).split("/")[-1] if m_f else self._last_transfer_file
            self._set_transfer(active=True, direction="Drive → Vast", file=fname, progress_pct=0)
            self.current_action = f"Drive → Vast: {fname or 'đang tải...'}"
            self._add_timeline(self.current_stage, self.current_action)
        elif "[GPU->DRIVE]" in s or "GPU->DRIVE]" in s:
            if "OK" in s:
                self._set_transfer(active=False, direction="Vast → Drive", progress_pct=100, eta="0s")
            else:
                m_f = re.search(r"GPU->DRIVE\]?\s*[:\-]?\s*([^\s]+)", s)
                fname = m_f.group(1).split("/")[-1] if m_f else self._last_transfer_file
                self._set_transfer(active=True, direction="Vast → Drive", file=fname, progress_pct=0)
                self.current_action = f"Vast → Drive: {fname or 'đang đẩy...'}"
                self._add_timeline(self.current_stage, self.current_action)
        elif "[LOCAL->GPU]" in s or "[PUSH-OK]" in s or "[PULL-OK]" in s:
            m_f = re.search(r"(?:LOCAL->GPU|PUSH-OK|PULL-OK)\]?\s*[:\-]?\s*([^\s]+)", s)
            fname = m_f.group(1).split("/")[-1].split("\\")[-1] if m_f else self._last_transfer_file
            if "[PUSH-OK]" in s:
                self._set_transfer(active=False, direction="Local → Vast", file=fname, progress_pct=100, eta="0s")
            elif "[PULL-OK]" in s:
                self._set_transfer(active=False, direction="Vast → Local", file=fname, progress_pct=100, eta="0s")
            else:
                self._set_transfer(active=True, direction="Local → Vast", file=fname)
                self.current_action = f"Local → Vast: {fname or 'đang đẩy...'}"

        # Bắt tiến độ từng file rclone dạng: " *  path/to/file.mp4: 45% /3.655Gi, 24.512Mi/s, 1m23s"
        m_rc_file = re.search(r"\*\s*([^:]+):\s*(\d+)%\s*/([^,\s]+),\s*([\d.]+\s*[KMGTP]?i?B?/s),\s*([^\s,]+)", s)
        if m_rc_file:
            fname = m_rc_file.group(1).strip().split("/")[-1]
            pct_f = int(m_rc_file.group(2))
            total_f = m_rc_file.group(3).strip()
            spd_raw = m_rc_file.group(4).strip()
            eta_f = m_rc_file.group(5).strip()
            m_spd = re.search(r"([\d.]+)\s*([KMGTP]?i?B?/s)", spd_raw, re.IGNORECASE)
            if m_spd:
                mbs = self._speed_to_mbs(float(m_spd.group(1)), m_spd.group(2))
                cmp = _cmp_baseline(mbs, BASELINES["rclone_mbs"])
                st["speed_text"] = f"{mbs:.1f} MB/s (ETA {eta_f})"
                st["baseline_text"] = cmp["text"]
                st["verdict"] = cmp["verdict"]
                spd_disp = f"{mbs:.1f} MB/s"
            else:
                spd_disp = spd_raw
            self._set_transfer(
                active=pct_f < 100,
                file=fname,
                progress_pct=pct_f,
                total=total_f,
                speed=spd_disp,
                eta=eta_f,
            )
            dir_lbl = self.transfer.get("direction") or "Truyền file"
            self.current_action = f"{dir_lbl}: {fname} ({pct_f}% · {spd_disp} · ETA {eta_f})"

        # Bắt dòng tổng kết rclone: "Transferred: 1.234 GiB / 3.655 GiB, 34%, 24.512 MiB/s, ETA 1m40s"
        m_rc_sum = re.search(
            r"Transferred:\s*([\d.]+\s*\S+)\s*/\s*([\d.]+\s*\S+),\s*(\d+)%,\s*([\d.]+\s*[KMGTP]?i?B?/s),\s*ETA\s*(\S+)",
            s,
            re.IGNORECASE,
        )
        if m_rc_sum:
            done_sz, tot_sz = m_rc_sum.group(1), m_rc_sum.group(2)
            pct_f = int(m_rc_sum.group(3))
            spd_raw, eta_f = m_rc_sum.group(4), m_rc_sum.group(5)
            m_spd = re.search(r"([\d.]+)\s*([KMGTP]?i?B?/s)", spd_raw, re.IGNORECASE)
            if m_spd:
                mbs = self._speed_to_mbs(float(m_spd.group(1)), m_spd.group(2))
                cmp = _cmp_baseline(mbs, BASELINES["rclone_mbs"])
                st["speed_text"] = f"{mbs:.1f} MB/s (ETA {eta_f})"
                st["baseline_text"] = cmp["text"]
                st["verdict"] = cmp["verdict"]
                spd_disp = f"{mbs:.1f} MB/s"
            else:
                spd_disp = spd_raw
            self._set_transfer(
                active=pct_f < 100,
                progress_pct=pct_f,
                transferred=done_sz,
                total=tot_sz,
                speed=spd_disp,
                eta=eta_f,
            )
            dir_lbl = self.transfer.get("direction") or "Truyền file"
            fname = self.transfer.get("file") or "dữ liệu"
            self.current_action = f"{dir_lbl}: {fname} · {done_sz}/{tot_sz} ({pct_f}% · {spd_disp} · ETA {eta_f})"

        # Nhận diện các tác vụ môi trường / thuê GPU rõ ràng
        if "find-gpu" in s:
            self.current_action = "Đang tìm GPU Vast.ai phù hợp..."
            self._add_timeline(self.current_stage, self.current_action)
        elif "create instance" in low_s:
            self.current_action = "Đang thuê & khởi tạo GPU trên Vast.ai..."
            self._add_timeline(self.current_stage, self.current_action)
        elif "setup_remote_env" in s or "uv pip install" in s:
            self.current_action = "Đang cài môi trường & model trên GPU..."
            self._add_timeline(self.current_stage, self.current_action)

        # 1. Step 1 normalize fps
        m_norm = re.search(r"frame=\s*\d+\s+fps=\s*([\d.]+).*speed=\s*([\d.]+)x", s)
        if m_norm and self.current_stage in ("C1", "R1"):
            fps = float(m_norm.group(1))
            spd = float(m_norm.group(2))
            if fps > 5:
                cmp = _cmp_baseline(fps, BASELINES["norm_fps"])
                st["percent"] = max(st["percent"], 20)
                st["substage"] = "Bước 1 · Chuẩn hóa 1080p"
                st["speed_text"] = f"{fps:.0f} fps/luồng ({spd:.1f}x)"
                st["baseline_text"] = cmp["text"]
                st["verdict"] = cmp["verdict"]
                self.current_action = f"Chuẩn hóa video: {st['speed_text']}"

        # 2. BandIt v2
        m_band = re.search(r"\[3\.1-BANDIT\]\s+Separating chunk\s+(\d+)/(\d+)", s)
        if m_band and self.current_stage == "C1":
            c_i, c_n = int(m_band.group(1)), int(m_band.group(2))
            now = time.time()
            if c_i == 1 and self._bandit_t0 == 0.0:
                self._bandit_t0 = now
            elif c_i > 1 and self._bandit_t0 > 0:
                avg_s = (now - self._bandit_t0) / (c_i - 1)
                cmp = _cmp_baseline(avg_s, BASELINES["bandit_s"], higher_is_faster=False)
                st["speed_text"] = f"{avg_s:.0f}s / chunk"
                st["baseline_text"] = cmp["text"]
                st["verdict"] = cmp["verdict"]
            st["percent"] = max(st["percent"], 35 + int((c_i / max(c_n, 1)) * 25))
            st["substage"] = f"Bước 3.1 · Tách âm BandIt ({c_i}/{c_n})"
            self.current_action = st["substage"]

        # 3. PyNvVideoCodec Extract
        m_ext = re.search(r"\[EXTRACT-W\d+\]\s+\d+/\d+\s+\(([\d.]+)%\)\s+@\s+([\d.]+)\s+fps", s)
        if m_ext and self.current_stage in ("C1", "R1"):
            p_ext, fps = float(m_ext.group(1)), float(m_ext.group(2))
            cmp = _cmp_baseline(fps, BASELINES["ocr_extract_fps"])
            st["percent"] = max(st["percent"], 60 + int(p_ext * 0.2))
            st["substage"] = f"Bước 3.2 · Quét khung ({p_ext:.0f}%)"
            st["speed_text"] = f"{fps:.0f} fps/luồng"
            st["baseline_text"] = cmp["text"]
            st["verdict"] = cmp["verdict"]
            self.current_action = f"Quét hardsub GPU: {st['speed_text']}"

        # 4. PP-OCRv5
        m_ocr = re.search(r"\[PASS1-PPOCRv5\s+(\d+)/(\d+)\]", s)
        if m_ocr and self.current_stage in ("C1", "R1"):
            a, b = int(m_ocr.group(1)), int(m_ocr.group(2))
            st["percent"] = max(st["percent"], 82 + int((a / max(b, 1)) * 15))
            st["substage"] = f"Bước 3.3 · OCR PP-OCRv5 ({a}/{b})"
            self.current_action = st["substage"]

        if "[GPU->DRIVE-OK]" in s and self.current_stage in ("C1", "R1"):
            st["percent"] = 100
            if self.current_stage == "C1":
                st["status"] = "done"
            st["substage"] = "Xong Prep & đẩy Drive"

        # 5. Stage 2 AI
        if self.current_stage == "C2":
            if "HO_SO_NHAN_VAT" in s:
                st["percent"] = max(st["percent"], 20)
                st["substage"] = "Lập hồ sơ nhân vật"
            elif "role_lines.json" in s and "audit" not in s:
                st["percent"] = max(st["percent"], 55)
                st["substage"] = "Đang dịch thoại VI"
            elif "audit_step4.py" in s:
                st["percent"] = max(st["percent"], 75)
                st["substage"] = "Kiểm toán Step 4"
            elif "ERRORS: 0" in s:
                st["percent"] = 100
                st["status"] = "done"
                st["substage"] = "Sạch 0 ERROR"
            st["speed_text"] = "agy CLI"
            st["baseline_text"] = "Tự động"

        # 6. Stage 3 Render GPU
        m_ren = re.search(r"\[GPU-W\d+\]\s+frames=\d+/\d+\s+\(([\d.]+)%\)\s+fps=([\d.]+)\s+speed=([\d.]+)x", s)
        if m_ren and self.current_stage == "C3":
            pct_r, fps, spd = float(m_ren.group(1)), float(m_ren.group(2)), float(m_ren.group(3))
            cmp = _cmp_baseline(fps, BASELINES["render_fps"])
            st["percent"] = max(st["percent"], 45 + int(pct_r * 0.45))
            st["substage"] = f"Render 1080p ({pct_r:.0f}%)"
            st["speed_text"] = f"{fps:.0f} fps ({spd:.1f}x)"
            st["baseline_text"] = cmp["text"]
            st["verdict"] = cmp["verdict"]
            self.current_action = f"Render GPU: {st['speed_text']}"

        # 7. rclone speed (fallback ngắn)
        m_rc = re.search(r"([\d.]+)\s+([KMG]?i?B/s),\s+ETA\s+(\S+)", s)
        if m_rc and not m_rc_sum and not m_rc_file and self.current_stage in ("C1", "C3", "C4", "R1", "R3", "R4"):
            mbs = self._speed_to_mbs(float(m_rc.group(1)), m_rc.group(2))
            eta = m_rc.group(3)
            cmp = _cmp_baseline(mbs, BASELINES["rclone_mbs"])
            st["speed_text"] = f"{mbs:.1f} MB/s (ETA {eta})"
            st["baseline_text"] = cmp["text"]
            st["verdict"] = cmp["verdict"]
            self._set_transfer(active=True, speed=f"{mbs:.1f} MB/s", eta=eta)

        if "[GPU->DRIVE-OK]" in s and self.current_stage == "C3":
            st["percent"] = 100
            st["status"] = "done"
            st["substage"] = "Đã đẩy thành phẩm lên Drive"

        # 8. Stage 4
        if self.current_stage == "C4":
            if "audit_final_video" in s:
                st["percent"] = max(st["percent"], 35)
                st["substage"] = "Kiểm toán cuối"
            elif "youtube_trend_scan" in s:
                st["percent"] = max(st["percent"], 65)
                st["substage"] = "Quét SEO VN"
            elif "youtube_vi.txt" in s:
                st["percent"] = max(st["percent"], 90)
                st["substage"] = "Xuất youtube_vi.txt"

        # 9. Review mode telemetry
        if self.mode == "review":
            if self.current_stage == "R1":
                if "[TRY-OFFER" in s or "[GPU-CREATED]" in s or "[SSH-READY]" in s:
                    st["percent"] = max(st["percent"], 8)
                    st["substage"] = "Đang khởi tạo GPU Vast.ai (R1)"
                    self.current_action = s[:120]
            elif self.current_stage == "R2":
                if "[VALIDATE-SCRIPT]" in s:
                    st["percent"] = 100
                    st["status"] = "done"
                    st["substage"] = "Đã kiểm định kịch bản & overlay"
                    self._push_detail(st, s)
            elif self.current_stage == "R3":
                if "[TRY-OFFER" in s or "[GPU-CREATED]" in s:
                    st["percent"] = max(st["percent"], 8)
                    st["substage"] = "Đang khởi tạo GPU Vast.ai"
                    self.current_action = s[:120]
                elif "[SETUP-" in s or "[DRIVE->GPU]" in s:
                    st["percent"] = max(st["percent"], 16)
                    st["substage"] = "Cài môi trường & kéo source"
                    self.current_action = s[:120]
                elif "[TTS-PRESET]" in s or "[TTS-CLONE]" in s:
                    st["percent"] = max(st["percent"], 24)
                    st["substage"] = "Đang tổng hợp giọng đọc VieNeu"
                    self.current_action = s[:120]
                elif "[TTS-DONE]" in s:
                    st["percent"] = max(st["percent"], 40)
                    st["substage"] = "Xong TTS, chuẩn bị render NVENC"
                    self.current_action = s[:120]
                m_rp = re.search(r"\[RENDER-PROG\]\s+(\d+)/(\d+)\s+cuts\s+\(([\d.]+)s\)", s)
                if m_rp:
                    cur_c, tot_c, sec_c = int(m_rp.group(1)), int(m_rp.group(2)), float(m_rp.group(3))
                    st["percent"] = max(st["percent"], 40 + int((cur_c / max(tot_c, 1)) * 48))
                    st["substage"] = f"Render cắt cảnh ({cur_c}/{tot_c} cuts)"
                    st["speed_text"] = f"{cur_c / max(sec_c, 0.1):.2f} cuts/s"
                    st["baseline_text"] = "NVENC 3x"
                    self.current_action = f"Render 16:9: {cur_c}/{tot_c} cuts ({sec_c:.0f}s)"
                m_rd = re.search(r"\[RENDER-DONE\]\s+(\d+)\s+frames\s+in\s+([\d.]+)s\s+\(([\d.]+)\s+fps\)", s)
                if m_rd:
                    fps_r = float(m_rd.group(3))
                    st["percent"] = max(st["percent"], 90)
                    st["substage"] = "Đã ghép MP4, đang đẩy Drive"
                    st["speed_text"] = f"{fps_r:.1f} fps"
                    st["baseline_text"] = "0.000s drift"
                    st["verdict"] = "fast"
                elif "[GPU->DRIVE]" in s or "[PULL]" in s:
                    st["percent"] = max(st["percent"], 95)
                    st["substage"] = "Đồng bộ Drive & tải về máy"
                elif "[SUCCESS]" in s:
                    st["percent"] = 100
                    st["status"] = "done"
                    st["substage"] = "Xong Render GPU & Drive"
            elif self.current_stage == "R4":
                if "youtube_review_vi" in s:
                    st["percent"] = max(st["percent"], 80)
                    st["substage"] = "Đã xuất youtube_review_vi.txt"
                elif "VAST_INSTANCES: 0" in s or "list_instances" in s:
                    st["percent"] = max(st["percent"], 92)
                    st["substage"] = "Đã xác nhận 0 GPU chạy"

    def to_dict(self) -> dict[str, Any]:
        order, _ = self._stage_meta()
        elapsed = int((self.finished_at or time.time()) - self.started_at) if self.started_at else 0
        return {
            "status": self.status,
            "mode": self.mode,
            "current_stage": self.current_stage,
            "series_name": self.series_name,
            "slug": self.slug,
            "source_folder": self.source_folder,
            "parts": self.parts,
            "elapsed_sec": elapsed,
            "current_action": self.current_action,
            "error_message": self.error_message,
            "session_tokens": self.session_tokens,
            "transfer": self.transfer if self.transfer else None,
            "timeline": self.timeline[-8:],
            "stages": [self.stages[k] for k in order if k in self.stages] if self.stages else [],
            "review_parts": self.review_parts,
            "active_lanes": self.active_lanes,
            "logs": self.logs[-150:],
        }
