const $ = (id) => document.getElementById(id);

const DEFAULT_STAGES = [
  { id: "C0", label: "Test bản quyền", status: "pending", percent: 0, substage: "Chờ", speed_text: "--", baseline_text: "--", verdict: "normal" },
  { id: "C1", label: "Prep GPU (Norm · Tách âm · OCR)", status: "pending", percent: 0, substage: "Chờ", speed_text: "--", baseline_text: "--", verdict: "normal" },
  { id: "C2", label: "AI Dịch & Audit (agy)", status: "pending", percent: 0, substage: "Chờ", speed_text: "--", baseline_text: "--", verdict: "normal" },
  { id: "C3", label: "Dub Ngọc Huyền & Render 1080p", status: "pending", percent: 0, substage: "Chờ", speed_text: "--", baseline_text: "--", verdict: "normal" },
  { id: "C4", label: "Kiểm toán & SEO Drive", status: "pending", percent: 0, substage: "Chờ", speed_text: "--", baseline_text: "--", verdict: "normal" },
];

const DEFAULT_REVIEW_STAGES = [
  { id: "R1", label: "Chuẩn bị nguồn & Transcript", status: "pending", percent: 0, substage: "Chờ", speed_text: "--", baseline_text: "--", verdict: "normal" },
  { id: "R2", label: "Kịch bản (1:3 / 1:4) & Dry-run", status: "pending", percent: 0, substage: "Chờ", speed_text: "--", baseline_text: "--", verdict: "normal" },
  { id: "R3", label: "TTS Ngọc Huyền & Render 16:9 GPU", status: "pending", percent: 0, substage: "Chờ", speed_text: "--", baseline_text: "--", verdict: "normal" },
  { id: "R4", label: "QC Video · SEO & Drive Sync", status: "pending", percent: 0, substage: "Chờ", speed_text: "--", baseline_text: "--", verdict: "normal" },
];

let nextId = "019";
let revInspectCache = null;
let userToggledLog = false;
let pollInFlight = false;
const notifyState = {
  initialized: false,
  jobKey: "",
  status: "",
  stages: {},
  partCells: {},
  mergeStatus: "",
};

function isNotifyEnabled() {
  if (!("Notification" in window) || Notification.permission !== "granted") return false;
  try {
    return localStorage.getItem("mt_notify_enabled") !== "0";
  } catch (e) {
    return true;
  }
}

function updateNotifyUI() {
  const btn = $("btnNotify");
  const callout = $("notifyCallout");
  if (!("Notification" in window)) {
    if (btn) btn.classList.add("hidden");
    if (callout) callout.classList.add("hidden");
    return;
  }
  const perm = Notification.permission;
  if (callout) callout.classList.toggle("hidden", perm !== "default");
  if (!btn) return;
  btn.classList.remove("hidden", "ask", "on", "off");
  if (perm === "default") {
    btn.textContent = "🔔 Bật thông báo";
    btn.classList.add("ask");
  } else if (perm === "denied") {
    btn.textContent = "🔕 Đã chặn TB";
    btn.classList.add("off");
  } else if (isNotifyEnabled()) {
    btn.textContent = "🔔 Thông báo: BẬT";
    btn.classList.add("on");
  } else {
    btn.textContent = "🔕 Thông báo: TẮT";
    btn.classList.add("off");
  }
}

function sendBrowserNotification(title, body, opts = {}) {
  if (!isNotifyEnabled()) return;
  try {
    const n = new Notification(title, {
      body: body || "",
      tag: opts.tag || undefined,
      requireInteraction: Boolean(opts.requireInteraction),
      silent: false,
    });
    n.onclick = () => {
      try { window.focus(); } catch (e) {}
      n.close();
    };
  } catch (e) { /* ignore */ }
}

async function handleNotifyClick() {
  if (!("Notification" in window)) {
    alert("Trình duyệt không hỗ trợ Web Notifications.");
    return;
  }
  const perm = Notification.permission;
  if (perm === "default") {
    try {
      const p = await Notification.requestPermission();
      if (p === "granted") {
        try { localStorage.setItem("mt_notify_enabled", "1"); } catch (e) {}
        updateNotifyUI();
        sendBrowserNotification(
          "✅ Đã bật thông báo MT-Reel Auto Tool",
          "Trình duyệt sẽ tự hiện popup góc màn hình mỗi khi xong từng phần / từng chặng hoặc hoàn tất video.",
          { tag: "mt-notify-test" }
        );
      } else {
        updateNotifyUI();
      }
    } catch (e) {
      updateNotifyUI();
    }
    return;
  }
  if (perm === "denied") {
    alert("Quyền Thông báo đang bị chặn cho 127.0.0.1:8788. Hãy bấm biểu tượng ổ khóa/cài đặt cạnh thanh URL trình duyệt → Thông báo (Notifications) → Cho phép (Allow).");
    return;
  }
  const nextVal = isNotifyEnabled() ? "0" : "1";
  try { localStorage.setItem("mt_notify_enabled", nextVal); } catch (e) {}
  updateNotifyUI();
  if (nextVal === "1") {
    sendBrowserNotification("🔔 Đã bật lại thông báo", "Sẽ tự báo mỗi khi xong từng tiến trình.", { tag: "mt-notify-test" });
  }
}

function maybeAskNotifyOnStart() {
  if ("Notification" in window && Notification.permission === "default") {
    Notification.requestPermission().then(() => updateNotifyUI()).catch(() => {});
  }
}

async function handleTestNotifyClick() {
  if (!("Notification" in window)) {
    alert("Trình duyệt không hỗ trợ Web Notifications.");
    return;
  }
  if (Notification.permission === "default") {
    await handleNotifyClick();
    return;
  }
  if (Notification.permission === "denied") {
    alert("Quyền Thông báo đang bị chặn cho 127.0.0.1:8788. Hãy bấm biểu tượng ổ khóa/cài đặt cạnh thanh URL trình duyệt → Thông báo (Notifications) → Cho phép (Allow).");
    return;
  }
  try { localStorage.setItem("mt_notify_enabled", "1"); } catch (e) {}
  updateNotifyUI();
  sendBrowserNotification(
    "🔔 Thông báo thử nghiệm thành công!",
    "Popup trình duyệt hoạt động tốt — sẽ tự hiện góc màn hình mỗi khi xong OCR & Grids hoặc Kịch bản & Dry-run từng phần.",
    { tag: `mt-test-${Date.now()}`, requireInteraction: true }
  );
}

function shortSeriesLabel(name) {
  const s = String(name || "").replace(/^\d+_/, "").trim();
  return s || String(name || "MT-Reel");
}

function checkAndNotifyMilestones(d) {
  const jobKey = `${d.mode || ""}|${d.series_name || ""}|${d.parts || ""}`;
  const curMerge = (d.merge && d.merge.status) || "idle";
  const sLbl = shortSeriesLabel(d.series_name);

  if (notifyState.initialized && notifyState.mergeStatus === "running" && (curMerge === "done" || curMerge === "error")) {
    if (curMerge === "done") {
      sendBrowserNotification("🎬 Đã gộp Video Full xong!", (d.merge && d.merge.message) || "Hoàn tất gộp lossless.", {
        tag: "mt-merge-done",
        requireInteraction: true,
      });
    } else {
      sendBrowserNotification("❌ Lỗi gộp Video Full", (d.merge && d.merge.message) || "Kiểm tra lại tiến trình gộp.", {
        tag: "mt-merge-err",
        requireInteraction: true,
      });
    }
  }

  if (!notifyState.initialized || notifyState.jobKey !== jobKey) {
    notifyState.initialized = true;
    notifyState.jobKey = jobKey;
    notifyState.status = d.status || "idle";
    notifyState.stages = {};
    for (const st of (d.stages || [])) {
      notifyState.stages[st.id] = st.status;
    }
    notifyState.partCells = {};
    for (const row of (d.review_parts || [])) {
      for (const rk of ["r1", "r2", "r3", "r4"]) {
        notifyState.partCells[`${row.part}:${rk}`] = row[rk]?.status || "pending";
      }
    }
    notifyState.mergeStatus = curMerge;
    return;
  }

  const totalPts = (d.review_parts || []).length;
  const doneCounts = {
    r1: (d.review_parts || []).filter((r) => r.r1?.status === "done").length,
    r2: (d.review_parts || []).filter((r) => r.r2?.status === "done").length,
    r3: (d.review_parts || []).filter((r) => r.r3?.status === "done").length,
  };

  for (const st of (d.stages || [])) {
    const prev = notifyState.stages[st.id];
    if (prev && prev !== "done" && prev !== "skipped" && st.status === "done") {
      if (d.mode === "review" && totalPts >= 1) {
        if (st.id === "R4") {
          sendBrowserNotification(
            `✅ Hoàn tất Gộp & SEO R4 — ${sLbl}`,
            `${st.label} · ${st.substage || "Hoàn tất 100%"}`,
            { tag: `mt-stage-${jobKey}-${st.id}-${Date.now()}`, requireInteraction: true }
          );
        }
      } else {
        sendBrowserNotification(
          `✅ Xong chặng ${st.id} (${d.parts || "P1"}) — ${sLbl}`,
          `${st.label} · ${st.substage || "Hoàn tất 100%"}`,
          { tag: `mt-stage-${jobKey}-${st.id}-${Date.now()}`, requireInteraction: true }
        );
      }
    }
    notifyState.stages[st.id] = st.status;
  }

  for (const row of (d.review_parts || [])) {
    for (const rk of ["r1", "r2", "r3"]) {
      const cellKey = `${row.part}:${rk}`;
      const prev = notifyState.partCells[cellKey];
      const cur = row[rk]?.status || "pending";
      if (prev && prev !== "done" && cur === "done") {
        if (rk === "r1") {
          sendBrowserNotification(
            `🔍 [${row.part}] Xong OCR & Grids (${doneCounts.r1}/${totalPts} phần)`,
            `${sLbl} · ${row.part}: ${row.r1?.text || "Hoàn tất OCR & Grids"}`,
            { tag: `mt-part-${row.part}-r1-${Date.now()}`, requireInteraction: true }
          );
        } else if (rk === "r2") {
          sendBrowserNotification(
            `📝 [${row.part}] Xong Kịch bản & Dry-run (${doneCounts.r2}/${totalPts} phần)`,
            `${sLbl} · ${row.part}: ${row.r2?.text || "Đạt kiểm định Dry-run"}`,
            { tag: `mt-part-${row.part}-r2-${Date.now()}`, requireInteraction: true }
          );
        } else if (rk === "r3") {
          sendBrowserNotification(
            `🎬 [${row.part}] Xong Lồng tiếng & Render MP4 (${doneCounts.r3}/${totalPts} phần)`,
            `${sLbl} · ${row.part}: ${row.r3?.text || "Đã xuất video Review"}`,
            { tag: `mt-part-${row.part}-r3-${Date.now()}`, requireInteraction: true }
          );
        }
      }
      notifyState.partCells[cellKey] = cur;
    }
    notifyState.partCells[`${row.part}:r4`] = row.r4?.status || "pending";
  }

  if (notifyState.status === "running" && d.status === "done") {
    sendBrowserNotification(
      `🎉 HOÀN TẤT TOÀN BỘ: ${sLbl} (${d.parts || ""})`,
      `Đã chạy xong trong ${fmtSec(d.elapsed_sec || 0)} · Sẵn sàng kiểm tra thành phẩm!`,
      { tag: `mt-job-done-${Date.now()}`, requireInteraction: true }
    );
  } else if (notifyState.status === "running" && d.status === "error") {
    sendBrowserNotification(
      `❌ LỖI TIẾN TRÌNH: ${sLbl} (${d.parts || ""})`,
      d.error_message || d.current_action || "Mở giao diện để kiểm tra lỗi",
      { tag: `mt-job-err-${Date.now()}`, requireInteraction: true }
    );
  }

  notifyState.status = d.status || "idle";
  notifyState.mergeStatus = curMerge;
}

function updatePageTitle(d) {
  if (d.status === "running") {
    const cur = (d.stages || []).find((s) => s.id === d.current_stage) || (d.stages || []).find((s) => s.status === "running");
    const pctStr = cur ? ` ${cur.percent}%` : "";
    document.title = `[${d.current_stage || "RUN"}${pctStr}] ${shortSeriesLabel(d.series_name)} · MT-Reel`;
  } else if (d.status === "done") {
    document.title = `✅ Xong · ${shortSeriesLabel(d.series_name)} · MT-Reel`;
  } else if (d.status === "error") {
    document.title = `❌ Lỗi · ${shortSeriesLabel(d.series_name)} · MT-Reel`;
  } else {
    document.title = "MT-Reel Auto Tool";
  }
}

function switchTab(tab) {
  const isRev = tab === "review";
  $("tabBtnFull").classList.toggle("active", !isRev);
  $("tabBtnReview").classList.toggle("active", isRev);
  $("paneFull").classList.toggle("hidden", isRev);
  $("paneReview").classList.toggle("hidden", !isRev);
  try { localStorage.setItem("mt_active_tab", isRev ? "review" : "full"); } catch (e) {}
}

$("tabBtnFull").addEventListener("click", () => switchTab("full"));
$("tabBtnReview").addEventListener("click", () => switchTab("review"));

function toSlug(name) {
  const clean = name.replace(/^\d+_/, "").normalize("NFD").replace(/[\u0300-\u036f]/g, "");
  const ascii = clean.replace(/[^A-Za-z0-9]+/g, "");
  return ascii || `Phim${nextId}`;
}

function fmtSec(sec) {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

async function applySelectedFolder(path, name, mp4Count, sizeMb) {
  $("inpFolder").value = path;
  $("folderMeta").textContent = `${mp4Count} tập · ${sizeMb} MB · Đang nhận diện...`;
  const hasPrefix = /^\d{3}_/.test(name);
  $("inpSeries").value = hasPrefix ? name : `${nextId}_${name}`;
  $("inpSlug").value = toSlug(name);

  try {
    const res = await fetch(`/api/identify-source?folder=${encodeURIComponent(path)}`);
    if (!res.ok) throw new Error("identify failed");
    const info = await res.json();
    $("inpSeries").value = info.series_name;
    $("inpSlug").value = info.slug;
    $("inpParts").value = info.parts;
    const extras = [];
    if (info.matched) {
      extras.push(`Khớp cũ (${(info.existing_parts || []).join(",") || "chưa có P"} → ${info.parts})`);
      if (info.has_ho_so) extras.push("có Hồ sơ");
    } else {
      extras.push(`Phim mới (${info.parts})`);
    }
    if (info.poster_count > 0) extras.push(`${info.poster_count} ảnh`);
    if (info.txt_count > 0) extras.push(`${info.txt_count} txt`);
    $("folderMeta").textContent = `${info.mp4_count} tập · ${info.size_mb} MB · ${extras.join(" · ")}`;
  } catch (e) {
    $("folderMeta").textContent = `${mp4Count} tập · ${sizeMb} MB`;
  }
}

function escHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderLiveActivity(d) {
  const card = $("liveActivityCard");
  if (!card) return;
  const tr = d.transfer || {};
  const timeline = d.timeline || [];
  const hasAny = d.status === "running" || d.proc_alive || tr.file || timeline.length > 0;
  if (!hasAny) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");

  const trBlock = tr.file
    ? `
      <div class="transfer-box ${tr.active ? "active" : ""}">
        <div class="tr-head">
          <span class="tr-dir">${escHtml(tr.direction || "Truyền file")}</span>
          <b class="tr-file" title="${escHtml(tr.file)}">${escHtml(tr.file)}</b>
          <span class="tr-spd">${escHtml(tr.speed || (tr.active ? "Đang đo..." : "Hoàn tất"))}</span>
        </div>
        <div class="v-bar tr-bar"><div class="${tr.active ? "blue" : ""}" style="width:${Math.min(100, Math.max(0, tr.progress_pct || 0))}%"></div></div>
        <div class="tr-meta">
          <span>${tr.transferred && tr.total ? `${escHtml(tr.transferred)} / ${escHtml(tr.total)}` : (tr.total ? `Tổng: ${escHtml(tr.total)}` : "Đang cập nhật dung lượng...")}</span>
          <span>${tr.progress_pct || 0}%${tr.eta ? ` · ETA ${escHtml(tr.eta)}` : ""}</span>
        </div>
      </div>`
    : "";

  const tlBlock = timeline.length
    ? `
      <div class="timeline-box">
        <div class="tl-title">📋 Hoạt động gần nhất</div>
        <div class="tl-list">
          ${timeline.slice().reverse().map((it) => `
            <div class="tl-item">
              <span class="tl-time">${escHtml(it.time)}</span>
              <span class="tl-stage">${escHtml(it.stage)}</span>
              <span class="tl-text" title="${escHtml(it.text)}">${escHtml(it.text)}</span>
            </div>
          `).join("")}
        </div>
      </div>`
    : "";

  card.innerHTML = `
    <div class="live-head">
      <span class="live-badge">${escHtml(d.current_stage || "--")}</span>
      <span class="live-now" title="${escHtml(d.current_action || "")}">${escHtml(d.current_action || "Đang xử lý...")}</span>
    </div>
    ${(trBlock || tlBlock) ? `<div class="live-grid ${trBlock && tlBlock ? "two-col" : ""}">${trBlock}${tlBlock}</div>` : ""}
  `;
}

function renderStagesList(targetEl, stages, defaultList) {
  const list = stages && stages.length ? stages : defaultList;
  const icons = { pending: "⏳", running: "⚡", done: "✅", skipped: "⏭️", error: "❌" };
  targetEl.innerHTML = list.map((st) => {
    const det = (st.details || []).map((ln) => `<div title="${escHtml(ln)}">${escHtml(ln)}</div>`).join("");
    return `
    <div class="stage-card ${st.status}">
      <div class="st-top">
        <span class="st-code">${icons[st.status] || "⏳"} ${st.id}</span>
        <span class="st-pct">${st.percent}%</span>
      </div>
      <div class="st-name">${st.label}</div>
      <div class="bar-bg"><div class="bar-fill" style="width:${st.percent}%"></div></div>
      <div class="st-sub" title="${escHtml(st.substage)}">${escHtml(st.substage)}</div>
      <div class="st-metrics">
        <div>⚡ <b>${escHtml(st.speed_text)}</b></div>
        <span class="badge ${st.verdict}">${escHtml(st.baseline_text)}</span>
      </div>
      ${det ? `<div class="st-details">${det}</div>` : ""}
    </div>`;
  }).join("");
}

function renderStages(stages) {
  renderStagesList($("stagesGrid"), stages, DEFAULT_STAGES);
}

function renderReviewStages(stages) {
  renderStagesList($("reviewStagesGrid"), stages, DEFAULT_REVIEW_STAGES);
}

function renderReviewBoard(d) {
  const card = $("revBoardCard");
  if (!card) return;
  const rows = d.review_parts || [];
  const lanes = d.active_lanes || [];
  if (d.mode !== "review" || (!rows.length && !lanes.length)) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");

  const doneCount = rows.filter((r) =>
    r.r1?.status === "done" && r.r2?.status === "done" && r.r3?.status === "done" && r.r4?.status === "done"
  ).length;
  const icons = { done: "✅", running: "⚡", pending: "⏳" };
  const cellHtml = (c) => {
    const st = (c && c.status) || "pending";
    const txt = (c && c.text) || "Chờ";
    return `<span class="cell-pill ${escHtml(st)}" title="${escHtml(txt)}">${icons[st] || "⏳"} ${escHtml(txt)}</span>`;
  };

  const lanesHtml = lanes.length
    ? `<div class="lanes-strip">
        ${lanes.map((l) => `
          <div class="lane-pill">
            <span class="lane-dot"></span>
            <b class="lane-name">${escHtml(l.lane)}</b>
            <span class="lane-detail" title="${escHtml(l.detail)}">${escHtml(l.detail)}</span>
          </div>
        `).join("")}
      </div>`
    : "";

  const matrixHtml = rows.length
    ? `<div class="parts-matrix-wrap">
        <table class="parts-matrix">
          <thead>
            <tr>
              <th>Phần</th>
              <th>R1 · Nguồn &amp; OCR</th>
              <th>R2 · Kịch bản &amp; Dry-run</th>
              <th>R3 · TTS &amp; Render GPU</th>
              <th>R4 · Gộp &amp; SEO</th>
            </tr>
          </thead>
          <tbody>
            ${rows.map((r) => `
              <tr>
                <td class="pm-part">${escHtml(r.part)}</td>
                <td>${cellHtml(r.r1)}</td>
                <td>${cellHtml(r.r2)}</td>
                <td>${cellHtml(r.r3)}</td>
                <td>${cellHtml(r.r4)}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      </div>`
    : "";

  card.innerHTML = `
    <div class="rev-board-head">
      <div class="rev-board-title">🎬 Đang theo dõi trực tiếp: <b>${escHtml(d.series_name || "--")}</b> (${escHtml(d.parts || "P1")})</div>
      <div class="rev-board-meta">
        <span class="badge ${doneCount === rows.length && rows.length ? "fast" : "normal"}">Hoàn tất ${doneCount}/${rows.length} phần</span>
        <span class="rev-board-time">⏱️ ${fmtSec(d.elapsed_sec || 0)}</span>
      </div>
    </div>
    ${lanesHtml}
    ${matrixHtml}
  `;
}

function renderVastCard(gpus) {
  const card = $("vastDetailCard");
  if (!gpus || !gpus.length) {
    card.classList.add("hidden");
    return;
  }
  card.classList.remove("hidden");
  card.innerHTML = gpus.map((g) => {
    const diskPct = g.disk_total_gb > 0 ? Math.min(100, Math.round((g.disk_used_gb / g.disk_total_gb) * 100)) : 0;
    const utilPct = Math.min(100, Math.round(g.util_pct || 0));
    const est = (g.est_cost_usd || 0).toFixed(3);
    return `
      <div class="vast-head">
        <div>
          <div class="vast-title">🖥️ GPU #${g.id} · ${g.gpu || "--"} (${g.vram_gb || "--"} GB · CUDA ${g.cuda || "--"})</div>
          <div class="vast-sub">${g.geo || "--"} · Host #${g.host_id || "--"} · Machine #${g.machine_id || "--"} · SSH: <code>${g.ip_port || "--"}</code></div>
        </div>
        <span class="badge ${g.status === 'running' ? 'fast' : 'slow'}">${g.status || 'unknown'}</span>
      </div>
      <div class="vast-grid">
        <div class="v-stat">
          <span class="v-lbl">GPU Utilization</span>
          <span class="v-val">${utilPct}% · ${g.temp_c || "--"}°C</span>
          <div class="v-bar"><div class="${utilPct > 80 ? 'amber' : ''}" style="width:${utilPct}%"></div></div>
        </div>
        <div class="v-stat">
          <span class="v-lbl">Ổ cứng (Disk)</span>
          <span class="v-val">${g.disk_used_gb || 0} / ${g.disk_total_gb || 0} GB</span>
          <div class="v-bar"><div class="${diskPct > 80 ? 'amber' : ''}" style="width:${diskPct}%"></div></div>
        </div>
        <div class="v-stat">
          <span class="v-lbl">CPU · RAM</span>
          <span class="v-val">${g.cpu_util_pct || 0}% · ${g.ram_used_gb || 0}/${g.ram_total_gb || 0}G</span>
        </div>
        <div class="v-stat">
          <span class="v-lbl">Giá GPU + Disk</span>
          <span class="v-val">$${g.dph_base ?? g.dph}/h + $${g.dph_disk ?? 0}/h</span>
        </div>
        <div class="v-stat">
          <span class="v-lbl">Đã chạy · Tiền</span>
          <span class="v-val">${fmtSec(g.duration_sec || 0)} · ~$${est}</span>
        </div>
        <div class="v-stat">
          <span class="v-lbl">Mạng Down / Up</span>
          <span class="v-val">${g.inet_down || 0} / ${g.inet_up || 0} Mbps</span>
        </div>
      </div>
    `;
  }).join("<hr style='border:none;border-top:1px solid #233047;margin:12px 0;'/>");
}

async function loadSources() {
  const res = await fetch("/api/sources");
  const data = await res.json();
  nextId = data.next_id || "019";
  const sel = $("selQuickSource");
  const optsHtml = data.sources.map((s) =>
    `<option value="${s.path}" data-name="${s.name}" data-count="${s.mp4_count}" data-mb="${s.size_mb}">${s.name}</option>`
  ).join("");
  sel.innerHTML = `<option value="">-- Download/ --</option>` + optsHtml;
  const revQuick = $("selRevQuickSource");
  if (revQuick) {
    revQuick.innerHTML = `<option value="">-- Chọn nhanh từ Download/ --</option>` + optsHtml;
  }
  // Không tự điền folder đầu tiên khi chưa chạy; giữ trống khi rảnh
}

async function loadAgyInfo(refresh = false) {
  try {
    const res = await fetch(`/api/agy/info?refresh=${refresh}`);
    const d = await res.json();
    const pill = $("agyPill");
    $("agyAccount").textContent = d.account || "Chưa đăng nhập";
    $("agyQuota").textContent = d.quota_text || "--";
    pill.className = d.logged_in ? "pill" : "pill warn";
    $("btnAgyLogin").textContent = d.logged_in ? "🔑 Đổi TK agy" : "🔑 Đăng nhập agy";

    if (d.models && d.models.length) {
      const optsHtml = d.models.map((m) => `<option value="${m.id}">${m.label}</option>`).join("");
      ["selModel", "selRevModel"].forEach((sid) => {
        const sel = $(sid);
        if (!sel) return;
        const prev = sel.dataset.userPicked ? sel.value : "";
        sel.innerHTML = optsHtml;
        if (prev && d.models.some((m) => m.id === prev)) {
          sel.value = prev;
        } else if (d.models.some((m) => m.id === "gemini-pro-orchestrator")) {
          sel.value = "gemini-pro-orchestrator";
        } else if (d.models.some((m) => m.id === "gemini-4-carbon-high")) {
          sel.value = "gemini-4-carbon-high";
        }
      });
    }
    const activeSel = $("selRevModel") && !$("paneReview").classList.contains("hidden") ? $("selRevModel") : $("selModel");
    const selOpt = activeSel && activeSel.selectedOptions[0];
    $("agyModel").textContent = selOpt ? selOpt.textContent : (d.active_model || "Orchestrator (Carbon)");
  } catch (e) { /* ignore */ }
}

async function pollStatus() {
  if (pollInFlight) return;
  pollInFlight = true;
  try {
    const res = await fetch("/api/status");
    const d = await res.json();
    if (d.mode === "review") {
      renderStages(DEFAULT_STAGES);
      renderReviewStages(d.stages);
    } else {
      renderStages(d.stages);
      renderReviewStages(DEFAULT_REVIEW_STAGES);
    }
    $("actionText").textContent = d.current_action || "Sẵn sàng";
    $("statusDot").className = `dot ${d.status}`;
    $("timerPill").innerHTML = `⏱️ <b>${fmtSec(d.elapsed_sec || 0)}</b>`;
    if (d.session_tokens > 0) {
      $("agyQuota").textContent = `${(d.session_tokens / 1000).toFixed(1)}k tok phiên này`;
    }

    const gpus = d.vast_gpus || [];
    renderVastCard(gpus);
    renderReviewBoard(d);
    renderLiveActivity(d);
    const gpuPill = $("gpuPill");
    if (gpus.length >= 2) {
      const totalDph = gpus.reduce((s, g) => s + Number(g.dph || 0), 0);
      gpuPill.className = "pill warn";
      gpuPill.innerHTML = `🖥️ <b>${gpus.length} GPU ($${totalDph.toFixed(2)}/h)</b>`;
    } else if (gpus.length === 1) {
      gpuPill.className = "pill warn";
      gpuPill.innerHTML = `🖥️ <b>1 GPU (#${gpus[0].id} · $${gpus[0].dph}/h)</b>`;
    } else {
      gpuPill.className = "pill";
      gpuPill.innerHTML = `🖥️ <b>0 GPU</b>`;
    }

    const active = d.status === "running" || d.proc_alive;
    if (active && d.series_name && d.mode !== "review") {
      if (d.source_folder) $("inpFolder").value = d.source_folder;
      $("inpSeries").value = d.series_name;
      if (d.slug) $("inpSlug").value = d.slug;
      if (d.parts) $("inpParts").value = d.parts;
      if (!$("inpFolder").value) $("folderMeta").textContent = "Đang chạy";
    }
    $("btnStart").disabled = active;
    if ($("btnRevStart")) $("btnRevStart").disabled = active;
    if ($("btnRevRenderDirect")) $("btnRevRenderDirect").disabled = active;
    $("btnAbort").disabled = !active && gpus.length === 0;
    renderQueue(d.queue || []);
    renderMerge(d.merge || {});
    if (active && !userToggledLog) {
      $("logBox").classList.remove("hidden");
    }
    if (d.logs && d.logs.length) {
      $("logBox").textContent = d.logs.join("\n");
      $("logBox").scrollTop = $("logBox").scrollHeight;
    }
    checkAndNotifyMilestones(d);
    updatePageTitle(d);
  } catch (e) { /* ignore transient */ } finally {
    pollInFlight = false;
  }
}

$("selQuickSource").addEventListener("change", () => {
  const opt = $("selQuickSource").selectedOptions[0];
  if (!opt || !opt.value) return;
  applySelectedFolder(opt.value, opt.dataset.name, opt.dataset.count, opt.dataset.mb);
});

$("btnBrowse").addEventListener("click", async () => {
  $("btnBrowse").disabled = true;
  try {
    const res = await fetch("/api/browse-folder", { method: "POST" });
    const d = await res.json();
    if (!res.ok) {
      alert(d.detail || "Lỗi khi chọn thư mục");
      return;
    }
    if (!d.cancelled && d.path) {
      applySelectedFolder(d.path, d.name, d.mp4_count, d.size_mb);
    }
  } catch (e) {
    alert("Lỗi kết nối khi chọn thư mục: " + e.message);
  } finally {
    $("btnBrowse").disabled = false;
  }
});

$("selModel").addEventListener("change", () => {
  $("selModel").dataset.userPicked = "1";
  const opt = $("selModel").selectedOptions[0];
  if (opt) $("agyModel").textContent = opt.textContent;
});
if ($("selRevModel")) {
  $("selRevModel").addEventListener("change", () => {
    $("selRevModel").dataset.userPicked = "1";
    const opt = $("selRevModel").selectedOptions[0];
    if (opt) $("agyModel").textContent = opt.textContent;
  });
}

$("btnToggleLog").addEventListener("click", () => {
  userToggledLog = true;
  $("logBox").classList.toggle("hidden");
});
$("btnClosePreview").addEventListener("click", () => $("previewModal").classList.add("hidden"));

$("btnPreview").addEventListener("click", () => {
  const folder = $("inpFolder").value.trim();
  if (!folder) return alert("Hãy chọn thư mục phim gốc trước!");
  $("previewImg").src = `/api/preview-frame?folder=${encodeURIComponent(folder)}&t=${Date.now()}`;
  $("previewModal").classList.remove("hidden");
});

function buildStartPayload() {
  return {
    source_folder: $("inpFolder").value.trim(),
    series_name: $("inpSeries").value.trim(),
    slug: $("inpSlug").value.trim(),
    parts: $("inpParts").value.trim() || "P1",
    model: $("selModel").value,
    effort: "high",
    skip_ch0: $("ckSkipCh0").checked,
    delogo_top_left: $("ckDelogo").checked,
    cut_shorts: $("ckShorts").checked,
    auto_shutdown: $("ckShutdown").checked,
    auto_identify: $("ckAutoIdentify").checked,
    start_stage: $("selStartStage").value || "C1",
  };
}

function renderQueue(queue) {
  const cnt = $("queueCount");
  const list = $("queueList");
  if (!cnt || !list) return;
  cnt.textContent = String(queue.length);
  if (!queue.length) {
    list.innerHTML = `<div class="qm-empty">Chưa có phần nào chờ. Bấm <b>📂 Thêm folder...</b> ngay đây để xếp các phần tiếp theo.</div>`;
    return;
  }
  list.innerHTML = queue.map((q, idx) => `
    <div class="queue-item">
      <span class="q-idx">#${idx + 1}</span>
      <span class="q-main" title="${escHtml(q.source_folder || "")}">${escHtml(q.series_name || "--")} · <b>${escHtml(q.parts || "P1")}</b> (${escHtml(q.start_stage || "C1")})</span>
      <button class="btn ghost sm" onclick="removeQueue(${idx})" title="Bỏ khỏi hàng đợi">✕</button>
    </div>
  `).join("");
}

window.removeQueue = async (idx) => {
  await fetch(`/api/queue/remove/${idx}`, { method: "POST" });
  pollStatus();
};

function renderMerge(m) {
  const isRev = Boolean(m && m.review_mode);
  const running = m && m.status === "running";

  const st1 = $("mergeStatus");
  const btn1 = $("btnMergeParts");
  const ch1 = $("mergeChapters");
  if (st1 && btn1 && ch1) {
    btn1.disabled = running;
    if (!isRev || !m || m.status === "idle") {
      st1.textContent = (m && m.message) || "Sẵn sàng gộp lossless (.mp4 + .vi.srt + Chapters)";
      st1.className = `merge-status ${(m && m.status) || "idle"}`;
      if (m && m.report && m.report.chapters && m.report.chapters.length && !isRev) {
        ch1.textContent = m.report.chapters.join("\n");
        ch1.classList.remove("hidden");
      } else if (!m || m.status !== "done") {
        ch1.classList.add("hidden");
      }
    }
  }

  const st2 = $("revMergeStatus");
  const btn2 = $("btnRevMergeParts");
  const ch2 = $("revMergeChapters");
  if (st2 && btn2 && ch2) {
    btn2.disabled = running;
    if (isRev && m && m.status !== "idle") {
      st2.textContent = m.message || "Đang gộp các phần Review...";
      st2.className = `merge-status ${m.status || "idle"}`;
      if (m.report && m.report.chapters && m.report.chapters.length) {
        ch2.textContent = m.report.chapters.join("\n");
        ch2.classList.remove("hidden");
      } else if (m.status !== "done") {
        ch2.classList.add("hidden");
      }
    } else if (!m || m.status === "idle") {
      st2.textContent = "Mỗi phần luôn lưu riêng ở REVIEW_P1..PN — sửa lẻ phần nào xong bấm đây gộp lại lossless trong ~15s (0đ GPU)";
      st2.className = "merge-status idle";
    }
  }
}

function formatPartsRangeHint(partsArr) {
  if (!partsArr || !partsArr.length) return "";
  if (partsArr.length >= 2) {
    return `${partsArr[0]}-${partsArr[partsArr.length - 1]}`;
  }
  return partsArr.join(",");
}

function syncRevMergeBox(seriesName, fallbackParts) {
  const selM = $("selRevMergeSeries");
  const inpM = $("inpRevMergeParts");
  if (!selM || !inpM || !seriesName) return;
  if (Array.from(selM.options).some((o) => o.value === seriesName)) {
    selM.value = seriesName;
  }
  if (!inpM.dataset.edited) {
    const opt = selM.selectedOptions[0];
    const rList = (opt && opt.dataset.reviewParts) ? opt.dataset.reviewParts.split(",").filter(Boolean) : [];
    const pList = (opt && opt.dataset.parts) ? opt.dataset.parts.split(",").filter(Boolean) : [];
    const chosen = rList.length >= 2 ? formatPartsRangeHint(rList) : (fallbackParts || formatPartsRangeHint(pList));
    if (chosen) inpM.value = chosen;
  }
}

async function loadSeriesList() {
  try {
    const res = await fetch("/api/series");
    const data = await res.json();
    const list = data.series || [];
    const optsHtml = `<option value="">-- Chọn dự án --</option>` + list.map((s) =>
      `<option value="${escHtml(s.series_name)}" data-parts="${escHtml((s.parts || []).join(","))}" data-review-parts="${escHtml((s.review_parts || []).join(","))}">${escHtml(s.series_name)} (${escHtml((s.parts || []).join(", ") || "trống")})</option>`
    ).join("");
    const sel = $("selMergeSeries");
    if (sel) {
      const prev = sel.value;
      sel.innerHTML = optsHtml;
      if (prev) sel.value = prev;
    }
    const selRev = $("selRevSeries");
    if (selRev) {
      const prevR = selRev.value;
      selRev.innerHTML = optsHtml;
      if (prevR) selRev.value = prevR;
    }
    const selRevMerge = $("selRevMergeSeries");
    if (selRevMerge) {
      const prevRM = selRevMerge.value;
      selRevMerge.innerHTML = `<option value="">-- Chọn dự án --</option>` + list.map((s) => {
        const rp = s.review_parts || [];
        const tag = rp.length ? `Review xong: ${rp.join(", ")}` : `Raw: ${(s.parts || []).join(", ") || "trống"}`;
        return `<option value="${escHtml(s.series_name)}" data-parts="${escHtml((s.parts || []).join(","))}" data-review-parts="${escHtml(rp.join(","))}">${escHtml(s.series_name)} (${escHtml(tag)})</option>`;
      }).join("");
      if (prevRM) selRevMerge.value = prevRM;
    }
  } catch (e) { /* ignore */ }
}

$("selMergeSeries").addEventListener("change", () => {
  const opt = $("selMergeSeries").selectedOptions[0];
  if (opt && opt.dataset.parts && !$("inpMergeParts").value.trim()) {
    $("inpMergeParts").value = opt.dataset.parts;
  }
});

$("btnRefreshSeries").addEventListener("click", loadSeriesList);

$("btnAddQueue").addEventListener("click", async () => {
  const body = buildStartPayload();
  if (body.start_stage === "C1" && !body.source_folder) return alert("Hãy chọn thư mục phim gốc trước!");
  if (body.start_stage !== "C1" && !body.series_name) return alert("Hãy nhập Tên dự án!");
  const res = await fetch("/api/queue/add", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const d = await res.json();
  if (!res.ok) return alert(d.detail || "Không thêm được vào hàng đợi");
  pollStatus();
});

$("btnQueueBrowse").addEventListener("click", async () => {
  const btn = $("btnQueueBrowse");
  btn.disabled = true;
  try {
    const res = await fetch("/api/browse-folder", { method: "POST" });
    const picked = await res.json();
    if (!res.ok) return alert(picked.detail || "Lỗi khi chọn thư mục");
    if (picked.cancelled || !picked.path) return;

    let seriesName = /^\d{3}_/.test(picked.name) ? picked.name : `${nextId}_${picked.name}`;
    let slug = toSlug(picked.name);
    let parts = "P1";
    try {
      const idRes = await fetch(`/api/identify-source?folder=${encodeURIComponent(picked.path)}`);
      if (idRes.ok) {
        const info = await idRes.json();
        seriesName = info.series_name || seriesName;
        slug = info.slug || slug;
        parts = info.parts || parts;
      }
    } catch (e) { /* fallback to guessed names */ }

    const body = {
      ...buildStartPayload(),
      source_folder: picked.path,
      series_name: seriesName,
      slug,
      parts,
      start_stage: "C1",
    };
    const addRes = await fetch("/api/queue/add", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
    });
    const addData = await addRes.json();
    if (!addRes.ok) return alert(addData.detail || "Không thêm được vào hàng đợi");
    pollStatus();
  } catch (e) {
    alert("Lỗi kết nối: " + e.message);
  } finally {
    btn.disabled = false;
  }
});

$("btnClearQueue").addEventListener("click", async () => {
  await fetch("/api/queue/clear", { method: "POST" });
  pollStatus();
});

$("btnMergeParts").addEventListener("click", async () => {
  maybeAskNotifyOnStart();
  const seriesName = $("selMergeSeries").value.trim() || $("inpSeries").value.trim();
  const parts = $("inpMergeParts").value.trim();
  if (!seriesName) return alert("Hãy chọn dự án cần gộp!");
  if (!parts || expandPartsJs(parts).length < 2) {
    return alert("Hãy nhập ít nhất 2 phần (vd: P7,P8 hoặc P1-P12)!");
  }
  const res = await fetch("/api/merge-parts", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      series_name: seriesName,
      parts,
      slug: "",
      upload_drive: $("ckMergeDrive").checked,
      review_mode: false,
    }),
  });
  const d = await res.json();
  if (!res.ok) return alert(d.detail || "Không bắt đầu gộp được");
  pollStatus();
});

if ($("btnRevRefreshSeries")) $("btnRevRefreshSeries").addEventListener("click", loadSeriesList);
if ($("selRevMergeSeries")) {
  $("selRevMergeSeries").addEventListener("change", () => {
    delete $("inpRevMergeParts").dataset.edited;
    syncRevMergeBox($("selRevMergeSeries").value.trim(), "");
  });
}
if ($("inpRevMergeParts")) {
  $("inpRevMergeParts").addEventListener("input", () => { $("inpRevMergeParts").dataset.edited = "1"; });
}
if ($("btnRevMergeParts")) {
  $("btnRevMergeParts").addEventListener("click", async () => {
    maybeAskNotifyOnStart();
    const seriesName = $("selRevMergeSeries").value.trim() || $("selRevSeries").value.trim();
    const parts = $("inpRevMergeParts").value.trim();
    if (!seriesName) return alert("Hãy chọn dự án cần gộp Review!");
    if (!parts || expandPartsJs(parts).length < 2) {
      return alert("Hãy nhập ít nhất 2 phần đã xong Review (vd: P1-P12 hoặc P1,P2)!");
    }
    const res = await fetch("/api/merge-parts", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        series_name: seriesName,
        parts,
        slug: "",
        upload_drive: $("ckRevMergeDrive") ? $("ckRevMergeDrive").checked : true,
        review_mode: true,
      }),
    });
    const d = await res.json();
    if (!res.ok) return alert(d.detail || "Không bắt đầu gộp Review được");
    pollStatus();
  });
}

$("btnStart").addEventListener("click", async () => {
  maybeAskNotifyOnStart();
  const body = buildStartPayload();
  if (body.start_stage === "C1" && !body.source_folder) return alert("Hãy chọn thư mục phim gốc trước!");
  if (body.start_stage !== "C1" && !body.series_name) return alert("Hãy nhập Tên dự án (vd: 007_...) để chạy tiếp từ " + body.start_stage + "!");
  const res = await fetch("/api/start", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!res.ok) alert((await res.json()).detail || "Lỗi khởi chạy");
  pollStatus();
});

$("btnAbort").addEventListener("click", async () => {
  if (!confirm("Dừng agy và hủy toàn bộ GPU đang thuê trên Vast.ai?")) return;
  await fetch("/api/abort", { method: "POST" });
  pollStatus();
});

$("btnRefreshAgy").addEventListener("click", () => loadAgyInfo(true));
$("btnAgyLogin").addEventListener("click", async () => {
  await fetch("/api/agy/login", { method: "POST" });
  alert("Đã mở cửa sổ đăng nhập agy. Hoàn tất trên trình duyệt rồi bấm 🔄 để cập nhật.");
});

renderStages(DEFAULT_STAGES);
renderReviewStages(DEFAULT_REVIEW_STAGES);

// ================= REVIEW PHIM LOGIC =================
function renderScriptItem(it) {
  return `
    <div class="script-item">
      <div class="sc-row">
        <span class="sc-path" title="${escHtml(it.path)}">${escHtml(it.path)}</span>
        <span class="sc-tags">
          <span class="sc-stage">${escHtml(it.stage || "--")}</span>
          <span class="badge ${it.exists ? "fast" : "slow"}">${it.exists ? "OK" : "Thiếu"}</span>
        </span>
      </div>
      <div class="sc-role">${escHtml(it.role)}</div>
    </div>
  `;
}

async function loadReviewConfig() {
  try {
    const res = await fetch("/api/review/config");
    const cfg = await res.json();
    if ($("revSharedList")) {
      $("revSharedList").innerHTML = (cfg.shared_scripts || []).map(renderScriptItem).join("");
    }
    if ($("revPrivateList")) {
      const priv = [...(cfg.review_scripts || []), ...(cfg.review_assets || [])];
      $("revPrivateList").innerHTML = priv.map(renderScriptItem).join("");
    }
    if ($("revFullOnlyList")) {
      $("revFullOnlyList").innerHTML = (cfg.full_only_scripts || [])
        .map((x) => `<span class="sc-skip-pill" title="${escHtml(x.reason)}">${escHtml(x.path.replace("scripts/", ""))}</span>`)
        .join("");
    }
  } catch (e) { /* ignore */ }
}

function expandPartsJs(raw) {
  const out = [];
  const seen = new Set();
  for (const tok of String(raw || "").trim().split(/[,;\s]+/)) {
    const t = tok.trim();
    if (!t) continue;
    const m = t.match(/^P?(\d{1,2})\s*(?:-|\.\.)\s*P?(\d{1,2})$/i);
    if (m) {
      const a = parseInt(m[1], 10);
      const b = parseInt(m[2], 10);
      const step = b >= a ? 1 : -1;
      for (let k = a; step > 0 ? k <= b : k >= b; k += step) {
        const p = `P${k}`;
        if (!seen.has(p)) { seen.add(p); out.push(p); }
      }
      continue;
    }
    const m1 = t.match(/^P?(\d{1,2})$/i);
    const p = m1 ? `P${parseInt(m1[1], 10)}` : t.toUpperCase();
    if (!seen.has(p)) { seen.add(p); out.push(p); }
  }
  return out.length ? out : ["P1"];
}

function updateLayoutLockText() {
  const el = $("revLayoutLockCode");
  if (!el || !$("selRevCropH")) return;
  const ch = parseInt($("selRevCropH").value || "1800", 10) || 1800;
  const cw = ch >= 1900 ? "608×1080 (Full 1920px sạch đáy)" : "648×1080 (cắt dải AI đáy 1800px)";
  el.textContent = `Cách 2 · crop=1080:${ch}:0:0 → ${cw} (16:9 SAR 1:1) · giữ chữ Trung · Watermark MT REVIEW trượt liên tục trong khung · Đọc "Em Ti Rì viu"`;
}

function updateDurationDisplay() {
  const mode = $("selRevDurMode").value;
  const custInp = $("inpRevCustomMin");
  if (mode === "custom") {
    custInp.disabled = false;
    const m = parseFloat(custInp.value || "0") || 0;
    const w = Math.round(m * 60 * 4.5 * 0.93);
    const segs = Math.max(1, Math.round(w / 21));
    $("revRatioBadge").textContent = "TÙY CHỈNH THỦ CÔNG";
    $("revTargetTxt").textContent = `${m.toFixed(1)} phút`;
    $("revWordsTxt").textContent = `~${w.toLocaleString("vi-VN")} từ / ~${segs} câu đơn`;
    return;
  }
  custInp.disabled = true;
  if (mode === "test_5m") {
    custInp.value = "5";
    $("revRatioBadge").textContent = "TEST NHANH 5 PHÚT ĐẦU";
    $("revTargetTxt").textContent = "~5.0 phút";
    $("revWordsTxt").textContent = "~1,280 từ / ~58 câu đơn";
    return;
  }
  if (revInspectCache && revInspectCache.source_minutes > 0) {
    const is14 = mode === "ratio_1_4" || (mode !== "ratio_1_3" && revInspectCache.source_minutes >= 180);
    const div = is14 ? 4.0 : 3.0;
    const ratioLbl = is14 ? "1:4" : "1:3";
    const tMin = Math.round((revInspectCache.source_minutes / div) * 10) / 10;
    const tWords = Math.round(tMin * 60 * 4.5 * 0.93);
    const tSegs = Math.max(1, Math.round(tWords / 21));
    custInp.value = String(tMin);
    $("revRatioBadge").textContent = mode === "ratio_1_4" || mode === "ratio_1_3"
      ? `ÉP TỶ LỆ ${ratioLbl} (${revInspectCache.parts_count || 1} phần)`
      : `ÁP DỤNG TỶ LỆ ${ratioLbl} (${revInspectCache.source_minutes >= 180 ? "≥ 3 tiếng" : "< 3 tiếng"})`;
    $("revSourceDurTxt").textContent = `${revInspectCache.source_minutes} phút (${revInspectCache.duration_source})`;
    $("revTargetTxt").textContent = `${tMin} phút`;
    $("revWordsTxt").textContent = `~${tWords.toLocaleString("vi-VN")} từ / ~${tSegs} câu đơn`;
  } else {
    $("revRatioBadge").textContent = mode === "ratio_1_4" ? "ÉP TỶ LỆ 1:4" : (mode === "ratio_1_3" ? "ÉP TỶ LỆ 1:3" : "TỶ LỆ CHUẨN · < 3h → 1:3 · ≥ 3h → 1:4");
    $("revSourceDurTxt").textContent = "-- phút";
    $("revTargetTxt").textContent = "-- phút";
    $("revWordsTxt").textContent = "-- từ / -- câu đơn";
  }
}

function syncRevOutputPreview() {
  const parts = $("inpRevParts").value.trim() || "P1";
  const plist = expandPartsJs(parts);
  const autoMerge = $("ckRevMergeAll") ? $("ckRevMergeAll").checked : false;
  const d = revInspectCache || {};
  if (!$("inpRevDir").dataset.edited) {
    if (plist.length >= 2) {
      $("inpRevDir").value = autoMerge
        ? `REVIEW_P1..${plist[plist.length - 1]} → ${d.suggested_review_dir || "REVIEW_FULL"}`
        : `REVIEW_${plist[0]}..${plist[plist.length - 1]} (xuất rời từng phần)`;
    } else if (d.suggested_review_dir) {
      $("inpRevDir").value = d.suggested_review_dir;
    }
  }
  if (!$("inpRevOutName").dataset.edited) {
    if (plist.length >= 2) {
      $("inpRevOutName").value = autoMerge
        ? (d.suggested_output_name || "")
        : `*_Review.mp4 riêng cho từng phần`;
    } else if (d.suggested_output_name) {
      $("inpRevOutName").value = d.suggested_output_name;
    }
  }
}

async function inspectReviewTarget() {
  const series = $("selRevSeries").value.trim();
  const parts = $("inpRevParts").value.trim() || "P1";
  const folder = $("inpRevFolder").value.trim();
  const durationMode = $("selRevDurMode").value || "auto";
  const plist = expandPartsJs(parts);
  if ($("ckRevMergeAll") && !$("ckRevMergeAll").dataset.userToggled) {
    $("ckRevMergeAll").checked = plist.length >= 2;
  }
  syncRevMergeBox(series, parts);
  if (!series && !folder) return;
  try {
    const q = new URLSearchParams({ series, parts, folder, duration_mode: durationMode });
    const res = await fetch(`/api/review/inspect?${q.toString()}`);
    if (!res.ok) return;
    const d = await res.json();
    revInspectCache = d;
    syncRevOutputPreview();
    $("revSourceDurTxt").textContent = d.source_minutes > 0 ? `${d.source_minutes} phút (${d.duration_source})` : "Chưa đo được";
    updateDurationDisplay();

    const badges = [
      { ok: d.has_source_norm, txt: "source_norm.mp4" },
      { ok: d.has_vi_srt, txt: "vi.srt" },
      { ok: d.has_hardsub, txt: "hardsub_events.json" },
      { ok: d.has_grids, txt: "grids/" },
    ];
    const doneRev = d.completed_review_parts || [];
    if (plist.length >= 2) {
      badges.push({ ok: doneRev.length === plist.length, txt: `Review lẻ: ${doneRev.length}/${plist.length} phần` });
    } else {
      badges.push({ ok: doneRev.length >= 1, txt: `REVIEW_${plist[0]}.mp4` });
    }
    $("revSourceBadges").innerHTML = badges
      .map((b) => `<span class="rev-badge ${b.ok ? "ok" : "miss"}">${b.ok ? "✅" : "⚠️"} ${b.txt}</span>`)
      .join("");

    const sel = $("selRevScriptJson");
    const list = d.review_scripts || [];
    sel.innerHTML = `<option value="">-- Tự tạo mới ở R2 (agy) --</option>` + list.map((s) =>
      `<option value="${escHtml(s.path)}">${escHtml(s.label)}</option>`
    ).join("");
    if (list.length) sel.value = list[0].path;
  } catch (e) { /* ignore */ }
}

$("selRevSeries").addEventListener("change", () => {
  delete $("inpRevDir").dataset.edited;
  delete $("inpRevOutName").dataset.edited;
  delete $("inpRevMergeParts").dataset.edited;
  const val = $("selRevSeries").value;
  if (val && val.includes("持械入宋")) {
    if ($("selRevCropH")) { $("selRevCropH").value = "1920"; updateLayoutLockText(); }
    if ($("selRevDurMode")) $("selRevDurMode").value = "ratio_1_4";
  }
  const opt = $("selRevSeries").selectedOptions[0];
  if (opt && opt.dataset.parts) {
    const pArr = opt.dataset.parts.split(",").filter(Boolean);
    const suggestP = pArr.length >= 2 ? formatPartsRangeHint(pArr) : (pArr[0] || "P1");
    if (suggestP && !$("inpRevParts").dataset.userEdited) $("inpRevParts").value = suggestP;
  }
  inspectReviewTarget();
});
let revPartsTimer = null;
$("inpRevParts").addEventListener("input", () => {
  $("inpRevParts").dataset.userEdited = "1";
  delete $("inpRevDir").dataset.edited;
  delete $("inpRevOutName").dataset.edited;
  delete $("ckRevMergeAll").dataset.userToggled;
  const plist = expandPartsJs($("inpRevParts").value);
  if ($("ckRevMergeAll")) $("ckRevMergeAll").checked = plist.length >= 2;
  syncRevOutputPreview();
  clearTimeout(revPartsTimer);
  revPartsTimer = setTimeout(inspectReviewTarget, 350);
});
if ($("ckRevMergeAll")) {
  $("ckRevMergeAll").addEventListener("change", () => {
    $("ckRevMergeAll").dataset.userToggled = "1";
    syncRevOutputPreview();
  });
}
if ($("selRevCropH")) $("selRevCropH").addEventListener("change", updateLayoutLockText);
$("inpRevDir").addEventListener("input", () => { $("inpRevDir").dataset.edited = "1"; });
$("inpRevOutName").addEventListener("input", () => { $("inpRevOutName").dataset.edited = "1"; });
$("btnRevInspect").addEventListener("click", inspectReviewTarget);
$("selRevDurMode").addEventListener("change", updateDurationDisplay);
$("inpRevCustomMin").addEventListener("input", updateDurationDisplay);

$("btnToggleScripts").addEventListener("click", () => {
  const g = $("revScriptsGrid");
  const isHidden = g.classList.toggle("hidden");
  $("btnToggleScripts").textContent = isHidden ? "Mở rộng ▸" : "Thu gọn ▾";
});

async function applyReviewSourceFolder(folderPath) {
  const fp = (folderPath || "").trim();
  $("inpRevFolder").value = fp;
  if (!fp) return;
  delete $("inpRevDir").dataset.edited;
  delete $("inpRevOutName").dataset.edited;
  delete $("inpRevMergeParts").dataset.edited;
  delete $("inpRevParts").dataset.userEdited;
  if ($("ckRevMergeAll")) delete $("ckRevMergeAll").dataset.userToggled;
  try {
    const res = await fetch(`/api/identify-source?folder=${encodeURIComponent(fp)}`);
    if (res.ok) {
      const idn = await res.json();
      if (idn.series_name) {
        const sel = $("selRevSeries");
        const exists = Array.from(sel.options).some((o) => o.value === idn.series_name);
        if (!exists) {
          const opt = document.createElement("option");
          opt.value = idn.series_name;
          opt.textContent = `${idn.series_name} (${idn.matched ? "khớp dự án" : "mới"})`;
          sel.appendChild(opt);
        }
        sel.value = idn.series_name;
      }
      if (idn.parts) $("inpRevParts").value = idn.parts;
      const isMulti = Boolean(idn.is_multi_season) || /[-,]/.test(idn.parts || "");
      if ($("ckRevMergeAll")) $("ckRevMergeAll").checked = isMulti;
      if ($("selRevDurMode") && isMulti && Number(idn.season_count || 0) >= 3) {
        $("selRevDurMode").value = "auto";
      }
    }
  } catch (e) {
    console.warn("applyReviewSourceFolder:", e);
  }
  await inspectReviewTarget();
}

if ($("selRevQuickSource")) {
  $("selRevQuickSource").addEventListener("change", () => {
    const fp = $("selRevQuickSource").value.trim();
    if (fp) applyReviewSourceFolder(fp);
  });
}

$("btnRevBrowseFolder").addEventListener("click", async () => {
  const res = await fetch("/api/browse-folder", { method: "POST" });
  const d = await res.json();
  if (res.ok && !d.cancelled && d.path) {
    if ($("selRevQuickSource")) $("selRevQuickSource").value = "";
    await applyReviewSourceFolder(d.path);
  }
});

$("btnRevBrowseWav").addEventListener("click", async () => {
  const res = await fetch("/api/review/browse-wav", { method: "POST" });
  const d = await res.json();
  if (res.ok && !d.cancelled && d.path) {
    $("inpRevCloneWav").value = d.path;
  }
});

$("btnRevDryRun").addEventListener("click", async () => {
  const scriptJson = $("selRevScriptJson").value.trim();
  const box = $("revDryRunBox");
  if (!scriptJson) return alert("Hãy chọn kịch bản review_script*.json sẵn có để kiểm định khô!");
  box.classList.remove("hidden", "err");
  box.textContent = "Đang chạy kiểm định khô (--dry-run-hud)...";
  try {
    const res = await fetch("/api/review/dry-run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        script_json: scriptJson,
        crop_y: 0,
        crop_top_h: ($("selRevCropH") ? parseInt($("selRevCropH").value, 10) : 1800) || 1800,
      }),
    });
    const d = await res.json();
    if (!res.ok) {
      box.classList.add("err");
      box.textContent = d.detail || "Lỗi kiểm định";
      return;
    }
    const m = d.meta || {};
    box.textContent = `✅ Đạt chuẩn v3: ${m.segments || 0} câu · ${m.words || 0} từ · Ước tính ${m["est_minutes_4.5wps"] || "--"} phút · ${m.total_unique_shots || 0} shot · Thiếu phủ: ${(m.short_coverage_segs || []).length}\nOverlay preview: ${d.preview_overlay}`;
  } catch (e) {
    box.classList.add("err");
    box.textContent = "Lỗi kết nối: " + e.message;
  }
});

function buildReviewStartPayload(modeRun) {
  return {
    mode_run: modeRun,
    series_name: $("selRevSeries").value.trim(),
    parts: $("inpRevParts").value.trim() || "P1",
    source_folder: $("inpRevFolder").value.trim(),
    review_dir_name: $("inpRevDir").dataset.edited ? $("inpRevDir").value.trim() : "",
    output_name: $("inpRevOutName").dataset.edited ? $("inpRevOutName").value.trim() : "",
    script_json: $("selRevScriptJson").value.trim(),
    drive_source: revInspectCache ? (revInspectCache.suggested_drive_source || "") : "",
    source_minutes: revInspectCache ? (revInspectCache.source_minutes || 0) : 0,
    duration_mode: $("selRevDurMode").value || "auto",
    custom_minutes: parseFloat($("inpRevCustomMin").value || "10") || 10,
    vi_voice: $("selRevVoice").value || "Ngọc Huyền",
    clone_ref_wav: $("inpRevCloneWav").value.trim(),
    bgm_mode: $("selRevBgmMode") ? $("selRevBgmMode").value : "auto",
    crop_y: 0,
    crop_top_h: ($("selRevCropH") ? parseInt($("selRevCropH").value, 10) : 1800) || 1800,
    workers: 3,
    max_dph: 0.20,
    keep_gpu: $("ckRevKeepGpu").checked,
    auto_shutdown: $("ckRevShutdown").checked,
    merge_all: $("ckRevMergeAll") ? $("ckRevMergeAll").checked : false,
    model: $("selRevModel").value,
    effort: ($("selRevEffort") ? $("selRevEffort").value : "high") || "high",
    start_stage: modeRun === "direct_gpu" ? "R3" : ($("selRevStartStage").value || "R1"),
  };
}

if ($("btnRevPreviewPrompt")) {
  $("btnRevPreviewPrompt").addEventListener("click", async () => {
    const body = buildReviewStartPayload("agy");
    if (!body.series_name && !body.source_folder) return alert("Hãy chọn Folder phim gốc hoặc Dự án trước!");
    const box = $("revDryRunBox");
    box.classList.remove("hidden", "err");
    box.textContent = "Đang tổng hợp lệnh & siêu prompt gửi agy CLI...";
    try {
      const res = await fetch("/api/review/preview-prompt", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const d = await res.json();
      if (!res.ok) {
        box.classList.add("err");
        box.textContent = d.detail || "Lỗi tạo preview prompt";
        return;
      }
      box.textContent =
        `CMD: ${d.cli_preview}\n` +
        `Series: ${d.series} · Phần: ${d.parts} · Nguồn: ${d.source_minutes}m · Merge Full: ${d.merge_all ? "CÓ" : "KHÔNG"}\n` +
        `${"─".repeat(60)}\n${d.prompt}`;
    } catch (e) {
      box.classList.add("err");
      box.textContent = "Lỗi kết nối: " + e.message;
    }
  });
}

$("btnRevRenderDirect").addEventListener("click", async () => {
  maybeAskNotifyOnStart();
  const body = buildReviewStartPayload("direct_gpu");
  if (!body.series_name) return alert("Hãy chọn Dự án trước!");
  if (!body.script_json) return alert("Hãy chọn file review_script*.json để render GPU trực tiếp!");
  const res = await fetch("/api/review/start", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!res.ok) alert((await res.json()).detail || "Lỗi khởi chạy Render GPU trực tiếp");
  pollStatus();
});

$("btnRevStart").addEventListener("click", async () => {
  maybeAskNotifyOnStart();
  const body = buildReviewStartPayload("agy");
  if (!body.series_name && !body.source_folder) return alert("Hãy chọn Dự án hoặc Thư mục phim mới!");
  const res = await fetch("/api/review/start", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  if (!res.ok) alert((await res.json()).detail || "Lỗi khởi chạy Review agy");
  pollStatus();
});

try {
  const savedTab = localStorage.getItem("mt_active_tab");
  if (savedTab === "review") switchTab("review");
} catch (e) {}

if ($("btnNotify")) $("btnNotify").addEventListener("click", handleNotifyClick);
if ($("btnNotifyBanner")) $("btnNotifyBanner").addEventListener("click", handleNotifyClick);
if ($("btnTestNotify")) $("btnTestNotify").addEventListener("click", handleTestNotifyClick);
updateNotifyUI();

loadSources();
loadSeriesList();
loadReviewConfig();
loadAgyInfo(true);
pollStatus();

try {
  const wBlob = new Blob(["setInterval(() => postMessage('t'), 3000);"], { type: "application/javascript" });
  const wUrl = URL.createObjectURL(wBlob);
  const pollWorker = new Worker(wUrl);
  pollWorker.onmessage = () => pollStatus();
} catch (e) {
  setInterval(pollStatus, 2500);
}
document.addEventListener("visibilitychange", () => {
  if (!document.hidden) pollStatus();
});
setInterval(() => loadAgyInfo(true), 60000);
