import {
  escapeHtml,
  formatBytes,
  formatSpeed,
  formatDuration,
  formatStopwatch,
  getJobId,
  toEpochSeconds,
  isOptimizeJob,
  resolveOptimizeTaskMode,
  getOptimizeTaskMeta,
  getJobDisplayTitle,
  getJobProgressPercent,
} from "../formatters.js";
import { icons } from "../icons.js";

const ACTIVE_JOB_STATUSES = new Set([
  "running",
  "downloading",
  "uploading",
  "extracting",
  "converting",
  "optimizing",
  "waiting_confirmation",
]);

function getModeIcon(mode, cls = "icon-sm") {
  switch (mode) {
    case "upscale":
      return icons.sparkles(cls);
    case "spatial3d":
      return icons.box(cls);
    case "autotag":
      return icons.tag(cls);
    case "downscale":
      return icons.image(cls);
    default:
      return icons.zap(cls);
  }
}

function formatShortClock(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds || 0)));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  if (h > 0) return `${h}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function formatInferMs(ms) {
  const v = Number(ms || 0);
  if (v <= 0) return "-";
  return v >= 1000 ? `${(v / 1000).toFixed(1)}s` : `${Math.round(v)}ms`;
}

function isSkippedEntry(entry) {
  const st = String(entry?.status || "").toLowerCase();
  return st.includes("skip") || st.includes("bỏ qua");
}

function isFailedEntry(entry) {
  const st = String(entry?.status || "").toLowerCase();
  return st.includes("fail") || st.includes("lỗi") || st.includes("error");
}

export class JobCardComponent {
  constructor(containerEl, onSelectJob = null) {
    this.containerEl = containerEl;
    this.onSelectJob = onSelectJob;
    this.jobs = [];
    this.selectedJobId = null;
    this.currentJob = null;
    this.queueExpanded = false;
    this.telemetryFilesExpanded = true;
    this.resultsExpanded = true;
    this.uiStateByJob = new Map();
  }

  getJobUiState(jobId) {
    const key = String(jobId || "__default__");
    if (!this.uiStateByJob.has(key)) {
      this.uiStateByJob.set(key, {
        compFilter: "all",
        compSearch: "",
      });
    }
    return this.uiStateByJob.get(key);
  }

  setJobsData(jobsList, selectedJobId = null) {
    this.jobs = Array.isArray(jobsList) ? [...jobsList] : [];

    for (const j of this.jobs) {
      if (!j.jobId) j.jobId = getJobId(j);
    }

    this.jobs.sort((a, b) => {
      const ta = toEpochSeconds(a.createdAt || a.created_at);
      const tb = toEpochSeconds(b.createdAt || b.created_at);
      return ta - tb || String(a.jobId).localeCompare(String(b.jobId));
    });

    if (selectedJobId && this.jobs.some((j) => String(j.jobId) === String(selectedJobId))) {
      this.selectedJobId = String(selectedJobId);
    } else if (this.selectedJobId && this.jobs.some((j) => String(j.jobId) === String(this.selectedJobId))) {
      // Keep user selection locked
    } else if (this.jobs.length > 0) {
      const active = this.jobs.find((j) => ACTIVE_JOB_STATUSES.has(String(j.status || "").toLowerCase()));
      this.selectedJobId = String((active || this.jobs[0]).jobId);
    } else {
      this.selectedJobId = null;
    }

    this.currentJob =
      this.jobs.find((j) => String(j.jobId) === String(this.selectedJobId)) ||
      (this.jobs.length > 0 ? this.jobs[0] : null);

    this.render();
  }

  setJob(job) {
    if (!job) {
      this.setJobsData([]);
      return;
    }
    const jid = getJobId(job);
    const existingIdx = this.jobs.findIndex((j) => getJobId(j) === jid);
    if (existingIdx >= 0) {
      this.jobs[existingIdx] = { ...this.jobs[existingIdx], ...job, jobId: jid };
    } else {
      this.jobs.push({ ...job, jobId: jid });
    }
    if (!this.selectedJobId) {
      this.selectedJobId = jid;
    }
    this.setJobsData(this.jobs, this.selectedJobId);
  }

  captureDomPreservation() {
    const root = this.containerEl;
    if (!root) return {};
    const searchEl = root.querySelector("#optCompSearchInput");
    const activeSearch = Boolean(searchEl && document.activeElement === searchEl);
    return {
      tabsScrollLeft: root.querySelector("#jobTabsList")?.scrollLeft || 0,
      queueScrollTop: root.querySelector("#queueListBody")?.scrollTop || 0,
      telemetryFilesScrollTop: root.querySelector("#optTelemetryFilesList")?.scrollTop || 0,
      resultsScrollTop: root.querySelector("#optComparisonTableWrap")?.scrollTop || 0,
      searchFocused: activeSearch,
      searchSelStart: activeSearch ? searchEl.selectionStart : null,
      searchSelEnd: activeSearch ? searchEl.selectionEnd : null,
    };
  }

  restoreDomPreservation(snap) {
    const root = this.containerEl;
    if (!root || !snap) return;
    const tabsEl = root.querySelector("#jobTabsList");
    if (tabsEl && snap.tabsScrollLeft) tabsEl.scrollLeft = snap.tabsScrollLeft;

    const queueEl = root.querySelector("#queueListBody");
    if (queueEl && snap.queueScrollTop) queueEl.scrollTop = snap.queueScrollTop;

    const telFilesEl = root.querySelector("#optTelemetryFilesList");
    if (telFilesEl && snap.telemetryFilesScrollTop) telFilesEl.scrollTop = snap.telemetryFilesScrollTop;

    const resWrapEl = root.querySelector("#optComparisonTableWrap");
    if (resWrapEl && snap.resultsScrollTop) resWrapEl.scrollTop = snap.resultsScrollTop;

    if (snap.searchFocused) {
      const searchEl = root.querySelector("#optCompSearchInput");
      if (searchEl) {
        searchEl.focus({ preventScroll: true });
        if (typeof snap.searchSelStart === "number" && typeof snap.searchSelEnd === "number") {
          try {
            searchEl.setSelectionRange(snap.searchSelStart, snap.searchSelEnd);
          } catch {}
        }
      }
    }
  }

  buildTabsHtml() {
    return this.jobs
      .map((j) => {
        const jid = getJobId(j);
        const jActive = String(this.selectedJobId) === jid;
        const jOpt = isOptimizeJob(j);
        const jMode = jOpt ? resolveOptimizeTaskMode(j) : "transfer";
        const jStatus = String(j.status || "idle").toLowerCase();
        const jPct = getJobProgressPercent(j);

        let dotClass = "waiting";
        if (j.runtimeDisconnected) dotClass = "error";
        else if (ACTIVE_JOB_STATUSES.has(jStatus)) dotClass = "running";
        else if (jStatus === "completed" || jStatus === "done") dotClass = "done";
        else if (["failed", "error", "cancelled", "interrupted"].includes(jStatus)) dotClass = "error";

        const titleText = getJobDisplayTitle(j);
        const typeClass = jOpt ? `type-opt mode-${jMode}` : "type-transfer";

        return `
          <button class="colab-job-tab-btn ${typeClass} ${jActive ? "active" : ""}" data-job-id="${escapeHtml(jid)}" title="${escapeHtml(titleText)}">
            <span class="colab-tab-type-icon ${jOpt ? jMode : "transfer"}">
              ${getModeIcon(jMode, "icon-sm")}
            </span>
            <span class="colab-job-tab-dot ${dotClass}"></span>
            <span class="colab-job-tab-label">${escapeHtml(titleText)}</span>
            <span class="colab-job-tab-pct">${jPct}%</span>
          </button>
        `;
      })
      .join("");
  }

  buildStepperHtml(job, isOpt, taskMode, status, step, upProg) {
    const isSpatialOrMeta = isOpt && (taskMode === "spatial3d" || taskMode === "autotag");
    const isDone = status === "completed" || status === "done";
    const subStep = Number(upProg?.subStep || 0);

    let step1State = "";
    let step2State = "";
    let step3State = "";
    let lineWidth = "12%";

    if (isDone) {
      step1State = "completed";
      step2State = "completed";
      step3State = "completed";
      lineWidth = "100%";
    } else if (isSpatialOrMeta) {
      if (subStep >= 3) {
        step1State = "completed";
        step2State = "completed";
        step3State = "active";
        lineWidth = "85%";
      } else if (subStep === 2) {
        step1State = "completed";
        step2State = "active";
        lineWidth = "52%";
      } else if (subStep === 1 || ACTIVE_JOB_STATUSES.has(status)) {
        step1State = "active";
        lineWidth = "18%";
      } else {
        lineWidth = "0%";
      }
    } else {
      const isUploadActive = status === "uploading" || step.includes("upload");
      const isMiddleActive =
        status === "optimizing" ||
        status === "extracting" ||
        status === "converting" ||
        status === "waiting_confirmation" ||
        step.includes("optim") ||
        step.includes("extract") ||
        step.includes("convert") ||
        Boolean(upProg?.active);
      const isDownloadActive = status === "downloading" || step.includes("download");

      if (isUploadActive) {
        step1State = "completed";
        step2State = "completed";
        step3State = "active";
        lineWidth = "85%";
      } else if (isMiddleActive) {
        step1State = "completed";
        step2State = "active";
        lineWidth = "50%";
      } else if (isDownloadActive) {
        step1State = "active";
        lineWidth = "18%";
      } else {
        lineWidth = "5%";
      }
    }

    const titles = isOpt
      ? taskMode === "autotag"
        ? ["Fetch Video", "CPU AI Metadata", "Sync VAULTDATA"]
        : taskMode === "spatial3d"
        ? ["Fetch Media", "Spatial 3D", "Sync VAULTDATA"]
        : taskMode === "upscale"
        ? ["Download Media", "AI Upscale", "Upload HD Output"]
        : ["Download", "Smart Downscale", "Upload"]
      : ["Download", "Process", "Upload"];

    const steps = [
      { idx: 1, title: titles[0], state: step1State },
      { idx: 2, title: titles[1], state: step2State },
      { idx: 3, title: titles[2], state: step3State },
    ];

    const stepNodes = steps
      .map(
        (s) => `
          <div class="colab-step-item ${s.state}">
            <div class="colab-step-circle-wrap">
              <span class="colab-step-pulse-ring"></span>
              <div class="colab-step-circle">${s.state === "completed" ? "✓" : s.idx}</div>
            </div>
            <div class="colab-step-text">
              <span class="colab-step-title">${escapeHtml(s.title)}</span>
            </div>
          </div>
        `
      )
      .join("");

    return `
      <div class="colab-stepper-container">
        <div class="colab-stepper-track">
          <div class="colab-stepper-line-bg"></div>
          <div class="colab-stepper-progress-line" style="width: ${lineWidth};"></div>
          ${stepNodes}
        </div>
      </div>
    `;
  }

  buildSpeedAndStepSummary(job, isOpt, taskMode, status, step, upProg) {
    const isOptimizingPhase =
      isOpt &&
      (status === "optimizing" ||
        step.includes("optimi") ||
        Boolean(upProg?.active) ||
        (status === "running" && (taskMode === "spatial3d" || taskMode === "autotag")));
    const phase = String(upProg?.phase || "").toLowerCase();

    let speedLabel = "Speed";
    let speedText = formatSpeed(job.speed || 0);
    let stepText = job.message || job.step || "Processing...";

    if (isOpt && upProg) {
      if (taskMode === "autotag") {
        speedLabel = "AI Metadata Speed";
        const fps = Number(upProg.fps || 0);
        const avgMs = Number(upProg.avgInferMs || 0);
        const cores = upProg.cpuCores || 2;
        if (phase === "installing_autotag") speedText = "Installing ONNX...";
        else if (fps > 0) speedText = `${fps.toFixed(1)} fps · ${cores}x CPU`;
        else if (avgMs > 0) speedText = `${(avgMs / 1000).toFixed(1)}s/video · CPU`;
        else speedText = `CPU ${cores}x Ready`;

        if (Number(upProg.totalItems || 0) > 0 && status !== "completed") {
          const curIdx = Number(upProg.currentIndex || 1);
          const tot = Number(upProg.totalItems || 1);
          const fPct = Math.round(Number(upProg.filePercent || 0));
          const phShort =
            phase === "downloading_video"
              ? "Tải video"
              : phase === "uploading_vaultdata"
              ? "Lưu VAULTDATA"
              : phase === "completed"
              ? "Hoàn tất"
              : "Quét AI";
          stepText = `AI Metadata (${curIdx}/${tot} · ${phShort}${fPct > 0 && phase !== "completed" ? ` · ${fPct}%` : ""})`;
        }
      } else if (taskMode === "spatial3d") {
        speedLabel = "3D Engine Speed";
        const avgMs = Number(upProg.avgInferMs || upProg.lastInferMs || 0);
        const hw = upProg.hasGpu ? "GPU" : "CPU";
        if (phase === "installing_sharp") speedText = "Installing SHARP...";
        else if (avgMs > 0) speedText = `${formatInferMs(avgMs)}/ảnh · ${hw}`;
        else if (job.speed > 0) speedText = formatSpeed(job.speed);
        else speedText = upProg.hasGpu ? "GPU Ready" : "CPU Mode";

        if (Number(upProg.totalItems || 0) > 0 && status !== "completed") {
          const curIdx = Number(upProg.currentIndex || 1);
          const tot = Number(upProg.totalItems || 1);
          const fPct = Math.round(Number(upProg.filePercent || 0));
          const phShort =
            phase === "downloading_photo"
              ? "Tải tệp"
              : phase === "uploading_vaultdata"
              ? "Lưu VAULTDATA"
              : phase === "completed"
              ? "Hoàn tất"
              : "Dựng 3D";
          stepText = `Spatial 3D (${curIdx}/${tot} · ${phShort}${fPct > 0 && phase !== "completed" ? ` · ${fPct}%` : ""})`;
        }
      } else if (taskMode === "upscale" && isOptimizingPhase) {
        speedLabel = "Render Speed";
        if (phase === "merging_parts") speedText = "Lossless Mux...";
        else if (phase === "loading_model") speedText = "Loading AI...";
        else if (phase === "compiling_tpu") speedText = "Compiling XLA...";
        else if (phase === "compiling") speedText = "Compiling...";
        else if (Number(upProg.fps || 0) > 0) speedText = `${Number(upProg.fps).toFixed(2)} FPS`;

        if (Number(upProg.totalItems || 0) > 0) {
          const curIdx = Number(upProg.currentIndex || 1);
          const tot = Number(upProg.totalItems || 1);
          const fPct = Math.round(Number(upProg.filePercent || 0));
          const pTot = Number(upProg.partsTotal || 0);
          const pIdx = Number(upProg.partIndex || 0);
          const partTag = pTot > 1 && pIdx > 0 && phase !== "upscaling_image" ? ` · Part ${pIdx}/${pTot}` : "";
          stepText = `AI Upscale (${curIdx}/${tot}${partTag} · ${fPct}%)`;
        }
      } else if (taskMode === "downscale" && isOptimizingPhase && Number(upProg.imagesPerSec || 0) > 0) {
        speedLabel = "Compress Speed";
        speedText = `${Number(upProg.imagesPerSec).toFixed(2)} img/s`;
        if (Number(upProg.targetImages || 0) > 0) {
          stepText = `Downscale (${upProg.completedItems || 0}/${upProg.targetImages} · -${Math.round(Number(upProg.avgReductionPct || 0))}%)`;
        }
      }
    }

    return { speedLabel, speedText, stepText };
  }

  buildDownscaleTelemetryHtml(job, upProg, status, step, overallPct) {
    const hasTelemetry = upProg && upProg.taskMode === "downscale" && (upProg.totalItems > 0 || upProg.active);
    const show = hasTelemetry || ["downloading", "optimizing", "uploading", "waiting_confirmation"].includes(status);
    if (!show) return "";

    const targetTotal = Number(upProg?.targetImages || job.filesToDownload || 0);
    const done = Number(upProg?.completedItems || 0);
    const skip = Number(upProg?.skippedItems || 0);
    const saved = Number(upProg?.savedBytes || 0);
    const redPct = Math.round(Number(upProg?.avgReductionPct || 0));
    const dPct = hasTelemetry ? Math.round(Number(upProg.overallPercent || 0)) : overallPct;

    let phaseLabel = "Compressing";
    let phaseClass = "active";
    if (status === "completed") {
      phaseLabel = "Done";
      phaseClass = "done";
    } else if (status === "waiting_confirmation") {
      phaseLabel = "Waiting Confirm";
      phaseClass = "loading";
    } else if (status === "uploading" || step.includes("upload")) {
      phaseLabel = "Uploading";
      phaseClass = "active";
    } else if (status === "downloading" || step.includes("download")) {
      phaseLabel = "Downloading";
      phaseClass = "prep";
    }

    let subText = `Đang tối ưu ảnh song song (${upProg?.workers || 1} luồng)...`;
    if (status === "downloading") subText = "Đang tải ảnh gốc & giải nén vào Colab để chuẩn bị nén thông minh...";
    else if (status === "uploading") subText = `Đã nén tiết kiệm ${formatBytes(saved)} (-${redPct}%) — Đang tải lên đám mây...`;
    else if (status === "waiting_confirmation") subText = `Đã nén xong ${done} ảnh (tiết kiệm ${formatBytes(saved)}) — Chờ xác nhận upload...`;
    else if (status === "completed") subText = `Hoàn tất tối ưu ${done} ảnh · Tiết kiệm ${formatBytes(saved)} (-${redPct}%)`;

    const jOpts = { ...(job.payload?.options || {}), ...(job.options || {}) };
    const ips = Number(upProg?.imagesPerSec || 0);
    const eta = Number(upProg?.etaSeconds || 0);
    const activeFile = upProg?.currentFile || job.currentFile || job.lastActiveFile || job.message || "Đang xử lý...";

    const chips = [
      { k: "Target Size", v: upProg?.targetRangeMb || `${jOpts.min_target_mb || 1}–${jOpts.max_target_mb || 3} MB` },
      { k: "Min Quality", v: `q=${upProg?.minQuality || jOpts.min_quality || 75}` },
      { k: "Workers", v: `${upProg?.workers || jOpts.optimize_workers || "Auto"} luồng` },
    ];
    if (upProg?.lastQuality) {
      chips.push({ k: "Adaptive Q", v: `q=${upProg.lastQuality}` });
    }

    return `
      <div class="vb-live-card mode-downscale">
        <div class="vb-live-header">
          <div class="vb-live-title-wrap">
            <span class="vb-live-icon downscale">${icons.image("icon-sm")}</span>
            <div>
              <div class="vb-live-heading">
                <span>Smart Downscale &amp; Compression</span>
                <span class="vb-phase-pill ${phaseClass}">${escapeHtml(phaseLabel)}</span>
              </div>
              <div class="vb-live-sub">${escapeHtml(subText)}</div>
            </div>
          </div>
          <div class="vb-live-header-right">
            <span class="vb-counter-pill">${targetTotal > 0 ? `${done} / ${targetTotal} ảnh${skip > 0 ? ` · ${skip} skip` : ""}` : `${dPct}%`}</span>
            <span class="vb-overall-pill downscale">${saved > 0 ? `Saved -${formatBytes(saved)} (-${redPct}%)` : "Calculating..."}</span>
          </div>
        </div>

        <div class="vb-live-active-box">
          <div class="vb-live-active-top">
            <div class="vb-live-file-wrap">
              <span class="vb-live-filename" title="${escapeHtml(activeFile)}">${escapeHtml(activeFile)}</span>
            </div>
            <div class="vb-live-metrics">
              ${ips > 0 ? `<span class="vb-metric-item accent">${ips.toFixed(2)} img/s</span>` : ""}
              ${eta > 0 && upProg?.active ? `<span class="vb-metric-item">ETA ${formatShortClock(eta)}</span>` : ""}
              <span class="vb-live-file-pct">${dPct}%</span>
            </div>
          </div>
          <div class="vb-live-bar-track">
            <div class="vb-live-bar-fill downscale" style="width: ${dPct}%;"></div>
          </div>
          <div class="vb-specs-grid">
            ${chips.map((c) => `<div class="vb-spec-chip"><span class="spec-k">${escapeHtml(c.k)}</span><span class="spec-v">${escapeHtml(c.v)}</span></div>`).join("")}
          </div>
        </div>
      </div>
    `;
  }

  buildUpscaleTelemetryHtml(job, upProg, status, step) {
    const hasTelemetry = Boolean(
      upProg && (upProg.totalItems > 0 || upProg.active || (Array.isArray(upProg.files) && upProg.files.length > 0))
    );
    const isOptimizing = status === "optimizing" || step.includes("optimi") || Boolean(upProg?.active);
    if (!hasTelemetry && !isOptimizing) return "";

    const uPhase = String(upProg?.phase || (isOptimizing ? "preparing" : "completed")).toLowerCase();
    const isTpu = upProg?.accelerator === "tpu" || /\btpu\b/i.test(String(upProg?.gpuName || ""));
    const totItems = Number(upProg?.totalItems || (Array.isArray(upProg?.files) ? upProg.files.length : 0));
    const doneItems = Number(upProg?.completedItems || 0);
    const skipItems = Number(upProg?.skippedItems || 0);
    const curIdx = Math.min(totItems || 1, Math.max(1, Number(upProg?.currentIndex || doneItems + skipItems + 1)));
    const overallPct = Math.max(0, Math.min(100, Math.round(Number(upProg?.overallPercent ?? (status === "completed" ? 100 : 0)))));
    const filePct = Math.max(0, Math.min(100, Math.round(Number(upProg?.filePercent ?? (uPhase === "completed" ? 100 : 0)))));

    const phaseMap = {
      loading_model: ["Loading AI Model", "loading"],
      compiling_tpu: ["Compiling TPU XLA", "loading"],
      compiling: ["Compiling GPU", "loading"],
      generating_preview: ["Generating Preview", "active"],
      waiting_preview_approval: ["Preview Ready", "loading"],
      merging_parts: ["Merging Parts", "loading"],
      upscaling_video: ["Upscaling Video", "active"],
      upscaling_image: ["Upscaling Image", "active"],
      completed: ["Upscale Done", "done"],
    };
    let [pLabel, pClass] = phaseMap[uPhase] || ["Preparing", "prep"];
    if (!upProg?.active && totItems > 0 && doneItems + skipItems >= totItems) {
      pLabel = "Upscale Done";
      pClass = "done";
    }

    const pTot = Number(upProg?.partsTotal || 0);
    const pIdx = Number(upProg?.partIndex || 0);
    const pSynced = Number(upProg?.partsSynced || 0);
    let subText = "Đang quét danh sách file cần nâng cấp độ phân giải...";
    if (pClass === "done") {
      subText = `Đã xử lý xong ${doneItems}/${totItems} file${skipItems > 0 ? ` (${skipItems} bỏ qua)` : ""} · Sẵn sàng tải lên đích`;
    } else if (uPhase === "generating_preview") {
      subText = `Đang cắt & AI Upscale phân đoạn mẫu (${pIdx || 1}/${pTot || 1})...`;
    } else if (uPhase === "waiting_preview_approval") {
      subText = "Đã gửi phân đoạn mẫu — Đang chờ duyệt chạy Full Video";
    } else if (uPhase === "merging_parts") {
      subText = `Đang ghép nối lossless ${pTot > 0 ? `${pTot} Part` : "các Part"} & âm thanh gốc...`;
    } else if (uPhase === "loading_model") {
      subText = `Đang nạp trọng số AI ${upProg?.model || ""} lên ${isTpu ? "HBM (TPU)" : "VRAM"}...`;
    } else if (uPhase === "compiling_tpu") {
      subText = "Đang biên dịch đồ thị XLA BF16 trên TPU...";
    } else if (uPhase === "compiling") {
      subText = "Đang tối ưu hóa nhân GPU (torch.compile)...";
    } else if (upProg?.currentFile) {
      const partSub = uPhase === "upscaling_video" && pTot > 1 && pIdx > 0 ? ` · Part ${pIdx}/${pTot}${pSynced > 0 ? ` (${pSynced} đã lưu)` : ""}` : "";
      subText = `Đang xử lý mục ${curIdx}/${totItems || 1}${partSub} bằng ${isTpu ? "TPU XLA" : "GPU"} Super-Resolution`;
    }

    const activeFile = upProg?.currentFile || job.currentFile || job.lastActiveFile || "Đang chuẩn bị dữ liệu...";
    const resPill =
      upProg?.inRes && upProg?.outRes
        ? `${upProg.inRes} → ${upProg.outRes}`
        : upProg?.inRes && upProg?.targetResolution
        ? `${upProg.inRes} → ${upProg.targetResolution}`
        : "";

    const fDone = Number(upProg?.framesDone || 0);
    const fTot = Number(upProg?.framesTotal || 0);
    const framesText = fTot > 0 ? `${fDone} / ${fTot} frames` : fDone > 0 ? `${fDone} frames` : "";
    const fpsNum = Number(upProg?.fps || 0);
    const etaSec = Number(upProg?.etaSeconds || 0);
    const isIndet =
      ["loading_model", "compiling", "compiling_tpu", "merging_parts"].includes(uPhase) ||
      (uPhase === "preparing" && filePct === 0);

    const chips = [];
    if (upProg?.model) {
      const prec = upProg.precision ? ` · ${upProg.precision}` : "";
      const bSz = upProg.batchSize ? ` · B=${upProg.batchSize}` : "";
      chips.push({ k: "Model", v: `${upProg.model}${prec}${bSz}` });
    }
    if (upProg?.pipeline) chips.push({ k: "Pipeline", v: upProg.pipeline });
    if (upProg?.gpuName || Number(upProg?.vramTotalGb || 0) > 0) {
      const vUsed = Number(upProg.vramUsedGb || 0);
      const vTot = Number(upProg.vramTotalGb || 0);
      const hwKey = isTpu ? "TPU" : "GPU";
      const memKey = isTpu ? "HBM" : "VRAM";
      const hwShort = String(upProg.gpuName || hwKey).replace(/\b(nvidia|geforce|tesla)\b/gi, "").trim() || hwKey;
      const vTxt =
        vTot > 0
          ? vUsed > 0
            ? `${hwShort} · ${memKey} ${vUsed.toFixed(1)}/${vTot.toFixed(1)} GB`
            : `${hwShort} · ${vTot.toFixed(1)} GB ${memKey}`
          : hwShort;
      chips.push({ k: hwKey, v: vTxt });
    }
    if (upProg?.targetResolution) chips.push({ k: "Target", v: upProg.targetResolution });
    if (upProg?.upscaleStrategy) {
      const stratStr = String(upProg.upscaleStrategy).toLowerCase();
      const pMin = Number(upProg.partMinutes || 3);
      let stratLabel = "Full Video";
      if (uPhase === "upscaling_image") stratLabel = "Full Image";
      else if (stratStr === "part_resume") {
        stratLabel = pTot > 0 ? `Part ${Math.max(1, pIdx)}/${pTot} · ${pMin}m${pSynced > 0 ? ` · ${pSynced} lưu` : ""}` : `Part (${pMin}m/part)`;
      }
      chips.push({ k: "Strategy", v: stratLabel });
    }
    if (upProg?.preDownscaled) chips.push({ k: "Restore", v: "Khử HD giả" });

    const bFiles = Array.isArray(upProg?.files) ? upProg.files : [];
    const filesHtml = bFiles.length > 0 ? this.buildTelemetryFilesListHtml("upscale", bFiles, doneItems, skipItems) : "";

    return `
      <div class="vb-live-card mode-upscale">
        <div class="vb-live-header">
          <div class="vb-live-title-wrap">
            <span class="vb-live-icon upscale">${icons.sparkles("icon-sm")}</span>
            <div>
              <div class="vb-live-heading">
                <span>AI Upscale Processing</span>
                <span class="vb-phase-pill ${pClass}">${escapeHtml(pLabel)}</span>
              </div>
              <div class="vb-live-sub">${escapeHtml(subText)}</div>
            </div>
          </div>
          <div class="vb-live-header-right">
            <span class="vb-counter-pill">${totItems > 0 ? `${Math.min(totItems, doneItems + skipItems)} / ${totItems} files` : "Scanning..."}</span>
            <span class="vb-overall-pill upscale">Batch ${overallPct}%</span>
          </div>
        </div>

        <div class="vb-live-active-box">
          <div class="vb-live-active-top">
            <div class="vb-live-file-wrap">
              <span class="vb-live-filename" title="${escapeHtml(activeFile)}">${escapeHtml(activeFile)}</span>
              ${resPill ? `<span class="vb-res-pill">${escapeHtml(resPill)}</span>` : ""}
            </div>
            <div class="vb-live-metrics">
              ${framesText ? `<span class="vb-metric-item">${escapeHtml(framesText)}</span>` : ""}
              ${fpsNum > 0 ? `<span class="vb-metric-item accent">${fpsNum.toFixed(2)} FPS</span>` : ""}
              ${etaSec > 0 && upProg?.active ? `<span class="vb-metric-item">ETA ${formatShortClock(etaSec)}</span>` : ""}
              <span class="vb-live-file-pct">${filePct}%</span>
            </div>
          </div>
          <div class="vb-live-bar-track">
            <div class="vb-live-bar-fill upscale ${isIndet ? "indeterminate" : ""}" style="width: ${isIndet ? "35" : filePct}%;"></div>
          </div>
          ${chips.length > 0 ? `<div class="vb-specs-grid">${chips.map((c) => `<div class="vb-spec-chip"><span class="spec-k">${escapeHtml(c.k)}</span><span class="spec-v">${escapeHtml(c.v)}</span></div>`).join("")}</div>` : ""}
        </div>

        ${filesHtml}
      </div>
    `;
  }

  buildSpatialOrMetadataTelemetryHtml(job, taskMode, upProg, status, overallPct) {
    const isMeta = taskMode === "autotag";
    const hasTelemetry = Boolean(
      upProg &&
        (upProg.totalItems > 0 ||
          upProg.active ||
          (Array.isArray(upProg.files) && upProg.files.length > 0) ||
          status === "running" ||
          status === "optimizing" ||
          status === "completed")
    );
    if (!hasTelemetry) return "";

    const phase = String(upProg?.phase || (status === "completed" ? "completed" : "preparing")).toLowerCase();
    const totP = Number(upProg?.totalItems || job.filesToDownload || 0);
    const doneP = Number(upProg?.completedItems || 0);
    const skipP = Number(upProg?.skippedItems || 0);
    const curIdx = Math.min(totP || 1, Math.max(1, Number(upProg?.currentIndex || doneP + skipP + 1)));
    const spOverallPct = status === "completed" ? 100 : Math.max(0, Math.min(100, Math.round(Number(upProg?.overallPercent ?? overallPct))));
    const spFilePct = status === "completed" ? 100 : Math.max(0, Math.min(100, Math.round(Number(upProg?.filePercent ?? 0))));
    const spStagePct = status === "completed" ? 100 : Math.max(0, Math.min(100, Math.round(Number(upProg?.spatialPercent ?? 0))));
    const subStep = status === "completed" ? 4 : Number(upProg?.subStep || 0);
    const activeName = upProg?.currentFile || job.currentFile || job.lastActiveFile || "";
    const isVideoActive = isMeta || upProg?.mediaKind === "video" || /\.(mp4|mkv|mov|webm|avi|m4v|ts|flv|wmv)$/i.test(activeName);

    const phaseMap = {
      scanning_folders: ["Quét thư mục", "prep"],
      installing_autotag: ["Cài ONNX CPU", "loading"],
      installing_sharp: ["Cài Spatial 3D", "loading"],
      downloading_video: ["Tải video gốc", "active"],
      downloading_photo: ["Tải tệp gốc", "active"],
      analyzing_cpu: ["Quét AI (CPU)", "active"],
      predicting_3d: [isVideoActive ? "Dựng Video 3D" : "Dựng cảnh 3D", "active"],
      uploading_vaultdata: ["Lưu VAULTDATA", "active"],
      completed: [isMeta ? "Metadata Hoàn tất" : "3D Hoàn tất", "done"],
    };
    const [pLabel, pClass] = phaseMap[phase] || ["Preparing", "prep"];

    let subText = "";
    if (isMeta) {
      if (status === "completed" || phase === "completed") {
        subText = `Đã gắn thẻ xong ${doneP} video · ${upProg?.totalSegments || 0} phân đoạn (${upProg?.totalHighlights || 0} hay) → VAULTDATA`;
      } else if (phase === "installing_autotag") {
        subText = "Đang cài đặt NudeNet v3 + MobileCLIP2 ONNX lên Colab CPU...";
      } else if (phase === "scanning_folders") {
        subText = "Đang quét danh sách video & kiểm tra autotag.json trong VAULTDATA...";
      } else {
        subText = `Đang phân tích video ${curIdx}/${totP || 1} bằng CPU ${upProg?.cpuCores || 2} vCPU (preset ${String(upProg?.preset || "balanced").toUpperCase()}) · Bản gốc giữ nguyên 100%`;
      }
    } else {
      if (status === "completed" || phase === "completed") {
        subText = `Đã tạo xong ${doneP} cảnh 3D (${skipP > 0 ? `${skipP} tệp đã có sẵn bỏ qua · ` : ""}tổng ${formatBytes(Number(upProg?.totalVbsplatBytes || 0))} trong VAULTDATA)`;
      } else if (phase === "installing_sharp") {
        subText = "Đang tự động cài đặt & nạp mô hình Apple ML-SHARP lên Colab...";
      } else if (phase === "scanning_folders") {
        subText = "Đang quét danh sách tệp & kiểm tra dữ liệu 3D trong VAULTDATA...";
      } else {
        const hwDesc = upProg?.hasGpu
          ? `GPU ${upProg.gpuName || "CUDA"}${isVideoActive ? " · LDV 2-Lớp" : ""}`
          : `CPU ${upProg?.cpuCores || 2} vCPU`;
        const concParts = [];
        if (Number(upProg?.activeDownloads || 0) > 0) concParts.push(`${upProg.activeDownloads} tải`);
        if (Number(upProg?.activeInfer || 0) > 0) concParts.push(`${upProg.activeInfer} dựng 3D`);
        if (Number(upProg?.activeUploads || 0) > 0) concParts.push(`${upProg.activeUploads} lưu`);
        const concTxt = concParts.length > 0 ? ` · Đang chạy: ${concParts.join(", ")}` : "";
        subText = `Đang xử lý tệp ${curIdx}/${totP || 1} bằng ${hwDesc}${concTxt} · Bản gốc giữ nguyên 100%`;
      }
    }

    let extraBadge = "";
    if (!isMeta) {
      const lastSp = Number(upProg?.lastSplats || 0);
      if (!isVideoActive && lastSp > 0) {
        extraBadge = `<span class="vb-res-pill spatial3d">${Math.round(lastSp / 1000)}K điểm 3D</span>`;
      } else if (isVideoActive && upProg?.modelName) {
        extraBadge = `<span class="vb-res-pill spatial3d">${escapeHtml(String(upProg.modelName).split("/").pop())}</span>`;
      }
    }

    const fDone = Number(upProg?.framesDone || 0);
    const fTot = Number(upProg?.framesTotal || 0);
    const stIdx = Number(upProg?.stepIndex || 0);
    const stTot = Number(upProg?.stepTotal || 0);
    let framesText = "";
    if (isVideoActive && fTot > 0) framesText = `${fDone} / ${fTot} frames`;
    else if (isVideoActive && fDone > 0) framesText = `${fDone} frames`;
    else if (stTot > 0 && stIdx > 0) framesText = `Bước ${stIdx}/${stTot}`;
    else if (spStagePct > 0 && subStep === 2) framesText = `${isMeta ? "AI" : "Spatial"} ${spStagePct}%`;

    let speedText = "";
    const fpsNum = Number(upProg?.fps || 0);
    const avgMs = Number(upProg?.avgInferMs || upProg?.lastInferMs || 0);
    const elSec = Number(upProg?.inferElapsedSec || 0);
    if (isVideoActive && fpsNum > 0) speedText = `${fpsNum.toFixed(2)} FPS`;
    else if (!isVideoActive && avgMs > 0 && subStep !== 2) speedText = `${formatInferMs(avgMs)}/ảnh`;
    else if (elSec > 0 && upProg?.active) speedText = `Elapsed ${formatShortClock(elSec)}`;
    else if (avgMs > 0) speedText = `${formatInferMs(avgMs)}/ảnh`;

    const fileEta = Number(upProg?.fileEtaSeconds || 0);
    const batchEta = Number(upProg?.etaSeconds || 0);
    const eta = fileEta > 0 ? fileEta : batchEta;

    const showStageLine = Boolean(
      upProg?.active &&
        (upProg.stageLabel || spStagePct > 0) &&
        !["scanning_folders", "installing_sharp", "installing_autotag"].includes(phase)
    );

    const subS = String(upProg?.subStage || "");
    const isPack = subS === "packing_vbsplat" || subS === "finalizing_mp4";
    const s1Cls = subStep >= 2 ? "done" : subStep === 1 ? "active" : "";
    const s2Cls = subStep >= 3 ? "done" : subStep === 2 && !isPack ? "active" : isPack ? "done" : "";
    const s3Cls = subStep >= 3 ? "done" : isPack ? "active" : "";
    const s4Cls = phase === "completed" ? "done" : subStep >= 3 ? "active" : "";
    const showMicroSteps = Boolean(upProg?.active && !["scanning_folders", "installing_sharp", "installing_autotag"].includes(phase));

    const microStepsHtml = showMicroSteps
      ? isMeta
        ? `
          <div class="vb-spatial-micro-steps">
            <span class="vb-sp-mstep ${s1Cls}">1. Tải video</span>
            <span class="vb-sp-marrow">→</span>
            <span class="vb-sp-mstep ${s2Cls}">2. Quét AI (${spStagePct}%)</span>
            <span class="vb-sp-marrow">→</span>
            <span class="vb-sp-mstep ${s3Cls}">3. Gom phân đoạn</span>
            <span class="vb-sp-marrow">→</span>
            <span class="vb-sp-mstep ${s4Cls}">4. Lưu VAULTDATA</span>
          </div>
        `
        : `
          <div class="vb-spatial-micro-steps">
            <span class="vb-sp-mstep ${s1Cls}">1. Tải tệp</span>
            <span class="vb-sp-marrow">→</span>
            <span class="vb-sp-mstep ${s2Cls}">2. Spatial 3D (${spStagePct}%)</span>
            <span class="vb-sp-marrow">→</span>
            <span class="vb-sp-mstep ${s3Cls}">3. Đóng gói</span>
            <span class="vb-sp-marrow">→</span>
            <span class="vb-sp-mstep ${s4Cls}">4. Lưu VAULTDATA</span>
          </div>
        `
      : "";

    const jOpts = { ...(job.payload?.options || {}), ...(job.options || {}) };
    const hwTxt = upProg?.hasGpu
      ? `GPU ${upProg.gpuName || "CUDA"}${upProg.vramTotalGb ? ` · ${upProg.vramTotalGb}GB` : ""}`
      : `CPU ${upProg?.cpuCores || 2} vCPU`;

    const chips = isMeta
      ? [
          { k: "Compute", v: hwTxt },
          { k: "Preset", v: `${String(upProg?.preset || jOpts.autotag_preset || "balanced").toUpperCase()} · ★≥${Number(upProg?.minScore || jOpts.autotag_min_score || 7.0).toFixed(1)}` },
          { k: "Storage", v: "autotag.json (VAULTDATA)" },
          { k: "Tagged", v: `${doneP} video · ${upProg?.totalSegments || 0} đoạn (${upProg?.totalHighlights || 0} hay)` },
        ]
      : [
          { k: "Compute", v: hwTxt },
          { k: "Preset", v: `ML-SHARP · ${String(upProg?.quality || jOpts.spatial_quality || "balanced").toUpperCase()} (.vbsplat)` },
          { k: "Storage", v: "VAULTDATA ẩn (Gốc 100%)" },
          { k: "Created", v: `${doneP} cảnh · ${formatBytes(Number(upProg?.totalVbsplatBytes || 0))}` },
        ];
    const totSplats = Number(upProg?.totalSplats || 0);
    if (!isMeta && totSplats > 0) {
      chips.push({ k: "Total Splats", v: `${(totSplats / 1e6).toFixed(2)}M hạt` });
    }

    const isIndet = ["installing_sharp", "installing_autotag", "scanning_folders"].includes(phase);
    const sFiles = Array.isArray(upProg?.files) ? upProg.files : [];
    const filesHtml = sFiles.length > 0 ? this.buildTelemetryFilesListHtml(taskMode, sFiles, doneP, skipP) : "";
    const modeClass = isMeta ? "autotag" : "spatial3d";

    return `
      <div class="vb-live-card mode-${modeClass}">
        <div class="vb-live-header">
          <div class="vb-live-title-wrap">
            <span class="vb-live-icon ${modeClass}">${isMeta ? icons.tag("icon-sm") : icons.box("icon-sm")}</span>
            <div>
              <div class="vb-live-heading">
                <span>${isMeta ? "AI Metadata (CPU)" : "Spatial 3D"}</span>
                <span class="vb-phase-pill ${pClass}">${escapeHtml(pLabel)}</span>
              </div>
              <div class="vb-live-sub">${escapeHtml(subText)}</div>
            </div>
          </div>
          <div class="vb-live-header-right">
            <span class="vb-counter-pill">${totP > 0 ? `${Math.min(totP, doneP + skipP)} / ${totP} tệp` : "Scanning..."}</span>
            <span class="vb-overall-pill ${modeClass}">${isMeta ? `Meta ${spOverallPct}%` : `3D ${spOverallPct}%`}</span>
          </div>
        </div>

        <div class="vb-live-active-box">
          <div class="vb-live-active-top">
            <div class="vb-live-file-wrap">
              ${activeName && status !== "completed" && phase !== "completed" ? `<span class="vb-sp-kind-pill ${isVideoActive ? "video" : "image"}">${isMeta ? "AI METADATA" : isVideoActive ? "VIDEO 3D" : "ẢNH 3D"}</span>` : ""}
              <span class="vb-live-filename" title="${escapeHtml(activeName)}">${escapeHtml(activeName || (status === "completed" ? (isMeta ? "Tất cả metadata đã lưu VAULTDATA" : "Tất cả cảnh 3D đã lưu VAULTDATA") : "Đang chuẩn bị tệp..."))}</span>
              ${extraBadge}
            </div>
            <div class="vb-live-metrics">
              ${framesText ? `<span class="vb-metric-item">${escapeHtml(framesText)}</span>` : ""}
              ${speedText ? `<span class="vb-metric-item accent">${escapeHtml(speedText)}</span>` : ""}
              ${eta > 0 && upProg?.active ? `<span class="vb-metric-item">ETA ${formatShortClock(eta)}</span>` : ""}
              <span class="vb-live-file-pct">${spFilePct}%</span>
            </div>
          </div>

          ${
            showStageLine
              ? `<div class="vb-sp-active-stage-line">
                  <span class="vb-sp-stage-text">${escapeHtml(upProg.stageLabel || "Đang xử lý tệp...")}</span>
                  ${subStep === 2 || spStagePct > 0 ? `<span class="vb-sp-stage-pct-pill">${isMeta ? "AI" : "Spatial 3D"}: ${spStagePct}%</span>` : ""}
                </div>`
              : ""
          }
          ${microStepsHtml}

          <div class="vb-live-bar-track">
            <div class="vb-live-bar-fill ${modeClass} ${isIndet ? "indeterminate" : ""}" style="width: ${isIndet ? "35" : spFilePct}%;"></div>
          </div>

          <div class="vb-specs-grid">
            ${chips.map((c) => `<div class="vb-spec-chip"><span class="spec-k">${escapeHtml(c.k)}</span><span class="spec-v">${escapeHtml(c.v)}</span></div>`).join("")}
          </div>
        </div>

        ${filesHtml}
      </div>
    `;
  }

  buildTelemetryFilesListHtml(taskMode, files, doneCount, skipCount) {
    const isSpatialOrMeta = taskMode === "spatial3d" || taskMode === "autotag";
    const isMeta = taskMode === "autotag";
    const rem = Math.max(0, files.length - doneCount - skipCount);
    const headerTitle =
      taskMode === "upscale"
        ? `Danh sách file AI Upscale (${files.length})`
        : isMeta
        ? `Tiến độ AI Metadata từng video (${files.length})`
        : `Tiến độ Spatial 3D từng tệp (${files.length})`;
    const summaryText = isMeta
      ? `${doneCount} đã gắn thẻ · ${skipCount} bỏ qua · ${rem} chờ/chạy`
      : taskMode === "spatial3d"
      ? `${doneCount} đã tạo 3D · ${skipCount} bỏ qua · ${rem} chờ/chạy`
      : `${doneCount} hoàn tất · ${skipCount} bỏ qua · ${rem} chờ/chạy`;

    const rowsHtml = files
      .map((bf) => {
        const st = String(bf.status || "pending").toLowerCase();
        const isRowVid = isMeta || bf.mediaKind === "video" || /\.(mp4|mkv|mov|webm|avi|m4v|ts|flv|wmv)$/i.test(bf.name || "");
        const kindPill = isSpatialOrMeta ? `<span class="vb-sp-row-kind ${isRowVid ? "video" : "image"}">${isRowVid ? "VIDEO" : "ẢNH"}</span>` : "";

        let displayName = bf.name || `Item ${bf.index || ""}`;
        let metaTxt = "";
        let badgeHtml = `<span class="vb-up-file-badge pending">Queued</span>`;

        if (taskMode === "upscale") {
          if (bf.outputName && st === "done") displayName = bf.outputName;
          const resInfo = bf.inRes && bf.outRes ? `${bf.inRes} → ${bf.outRes}` : bf.inRes || "";
          const modInfo = bf.model || "";
          if (st === "done") {
            metaTxt = [
              resInfo,
              modInfo,
              bf.fps ? `${Number(bf.fps).toFixed(2)} FPS` : "",
              bf.outputSizeBytes ? formatBytes(bf.outputSizeBytes) : "",
              bf.durationSec ? `${bf.durationSec}s` : "",
            ]
              .filter(Boolean)
              .join(" · ");
            badgeHtml = `<span class="vb-up-file-badge done">Done</span>`;
          } else if (st === "active") {
            const p = Math.max(0, Math.min(100, Math.round(Number(bf.percent || 0))));
            metaTxt = [
              resInfo,
              modInfo,
              bf.framesTotal ? `${bf.framesDone || 0}/${bf.framesTotal}f` : "",
              bf.fps ? `${Number(bf.fps).toFixed(1)} FPS` : "",
            ]
              .filter(Boolean)
              .join(" · ");
            badgeHtml = `
              <div class="vb-up-inline-prog">
                <div class="vb-up-inline-bar"><div class="vb-up-inline-fill" style="width:${p}%"></div></div>
                <span class="vb-up-file-badge active">${p}%</span>
              </div>
            `;
          } else if (st === "skipped") {
            metaTxt = bf.skipReason || resInfo || "Skipped";
            badgeHtml = `<span class="vb-up-file-badge skipped">Skipped</span>`;
          }
        } else {
          if (st === "done") {
            const spCnt =
              bf.segments !== undefined
                ? `${bf.segments} đoạn (${bf.highlights || 0} hay)`
                : bf.splats
                ? `${Math.round(bf.splats / 1000)}K điểm`
                : bf.frames
                ? `${bf.frames} frames`
                : "";
            metaTxt = [
              bf.outputName || "VAULTDATA",
              spCnt,
              bf.outputSizeBytes ? formatBytes(bf.outputSizeBytes) : "",
              bf.inferMs ? formatInferMs(bf.inferMs) : "",
            ]
              .filter(Boolean)
              .join(" · ");
            badgeHtml = `<span class="vb-up-file-badge done">VAULTDATA</span>`;
          } else if (st === "active") {
            const p = Math.max(0, Math.min(100, Math.round(Number(bf.percent || 0))));
            const spP = Math.max(0, Math.min(100, Math.round(Number(bf.spatialPercent || 0))));
            const parts = [bf.stage || "Đang xử lý..."];
            if (bf.framesTotal > 0) parts.push(`${bf.framesDone || 0}/${bf.framesTotal}f`);
            else if (bf.framesDone > 0) parts.push(`${bf.framesDone}f`);
            if (bf.fps > 0) parts.push(`${Number(bf.fps).toFixed(1)} FPS`);
            if (bf.etaSeconds > 0) parts.push(`ETA ${formatShortClock(bf.etaSeconds)}`);
            else if (bf.inferElapsedSec > 0) parts.push(formatShortClock(bf.inferElapsedSec));
            metaTxt = parts.filter(Boolean).join(" · ");
            const showSpTag = (bf.activePhase === "spatial3d" || bf.activePhase === "packing") && spP > 0;
            badgeHtml = `
              <div class="vb-up-inline-prog">
                ${showSpTag ? `<span class="vb-sp-row-spatial-pill">3D ${spP}%</span>` : ""}
                <div class="vb-up-inline-bar"><div class="vb-up-inline-fill" style="width:${p}%"></div></div>
                <span class="vb-up-file-badge active">${p}%</span>
              </div>
            `;
          } else if (st === "skipped") {
            metaTxt = bf.skipReason || (isMeta ? "Đã có autotag.json" : "Đã có sẵn 3D");
            badgeHtml = `<span class="vb-up-file-badge skipped">Skipped</span>`;
          } else {
            metaTxt = isMeta ? "Video · Chờ quét AI Metadata" : isRowVid ? "Video · Chờ dựng 3D" : "Ảnh · Chờ dựng Spatial 3D";
          }
        }

        return `
          <div class="vb-up-file-row ${escapeHtml(st)}">
            <span class="vb-up-file-idx">#${escapeHtml(String(bf.index || ""))}</span>
            ${kindPill}
            <div class="vb-up-file-main">
              <span class="vb-up-file-name" title="${escapeHtml(displayName)}">${escapeHtml(displayName)}</span>
              ${metaTxt ? `<span class="vb-up-file-meta">${escapeHtml(metaTxt)}</span>` : ""}
            </div>
            <div class="vb-up-file-right">${badgeHtml}</div>
          </div>
        `;
      })
      .join("");

    return `
      <div class="vb-files-section">
        <div class="queue-header-bar" id="telemetryFilesToggleBtn">
          <span style="display:flex; align-items:center; gap:6px;">
            ${icons.layers("icon-sm")} ${escapeHtml(headerTitle)}
          </span>
          <span style="display:flex; align-items:center; gap:8px;">
            <span style="font-size:10px; color:var(--muted); font-weight:500;">${escapeHtml(summaryText)}</span>
            <span id="telemetryFilesArrow" style="display:flex; align-items:center;">
              ${this.telemetryFilesExpanded ? icons.chevronUp("icon-sm") : icons.chevronDown("icon-sm")}
            </span>
          </span>
        </div>
        <div class="vb-files-list" id="optTelemetryFilesList" style="${this.telemetryFilesExpanded ? "" : "display:none;"}">
          ${rowsHtml}
        </div>
      </div>
    `;
  }

  buildOptimizationResultsHtml(job, taskMode, uiState) {
    const optFiles = job.optimized_files || job.optimizedFiles || [];
    if (optFiles.length === 0) return "";

    let totalOrig = 0;
    let totalOpt = 0;
    let doneCount = 0;
    let skipCount = 0;

    optFiles.forEach((f) => {
      const orig = Number(f.original_size ?? f.originalSize ?? f.orig_size ?? f.size ?? 0);
      const opt = Number(f.optimized_size ?? f.optimizedSize ?? f.opt_size ?? f.new_size ?? 0);
      totalOrig += orig;
      totalOpt += opt;
      if (isSkippedEntry(f)) skipCount++;
      else doneCount++;
    });

    const totalSaved = Math.max(0, totalOrig - totalOpt);
    const totalSavedPct = totalOrig > 0 ? Math.round((totalSaved / totalOrig) * 100) : 0;

    const filterMode = uiState.compFilter || "all";
    const filterQ = (uiState.compSearch || "").trim().toLowerCase();

    const filteredFiles = optFiles.filter((f) => {
      const skipped = isSkippedEntry(f);
      if (filterMode === "done" && skipped) return false;
      if (filterMode === "skipped" && !skipped) return false;
      if (filterQ) {
        const nm = String(f.name || f.source_name || f.output_name || "").toLowerCase();
        if (!nm.includes(filterQ)) return false;
      }
      return true;
    });

    const meta = getOptimizeTaskMeta(taskMode);
    const titleText =
      taskMode === "autotag"
        ? "AI Metadata Saved to Hidden VAULTDATA"
        : taskMode === "spatial3d"
        ? "Spatial 3D Scenes Saved to Hidden VAULTDATA"
        : taskMode === "upscale"
        ? "AI Super-Resolution Output Results"
        : "Smart Downscale & Compression Results";

    const doneFilterLabel =
      taskMode === "autotag"
        ? "Metadata Ready"
        : taskMode === "spatial3d"
        ? "3D Created"
        : taskMode === "upscale"
        ? "Upscaled"
        : "Optimized";

    const summaryChips =
      taskMode === "autotag"
        ? [
            { k: "Videos", v: `${optFiles.length}` },
            { k: "Skipped", v: `${skipCount}`, cls: "warn" },
            { k: "Tagged", v: `${doneCount}`, cls: "ok" },
            { k: "VAULTDATA", v: formatBytes(totalOpt), cls: "accent" },
          ]
        : taskMode === "spatial3d"
        ? [
            { k: "Files", v: `${optFiles.length}` },
            { k: "Skipped", v: `${skipCount}`, cls: "warn" },
            { k: "3D Created", v: `${doneCount}`, cls: "ok" },
            { k: "VAULTDATA", v: formatBytes(totalOpt), cls: "accent" },
          ]
        : taskMode === "upscale"
        ? [
            { k: "Files", v: `${optFiles.length}` },
            { k: "Skipped", v: `${skipCount}`, cls: "warn" },
            { k: "Source", v: formatBytes(totalOrig) },
            { k: "Upscaled", v: formatBytes(totalOpt), cls: "accent" },
          ]
        : [
            { k: "Files", v: `${optFiles.length}` },
            { k: "Skipped", v: `${skipCount}`, cls: "warn" },
            { k: "Saved", v: formatBytes(totalSaved), cls: "ok" },
            { k: "Reduction", v: `-${totalSavedPct}%`, cls: "ok" },
          ];

    const colHeaders =
      taskMode === "autotag"
        ? ["Video File", "Video Size", "Metadata", "Segments / Highlights", "Infer Time", "Status"]
        : taskMode === "spatial3d"
        ? ["Source Media", "Source Size", "3D Output", "Splats / Frames", "Infer Time", "Status"]
        : taskMode === "upscale"
        ? ["Media File", "Source Size", "Upscaled Size", "Resolution", "AI Model", "Status"]
        : ["File Name", "Original", "Optimized", "Saved", "Quality", "Status"];

    const rowsHtml = filteredFiles
      .map((f) => {
        const name = f.name || f.source_name || f.path || "file";
        const orig = Number(f.original_size ?? f.originalSize ?? f.orig_size ?? f.size ?? 0);
        const opt = Number(f.optimized_size ?? f.optimizedSize ?? f.opt_size ?? f.new_size ?? 0);
        const skipped = isSkippedEntry(f);
        const failed = isFailedEntry(f);
        const badgeCls = failed ? "failed" : skipped ? "skipped" : "ok";

        let col4 = "-";
        let col5 = "-";
        let statusLabel = failed ? "Failed" : skipped ? "Skipped" : String(f.status || "Success");

        if (taskMode === "autotag") {
          const segs = Number(f.segments ?? 0);
          const hls = Number(f.highlights ?? 0);
          col4 = skipped ? "-" : `<span style="color: var(--accent); font-weight: 700;">${segs} đoạn (${hls} hay)</span>`;
          col5 = skipped ? "-" : escapeHtml(formatInferMs(f.infer_ms ?? f.inferMs));
          if (!skipped && !failed) statusLabel = "VAULTDATA ✓";
        } else if (taskMode === "spatial3d") {
          const splats = Number(f.splats ?? 0);
          const frames = Number(f.frames ?? 0);
          const spLabel = skipped
            ? "-"
            : splats > 0
            ? `${Math.round(splats / 1000)}K splats`
            : frames > 0
            ? `${frames} frames`
            : "3D Scene";
          col4 = `<span style="color: var(--src-color); font-weight: 700;">${escapeHtml(spLabel)}</span>`;
          col5 = skipped ? "-" : escapeHtml(formatInferMs(f.infer_ms ?? f.inferMs));
          if (!skipped && !failed) {
            statusLabel = f.status === "DrivePool" ? "DrivePool ✓" : "VAULTDATA ✓";
          }
        } else if (taskMode === "upscale") {
          const inRes = f.in_res || f.inRes || "";
          const outRes = f.out_res || f.outRes || "";
          const resTxt = skipped ? "-" : inRes && outRes ? `${inRes} → ${outRes}` : outRes || "AI HD";
          const modelTxt = String(f.model || f.quality || "-");
          col4 = `<span style="color: var(--tgt-color); font-weight: 700;">${escapeHtml(resTxt)}</span>`;
          col5 = `<span class="vb-q-pill">${escapeHtml(modelTxt)}</span>`;
          if (!skipped && !failed) statusLabel = "Upscaled ✓";
        } else {
          const savedPct = orig > 0 && !skipped ? Math.round(((orig - opt) / orig) * 100) : 0;
          const savedColor = skipped ? "var(--muted)" : savedPct > 0 ? "var(--ok)" : "var(--src-color)";
          const savedText = skipped ? "-" : savedPct > 0 ? `-${savedPct}%` : savedPct < 0 ? `+${Math.abs(savedPct)}%` : "0%";
          const qVal = f.quality ?? "-";
          const qText = qVal === "-" ? "-" : /^\d+(\.\d+)?$/.test(String(qVal)) ? `q=${qVal}` : String(qVal);
          col4 = `<span style="color: ${savedColor}; font-weight: 700;">${escapeHtml(savedText)}</span>`;
          col5 = `<span class="vb-q-pill">${escapeHtml(qText)}</span>`;
          if (!skipped && !failed) statusLabel = "Optimized ✓";
        }

        return `
          <tr>
            <td title="${escapeHtml(f.output_name ? `${name} → ${f.output_name}` : name)}" style="max-width: 210px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;">
              ${escapeHtml(name)}
            </td>
            <td>${formatBytes(orig)}</td>
            <td>${skipped && !opt ? "-" : formatBytes(opt)}</td>
            <td>${col4}</td>
            <td>${col5}</td>
            <td><span class="vb-result-badge ${badgeCls}">${escapeHtml(statusLabel)}</span></td>
          </tr>
        `;
      })
      .join("");

    return `
      <div class="queue-box vb-results-card">
        <div class="queue-header-bar" id="resultsToggleBtn">
          <span style="display:flex; align-items:center; gap:6px;">
            ${getModeIcon(taskMode, "icon-sm")} ${escapeHtml(titleText)} (${optFiles.length})
          </span>
          <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
            <div class="vb-results-summary-chips">
              ${summaryChips
                .map((c) => `<span class="vb-res-sum-chip ${c.cls || ""}">${escapeHtml(c.k)}: <b>${escapeHtml(c.v)}</b></span>`)
                .join("")}
            </div>
            <span id="resultsArrow" style="display:flex; align-items:center;">
              ${this.resultsExpanded ? icons.chevronUp("icon-sm") : icons.chevronDown("icon-sm")}
            </span>
          </div>
        </div>

        <div id="resultsBody" style="${this.resultsExpanded ? "" : "display:none;"}">
          <div class="vb-results-toolbar">
            <div class="vb-results-search-wrap">
              <span class="vb-results-search-icon">${icons.search("icon-sm")}</span>
              <input type="text" id="optCompSearchInput" class="vb-results-search-input" placeholder="Filter ${escapeHtml(meta.shortLabel.toLowerCase())} files..." value="${escapeHtml(uiState.compSearch || "")}" />
            </div>
            <div class="vb-results-filter-pills">
              <button type="button" class="vb-res-filter-btn ${filterMode === "all" ? "active" : ""}" data-res-filter="all">All (${optFiles.length})</button>
              <button type="button" class="vb-res-filter-btn ${filterMode === "done" ? "active" : ""}" data-res-filter="done">${escapeHtml(doneFilterLabel)} (${doneCount})</button>
              <button type="button" class="vb-res-filter-btn ${filterMode === "skipped" ? "active" : ""}" data-res-filter="skipped">Skipped (${skipCount})</button>
            </div>
          </div>

          <div class="opt-table-wrap" id="optComparisonTableWrap">
            <table class="opt-table">
              <thead>
                <tr>
                  ${colHeaders.map((h) => `<th>${escapeHtml(h)}</th>`).join("")}
                </tr>
              </thead>
              <tbody>
                ${rowsHtml || `<tr><td colspan="6" style="text-align:center; padding:14px; color:var(--muted);">No matching files</td></tr>`}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    `;
  }

  render() {
    if (!this.jobs || this.jobs.length === 0) {
      this.containerEl.innerHTML = `
        <div class="colab-job-card-wrapper" style="text-align: center; padding: 32px 20px;">
          <div style="width: 44px; height: 44px; margin: 0 auto 10px; border-radius: 50%; background: var(--panel-2); display: flex; align-items: center; justify-content: center; color: var(--muted);">
            ${icons.activity("icon-lg")}
          </div>
          <div style="font-weight: 700; font-size: 14px; margin-bottom: 4px; color: var(--text);">No Active Jobs On This Server</div>
          <div style="font-size: 11.5px; color: var(--muted); max-width: 360px; margin: 0 auto; line-height: 1.5;">
            The server runtime is connected and idle. When a transfer or optimize job (Downscale, Upscale, Spatial 3D, AI Metadata) is dispatched, live progress and stats will appear here.
          </div>
        </div>
      `;
      return;
    }

    const preserveSnap = this.captureDomPreservation();
    const job = this.currentJob || this.jobs[0];
    const jobId = getJobId(job);
    const uiState = this.getJobUiState(jobId);

    const isOpt = isOptimizeJob(job);
    const taskMode = isOpt ? resolveOptimizeTaskMode(job) : "transfer";
    const taskMeta = isOpt ? getOptimizeTaskMeta(taskMode) : null;
    const upProg =
      job.upscaleProgress && typeof job.upscaleProgress === "object"
        ? job.upscaleProgress
        : job.upscale_progress && typeof job.upscale_progress === "object"
        ? job.upscale_progress
        : null;

    const status = String(job.status || "idle").toLowerCase();
    const step = String(job.step || job.message || "").toLowerCase();
    const pct = getJobProgressPercent(job);

    const items = job.items || (job.payload && job.payload.items) || (job.payload && job.payload.source && job.payload.source.items) || [];
    const completedItems = job.completed_items || job.completedItems || [];
    const failedItems = job.failed_items || job.failedItems || [];
    const itemTimings = job.item_timings || job.itemTimings || {};

    const nameCounts = {};
    items.forEach((it, idx) => {
      const nm = (typeof it === "string" ? it : it.name || it.path || `File ${idx + 1}`).toLowerCase().trim();
      nameCounts[nm] = (nameCounts[nm] || 0) + 1;
    });

    const completedSet = new Set();
    completedItems.forEach((i) => {
      if (typeof i === "string") completedSet.add(i);
      else if (i) {
        if (i.id) completedSet.add(String(i.id));
        if (i.path) completedSet.add(String(i.path));
        const nm = String(i.name || "").toLowerCase().trim();
        if (i.name && (!i.id && !i.path || (nameCounts[nm] || 0) <= 1)) completedSet.add(String(i.name));
      }
    });

    const failedSet = new Set();
    failedItems.forEach((i) => {
      if (typeof i === "string") failedSet.add(i);
      else if (i) {
        if (i.id) failedSet.add(String(i.id));
        if (i.path) failedSet.add(String(i.path));
        const nm = String(i.name || "").toLowerCase().trim();
        if (i.name && (!i.id && !i.path || (nameCounts[nm] || 0) <= 1)) failedSet.add(String(i.name));
      }
    });

    const firstItemProv = items[0] && typeof items[0] === "object" ? items[0].provider || items[0].meta?.provider : "";
    const srcProvider = String(job.sourceProvider || job.source_provider || job.payload?.source?.provider || firstItemProv || "SOURCE").toUpperCase();
    const rawDst = job.targetProvider || job.target_provider || job.payload?.target?.provider || "";
    const dstProvider = rawDst
      ? String(rawDst).toUpperCase()
      : isOpt && (taskMode === "spatial3d" || taskMode === "autotag")
      ? "VAULTDATA"
      : isOpt
      ? srcProvider
      : "TARGET";

    const bytesDone = job.bytesDone || job.bytes_done || job.downloaded || 0;
    const bytesTotal = job.bytesTotal || job.bytes_total || job.total || 0;
    const currentFile = upProg?.currentFile || job.currentFile || job.current_file || job.lastActiveFile || "-";
    const createdSec = toEpochSeconds(job.createdAt || job.created_at);
    const updatedSec = toEpochSeconds(job.updatedAt || job.updated_at);
    const isTerminal = ["completed", "done", "failed", "cancelled", "interrupted", "error"].includes(status);
    const elapsedEndSec = isTerminal && updatedSec > createdSec ? updatedSec : Date.now() / 1000;
    const elapsedText = createdSec > 0 ? formatDuration(Math.max(0, elapsedEndSec - createdSec)) : "0s";

    const { speedLabel, speedText, stepText } = this.buildSpeedAndStepSummary(job, isOpt, taskMode, status, step, upProg);

    const tabsHtml = this.buildTabsHtml();
    const stepperHtml = this.buildStepperHtml(job, isOpt, taskMode, status, step, upProg);

    let telemetryHtml = "";
    if (isOpt) {
      if (taskMode === "upscale") telemetryHtml = this.buildUpscaleTelemetryHtml(job, upProg, status, step);
      else if (taskMode === "spatial3d" || taskMode === "autotag") telemetryHtml = this.buildSpatialOrMetadataTelemetryHtml(job, taskMode, upProg, status, pct);
      else telemetryHtml = this.buildDownscaleTelemetryHtml(job, upProg, status, step, pct);
    }

    const resultsHtml = this.buildOptimizationResultsHtml(job, taskMode, uiState);

    let queueRowsHtml = "";
    if (items.length > 0) {
      queueRowsHtml = items
        .map((item, idx) => {
          const name = typeof item === "string" ? item : item.name || item.path || `File ${idx + 1}`;
          const key = typeof item === "string" ? item : item.id || item.path || item.name || String(idx);
          const isUniqueName = (nameCounts[name.toLowerCase().trim()] || 0) <= 1;
          const timing = itemTimings[key] || (isUniqueName ? itemTimings[name] : null) || {};

          let badgeClass = "";
          let timeText = "--:--";

          if (failedSet.has(key) || (isUniqueName && failedSet.has(name)) || timing.status === "skipped" || timing.status === "failed") {
            badgeClass = "skipped";
            timeText = "Skip";
          } else if (completedSet.has(key) || (isUniqueName && completedSet.has(name)) || timing.status === "done") {
            badgeClass = "done";
            timeText = timing.duration != null ? `${timing.duration}s` : "Done";
          } else if (status !== "idle" && !isTerminal) {
            badgeClass = "active";
            const startSec = toEpochSeconds(timing.startTime);
            const elapsed = startSec > 0 ? Math.max(0, Math.floor(Date.now() / 1000 - startSec)) : 0;
            timeText = formatStopwatch(elapsed);
          }

          return `
            <div class="queue-row">
              <span class="queue-row-name" title="${escapeHtml(name)}">${escapeHtml(name)}</span>
              <span class="time-pill ${escapeHtml(badgeClass)}">${escapeHtml(timeText)}</span>
            </div>
          `;
        })
        .join("");
    }

    const totalItemsCount =
      upProg?.totalItems > 0 ? upProg.totalItems : items.length > 0 ? items.length : job.filesToDownload || job.files_to_download || 1;
    const doneItemsCount =
      upProg && typeof upProg.completedItems === "number" && (taskMode === "spatial3d" || taskMode === "autotag" || taskMode === "upscale")
        ? upProg.completedItems
        : completedItems.length;

    const transferredLabel = isOpt && (taskMode === "spatial3d" || taskMode === "autotag") && !bytesTotal ? "VAULTDATA" : "Transferred";
    const transferredText =
      isOpt && (taskMode === "spatial3d" || taskMode === "autotag") && !bytesTotal
        ? formatBytes(Number(upProg?.totalVbsplatBytes || 0))
        : `${formatBytes(bytesDone)} / ${formatBytes(bytesTotal)}`;

    const runtimeAlertHtml = job.runtimeDisconnected
      ? `
        <div class="vb-runtime-alert">
          ${icons.alertTriangle("icon-sm")}
          <span>Colab runtime disconnected while processing <b>${escapeHtml(currentFile)}</b>. Last synced progress &amp; logs are preserved.</span>
        </div>
      `
      : "";

    const modePillHtml = isOpt
      ? `<span class="vb-opt-task-mode-pill mode-${escapeHtml(taskMode)}">${escapeHtml(taskMeta.pillText)}</span>`
      : "";

    const statusBadgeClass = job.runtimeDisconnected ? "failed" : status;
    const statusBadgeText = job.runtimeDisconnected ? "offline" : job.status || "idle";

    this.containerEl.innerHTML = `
      <div class="colab-jobs-bar-container">
        <div class="colab-jobs-tabs-scroll-wrapper">
          <button class="colab-tabs-scroll-btn" id="jobTabScrollLeft" title="Scroll left">
            ${icons.chevronLeft("icon-sm")}
          </button>
          <div class="colab-jobs-tabs-list" id="jobTabsList">
            ${tabsHtml}
          </div>
          <button class="colab-tabs-scroll-btn" id="jobTabScrollRight" title="Scroll right">
            ${icons.chevronRight("icon-sm")}
          </button>
        </div>
      </div>

      <div class="colab-job-card-wrapper">
        ${runtimeAlertHtml}
        <div class="colab-card-header-unified">
          <div class="colab-card-title-group">
            <div class="colab-card-header-icon ${isOpt ? `mode-${escapeHtml(taskMode)}` : ""}">
              ${isOpt ? getModeIcon(taskMode, "icon-md") : icons.package("icon-md")}
            </div>
            <div style="min-width: 0;">
              <div style="display:flex; align-items:center; gap:7px; flex-wrap:wrap;">
                <div class="colab-card-main-title">${escapeHtml(getJobDisplayTitle(job))}</div>
                ${modePillHtml}
              </div>
              <div class="colab-card-subtitle">
                <span class="badge-code">${escapeHtml(srcProvider)}</span>
                ${icons.arrowRight("icon-sm")}
                <span class="badge-code">${escapeHtml(dstProvider)}</span>
                <span style="margin-left: 6px;">ID: <code style="color: var(--accent);">${escapeHtml(jobId || "-")}</code></span>
              </div>
            </div>
          </div>
          <span class="colab-status-badge ${escapeHtml(statusBadgeClass)}">
            <span class="pulse-dot ${status === "completed" ? "online" : status === "idle" || job.runtimeDisconnected ? "offline" : "active"}"></span>
            ${escapeHtml(statusBadgeText)}
          </span>
        </div>

        ${stepperHtml}

        <div class="colab-progress-wrapper">
          <div class="colab-progress-header">
            <span style="overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">${escapeHtml(stepText)}</span>
            <span style="font-family: var(--font-mono); font-size: 12px; color: var(--src-color); font-weight: 700; flex-shrink:0;">${pct}%</span>
          </div>
          <div class="colab-progress-bar-container">
            <div class="colab-progress-bar-fill ${isOpt ? `mode-${escapeHtml(taskMode)}` : ""}" style="width: ${pct}%;"></div>
          </div>
        </div>

        <div class="colab-progress-stats-grid">
          <div class="colab-stat-card">
            <span class="colab-stat-label">Status</span>
            <span class="colab-stat-value status-${escapeHtml(statusBadgeClass)}">${escapeHtml(String(statusBadgeText).toUpperCase())}</span>
          </div>
          <div class="colab-stat-card">
            <span class="colab-stat-label">${escapeHtml(speedLabel)}</span>
            <span class="colab-stat-value" style="color: var(--accent);">${escapeHtml(speedText)}</span>
          </div>
          <div class="colab-stat-card">
            <span class="colab-stat-label">${escapeHtml(transferredLabel)}</span>
            <span class="colab-stat-value">${escapeHtml(transferredText)}</span>
          </div>
          <div class="colab-stat-card">
            <span class="colab-stat-label">Items</span>
            <span class="colab-stat-value">${doneItemsCount} / ${totalItemsCount}</span>
          </div>
          <div class="colab-stat-card" title="${escapeHtml(currentFile)}">
            <span class="colab-stat-label">Active File</span>
            <span class="colab-stat-value" style="color: #93c5fd;">${escapeHtml(currentFile)}</span>
          </div>
          <div class="colab-stat-card">
            <span class="colab-stat-label">Elapsed</span>
            <span class="colab-stat-value">${escapeHtml(elapsedText)}</span>
          </div>
        </div>

        ${telemetryHtml}

        ${
          items.length > 0
            ? `
          <div class="queue-box">
            <div class="queue-header-bar" id="queueToggleBtn">
              <span style="display:flex; align-items:center; gap:6px;">
                ${icons.layers("icon-sm")} Items Queue (${completedItems.length}/${items.length} completed)
              </span>
              <span id="queueArrow" style="display:flex; align-items:center;">
                ${this.queueExpanded ? icons.chevronUp("icon-sm") : icons.chevronDown("icon-sm")}
              </span>
            </div>
            <div class="queue-items-container" id="queueListBody" style="${this.queueExpanded ? "" : "display:none;"}">
              ${queueRowsHtml}
            </div>
          </div>
        `
            : ""
        }

        ${resultsHtml}
      </div>
    `;

    this.bindEvents(uiState);
    this.restoreDomPreservation(preserveSnap);
  }

  bindEvents(uiState) {
    this.containerEl.querySelectorAll(".colab-job-tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const jid = btn.dataset.jobId;
        if (jid) {
          this.selectedJobId = jid;
          if (this.onSelectJob) {
            this.onSelectJob(jid);
          } else {
            this.setJobsData(this.jobs, jid);
          }
        }
      });
    });

    const scrollLeft = this.containerEl.querySelector("#jobTabScrollLeft");
    const scrollRight = this.containerEl.querySelector("#jobTabScrollRight");
    const tabsList = this.containerEl.querySelector("#jobTabsList");
    if (scrollLeft && tabsList) {
      scrollLeft.addEventListener("click", () => tabsList.scrollBy({ left: -150, behavior: "smooth" }));
    }
    if (scrollRight && tabsList) {
      scrollRight.addEventListener("click", () => tabsList.scrollBy({ left: 150, behavior: "smooth" }));
    }

    const queueToggleBtn = this.containerEl.querySelector("#queueToggleBtn");
    if (queueToggleBtn) {
      queueToggleBtn.addEventListener("click", () => {
        this.queueExpanded = !this.queueExpanded;
        const body = this.containerEl.querySelector("#queueListBody");
        const arrow = this.containerEl.querySelector("#queueArrow");
        if (body) body.style.display = this.queueExpanded ? "flex" : "none";
        if (arrow) arrow.innerHTML = this.queueExpanded ? icons.chevronUp("icon-sm") : icons.chevronDown("icon-sm");
      });
    }

    const telFilesToggle = this.containerEl.querySelector("#telemetryFilesToggleBtn");
    if (telFilesToggle) {
      telFilesToggle.addEventListener("click", () => {
        this.telemetryFilesExpanded = !this.telemetryFilesExpanded;
        const list = this.containerEl.querySelector("#optTelemetryFilesList");
        const arrow = this.containerEl.querySelector("#telemetryFilesArrow");
        if (list) list.style.display = this.telemetryFilesExpanded ? "flex" : "none";
        if (arrow) arrow.innerHTML = this.telemetryFilesExpanded ? icons.chevronUp("icon-sm") : icons.chevronDown("icon-sm");
      });
    }

    const resToggle = this.containerEl.querySelector("#resultsToggleBtn");
    if (resToggle) {
      resToggle.addEventListener("click", () => {
        this.resultsExpanded = !this.resultsExpanded;
        const body = this.containerEl.querySelector("#resultsBody");
        const arrow = this.containerEl.querySelector("#resultsArrow");
        if (body) body.style.display = this.resultsExpanded ? "block" : "none";
        if (arrow) arrow.innerHTML = this.resultsExpanded ? icons.chevronUp("icon-sm") : icons.chevronDown("icon-sm");
      });
    }

    const searchInput = this.containerEl.querySelector("#optCompSearchInput");
    if (searchInput) {
      searchInput.addEventListener("input", (e) => {
        uiState.compSearch = e.target.value;
        this.render();
      });
    }

    this.containerEl.querySelectorAll("[data-res-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        uiState.compFilter = btn.dataset.resFilter || "all";
        this.render();
      });
    });
  }
}
