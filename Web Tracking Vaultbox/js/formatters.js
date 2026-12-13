/**
 * VaultBox Formatters & Utility Functions
 */

export function escapeHtml(str) {
  if (str == null) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#039;");
}

export function getJobId(job) {
  if (!job) return "";
  return String(job.jobId || job.id || job.job_id || "");
}

export function formatBytes(bytes, decimals = 2) {
  if (!+bytes || bytes <= 0) return "0 B";
  const k = 1024;
  const dm = decimals < 0 ? 0 : decimals;
  const sizes = ["B", "KB", "MB", "GB", "TB", "PB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(dm))} ${sizes[i]}`;
}

export function formatSpeed(bytesPerSec) {
  if (!+bytesPerSec || bytesPerSec <= 0) return "0 MB/s";
  return `${formatBytes(bytesPerSec, 2)}/s`;
}

export function formatDuration(seconds) {
  if (!seconds || seconds <= 0) return "0s";
  const sec = Math.floor(seconds);
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;

  if (h > 0) return `${h}h ${m}m ${s}s`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}

export function formatStopwatch(seconds) {
  if (!seconds || seconds <= 0) return "00:00";
  const sec = Math.floor(seconds);
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export function formatRelativeTime(timestampMs) {
  if (!timestampMs) return "Never";
  const diffSec = Math.floor((Date.now() - timestampMs) / 1000);
  if (diffSec < 5) return "Just now";
  if (diffSec < 60) return `${diffSec}s ago`;
  const diffMin = Math.floor(diffSec / 60);
  if (diffMin < 60) return `${diffMin}m ago`;
  const diffHour = Math.floor(diffMin / 60);
  if (diffHour < 24) return `${diffHour}h ${diffMin % 60}m ago`;
  const diffDay = Math.floor(diffHour / 24);
  return `${diffDay}d ago`;
}

export function formatExpiresIn(expiresInMs) {
  if (expiresInMs == null) return "";
  if (expiresInMs <= 0) return "Expired (Hidden soon)";
  const diffSec = Math.floor(expiresInMs / 1000);
  const diffMin = Math.floor(diffSec / 60);
  const diffHour = Math.floor(diffMin / 60);
  if (diffHour > 0) return `Expires in ${diffHour}h ${diffMin % 60}m`;
  if (diffMin > 0) return `Expires in ${diffMin}m`;
  return `Expires in ${diffSec}s`;
}

export function toEpochSeconds(ts) {
  const n = Number(ts || 0);
  if (!Number.isFinite(n) || n <= 0) return 0;
  return n > 1e11 ? n / 1000 : n;
}

export function isOptimizeJob(job) {
  if (!job || typeof job !== "object") return false;
  const opts = { ...(job.payload?.options || {}), ...(job.options || {}) };
  if (opts.is_optimize_page === false || job.is_optimize_page === false || job.isOptimizeJob === false) {
    return false;
  }
  if (opts.is_optimize_page === true || job.is_optimize_page === true || job.isOptimizeJob === true) {
    return true;
  }
  const mode = String(job.mode || job.jobType || job.job_type || job.type || "").toLowerCase();
  if (["optimize", "downscale", "upscale", "spatial3d", "autotag", "compress", "convert"].includes(mode)) {
    return true;
  }
  if (opts.optimize_image === true || opts.optimizeImage === true || opts.upscale === true || opts.spatial_3d === true || opts.autotag === true) {
    return true;
  }
  const optMode = String(opts.optimize_mode || opts.optimizeMode || "").toLowerCase().trim();
  if (["downscale", "upscale", "spatial3d", "spatial_3d", "autotag", "metadata"].includes(optMode)) {
    return true;
  }
  const upProg = job.upscaleProgress || job.upscale_progress || {};
  const upTaskMode = String(upProg.taskMode || "").toLowerCase().trim();
  if (["downscale", "upscale", "spatial3d", "autotag"].includes(upTaskMode)) {
    return true;
  }
  if (Array.isArray(job.phases) && job.phases.some((p) => /optimi|downscale|compress/i.test(String(p)))) {
    return true;
  }
  if ((Array.isArray(job.optimized_files) && job.optimized_files.length > 0) || (Array.isArray(job.optimizedFiles) && job.optimizedFiles.length > 0)) {
    return true;
  }
  const nm = String(job.name || "").toLowerCase();
  if ((nm.startsWith("optimize") && !nm.includes(" -> ")) || /^(upscale|ai upscale|spatial3d|spatial 3d|autotag|auto-tag|metadata):/i.test(nm)) {
    return true;
  }
  return false;
}

export function resolveOptimizeTaskMode(job) {
  if (!job || typeof job !== "object") return "downscale";
  const opts = { ...(job.payload?.options || {}), ...(job.options || {}) };
  const upProg = job.upscaleProgress || job.upscale_progress || {};
  const firstOpt = (job.optimizedFiles || job.optimized_files || [])[0] || {};
  const rawMode = String(
    opts.optimize_mode ||
    opts.optimizeMode ||
    upProg.taskMode ||
    firstOpt.mode ||
    ""
  ).toLowerCase().trim().replace(/[-\s]/g, "");

  if (["autotag", "metadata", "aimetadata"].includes(rawMode) || opts.autotag === true) return "autotag";
  if (["spatial3d", "spatial_3d", "spatial", "3d"].includes(rawMode) || opts.spatial_3d === true) return "spatial3d";
  if (["upscale", "aiupscale"].includes(rawMode) || opts.upscale === true) return "upscale";
  if (rawMode === "downscale") return "downscale";

  const nm = String(job.name || "").toLowerCase();
  if (/^(autotag|auto-tag|metadata):/.test(nm)) return "autotag";
  if (/^(spatial3d|spatial 3d):/.test(nm)) return "spatial3d";
  if (/^(upscale|ai upscale):/.test(nm)) return "upscale";
  return "downscale";
}

export function getOptimizeTaskMeta(mode) {
  switch (mode) {
    case "upscale":
      return { mode: "upscale", label: "AI Upscale", pillText: "AI UPSCALE", shortLabel: "Upscale" };
    case "spatial3d":
      return { mode: "spatial3d", label: "Spatial 3D", pillText: "SPATIAL 3D · VAULTDATA", shortLabel: "Spatial 3D" };
    case "autotag":
      return { mode: "autotag", label: "AI Metadata", pillText: "AI METADATA CPU · VAULTDATA", shortLabel: "Metadata" };
    default:
      return { mode: "downscale", label: "Smart Downscale", pillText: "SMART DOWNSCALE", shortLabel: "Downscale" };
  }
}

export function getJobDisplayTitle(job) {
  if (!job || typeof job !== "object") return "Transfer Job";
  if (job.name && String(job.name).trim()) return String(job.name).trim();
  const isOpt = isOptimizeJob(job);
  const upProg = job.upscaleProgress || job.upscale_progress || {};
  const items = Array.isArray(job.items) ? job.items : (job.payload?.source?.items || []);
  const firstItemName = items[0] ? (typeof items[0] === "string" ? items[0] : (items[0].name || items[0].path || "")) : "";
  const activeName = upProg.currentFile || job.currentFile || job.current_file || job.lastActiveFile || firstItemName;
  const countHint = items.length > 1 ? ` (${items.length} items)` : "";

  if (isOpt) {
    const meta = getOptimizeTaskMeta(resolveOptimizeTaskMode(job));
    return activeName ? `${meta.shortLabel}: ${activeName}${items.length > 1 && !String(activeName).includes("items") ? countHint : ""}` : `${meta.label} Job${countHint}`;
  }
  return activeName ? `${activeName}${countHint}` : "Transfer Job";
}

export function getJobProgressPercent(job) {
  if (!job || typeof job !== "object") return 0;
  const status = String(job.status || "idle").toLowerCase();
  const step = String(job.step || job.message || "").toLowerCase();
  if (status === "completed" || status === "done") return 100;

  const isOpt = isOptimizeJob(job);
  const mode = isOpt ? resolveOptimizeTaskMode(job) : "transfer";
  const upProg = job.upscaleProgress || job.upscale_progress || null;

  let pct = 0;
  if (typeof job.progress === "number") {
    pct = Math.round(job.progress <= 1 && job.progress > 0 ? job.progress * 100 : job.progress);
  } else if (job.progress && typeof job.progress === "object") {
    const p = job.progress;
    if (Number(p.percent) > 0) pct = Math.round(Number(p.percent));
    else if (Number(p.upload) > 0) pct = Math.round(Number(p.upload));
    else if (Number(p.optimize) > 0) pct = Math.round(Number(p.optimize));
    else if (Number(p.convert) > 0) pct = Math.round(Number(p.convert));
    else if (Number(p.extract) > 0) pct = Math.round(Number(p.extract));
    else if (Number(p.download) > 0) pct = Math.round(Number(p.download));
  }

  if (isOpt && upProg && typeof upProg === "object") {
    if ((mode === "spatial3d" || mode === "autotag") && (upProg.totalItems > 0 || upProg.active)) {
      const spOverall = Math.max(0, Math.min(99, Math.round(Number(upProg.overallPercent ?? 0))));
      pct = Math.max(pct, spOverall);
    } else if (
      status !== "uploading" &&
      !step.includes("upload") &&
      (status === "optimizing" || step.includes("optimi") || upProg.active)
    ) {
      if (upProg.totalItems > 0 || upProg.active) {
        const upOverall = Math.max(0, Math.min(100, Number(upProg.overallPercent ?? upProg.filePercent ?? 0)));
        pct = Math.max(pct, Math.max(15, Math.min(88, Math.round(15 + upOverall * 0.73))));
      }
    }
  }

  return Math.max(0, Math.min(100, Number.isFinite(pct) ? pct : 0));
}
