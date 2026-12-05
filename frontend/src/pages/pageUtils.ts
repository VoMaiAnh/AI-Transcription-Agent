import { FitReport } from "../types";

export const ALLOWED_MEDIA_EXTENSIONS = [
  ".mp3",
  ".wav",
  ".flac",
  ".ogg",
  ".m4a",
  ".aac",
  ".mp4",
  ".mov",
  ".mkv",
  ".webm",
  ".avi",
];

export const MAX_FILE_SIZE = 50 * 1024 * 1024;

export function formatFileSize(bytes: number) {
  if (bytes === 0) return "0 B";
  const k = 1024;
  const sizes = ["B", "KB", "MB", "GB"];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return `${parseFloat((bytes / Math.pow(k, i)).toFixed(2))} ${sizes[i]}`;
}

export function formatDate(value: string) {
  return new Date(value).toLocaleString();
}

export function formatTime(seconds: number) {
  if (!Number.isFinite(seconds)) return "00:00";
  const mins = Math.floor(seconds / 60);
  const secs = Math.floor(seconds % 60);
  return `${mins.toString().padStart(2, "0")}:${secs.toString().padStart(2, "0")}`;
}

/** One-line summary of a dub fit report, e.g. "2 lines sped up, 1 cut short". */
export function describeFit(report?: FitReport | null): string | null {
  if (!report) return null;
  if (report.sped_up === 0 && report.cut === 0) return "all lines fit";
  const parts: string[] = [];
  if (report.sped_up > 0) {
    parts.push(
      `${report.sped_up} ${report.sped_up === 1 ? "line" : "lines"} sped up`,
    );
  }
  if (report.cut > 0) parts.push(`${report.cut} cut short`);
  return parts.join(", ");
}

/** Tooltip listing the lines that were cut short, so their text can be shortened. */
export function describeCutLines(
  report?: FitReport | null,
): string | undefined {
  const cut = (report?.details || []).filter((line) => line.cut_ms > 0);
  if (cut.length === 0) return undefined;
  return [
    "Too long even when sped up; shorten these lines:",
    ...cut.map((line) => `${formatTime(line.start)}  ${line.text}`),
  ].join("\n");
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

/**
 * Copy text to the clipboard. Returns false when the browser refuses.
 *
 * navigator.clipboard only exists in secure contexts (HTTPS or localhost), so
 * on a plain-HTTP address, such as the app opened by LAN IP, this falls back
 * to the older copy command.
 */
export async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      return true;
    }
  } catch {
    // Permission denied or document not focused; try the fallback.
  }

  const area = document.createElement("textarea");
  area.value = text;
  area.setAttribute("readonly", "");
  area.style.position = "fixed";
  area.style.opacity = "0";
  document.body.appendChild(area);
  area.select();
  try {
    return document.execCommand("copy");
  } catch {
    return false;
  } finally {
    document.body.removeChild(area);
  }
}

export function validateMediaFile(file: File) {
  const ext = `.${file.name.split(".").pop()?.toLowerCase()}`;
  if (!ALLOWED_MEDIA_EXTENSIONS.includes(ext)) {
    return `Invalid file format. Allowed: ${ALLOWED_MEDIA_EXTENSIONS.join(", ")}`;
  }

  if (file.size > MAX_FILE_SIZE) {
    return "File too large. Maximum size is 50 MB.";
  }

  return null;
}
