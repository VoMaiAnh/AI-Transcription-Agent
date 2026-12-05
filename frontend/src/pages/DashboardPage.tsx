import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import * as api from "../api/client";
import { HealthResponse, TranscriptionInfo, TTSCacheEntry } from "../types";
import { formatDate, formatFileSize, formatTime } from "./pageUtils";

type DashboardItem = {
  id: string;
  name: string;
  type: "Transcription" | "TTS";
  model: string;
  createdAt: string;
  language?: string | null;
  /** How far the project got, from what is saved on it. */
  stage: string;
};

/** Health checks grouped into the engines the app is built on. */
const ENGINES: { label: string; checks: string[] }[] = [
  { label: "Speech recognition", checks: ["whisper", "parakeet"] },
  { label: "Translation", checks: ["translation"] },
  { label: "Voice synthesis", checks: ["supertonic"] },
  { label: "Media processing (FFmpeg)", checks: ["ffmpeg"] },
  { label: "Archive and storage", checks: ["database", "storage"] },
];

function transcriptionStage(item: TranscriptionInfo): string {
  const renders = Object.keys(item.media_paths || {}).length;
  if (renders > 0) return `${renders} ${renders === 1 ? "render" : "renders"}`;
  const translations = Object.keys(item.translations || {}).length;
  if (translations > 0) return `Translated (${translations})`;
  return "Transcribed";
}

export function DashboardPage() {
  const [transcriptions, setTranscriptions] = useState<TranscriptionInfo[]>([]);
  const [ttsResults, setTtsResults] = useState<TTSCacheEntry[]>([]);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let mounted = true;

    async function loadDashboard() {
      setLoading(true);
      setError(null);

      try {
        const [transcriptionData, ttsData, healthData] = await Promise.all([
          api.listTranscriptions(),
          api.listTTSResults(),
          api.getHealth(),
        ]);

        if (!mounted) return;
        setTranscriptions(transcriptionData.transcriptions);
        setTtsResults(ttsData.results);
        setHealth(healthData);
      } catch (err) {
        if (!mounted) return;
        setError(
          err instanceof Error ? err.message : "Failed to load dashboard data",
        );
      } finally {
        if (mounted) setLoading(false);
      }
    }

    loadDashboard();
    return () => {
      mounted = false;
    };
  }, []);

  const recentItems = useMemo<DashboardItem[]>(() => {
    const transcriptionItems = transcriptions.map((item) => ({
      id: item.id,
      name: item.filename,
      type: "Transcription" as const,
      model: item.model_used,
      createdAt: item.created_at,
      language: item.result.language,
      stage: transcriptionStage(item),
    }));

    const ttsItems = ttsResults.map((item) => ({
      id: item.id,
      name: item.text.slice(0, 70) || `TTS result ${item.id}`,
      type: "TTS" as const,
      model: item.model,
      createdAt: item.created_at,
      language: item.language,
      stage: item.has_audio ? "Audio saved" : "No audio",
    }));

    return [...transcriptionItems, ...ttsItems]
      .sort(
        (a, b) =>
          new Date(b.createdAt).getTime() - new Date(a.createdAt).getTime(),
      )
      .slice(0, 6);
  }, [transcriptions, ttsResults]);

  const languageSummary = useMemo(() => {
    const counts = new Map<string, number>();
    transcriptions.forEach((item) => {
      const language = item.result.language || "Auto";
      counts.set(language, (counts.get(language) || 0) + 1);
    });
    return Array.from(counts.entries()).slice(0, 4);
  }, [transcriptions]);

  const usage = useMemo(
    () => ({
      sourceBytes: transcriptions.reduce(
        (total, item) => total + (item.source_size || 0),
        0,
      ),
      renders: transcriptions.reduce(
        (total, item) => total + Object.keys(item.media_paths || {}).length,
        0,
      ),
      translations: transcriptions.reduce(
        (total, item) => total + Object.keys(item.translations || {}).length,
        0,
      ),
      speechSeconds: ttsResults.reduce(
        (total, item) => total + (item.duration || 0),
        0,
      ),
    }),
    [transcriptions, ttsResults],
  );

  return (
    <div className="dashboard-page">
      <section className="page-heading">
        <div>
          <h1>Project Dashboard</h1>
          <p>Overview of your AI transcription and dubbing workflows.</p>
        </div>
        <div className="glass-card compact-status">
          <span className="status-dot" />
          {health ? `${health.status} on ${health.device}` : "Checking systems"}
        </div>
      </section>

      {error && <div className="alert-card">{error}</div>}

      <section className="dashboard-grid">
        <div className="glass-card recent-projects">
          <div className="card-header">
            <h2>Recent Projects</h2>
            <Link to="/archive">View All</Link>
          </div>
          {loading ? (
            <div className="loading-panel">Loading project history...</div>
          ) : recentItems.length === 0 ? (
            <div className="empty-panel">
              <strong>No projects yet</strong>
              <span>
                Start a transcription or dubbing pass to populate the dashboard.
              </span>
            </div>
          ) : (
            <div className="project-list">
              {recentItems.map((item) => (
                <article
                  className="project-row"
                  key={`${item.type}-${item.id}`}
                >
                  <div className="media-thumb">
                    {item.type === "TTS" ? "TT" : "AV"}
                  </div>
                  <div>
                    <h3>{item.name}</h3>
                    <p>
                      {item.type} · {item.model} · {item.language || "Auto"}
                    </p>
                  </div>
                  <div className="row-meta">
                    <span className="badge">{item.stage}</span>
                    <span>{formatDate(item.createdAt)}</span>
                  </div>
                </article>
              ))}
            </div>
          )}
        </div>

        <div className="glass-card quick-actions">
          <h2>Quick Actions</h2>
          <Link className="studio-button primary" to="/editor">
            New Transcription
          </Link>
          <Link className="studio-button ghost" to="/studio">
            Start Dubbing
          </Link>
          <Link className="studio-button ghost" to="/archive">
            Open Archive
          </Link>
        </div>

        <div className="glass-card usage-card">
          <h2>Library & Usage</h2>
          <div className="metric-row">
            <span>Transcriptions</span>
            <strong>{transcriptions.length}</strong>
          </div>
          <div className="metric-row">
            <span>Translations</span>
            <strong>{usage.translations}</strong>
          </div>
          <div className="metric-row">
            <span>Rendered videos</span>
            <strong>{usage.renders}</strong>
          </div>
          <div className="metric-row">
            <span>Uploaded source media</span>
            <strong>{formatFileSize(usage.sourceBytes)}</strong>
          </div>
          <div className="metric-row">
            <span>Speech generated</span>
            <strong>
              {ttsResults.length} clips · {formatTime(usage.speechSeconds)}
            </strong>
          </div>
        </div>

        <div className="glass-card queue-card">
          <div className="card-header">
            <h2>AI Engines</h2>
            <Link to="/status">Details</Link>
          </div>
          {health?.checks ? (
            ENGINES.map((engine) => {
              const results = engine.checks
                .map((name) => health.checks?.[name])
                .filter((ok): ok is boolean => ok !== undefined);
              const ready = results.length > 0 && results.every(Boolean);
              return (
                <div className="metric-row" key={engine.label}>
                  <span>{engine.label}</span>
                  <span className={`badge ${ready ? "success" : "danger"}`}>
                    {ready ? "Ready" : "Needs setup"}
                  </span>
                </div>
              );
            })
          ) : (
            <p>
              {loading
                ? "Checking engines..."
                : "The backend did not report its engines."}
            </p>
          )}
          {health && (
            <p className="engine-summary">
              {health.stt.available_models.length} speech models ·{" "}
              {health.tts.available_models.length} voice model
              {health.tts.available_models.length === 1 ? "" : "s"} · running on{" "}
              {health.device.toUpperCase()}
            </p>
          )}
        </div>

        <div className="glass-card language-card">
          <h2>Language Distribution</h2>
          {languageSummary.length === 0 ? (
            <div className="empty-panel small">No language data yet.</div>
          ) : (
            <div className="language-list">
              {languageSummary.map(([language, count]) => (
                <div className="metric-row" key={language}>
                  <span>{language}</span>
                  <strong>{count}</strong>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
