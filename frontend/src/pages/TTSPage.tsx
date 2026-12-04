import { FormEvent, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import * as api from "../api/client";
import { TTSModel, TTSVoice } from "../types";

const MAX_CHARACTERS = 5000;
const DEFAULT_MODEL_ID = "Supertone/supertonic-3";

// Labels for the language codes Supertonic 3 reports.
const LANGUAGE_LABELS: Record<string, string> = {
  en: "English",
  es: "Spanish",
  fr: "French",
  de: "German",
  ja: "Japanese",
  ko: "Korean",
  pt: "Portuguese",
  ru: "Russian",
  ar: "Arabic",
  bg: "Bulgarian",
  cs: "Czech",
  da: "Danish",
  el: "Greek",
  et: "Estonian",
  fi: "Finnish",
  hi: "Hindi",
  hr: "Croatian",
  hu: "Hungarian",
  id: "Indonesian",
  it: "Italian",
  lt: "Lithuanian",
  lv: "Latvian",
  nl: "Dutch",
  pl: "Polish",
  ro: "Romanian",
  sk: "Slovak",
  sl: "Slovenian",
  sv: "Swedish",
  tr: "Turkish",
  uk: "Ukrainian",
  vi: "Vietnamese",
  na: "Unknown / fallback",
};

const FALLBACK_LANGUAGES = Object.keys(LANGUAGE_LABELS);

const VOICE_IDS = ["M1", "M2", "M3", "M4", "M5", "F1", "F2", "F3", "F4", "F5"];

const FALLBACK_VOICES = VOICE_IDS.map((id): TTSVoice => ({
  id,
  name: `Supertonic ${id}`,
  language: "multilingual",
  model_family: "supertonic",
}));

type SpeechResult = {
  url: string;
  ttsId: string;
  duration: number;
  format: "wav" | "mp3";
  voice: string;
  language: string;
};

function languageLabel(code: string) {
  return LANGUAGE_LABELS[code] || code.toUpperCase();
}

export function TTSPage() {
  const [text, setText] = useState("");
  const [model, setModel] = useState<TTSModel | null>(null);
  const [voices, setVoices] = useState<TTSVoice[]>(FALLBACK_VOICES);
  const [voice, setVoice] = useState("M1");
  const [language, setLanguage] = useState("");
  const [speed, setSpeed] = useState(1);
  const [pitch, setPitch] = useState(1);
  const [outputFormat, setOutputFormat] = useState<"wav" | "mp3">("wav");
  const [synthesizing, setSynthesizing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<SpeechResult | null>(null);

  useEffect(() => {
    let active = true;

    Promise.all([api.getTTSModels(), api.getTTSVoices()])
      .then(([modelsData, voicesData]) => {
        if (!active) return;
        const defaultModel = modelsData.models.find(
          (item) => item.id === modelsData.default_model,
        );
        setModel(defaultModel || modelsData.models[0] || null);
        if (voicesData.voices.length > 0) {
          setVoices(voicesData.voices);
          setVoice(voicesData.default_voice || voicesData.voices[0].id);
        }
      })
      .catch(() => {
        // The fallback lists above still allow synthesis.
      });

    return () => {
      active = false;
    };
  }, []);

  // Free the previous audio when a new result replaces it, and on leaving.
  useEffect(() => {
    return () => {
      if (result) URL.revokeObjectURL(result.url);
    };
  }, [result]);

  const languages = model?.languages.length
    ? model.languages
    : FALLBACK_LANGUAGES;
  const trimmedText = text.trim();

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (!trimmedText) {
      setError("Enter some text to speak.");
      return;
    }

    setSynthesizing(true);
    setError(null);

    try {
      const response = await api.synthesizeSpeech(trimmedText, {
        model: model?.id || DEFAULT_MODEL_ID,
        voice,
        speed,
        pitch,
        // Empty: the backend detects the language from the text.
        language,
        output_format: outputFormat,
      });
      setResult({
        url: URL.createObjectURL(response.audioBlob),
        ttsId: response.ttsId,
        duration: response.duration,
        format: outputFormat,
        voice,
        language: language ? languageLabel(language) : "Auto-detected",
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Speech synthesis failed");
    } finally {
      setSynthesizing(false);
    }
  };

  const handleClear = () => {
    setText("");
    setResult(null);
    setError(null);
  };

  return (
    <div className="studio-grid editor-grid">
      <section className="stage-column">
        <form className="glass-card tts-compose" onSubmit={handleSubmit}>
          <div className="card-header">
            <div>
              <h1>Text to Speech</h1>
              <p>Type or paste text and Supertonic speaks it on this device.</p>
            </div>
            <span className="badge">
              {text.length} / {MAX_CHARACTERS}
            </span>
          </div>

          <label className="tts-text-field">
            Text
            <textarea
              value={text}
              onChange={(event) => setText(event.target.value)}
              placeholder="Enter the text you want to hear..."
              maxLength={MAX_CHARACTERS}
              rows={10}
              disabled={synthesizing}
            />
          </label>

          <div className="control-grid">
            <label>
              Voice
              <select
                value={voice}
                onChange={(event) => setVoice(event.target.value)}
                disabled={synthesizing}
              >
                {voices.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Language
              <select
                value={language}
                onChange={(event) => setLanguage(event.target.value)}
                disabled={synthesizing}
              >
                <option value="">Auto-detect</option>
                {languages.map((code) => (
                  <option key={code} value={code}>
                    {languageLabel(code)}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Format
              <select
                value={outputFormat}
                onChange={(event) =>
                  setOutputFormat(event.target.value as "wav" | "mp3")
                }
                disabled={synthesizing}
              >
                <option value="wav">WAV (uncompressed)</option>
                <option value="mp3">MP3 (smaller)</option>
              </select>
            </label>
          </div>

          <div className="control-grid two">
            <label className="range-control">
              <span>
                Speed <strong>{speed.toFixed(2)}x</strong>
              </span>
              <input
                type="range"
                min="0.7"
                max="2"
                step="0.05"
                value={speed}
                onChange={(event) => setSpeed(Number(event.target.value))}
                disabled={synthesizing}
              />
            </label>
            <label className="range-control">
              <span>
                Pitch <strong>{pitch.toFixed(2)}x</strong>
              </span>
              <input
                type="range"
                min="0.5"
                max="2"
                step="0.05"
                value={pitch}
                onChange={(event) => setPitch(Number(event.target.value))}
                disabled={synthesizing}
              />
            </label>
          </div>

          {error && <div className="alert-card tts-error">{error}</div>}

          <div className="button-row">
            <button
              className="studio-button primary"
              type="submit"
              disabled={synthesizing || !trimmedText}
            >
              {synthesizing ? "Synthesizing" : "Synthesize"}
            </button>
            {(text || result) && (
              <button
                className="studio-button"
                type="button"
                onClick={handleClear}
                disabled={synthesizing}
              >
                Clear
              </button>
            )}
          </div>
        </form>
      </section>

      <section className="side-column">
        <div className="glass-card tts-output">
          <h2>Output</h2>
          {result ? (
            <>
              <audio
                className="audio-player"
                controls
                autoPlay
                src={result.url}
              />
              <div className="metric-row">
                <span>Duration</span>
                <strong>{result.duration.toFixed(2)} s</strong>
              </div>
              <div className="metric-row">
                <span>Voice</span>
                <strong>{result.voice}</strong>
              </div>
              <div className="metric-row">
                <span>Language</span>
                <strong>{result.language}</strong>
              </div>
              <div className="button-row">
                <a
                  className="studio-button lime"
                  href={result.url}
                  download={`tts_${result.ttsId || Date.now()}.${result.format}`}
                >
                  Download {result.format.toUpperCase()}
                </a>
              </div>
            </>
          ) : (
            <p>Your generated speech will play here.</p>
          )}
          <p>
            Every result is saved. Replay or delete past results in the{" "}
            <Link to="/archive">Archive</Link>.
          </p>
        </div>

        {model && (
          <div className="glass-card tts-output">
            <h2>Engine</h2>
            <div className="model-feature-panel">
              <strong>{model.name}</strong>
              <span>{model.description}</span>
              <ul>
                {(model.features || []).map((feature) => (
                  <li key={feature}>{feature}</li>
                ))}
              </ul>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
