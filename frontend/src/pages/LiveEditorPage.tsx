import { FormEvent, useEffect, useMemo, useRef, useState } from "react";
import { useParams } from "react-router-dom";
import * as api from "../api/client";
import { useFeedback } from "../components/feedback/Feedback";
import {
  TranscriptionResponse,
  TranscriptionSegment,
  TranslationLanguage,
  TranslationModel,
  TranslationResult,
  TTSModel,
  TTSVoice,
} from "../types";
import {
  ALLOWED_MEDIA_EXTENSIONS,
  copyText,
  describeCutLines,
  describeFit,
  downloadBlob,
  formatFileSize,
  formatTime,
  validateMediaFile,
} from "./pageUtils";

const FALLBACK_TTS_MODELS: TTSModel[] = [
  {
    id: "Supertone/supertonic-3",
    name: "Supertonic 3",
    description:
      "Lightning-fast on-device multilingual TTS using ONNX Runtime.",
    sample_rate: 44100,
    languages: [
      "en",
      "ko",
      "ja",
      "ar",
      "bg",
      "cs",
      "da",
      "de",
      "el",
      "es",
      "et",
      "fi",
      "fr",
      "hi",
      "hr",
      "hu",
      "id",
      "it",
      "lt",
      "lv",
      "nl",
      "pl",
      "pt",
      "ro",
      "ru",
      "sk",
      "sl",
      "sv",
      "tr",
      "uk",
      "vi",
      "na",
    ],
    model_family: "supertonic",
    supports_instructions: false,
    supports_voice_presets: true,
    requires_reference_audio: false,
    features: [
      "31 language codes plus unknown-language fallback",
      "Built-in voice styles M1-M5 and F1-F5",
      "ONNX Runtime local inference",
      "Expression tags such as <laugh>, <breath>, and <sigh>",
    ],
  },
];

const FALLBACK_TTS_VOICES: TTSVoice[] = [
  {
    id: "M1",
    name: "Supertonic M1",
    language: "multilingual",
    model_family: "supertonic",
    native_language: "Multilingual",
  },
  {
    id: "M2",
    name: "Supertonic M2",
    language: "multilingual",
    model_family: "supertonic",
    native_language: "Multilingual",
  },
  {
    id: "M3",
    name: "Supertonic M3",
    language: "multilingual",
    model_family: "supertonic",
    native_language: "Multilingual",
  },
  {
    id: "M4",
    name: "Supertonic M4",
    language: "multilingual",
    model_family: "supertonic",
    native_language: "Multilingual",
  },
  {
    id: "M5",
    name: "Supertonic M5",
    language: "multilingual",
    model_family: "supertonic",
    native_language: "Multilingual",
  },
  {
    id: "F1",
    name: "Supertonic F1",
    language: "multilingual",
    model_family: "supertonic",
    native_language: "Multilingual",
  },
  {
    id: "F2",
    name: "Supertonic F2",
    language: "multilingual",
    model_family: "supertonic",
    native_language: "Multilingual",
  },
  {
    id: "F3",
    name: "Supertonic F3",
    language: "multilingual",
    model_family: "supertonic",
    native_language: "Multilingual",
  },
  {
    id: "F4",
    name: "Supertonic F4",
    language: "multilingual",
    model_family: "supertonic",
    native_language: "Multilingual",
  },
  {
    id: "F5",
    name: "Supertonic F5",
    language: "multilingual",
    model_family: "supertonic",
    native_language: "Multilingual",
  },
];

const FALLBACK_TRANSLATION_LANGUAGES: TranslationLanguage[] = [
  { code: "en", name: "English", nllb_code: "eng_Latn", tts_supported: true },
  { code: "es", name: "Spanish", nllb_code: "spa_Latn", tts_supported: true },
  { code: "fr", name: "French", nllb_code: "fra_Latn", tts_supported: true },
  { code: "de", name: "German", nllb_code: "deu_Latn", tts_supported: true },
  { code: "ja", name: "Japanese", nllb_code: "jpn_Jpan", tts_supported: true },
  { code: "ko", name: "Korean", nllb_code: "kor_Hang", tts_supported: true },
  {
    code: "pt",
    name: "Portuguese",
    nllb_code: "por_Latn",
    tts_supported: true,
  },
  { code: "ru", name: "Russian", nllb_code: "rus_Cyrl", tts_supported: true },
  { code: "ar", name: "Arabic", nllb_code: "arb_Arab", tts_supported: true },
  { code: "hi", name: "Hindi", nllb_code: "hin_Deva", tts_supported: true },
  { code: "it", name: "Italian", nllb_code: "ita_Latn", tts_supported: true },
  { code: "nl", name: "Dutch", nllb_code: "nld_Latn", tts_supported: true },
  { code: "pl", name: "Polish", nllb_code: "pol_Latn", tts_supported: true },
  { code: "tr", name: "Turkish", nllb_code: "tur_Latn", tts_supported: true },
  { code: "uk", name: "Ukrainian", nllb_code: "ukr_Cyrl", tts_supported: true },
  {
    code: "vi",
    name: "Vietnamese",
    nllb_code: "vie_Latn",
    tts_supported: true,
  },
];

const FALLBACK_TRANSLATION_MODELS: TranslationModel[] = [
  {
    id: "JustFrederik/nllb-200-distilled-600M-ct2-int8",
    name: "NLLB-200 Distilled 600M CT2 int8",
    description: "CPU-focused timestamp-preserving transcript translation.",
    device: "cpu",
    compute_type: "int8",
    languages: FALLBACK_TRANSLATION_LANGUAGES,
  },
];

// Languages offered for transcription. Parakeet only knows 25 European
// languages, so the list is narrowed when it is the selected model.
const TRANSCRIPTION_LANGUAGES = [
  { code: "en", label: "English", parakeet: true },
  { code: "es", label: "Spanish", parakeet: true },
  { code: "fr", label: "French", parakeet: true },
  { code: "de", label: "German", parakeet: true },
  { code: "zh", label: "Chinese", parakeet: false },
  { code: "ja", label: "Japanese", parakeet: false },
  { code: "ko", label: "Korean", parakeet: false },
  { code: "pt", label: "Portuguese", parakeet: true },
  { code: "ru", label: "Russian", parakeet: true },
];

// The TTS route accepts at most this many characters per request.
const TTS_TEXT_LIMIT = 5000;

/** The first ``limit`` characters of ``text``, ending on a word boundary. */
function clipText(text: string, limit: number) {
  if (text.length <= limit) return text;
  const clipped = text.slice(0, limit);
  const lastSpace = clipped.lastIndexOf(" ");
  return lastSpace > limit * 0.8 ? clipped.slice(0, lastSpace) : clipped;
}

// One shared empty list, so memoized values that depend on the segments do not
// change on every render.
const NO_SEGMENTS: TranscriptionSegment[] = [];

function isParakeet(modelId: string) {
  return modelId.startsWith("parakeet");
}

function mergeById<T extends { id: string }>(fallback: T[], remote: T[]): T[] {
  const merged = new Map<string, T>();
  fallback.forEach((item) => merged.set(item.id, item));
  remote.forEach((item) => merged.set(item.id, item));
  return Array.from(merged.values());
}

export function LiveEditorPage() {
  const { transcriptionId } = useParams();
  const [file, setFile] = useState<File | null>(null);
  const [language, setLanguage] = useState("");
  const [model, setModel] = useState("whisper-base");
  const [task, setTask] = useState<"transcribe" | "translate">("transcribe");
  const [loading, setLoading] = useState(false);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [result, setResult] = useState<TranscriptionResponse | null>(null);
  const [translations, setTranslations] = useState<
    Record<string, TranslationResult>
  >({});
  const [transcriptView, setTranscriptView] = useState("original");
  const [error, setError] = useState<string | null>(null);
  const [ttsModels, setTtsModels] = useState<TTSModel[]>(FALLBACK_TTS_MODELS);
  const [voices, setVoices] = useState<TTSVoice[]>(FALLBACK_TTS_VOICES);
  const [translationModels, setTranslationModels] = useState<
    TranslationModel[]
  >(FALLBACK_TRANSLATION_MODELS);
  const [translationModel, setTranslationModel] = useState(
    FALLBACK_TRANSLATION_MODELS[0].id,
  );
  const [translationTargetLanguage, setTranslationTargetLanguage] =
    useState("es");
  const [translating, setTranslating] = useState(false);
  const [generatingTranslatedAudio, setGeneratingTranslatedAudio] =
    useState(false);
  const [translatedAudioUrl, setTranslatedAudioUrl] = useState<string | null>(
    null,
  );
  const [ttsModel, setTtsModel] = useState("Supertone/supertonic-3");
  const [voice, setVoice] = useState("M1");
  const [ttsLanguage, setTtsLanguage] = useState("en");
  const [speed, setSpeed] = useState(1);
  const [synthesizing, setSynthesizing] = useState(false);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [mediaUrl, setMediaUrl] = useState<string | null>(null);
  const [mediaPlaying, setMediaPlaying] = useState(false);
  const [playbackTime, setPlaybackTime] = useState<number | null>(null);
  const [sourceMissing, setSourceMissing] = useState(false);
  const { confirm, notify } = useFeedback();

  const fileInputRef = useRef<HTMLInputElement>(null);
  const mediaAudioRef = useRef<HTMLAudioElement>(null);
  const mediaVideoRef = useRef<HTMLVideoElement>(null);
  const transcriptScrollRef = useRef<HTMLDivElement>(null);

  const selectedTtsModel = useMemo(
    () => ttsModels.find((item) => item.id === ttsModel),
    [ttsModel, ttsModels],
  );
  const ttsModelFamily = selectedTtsModel?.model_family || "supertonic";
  const supportsVoicePresets =
    selectedTtsModel?.supports_voice_presets !== false;
  const filteredVoices = useMemo(
    () =>
      voices.filter(
        (item) =>
          !item.model_family ||
          item.model_family === "all" ||
          item.model_family === ttsModelFamily,
      ),
    [ttsModelFamily, voices],
  );
  const selectedTranslationModel = useMemo(
    () => translationModels.find((item) => item.id === translationModel),
    [translationModel, translationModels],
  );
  const translationLanguages = selectedTranslationModel?.languages.length
    ? selectedTranslationModel.languages.filter((item) => item.tts_supported)
    : FALLBACK_TRANSLATION_LANGUAGES;
  const activeTranslation =
    transcriptView === "original" ? null : translations[transcriptView] || null;
  const activeTranscriptText = activeTranslation?.text || result?.text || "";
  const activeSegments =
    activeTranslation?.segments || result?.segments || NO_SEGMENTS;

  const fileKind = useMemo<"audio" | "video" | null>(() => {
    if (!file) return null;
    const extension = file.name.split(".").pop()?.toLowerCase();
    if (
      file.type.startsWith("video/") ||
      ["mp4", "mov", "mkv", "webm", "avi"].includes(extension || "")
    ) {
      return "video";
    }
    if (
      file.type.startsWith("audio/") ||
      ["mp3", "wav", "flac", "ogg", "m4a", "aac"].includes(extension || "")
    ) {
      return "audio";
    }
    return null;
  }, [file]);

  // An uploaded file plays from memory; a project opened from the Archive
  // plays its stored source media.
  const previewUrl = file
    ? mediaUrl
    : result && !sourceMissing
      ? api.getTranscriptionSourceUrl(result.transcription_id)
      : null;
  const previewKind = file
    ? fileKind
    : result
      ? result.is_video
        ? "video"
        : "audio"
      : null;
  const transcribing = loading && file !== null;

  useEffect(() => {
    let mounted = true;

    async function loadModelOptions() {
      try {
        const [modelsData, voicesData, translationData] = await Promise.all([
          api.getTTSModels(),
          api.getTTSVoices(),
          api.getTranslationModels(),
        ]);
        if (!mounted) return;
        setTtsModels(mergeById(FALLBACK_TTS_MODELS, modelsData.models));
        setVoices(mergeById(FALLBACK_TTS_VOICES, voicesData.voices));
        setTtsModel(modelsData.default_model || "Supertone/supertonic-3");
        setVoice(voicesData.default_voice || "M1");
        setTranslationModels(
          mergeById(FALLBACK_TRANSLATION_MODELS, translationData.models),
        );
        setTranslationModel(
          translationData.default_model || FALLBACK_TRANSLATION_MODELS[0].id,
        );
        setTranslationTargetLanguage(
          translationData.default_target_language || "es",
        );
      } catch {
        if (!mounted) return;
        setTtsModels(FALLBACK_TTS_MODELS);
        setVoices(FALLBACK_TTS_VOICES);
        setTranslationModels(FALLBACK_TRANSLATION_MODELS);
      }
    }

    loadModelOptions();
    return () => {
      mounted = false;
    };
  }, []);

  useEffect(() => {
    if (!transcriptionId) return;

    let mounted = true;
    const existingTranscriptionId = transcriptionId;

    async function loadExistingTranscription() {
      setLoading(true);
      setError(null);
      setFile(null);
      setSourceMissing(false);

      try {
        const item = await api.getTranscription(existingTranscriptionId);
        if (!mounted) return;

        setResult({
          success: true,
          transcription_id: item.id,
          filename: item.filename,
          language: item.result.language,
          text: item.result.text,
          segments: item.result.segments,
          time_taken: item.time_taken,
          model_used: item.model_used,
          model_type: item.model_type,
          is_video: item.is_video,
        });
        setTranslations(item.translations || {});
        setTranscriptView("original");
        setTranslatedAudioUrl(null);
        setModel(item.model_used);
        setLanguage(item.result.language || "");
      } catch (err) {
        if (!mounted) return;
        setError(
          err instanceof Error ? err.message : "Failed to open transcription",
        );
      } finally {
        if (mounted) setLoading(false);
      }
    }

    loadExistingTranscription();
    return () => {
      mounted = false;
    };
  }, [transcriptionId]);

  useEffect(() => {
    if (!file) {
      setMediaUrl(null);
      setMediaPlaying(false);
      return;
    }

    const nextMediaUrl = URL.createObjectURL(file);
    setMediaUrl(nextMediaUrl);
    setMediaPlaying(false);

    return () => {
      URL.revokeObjectURL(nextMediaUrl);
    };
  }, [file]);

  // Elapsed time while transcribing. The request reports no progress, so the
  // page shows how long it has been running instead of a made-up percentage.
  useEffect(() => {
    if (!transcribing) return;
    const startedAt = Date.now();
    setElapsedSeconds(0);
    const timer = window.setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - startedAt) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [transcribing]);

  useEffect(() => {
    setPlaybackTime(null);
    setMediaPlaying(false);
  }, [previewUrl]);

  useEffect(() => {
    if (selectedTtsModel?.languages?.[0]) {
      setTtsLanguage(selectedTtsModel.languages[0]);
    }
  }, [selectedTtsModel]);

  useEffect(() => {
    if (!supportsVoicePresets) {
      setVoice("");
      return;
    }
    if (filteredVoices.length === 0) return;
    if (!filteredVoices.some((item) => item.id === voice)) {
      setVoice(filteredVoices[0].id);
    }
  }, [filteredVoices, supportsVoicePresets, voice]);

  useEffect(() => {
    if (!result?.transcription_id || !activeTranslation?.tts_audio_path) {
      setTranslatedAudioUrl(null);
      return;
    }
    setTranslatedAudioUrl(
      `${api.getTranslationAudioUrl(
        result.transcription_id,
        activeTranslation.language,
      )}?t=${Date.now()}`,
    );
  }, [activeTranslation, result?.transcription_id]);

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = event.target.files?.[0];
    if (!selectedFile) return;

    const validationError = validateMediaFile(selectedFile);
    if (validationError) {
      setError(validationError);
      return;
    }

    setFile(selectedFile);
    setResult(null);
    setTranslations({});
    setTranscriptView("original");
    setTranslatedAudioUrl(null);
    setAudioUrl(null);
    setError(null);
  };

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    if (!file) {
      setError("Please select an audio or video file.");
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = await api.transcribeFile(file, {
        language: language || undefined,
        model,
        task,
      });
      setResult(response);
      setTranslations({});
      setTranscriptView("original");
      setTranslatedAudioUrl(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Transcription failed");
    } finally {
      setLoading(false);
    }
  };

  const handleDownloadTxt = () => {
    if (!activeTranscriptText) return;
    const track = activeTranslation?.language || "original";
    downloadBlob(
      new Blob([activeTranscriptText], { type: "text/plain" }),
      `transcription_${track}_${Date.now()}.txt`,
    );
  };

  const handleDownloadSubtitle = async (format: "srt" | "vtt") => {
    if (!result?.transcription_id) return;
    try {
      const { content, filename, mediaType } = await api.downloadSubtitle(
        result.transcription_id,
        format,
        transcriptView,
      );
      downloadBlob(new Blob([content], { type: mediaType }), filename);
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : `Failed to download ${format.toUpperCase()}`,
      );
    }
  };

  const handleTranslate = async () => {
    if (!result?.transcription_id) {
      setError("Run a transcription before translating.");
      return;
    }

    setTranslating(true);
    setError(null);

    try {
      const response = await api.translateTranscription(
        result.transcription_id,
        {
          source_language: result.language || language || null,
          target_language: translationTargetLanguage,
          model: translationModel,
        },
      );
      setTranslations((current) => ({
        ...current,
        [response.translation.language]: response.translation,
      }));
      setTranscriptView(response.translation.language);
      setTtsLanguage(response.translation.language);
      setTranslatedAudioUrl(
        response.translation.tts_audio_path
          ? `${api.getTranslationAudioUrl(
              result.transcription_id,
              response.translation.language,
            )}?t=${Date.now()}`
          : null,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : "Translation failed");
    } finally {
      setTranslating(false);
    }
  };

  const handleGenerateTranslatedAudio = async (replaceExisting = false) => {
    if (!result?.transcription_id || !activeTranslation) {
      setError("Translate the transcript before generating translated audio.");
      return;
    }

    setGeneratingTranslatedAudio(true);
    setError(null);

    try {
      const response = await api.generateTranslatedTTS(
        result.transcription_id,
        {
          target_language: activeTranslation.language,
          tts_model: ttsModel,
          voice: supportsVoicePresets ? voice : "",
          speed,
          replace_existing: replaceExisting,
        },
      );
      setTranslations((current) => ({
        ...current,
        [response.translation.language]: response.translation,
      }));
      setTranslatedAudioUrl(
        `${api.getTranslationAudioUrl(
          result.transcription_id,
          response.translation.language,
        )}?t=${Date.now()}`,
      );
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : "Translated audio generation failed",
      );
    } finally {
      setGeneratingTranslatedAudio(false);
    }
  };

  const handleSynthesize = async () => {
    if (!activeTranscriptText.trim()) {
      setError("Run a transcription before generating speech.");
      return;
    }

    const text = activeTranscriptText.trim();
    if (text.length > TTS_TEXT_LIMIT) {
      const proceed = await confirm({
        title: `Speak only the first ${TTS_TEXT_LIMIT.toLocaleString()} characters?`,
        message: `This transcript has ${text.length.toLocaleString()} characters, and one speech pass takes at most ${TTS_TEXT_LIMIT.toLocaleString()}. For timed audio of the whole transcript, render a dub in the Dubbing Studio.`,
        confirmLabel: "Speak the first part",
      });
      if (!proceed) return;
    }

    setSynthesizing(true);
    setError(null);

    try {
      const { audioBlob } = await api.synthesizeSpeech(
        clipText(text, TTS_TEXT_LIMIT),
        {
          model: ttsModel,
          voice: supportsVoicePresets ? voice : "",
          speed,
          pitch: 1,
          language: activeTranslation?.language || ttsLanguage,
          output_format: "wav",
        },
      );
      if (audioUrl) URL.revokeObjectURL(audioUrl);
      setAudioUrl(URL.createObjectURL(audioBlob));
    } catch (err) {
      setError(err instanceof Error ? err.message : "TTS synthesis failed");
    } finally {
      setSynthesizing(false);
    }
  };

  const clearProject = () => {
    setFile(null);
    setResult(null);
    setTranslations({});
    setTranscriptView("original");
    setError(null);
    setAudioUrl(null);
    setTranslatedAudioUrl(null);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const toggleMediaPlayback = async () => {
    const audioElement = mediaAudioRef.current;
    if (!audioElement) return;

    if (audioElement.paused) {
      await audioElement.play();
      setMediaPlaying(true);
    } else {
      audioElement.pause();
      setMediaPlaying(false);
    }
  };

  const segments = Array.isArray(activeSegments) ? activeSegments : NO_SEGMENTS;
  const transcriptItems = useMemo(() => {
    if (segments.length > 0) {
      return segments.map((segment) => ({
        id: segment.id,
        start: segment.start,
        text: segment.text,
      }));
    }
    if (!activeTranscriptText.trim()) return [];

    return [
      {
        id: "whole-transcript",
        start: null,
        text: activeTranscriptText.trim(),
      },
    ];
  }, [activeTranscriptText, segments]);

  // The segment under the playhead. Translations keep the original timing, so
  // this works for every track.
  const activeSegmentId = useMemo(() => {
    if (playbackTime === null) return null;
    const playing = segments.find(
      (segment) => playbackTime >= segment.start && playbackTime < segment.end,
    );
    return playing ? playing.id : null;
  }, [playbackTime, segments]);

  // Keep the playing segment visible inside the transcript panel without
  // scrolling the page itself.
  useEffect(() => {
    if (activeSegmentId === null || !mediaPlaying) return;
    const container = transcriptScrollRef.current;
    const row = container?.querySelector<HTMLElement>(
      `[data-segment-id="${activeSegmentId}"]`,
    );
    if (!container || !row) return;
    const top = row.offsetTop;
    const bottom = top + row.offsetHeight;
    if (
      top < container.scrollTop ||
      bottom > container.scrollTop + container.clientHeight
    ) {
      container.scrollTo({
        top: top - container.clientHeight / 3,
        behavior: "smooth",
      });
    }
  }, [activeSegmentId, mediaPlaying]);

  const canSeek = Boolean(previewUrl);

  const seekTo = (seconds: number) => {
    const player = mediaVideoRef.current || mediaAudioRef.current;
    if (!player) return;
    player.currentTime = seconds;
    setPlaybackTime(seconds);
    player.play().catch(() => {
      // Autoplay can be refused; the playhead still moved.
    });
  };

  const handleSegmentClick = (start: number | null) => {
    // Selecting text to copy should not jump the player.
    if (start === null || window.getSelection()?.toString()) return;
    seekTo(start);
  };

  const handleCopyTranscript = async () => {
    if (await copyText(activeTranscriptText)) {
      notify("Transcript copied");
    } else {
      notify("Could not copy. Select the text and copy it manually.", "error");
    }
  };

  const playerEvents = {
    onPlay: () => setMediaPlaying(true),
    onPause: () => setMediaPlaying(false),
    onEnded: () => setMediaPlaying(false),
    onTimeUpdate: (event: React.SyntheticEvent<HTMLMediaElement>) =>
      setPlaybackTime(event.currentTarget.currentTime),
    onSeeked: (event: React.SyntheticEvent<HTMLMediaElement>) =>
      setPlaybackTime(event.currentTarget.currentTime),
    onError: () => {
      if (!file) setSourceMissing(true);
    },
  };

  return (
    <div className="studio-grid editor-grid">
      <section className="stage-column">
        <form className="glass-card upload-stage" onSubmit={handleSubmit}>
          <div className="card-header">
            <div>
              <h1>Live Editor</h1>
            </div>
            <span className="badge">
              {result ? "Transcript Ready" : "Input Required"}
            </span>
          </div>

          <div className={`drop-zone ${previewUrl ? "has-preview" : ""}`}>
            <input
              id="live-editor-file"
              ref={fileInputRef}
              type="file"
              accept={ALLOWED_MEDIA_EXTENSIONS.join(",")}
              onChange={handleFileChange}
              disabled={loading}
            />
            {previewUrl && previewKind === "video" && (
              <video
                ref={mediaVideoRef}
                className="drop-media-video"
                src={previewUrl}
                controls
                preload="metadata"
                {...playerEvents}
              />
            )}
            {previewUrl && previewKind === "audio" && (
              <div className="audio-wave-preview">
                <button
                  type="button"
                  className="preview-play-button"
                  onClick={toggleMediaPlayback}
                >
                  {mediaPlaying ? "Pause" : "Play"}
                </button>
                <div className="inline-waveform" aria-hidden="true">
                  {Array.from({ length: 54 }).map((_, index) => (
                    <span
                      key={index}
                      style={{ height: `${20 + ((index * 19) % 72)}%` }}
                    />
                  ))}
                </div>
                <audio
                  ref={mediaAudioRef}
                  src={previewUrl}
                  preload="metadata"
                  {...playerEvents}
                />
              </div>
            )}
            <label className="drop-zone-picker" htmlFor="live-editor-file">
              <span>
                {file
                  ? file.name
                  : result?.filename || "Select audio or video media"}
              </span>
              <small>
                {file
                  ? formatFileSize(file.size)
                  : result
                    ? sourceMissing
                      ? "The source media is no longer in storage. Select a file to run a new transcription."
                      : "Opened from Archive. Select a file to run a new transcription."
                    : "MP3, WAV, MP4, MOV, MKV, WEBM up to 50 MB"}
              </small>
            </label>
          </div>

          <div className="control-grid">
            <label>
              Language
              <select
                value={language}
                onChange={(event) => setLanguage(event.target.value)}
                disabled={loading}
              >
                <option value="">Auto-detect</option>
                {TRANSCRIPTION_LANGUAGES.filter(
                  (item) => item.parakeet || !isParakeet(model),
                ).map((item) => (
                  <option key={item.code} value={item.code}>
                    {item.label}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Model
              <select
                value={model}
                onChange={(event) => {
                  const nextModel = event.target.value;
                  setModel(nextModel);
                  // Parakeet rejects languages it does not know.
                  const known = TRANSCRIPTION_LANGUAGES.find(
                    (item) => item.code === language,
                  );
                  if (isParakeet(nextModel) && known && !known.parakeet) {
                    setLanguage("");
                  }
                }}
                disabled={loading}
              >
                <option value="whisper-tiny">Whisper Tiny</option>
                <option value="whisper-base">Whisper Base</option>
                <option value="whisper-small">Whisper Small</option>
                <option value="whisper-medium">Whisper Medium</option>
                <option value="whisper-large">Whisper Large</option>
                <option value="parakeet-tdt-0.6b">Parakeet TDT 0.6B</option>
              </select>
            </label>
            <label>
              Task
              <select
                value={task}
                onChange={(event) =>
                  setTask(event.target.value as "transcribe" | "translate")
                }
                disabled={loading}
              >
                <option value="transcribe">Transcribe</option>
                <option value="translate">Translate to English</option>
              </select>
            </label>
          </div>

          {transcribing && (
            <div className="progress-block" role="status">
              <div className="meter indeterminate">
                <span />
              </div>
              <small>
                Transcribing for {formatTime(elapsedSeconds)}. Long files can
                take several minutes; keep this page open.
              </small>
            </div>
          )}

          {error && <div className="alert-card">{error}</div>}

          <div className="button-row">
            <button
              className="studio-button primary"
              type="submit"
              disabled={loading || !file}
            >
              {loading ? "Processing" : "Run Transcription"}
            </button>
            {result && (
              <button
                className="studio-button ghost"
                type="button"
                onClick={clearProject}
              >
                Clear
              </button>
            )}
          </div>
        </form>
      </section>

      <section className="side-column">
        <div className="glass-card transcript-card">
          <div className="card-header">
            <h2>Interactive Transcript</h2>
            <span className="badge">
              {activeTranslation
                ? activeTranslation.language.toUpperCase()
                : "Original"}
            </span>
          </div>
          {result && (
            <div className="track-tabs">
              <button
                className={transcriptView === "original" ? "active" : ""}
                type="button"
                onClick={() => setTranscriptView("original")}
              >
                Original
              </button>
              {Object.values(translations).map((translation) => (
                <button
                  className={
                    transcriptView === translation.language ? "active" : ""
                  }
                  key={translation.language}
                  type="button"
                  onClick={() => setTranscriptView(translation.language)}
                >
                  {translation.language.toUpperCase()}
                </button>
              ))}
            </div>
          )}
          <div className="transcript-scroll" ref={transcriptScrollRef}>
            {transcriptItems.length === 0 ? (
              <div className="empty-panel">
                {activeTranscriptText
                  ? activeTranscriptText
                  : "Transcript segments will appear here after transcription."}
              </div>
            ) : (
              transcriptItems.map((segment) => {
                const start =
                  typeof segment.start === "number" ? segment.start : null;
                const seekable = canSeek && start !== null;
                return (
                  <article
                    className={`transcript-segment ${
                      segment.id === activeSegmentId ? "active" : ""
                    } ${seekable ? "seekable" : ""}`}
                    key={segment.id}
                    data-segment-id={segment.id}
                    onClick={
                      seekable ? () => handleSegmentClick(start) : undefined
                    }
                  >
                    {canSeek && start !== null ? (
                      <button
                        type="button"
                        className="segment-time"
                        title="Play from here"
                        onClick={(event) => {
                          event.stopPropagation();
                          seekTo(start);
                        }}
                      >
                        {formatTime(start)}
                      </button>
                    ) : (
                      <time>{start !== null ? formatTime(start) : "Full"}</time>
                    )}
                    <div>
                      <p>{segment.text}</p>
                    </div>
                  </article>
                );
              })
            )}
          </div>
          {result && (
            <div className="button-row wrap">
              <button
                className="studio-button ghost"
                type="button"
                onClick={handleCopyTranscript}
              >
                Copy Text
              </button>
              <button
                className="studio-button ghost"
                type="button"
                onClick={handleDownloadTxt}
              >
                TXT
              </button>
              <button
                className="studio-button ghost"
                type="button"
                onClick={() => handleDownloadSubtitle("srt")}
              >
                SRT
              </button>
              <button
                className="studio-button ghost"
                type="button"
                onClick={() => handleDownloadSubtitle("vtt")}
              >
                VTT
              </button>
            </div>
          )}
        </div>

        <div className="glass-card translation-controls">
          <div className="card-header">
            <h2>Translate Transcript</h2>
            <span className="badge">CPU int8</span>
          </div>
          <div className="control-grid two">
            <label>
              Target Language
              <select
                value={translationTargetLanguage}
                onChange={(event) =>
                  setTranslationTargetLanguage(event.target.value)
                }
                disabled={!result || translating}
              >
                {translationLanguages.map((item) => (
                  <option key={item.code} value={item.code}>
                    {item.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Translation Model
              <select
                value={translationModel}
                onChange={(event) => setTranslationModel(event.target.value)}
                disabled={!result || translating}
              >
                {translationModels.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
              </select>
            </label>
          </div>
          {selectedTranslationModel && (
            <div className="model-feature-panel">
              <strong>{selectedTranslationModel.name}</strong>
              <span>
                {selectedTranslationModel.device.toUpperCase()} -{" "}
                {selectedTranslationModel.compute_type}
              </span>
              <span>{selectedTranslationModel.description}</span>
            </div>
          )}
          {activeTranslation && (
            <div className="translation-status">
              <strong>
                {activeTranslation.language.toUpperCase()} track ready
              </strong>
              <span title={describeCutLines(activeTranslation.tts_fit_report)}>
                {activeTranslation.segments.length} translated segments -{" "}
                {activeTranslation.tts_audio_path
                  ? `audio generated${
                      describeFit(activeTranslation.tts_fit_report)
                        ? ` (${describeFit(activeTranslation.tts_fit_report)})`
                        : ""
                    }`
                  : "audio pending"}
              </span>
            </div>
          )}
          <div className="button-row wrap">
            <button
              className="studio-button primary"
              type="button"
              onClick={handleTranslate}
              disabled={!result || translating}
            >
              {translating ? "Translating" : "Translate Transcript"}
            </button>
            <button
              className="studio-button lime"
              type="button"
              onClick={() =>
                handleGenerateTranslatedAudio(
                  Boolean(activeTranslation?.tts_audio_path),
                )
              }
              disabled={!activeTranslation || generatingTranslatedAudio}
            >
              {generatingTranslatedAudio
                ? "Generating Audio"
                : activeTranslation?.tts_audio_path
                  ? "Redo Translated Audio"
                  : "Generate Translated Audio"}
            </button>
          </div>
          {translatedAudioUrl && (
            <audio className="audio-player" controls src={translatedAudioUrl} />
          )}
        </div>

        <div className="glass-card dubbing-controls">
          <h2>AI Dubbing Controls</h2>
          <div className="control-grid two">
            <label>
              TTS Engine
              <select
                value={ttsModel}
                onChange={(event) => setTtsModel(event.target.value)}
              >
                {ttsModels.map((item) => (
                  <option key={item.id} value={item.id}>
                    {item.name}
                  </option>
                ))}
              </select>
            </label>
            <label>
              Voice Preset
              {supportsVoicePresets ? (
                <select
                  value={voice}
                  onChange={(event) => setVoice(event.target.value)}
                >
                  {filteredVoices.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name} - {item.native_language || item.language}
                    </option>
                  ))}
                </select>
              ) : (
                <div className="readonly-field">
                  No preset voices. Use voice design attributes.
                </div>
              )}
            </label>
          </div>
          <div className="control-grid two">
            <label>
              Output Language
              <select
                value={ttsLanguage}
                onChange={(event) => setTtsLanguage(event.target.value)}
              >
                {/* Empty value: the backend detects the language from the text. */}
                <option value="">Auto-detect</option>
                {(selectedTtsModel?.languages || ["EN"]).map((item) => (
                  <option key={item} value={item}>
                    {item}
                  </option>
                ))}
              </select>
            </label>
          </div>
          {selectedTtsModel && (
            <div className="model-feature-panel">
              <strong>{selectedTtsModel.name}</strong>
              <span>{selectedTtsModel.description}</span>
              <ul>
                {(selectedTtsModel.features || [])
                  .slice(0, 4)
                  .map((feature) => (
                    <li key={feature}>{feature}</li>
                  ))}
              </ul>
            </div>
          )}
          <label className="range-control">
            <span>
              Dubbing Speed <strong>{speed.toFixed(2)}x</strong>
            </span>
            <input
              min="0.7"
              max="2"
              step="0.05"
              type="range"
              value={speed}
              onChange={(event) => setSpeed(Number(event.target.value))}
            />
          </label>
          {activeTranscriptText.trim().length > TTS_TEXT_LIMIT && (
            <p className="field-note">
              One pass speaks the first {TTS_TEXT_LIMIT.toLocaleString()} of{" "}
              {activeTranscriptText.trim().length.toLocaleString()} characters.
              Render a dub in the Dubbing Studio for the whole transcript.
            </p>
          )}
          <button
            className="studio-button lime"
            type="button"
            onClick={handleSynthesize}
            disabled={synthesizing || !result}
          >
            {synthesizing ? "Synthesizing" : "Run Dubbing Pass"}
          </button>
          {audioUrl && (
            <audio className="audio-player" controls src={audioUrl} />
          )}
        </div>
      </section>
    </div>
  );
}
