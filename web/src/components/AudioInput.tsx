import { ChangeEvent, DragEvent, useEffect, useRef, useState } from "react";
import {
  type MicrophoneRecorder,
  startMicrophoneRecording,
} from "../audio/microphone";

interface AudioInputProps {
  disabled?: boolean;
  onAudioReady: (file: File, durationSeconds: number | null) => void;
  onAudioRemoved: () => void;
}

const MAX_FILE_BYTES = 16 * 1024 * 1024;
const SUPPORTED_EXTENSIONS = /\.(wav|mp3|m4a|ogg|flac|webm)$/i;
const SUPPORTED_FORMATS = "audio files, including WAV, MP3, M4A, OGG, FLAC, and WebM";
const GENERIC_BINARY_MIME_TYPES = new Set(["", "application/octet-stream"]);

function isSupportedAudioFile(file: File): boolean {
  const mimeType = file.type.trim().toLowerCase().split(";", 1)[0].trim();
  const hasAudioMimeType = /^audio\/[^/]+$/.test(mimeType);

  if (hasAudioMimeType) return true;

  return GENERIC_BINARY_MIME_TYPES.has(mimeType)
    && SUPPORTED_EXTENSIONS.test(file.name);
}

function getMicrophoneErrorMessage(error: unknown): string {
  const name = error instanceof Error ? error.name : "";

  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    return "Microphone access is blocked. Allow microphone access in your browser settings, or choose an audio file instead.";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "No microphone was found. Connect a microphone or choose an audio file instead.";
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return "Your microphone may be in use by another app. Close that app and try again, or choose an audio file.";
  }
  if (name === "SecurityError") {
    return "Your browser blocked microphone access. Open VoiceGuard on localhost or a secure connection, or choose an audio file.";
  }

  return error instanceof Error
    ? error.message
    : "The microphone could not start. Check it and try again, or choose an audio file.";
}

export function AudioInput({
  disabled = false,
  onAudioReady,
  onAudioRemoved,
}: AudioInputProps) {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [duration, setDuration] = useState<number | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const recorderRef = useRef<MicrophoneRecorder | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const isMountedRef = useRef(true);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  const selectFile = (nextFile: File) => {
    if (!isSupportedAudioFile(nextFile)) {
      setError(`That file could not be added. Choose ${SUPPORTED_FORMATS}. Files without an audio type need a WAV, MP3, M4A, OGG, FLAC, or WebM filename.`);
      return;
    }

    if (nextFile.size > MAX_FILE_BYTES) {
      setError("That file is larger than 16 MB. Choose a smaller recording.");
      return;
    }

    setError(null);
    setDuration(null);
    setFile(nextFile);
    onAudioReady(nextFile, null);

    setPreviewUrl((previous) => {
      if (previous) URL.revokeObjectURL(previous);
      return URL.createObjectURL(nextFile);
    });
  };

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const nextFile = event.target.files?.[0];
    if (nextFile) selectFile(nextFile);
    event.target.value = "";
  };

  const handleDragOver = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    if (!disabled && !isRecording) setIsDragging(true);
  };

  useEffect(() => {
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  useEffect(() => {
  isMountedRef.current = true;

  return () => {
    isMountedRef.current = false;
    recorderRef.current?.cancel();
    recorderRef.current = null;
  };
}, []);

  const handleDragLeave = (event: DragEvent<HTMLDivElement>) => {
    if (!event.currentTarget.contains(event.relatedTarget as Node | null)) {
      setIsDragging(false);
    }
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    if (disabled || isRecording) return;

    const nextFile = event.dataTransfer.files?.[0];
    if (nextFile) selectFile(nextFile);
  };

const toggleRecording = async () => {
  try {
    setError(null);

    if (!isRecording) {
      const recorder = await startMicrophoneRecording();

      if (!isMountedRef.current) {
        recorder.cancel();
        return;
      }

      recorderRef.current = recorder;
      setIsRecording(true);
      return;
    }

    const recorded = await recorderRef.current?.stop();
    recorderRef.current = null;

    if (!isMountedRef.current) return;

    setIsRecording(false);

    if (recorded) selectFile(recorded);
  } catch (recordingError) {
    recorderRef.current?.cancel();
    recorderRef.current = null;

    if (!isMountedRef.current) return;

    setIsRecording(false);
    setError(getMicrophoneErrorMessage(recordingError));
  }
};

  const removeFile = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setPreviewUrl(null);
    setDuration(null);
    setError(null);
    onAudioRemoved();
  };

  return (
    <section className="panel audio-input vg-audio-panel" data-onboarding-target="audio-input" aria-labelledby="audio-input-heading">
      <div className="section-heading">
        <div>
          <p className="eyebrow">STEP 1 · ADD A RECORDING</p>
          <h2 id="audio-input-heading">Start with a voice recording</h2>
        </div>
        <span className="local-pill">Up to 16 MB</span>
      </div>

      <p className="helper">
        Choose a recording from your device, or record one now. For the clearest
        result, use one person speaking naturally for about five seconds or longer.
      </p>

      <div
        className={`vg-dropzone vg-beginner-dropzone ${isDragging ? "is-dragging" : ""} ${isRecording ? "is-recording" : ""} ${file ? "has-file" : ""}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        aria-describedby="vg-audio-guidance"
      >
        {!file ? (
          <>
            <div className="vg-drop-icon" aria-hidden="true">
              {isRecording ? "●" : "♫"}
            </div>

            <div className="vg-drop-copy">
              <strong>
                {isRecording ? "Your microphone is recording" : "How would you like to add audio?"}
              </strong>
              <span>
                {isRecording
                  ? "Speak clearly and naturally. Select Stop recording when you are finished."
                  : "Choose the option that feels easiest. Both work the same way."}
              </span>
            </div>

            <div className="vg-input-choice-grid">
              <div className="vg-input-choice vg-input-choice-record">
                <span className="vg-input-choice-icon" aria-hidden="true">●</span>
                <strong>Record now</strong>
                <small>Your browser will ask for microphone permission the first time.</small>
                <button
                  type="button"
                  className={isRecording ? "button danger" : "button"}
                  onClick={toggleRecording}
                  disabled={disabled}
                >
                  {isRecording ? "Stop recording" : "Record a voice sample"}
                </button>
              </div>

              {!isRecording ? (
                <div className="vg-input-choice vg-input-choice-file">
                  <span className="vg-input-choice-icon" aria-hidden="true">↥</span>
                  <strong>Choose a saved file</strong>
                  <small>Pick an audio recording already on your device.</small>
                  <button
                    type="button"
                    className="button secondary"
                    onClick={() => inputRef.current?.click()}
                    disabled={disabled}
                  >
                    Choose a recording
                  </button>
                </div>
              ) : null}
            </div>

            {isRecording ? (
              <div className="vg-recording-indicator" role="status" aria-live="polite">
                <span /> Recording — speak normally
              </div>
            ) : (
              <p className="vg-drag-hint">You can also drag and drop an audio file here.</p>
            )}
          </>
        ) : (
          <div className="vg-selected-audio vg-selected-audio-guided">
            <div className="vg-audio-symbol" aria-hidden="true">♫</div>
            <div className="vg-selected-meta">
              <strong>{file.name}</strong>
              <span>
                {duration !== null ? `${duration.toFixed(1)} seconds` : "Reading recording length…"}
                {" · "}{(file.size / 1024 / 1024).toFixed(2)} MB
              </span>
            </div>
            <span className="vg-file-ready-label">Recording added</span>
            <audio
              controls
              preload="metadata"
              src={previewUrl ?? undefined}
              aria-label="Listen to your selected recording"
              onLoadedMetadata={(event) => {
                const seconds = Number.isFinite(event.currentTarget.duration)
                  ? event.currentTarget.duration
                  : null;
                setDuration(seconds);
                onAudioReady(file, seconds);
              }}
            />
            <div className="vg-selected-audio-help">
              <span>Listen to make sure the voice is clear.</span>
              <button
                className="text-button"
                type="button"
                disabled={disabled}
                onClick={removeFile}
              >
                Remove recording
              </button>
            </div>
          </div>
        )}
      </div>

      {error ? <p className="form-error" role="alert">{error}</p> : null}

      <div className="vg-audio-guidance" id="vg-audio-guidance">
        <div className="vg-audio-guidance-item">
          <strong>For a better result</strong>
          <span>One speaker · clear voice · little background noise · about 5 seconds or longer</span>
        </div>
        <div className="vg-audio-guidance-item">
          <strong>Your recording stays on this page until you start the check.</strong>
          <span>Choosing a file or listening to it does not send it for analysis. It is sent only after you select “Check this recording”.</span>
        </div>
      </div>

      <details className="vg-technical-details vg-recording-help">
        <summary>What audio files can I use?</summary>
        <p>
          VoiceGuard accepts {SUPPORTED_FORMATS}. Files must be 16 MB or smaller.
          If a recording does not contain enough clear speech, try a longer
          recording in a quieter place.
        </p>
      </details>

      <input
        ref={inputRef}
        className="sr-only"
        type="file"
        accept="audio/*,.wav,.mp3,.m4a,.ogg,.flac,.webm"
        onChange={handleFileChange}
      />
    </section>
  );
}
