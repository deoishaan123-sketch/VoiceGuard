import { FormEvent, useMemo, useRef, useState } from "react";
import {
  ApiError,
  deleteSpeaker,
  enrollSpeaker,
  verifySpeaker,
  type SpeakerEnrollmentResponse,
  type SpeakerVerificationResponse,
} from "../api/client";

const MAX_ENROLLMENT_FILES = 10;
const MIN_ENROLLMENT_FILES = 3;
const MAX_ENROLLMENT_BYTES = 15 * 1024 * 1024;
const SPEAKER_ID_PATTERN = /^[A-Za-z0-9_-]{1,64}$/;

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

function formatDate(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" }).format(date);
}

function validateSpeakerId(speakerId: string): string | null {
  if (!SPEAKER_ID_PATTERN.test(speakerId)) {
    return "Use 1–64 letters, numbers, hyphens, or underscores for the speaker ID.";
  }
  return null;
}

function describeApiError(error: unknown, fallback: string): string {
  if (error instanceof ApiError) {
    if (error.status === 401) return "Sign in to use speaker verification, then try again.";
    if (error.status === 404) return "No voice profile with that ID belongs to your account.";
    if (error.status === 409) return "This profile is not compatible with the active verification model.";
    return error.message;
  }
  return error instanceof Error ? error.message : fallback;
}

export function SpeakerVerificationPage({ standardMode = false }: { standardMode?: boolean }) {
  const [enrollmentSpeakerId, setEnrollmentSpeakerId] = useState("");
  const [enrollmentFiles, setEnrollmentFiles] = useState<File[]>([]);
  const [isEnrolling, setIsEnrolling] = useState(false);
  const [enrollmentError, setEnrollmentError] = useState<string | null>(null);
  const [enrollment, setEnrollment] = useState<SpeakerEnrollmentResponse | null>(null);

  const [verificationSpeakerId, setVerificationSpeakerId] = useState("");
  const [verificationFile, setVerificationFile] = useState<File | null>(null);
  const [isVerifying, setIsVerifying] = useState(false);
  const [verificationError, setVerificationError] = useState<string | null>(null);
  const [verification, setVerification] = useState<SpeakerVerificationResponse | null>(null);

  const [manageSpeakerId, setManageSpeakerId] = useState("");
  const [deleteConfirmed, setDeleteConfirmed] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [deleteSuccess, setDeleteSuccess] = useState<string | null>(null);
  const enrollmentInputRef = useRef<HTMLInputElement>(null);
  const verificationInputRef = useRef<HTMLInputElement>(null);

  const enrollmentBytes = useMemo(
    () => enrollmentFiles.reduce((total, file) => total + file.size, 0),
    [enrollmentFiles],
  );
  const enrollmentSelectionError = useMemo(() => {
    if (enrollmentFiles.length === 0) return null;
    if (enrollmentFiles.length < MIN_ENROLLMENT_FILES || enrollmentFiles.length > MAX_ENROLLMENT_FILES) {
      return `Choose ${MIN_ENROLLMENT_FILES}–${MAX_ENROLLMENT_FILES} recordings to enroll a voice.`;
    }
    if (enrollmentBytes > MAX_ENROLLMENT_BYTES) {
      return "The selected recordings exceed the 15 MiB combined upload limit.";
    }
    return null;
  }, [enrollmentBytes, enrollmentFiles.length]);

const selectEnrollmentFiles = (files: FileList | null) => {
  if (!files || files.length === 0) return;

  const incoming = Array.from(files);

  setEnrollmentFiles((current) => {
    const updated = [...current];

    for (const file of incoming) {
      const alreadySelected = updated.some(
        (existing) =>
          existing.name === file.name &&
          existing.size === file.size &&
          existing.lastModified === file.lastModified
      );

      if (!alreadySelected) {
        updated.push(file);
      }
    }

    return updated;
  });

  setEnrollment(null);
  setEnrollmentError(null);
};

  const handleEnroll = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const speakerId = enrollmentSpeakerId.trim();
    const speakerIdError = validateSpeakerId(speakerId);
    if (speakerIdError) {
      setEnrollmentError(speakerIdError);
      return;
    }
    if (enrollmentSelectionError) {
      setEnrollmentError(enrollmentSelectionError);
      return;
    }

    setIsEnrolling(true);
    setEnrollmentError(null);
    setEnrollment(null);
    try {
      const response = await enrollSpeaker(speakerId, enrollmentFiles);
      setEnrollment(response);
      setManageSpeakerId(response.speaker_id);
      setVerificationSpeakerId((current) => current || response.speaker_id);
    } catch (error) {
      setEnrollmentError(describeApiError(error, "VoiceGuard could not enroll this voice profile."));
    } finally {
      setIsEnrolling(false);
    }
  };

  const handleVerify = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const speakerId = verificationSpeakerId.trim();
    const speakerIdError = validateSpeakerId(speakerId);
    if (speakerIdError) {
      setVerificationError(speakerIdError);
      return;
    }
    if (!verificationFile) {
      setVerificationError("Choose one audio recording to compare.");
      return;
    }

    setIsVerifying(true);
    setVerificationError(null);
    setVerification(null);
    try {
      setVerification(await verifySpeaker(speakerId, verificationFile));
    } catch (error) {
      setVerificationError(describeApiError(error, "VoiceGuard could not verify this voice sample."));
    } finally {
      setIsVerifying(false);
    }
  };

  const handleDelete = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const speakerId = manageSpeakerId.trim();
    const speakerIdError = validateSpeakerId(speakerId);
    if (speakerIdError) {
      setDeleteError(speakerIdError);
      return;
    }
    if (!deleteConfirmed) {
      setDeleteError("Confirm that you want to permanently delete this voice profile.");
      return;
    }

    setIsDeleting(true);
    setDeleteError(null);
    setDeleteSuccess(null);
    try {
      await deleteSpeaker(speakerId);
      setDeleteSuccess(`The voice profile “${speakerId}” was deleted.`);
      setDeleteConfirmed(false);
      if (verificationSpeakerId.trim() === speakerId) setVerification(null);
    } catch (error) {
      setDeleteError(describeApiError(error, "VoiceGuard could not delete this voice profile."));
    } finally {
      setIsDeleting(false);
    }
  };

  return (
    <div className={`vg-page vg-speaker-page ${standardMode ? "vg-standard-speaker" : ""}`}>
      <header className="vg-page-heading vg-speaker-heading">
        <p className="vg-kicker">SPEAKER VERIFICATION</p>
        <h1>{standardMode ? "Compare a familiar voice with a saved profile." : "Compare a recording with an enrolled speaker."}</h1>
        <p>
  {standardMode
    ? "Save a few recordings from someone you know. Later, compare a new recording with that saved voice profile."
    : "Create a voice profile using several recordings, then compare a new recording against it. Profiles belong only to the signed-in account that created them."}
</p>
      </header>

      <section className="vg-speaker-safety" aria-labelledby="speaker-safety-heading">
        <span className="vg-speaker-safety-icon" aria-hidden="true">!</span>
        <div>
          <p className="vg-eyebrow">USE THIS RESULT CAREFULLY</p>
          <h2 id="speaker-safety-heading">A voice match is not proof of identity.</h2>
          <p>
            Speaker matching measures voice similarity, not probability. A replay of an enrolled person can still match.
            A match does not prove liveness or identity: run Protect&apos;s anti-spoof screening separately and confirm
            sensitive requests through an independently trusted channel.
          </p>
        </div>
      </section>

      <div className="vg-speaker-grid">
        <section className="vg-speaker-card" aria-labelledby="enroll-heading">
          <div className="vg-speaker-card-heading">
            <span className="vg-speaker-step">01</span>
            <div>
              <p className="vg-eyebrow">CREATE A PROFILE</p>
              <h2 id="enroll-heading">Enroll a voice</h2>
            </div>
          </div>
          <p className="vg-speaker-card-intro">
  Choose 3 to 10 clear recordings of the same person. Quiet recordings without music or other speakers work best. All selected files together must be within 15 MiB.
</p>
          <form onSubmit={handleEnroll} className="vg-speaker-form">
            <label htmlFor="enroll-speaker-id">Profile ID</label>
            <input
              id="enroll-speaker-id"
              value={enrollmentSpeakerId}
              onChange={(event) => { setEnrollmentSpeakerId(event.target.value); setEnrollmentError(null); }}
              maxLength={64}
              autoComplete="off"
              placeholder={standardMode ? "e.g. Family contact" : "e.g. family-contact"}
              disabled={isEnrolling}
            />
            <label className="vg-speaker-file-control" htmlFor="enrollment-files">
              <span>Choose recordings</span>
              <small>Audio files only · 3–10 files</small>
              <input
                id="enrollment-files"
                ref={enrollmentInputRef}
                type="file"
                accept="audio/*,.wav,.flac,.ogg,.webm,.mp3,.m4a,.aac"
                multiple
                onChange={(event) => selectEnrollmentFiles(event.target.files)}
                disabled={isEnrolling}
              />
            </label>
            {enrollmentFiles.length > 0 ? (
              <div className="vg-speaker-file-list" aria-live="polite">
                <div className="vg-speaker-file-summary">
                  <strong>{enrollmentFiles.length} selected</strong>
                  <span>{formatBytes(enrollmentBytes)} of 15 MiB</span>
                </div>
                <ul>
                  {enrollmentFiles.map((file, index) => (
                    <li key={`${file.name}-${file.lastModified}-${index}`}><span>{file.name}</span><small>{formatBytes(file.size)}</small></li>
                  ))}
                </ul>
                <button type="button" className="vg-speaker-text-button" onClick={() => { setEnrollmentFiles([]); if (enrollmentInputRef.current) enrollmentInputRef.current.value = ""; }} disabled={isEnrolling}>Clear selection</button>
              </div>
            ) : null}
            {enrollmentSelectionError ? <p className="vg-speaker-error" role="alert">{enrollmentSelectionError}</p> : null}
            {enrollmentError ? <p className="vg-speaker-error" role="alert">{enrollmentError}</p> : null}
            <button className="vg-button vg-button-primary" type="submit" disabled={isEnrolling || enrollmentFiles.length === 0}>
              {isEnrolling ? "Uploading and creating profile…" : "Enroll voice"}
            </button>
            {isEnrolling ? <p className="vg-speaker-progress" role="status">Uploading recordings securely, then creating the profile…</p> : null}
          </form>
          {enrollment ? (
            <div className="vg-speaker-success" role="status">
              <strong>Your voice profile is ready</strong>
              <p className="vg-speaker-success-help">
  Your profile has been created. Keep the Profile ID below safe. You will need the same ID in Step 02 to compare another recording.
</p>
              <dl>
                <div><dt>Speaker ID</dt><dd>{enrollment.speaker_id}</dd></div>
                <div><dt>Recordings</dt><dd>{enrollment.enrollment_utterances}</dd></div>
                <div><dt>Updated</dt><dd>{formatDate(enrollment.updated_at)}</dd></div>
              </dl>
            </div>
          ) : null}
        </section>

        <section className="vg-speaker-card" aria-labelledby="verify-heading">
          <div className="vg-speaker-card-heading">
            <span className="vg-speaker-step">02</span>
            <div>
              <p className="vg-eyebrow">COMPARE A RECORDING</p>
              <h2 id="verify-heading">Verify a voice</h2>
            </div>
          </div>
          <p className="vg-speaker-card-intro">
  Enter the Profile ID you created earlier, then choose one new recording. VoiceGuard will compare it with the saved profile.
</p>
          <form onSubmit={handleVerify} className="vg-speaker-form">
            <label htmlFor="verify-speaker-id">Speaker ID</label>
            <input id="verify-speaker-id" value={verificationSpeakerId} onChange={(event) => { setVerificationSpeakerId(event.target.value); setVerificationError(null); }} maxLength={64} autoComplete="off" placeholder="Profile to compare" disabled={isVerifying} />
            <label className="vg-speaker-file-control" htmlFor="verification-file">
              <span>{verificationFile ? verificationFile.name : "Choose one recording"}</span>
              <small>{verificationFile ? formatBytes(verificationFile.size) : "Audio file only"}</small>
              <input id="verification-file" ref={verificationInputRef} type="file" accept="audio/*,.wav,.flac,.ogg,.webm,.mp3,.m4a,.aac" onChange={(event) => { setVerificationFile(event.target.files?.[0] ?? null); setVerificationError(null); setVerification(null); }} disabled={isVerifying} />
            </label>
            {verificationError ? <p className="vg-speaker-error" role="alert">{verificationError}</p> : null}
            <button className="vg-button vg-button-primary" type="submit" disabled={isVerifying || !verificationFile}>
              {isVerifying ? "Comparing voice…" : "Verify voice"}
            </button>
            {isVerifying ? <p className="vg-speaker-progress" role="status">Uploading the recording and measuring voice similarity…</p> : null}
          </form>
          {verification ? (
            <div className={`vg-speaker-result ${verification.matched ? "is-match" : "is-no-match"}`} role="status">
              <span className="vg-speaker-result-label">{verification.matched ? "Similarity threshold met" : "Similarity threshold not met"}</span>
              <strong>{verification.matched ? "Voice sounds similar" : "Voice does not sound sufficiently similar"}</strong>
              <p>
  {verification.matched
    ? "The recording was similar enough to the saved voice profile to pass the comparison threshold. This does not prove who is speaking."
    : "The recording was not similar enough to pass the comparison threshold. This does not establish that the speaker is a different person."}
</p>
              <dl>
                <div><dt>Similarity</dt><dd>{verification.similarity.toFixed(4)}</dd></div>
                <div><dt>Threshold</dt><dd>{verification.threshold.toFixed(6)}</dd></div>
                <div><dt>Profile recordings</dt><dd>{verification.enrollment_utterances}</dd></div>
                <div><dt>Execution</dt><dd>{verification.execution_provider}</dd></div>
              </dl>
              <small>Similarity is not a probability and does not establish identity or liveness.</small>
            </div>
          ) : null}
        </section>
      </div>

      <section className="vg-speaker-card vg-speaker-manage" aria-labelledby="manage-heading">
        <div className="vg-speaker-card-heading">
          <span className="vg-speaker-step">03</span>
          <div>
            <p className="vg-eyebrow">PROFILE CONTROL</p>
            <h2 id="manage-heading">Manage voice profile</h2>
          </div>
        </div>
        <p className="vg-speaker-card-intro">
  Need to remove a saved voice profile? Enter its exact Profile ID below. Deletion is permanent and only removes a profile belonging to your account.
</p>
        <form onSubmit={handleDelete} className="vg-speaker-manage-form">
          <label htmlFor="manage-speaker-id">Profile ID to delete</label>
          <input id="manage-speaker-id" value={manageSpeakerId} onChange={(event) => { setManageSpeakerId(event.target.value); setDeleteConfirmed(false); setDeleteError(null); setDeleteSuccess(null); }} maxLength={64} autoComplete="off" placeholder="Profile to remove" disabled={isDeleting} />
          <label className="vg-speaker-confirm">
            <input type="checkbox" checked={deleteConfirmed} onChange={(event) => { setDeleteConfirmed(event.target.checked); setDeleteError(null); }} disabled={isDeleting} />
            <span>I understand this permanently deletes this voice profile from my account.</span>
          </label>
          {deleteError ? <p className="vg-speaker-error" role="alert">{deleteError}</p> : null}
          {deleteSuccess ? <p className="vg-speaker-success-text" role="status">{deleteSuccess}</p> : null}
          <button className="vg-speaker-delete" type="submit" disabled={isDeleting || !deleteConfirmed}>
            {isDeleting ? "Deleting profile…" : "Delete voice profile"}
          </button>
        </form>
      </section>
    </div>
  );
}
