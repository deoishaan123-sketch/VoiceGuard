export interface MicrophoneRecorder {
  stop: () => Promise<File>;
  cancel: () => void;
}

export async function startMicrophoneRecording(): Promise<MicrophoneRecorder> {
  if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
    throw new Error("This browser does not support microphone recording. Choose an audio file instead.");
  }

  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true } });
  const preferredType = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus"].find(MediaRecorder.isTypeSupported);
  const recorder = new MediaRecorder(stream, preferredType ? { mimeType: preferredType } : undefined);
  const chunks: BlobPart[] = [];
  recorder.addEventListener("dataavailable", (event) => {
    if (event.data.size) chunks.push(event.data);
  });
  recorder.start();

  const closeStream = () => stream.getTracks().forEach((track) => track.stop());
  return {
    stop: () =>
      new Promise<File>((resolve, reject) => {
        recorder.addEventListener(
          "stop",
          () => {
            closeStream();
            const type = recorder.mimeType || "audio/webm";
            const extension = type.includes("ogg") ? "ogg" : "webm";
            resolve(new File([new Blob(chunks, { type })], `voxguard-recording.${extension}`, { type }));
          },
          { once: true },
        );
        recorder.addEventListener("error", () => {
          closeStream();
          reject(new Error("The microphone recording failed."));
        }, { once: true });
        recorder.stop();
      }),
    cancel: () => {
      if (recorder.state !== "inactive") recorder.stop();
      closeStream();
    },
  };
}
