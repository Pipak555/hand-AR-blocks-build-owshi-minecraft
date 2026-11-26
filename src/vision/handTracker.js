import { FilesetResolver, HandLandmarker } from "@mediapipe/tasks-vision";
import {
  HAND_LANDMARKER_MODEL_URL,
  MEDIAPIPE_WASM_URL,
} from "../constants/handConfig";

const DEFAULT_LOAD_TIMEOUT_MS = 20000;

function formatTrackerError(err) {
  const name = err?.name || "";
  if (name === "NotAllowedError" || name === "PermissionDeniedError") {
    return "Camera permission was denied. Please allow camera access and retry.";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "No webcam was found. Connect a camera and retry.";
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return "Camera is already in use by another application.";
  }
  return err?.message || "Failed to initialize hand tracking or camera.";
}

function withTimeout(promise, ms, message, signal) {
  if (signal?.aborted) {
    return Promise.reject(new DOMException("Aborted", "AbortError"));
  }
  let timerId = null;
  let onAbort = null;
  const racePromise = new Promise((_, reject) => {
    timerId = setTimeout(() => reject(new Error(message)), ms);
    if (signal) {
      onAbort = () => reject(new DOMException("Aborted", "AbortError"));
      signal.addEventListener("abort", onAbort, { once: true });
    }
  });
  return Promise.race([promise, racePromise]).finally(() => {
    if (timerId !== null) clearTimeout(timerId);
    if (signal && onAbort) signal.removeEventListener("abort", onAbort);
  });
}

async function createLandmarkerWithFallback(vision, onStatus, signal) {
  const options = (delegate) => ({
    baseOptions: {
      modelAssetPath: HAND_LANDMARKER_MODEL_URL,
      delegate,
    },
    runningMode: "VIDEO",
    numHands: 2,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  try {
    return await HandLandmarker.createFromOptions(vision, options("GPU"));
  } catch (gpuErr) {
    if (signal?.aborted) throw gpuErr;
    onStatus?.("GPU unavailable, falling back to CPU...");
    return HandLandmarker.createFromOptions(vision, options("CPU"));
  }
}

/**
 * Initialize MediaPipe HandLandmarker (with timeout & CPU fallback)
 * and attach the webcam stream to `videoEl`.
 */
export async function initHandTracker(
  videoEl,
  { onStatus, signal, timeoutMs = DEFAULT_LOAD_TIMEOUT_MS } = {}
) {
  let stream = null;
  let handLandmarker = null;

  const checkAborted = () => {
    if (signal?.aborted) {
      throw new DOMException("Aborted", "AbortError");
    }
  };

  try {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Camera access is not supported in this browser.");
    }

    onStatus?.("Loading hand tracking model...");
    const vision = await withTimeout(
      FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL),
      timeoutMs,
      "Hand tracking WASM timed out. Check your network and retry.",
      signal
    );
    checkAborted();

    handLandmarker = await withTimeout(
      createLandmarkerWithFallback(vision, onStatus, signal),
      timeoutMs,
      "Hand tracking model timed out. Check your network and retry.",
      signal
    );
    checkAborted();

    onStatus?.("Requesting camera access...");
    stream = await navigator.mediaDevices.getUserMedia({
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: "user",
      },
      audio: false,
    });
    checkAborted();

    videoEl.srcObject = stream;
    await new Promise((resolve, reject) => {
      const onLoaded = () => {
        cleanupListeners();
        resolve();
      };
      const onError = () => {
        cleanupListeners();
        reject(new Error("Failed to start video stream."));
      };
      const cleanupListeners = () => {
        videoEl.removeEventListener("loadedmetadata", onLoaded);
        videoEl.removeEventListener("error", onError);
      };
      videoEl.addEventListener("loadedmetadata", onLoaded);
      videoEl.addEventListener("error", onError);
    });
    checkAborted();

    await videoEl.play();
    checkAborted();

    const dispose = () => {
      if (stream) {
        stream.getTracks().forEach((track) => track.stop());
        stream = null;
      }
      if (videoEl) {
        videoEl.srcObject = null;
      }
      if (handLandmarker) {
        handLandmarker.close();
        handLandmarker = null;
      }
    };

    return { handLandmarker, stream, dispose };
  } catch (err) {
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
    }
    if (handLandmarker) {
      handLandmarker.close();
    }
    if (err?.name === "AbortError") {
      throw err;
    }
    throw new Error(formatTrackerError(err));
  }
}
