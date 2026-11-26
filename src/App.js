import { Component, useCallback, useEffect, useRef, useState } from "react";
import { PALETTE_COLORS } from "./constants/handConfig";
import { createARScene } from "./scene/arScene";
import { createGestureEngine, hasHudChanged } from "./vision/gestureEngine";
import { initHandTracker } from "./vision/handTracker";
import { drawSkeleton } from "./vision/skeletonRenderer";
import "./App.css";

const STORAGE_KEY = "handar-blocks-v2-scene";

function loadSavedScene() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function saveScene(arScene) {
  try {
    if (!arScene?.serialize) return;
    localStorage.setItem(STORAGE_KEY, JSON.stringify(arScene.serialize()));
  } catch {
    // Ignore storage quota / privacy mode errors
  }
}

export class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error) {
    return {
      hasError: true,
      message: error?.message || "An unexpected rendering error occurred.",
    };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="app-root">
          <div className="ar-overlay ar-overlay-error" role="alert">
            <p className="ar-error-title">Something went wrong</p>
            <p className="ar-status-text">{this.state.message}</p>
            <button
              type="button"
              className="ar-retry-btn"
              onClick={() => this.setState({ hasError: false, message: "" })}
            >
              Reload App
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

function HandARApp() {
  const containerRef = useRef(null);
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const hudRef = useRef({});
  const arSceneRef = useRef(null);
  const gestureEngineRef = useRef(null);
  const blockCountRef = useRef(1);
  const selectedColorRef = useRef("auto");

  const [hudState, setHudState] = useState({ hands: {} });
  const [blockCount, setBlockCount] = useState(1);
  const [selectedColor, setSelectedColor] = useState("auto");
  const [status, setStatus] = useState("loading"); // 'loading' | 'ready' | 'error'
  const [statusText, setStatusText] = useState("Initializing...");
  const [errorText, setErrorText] = useState("");
  const [retryCount, setRetryCount] = useState(0);

  const handleSelectColor = useCallback((colorId) => {
    selectedColorRef.current = colorId;
    setSelectedColor(colorId);
  }, []);

  const handleUndo = useCallback(() => {
    const arScene = arSceneRef.current;
    if (!arScene) return;
    gestureEngineRef.current?.reset();
    const nextCount = arScene.undoLastBlock();
    blockCountRef.current = nextCount;
    setBlockCount(nextCount);
    saveScene(arScene);
  }, []);

  const handleDeleteTarget = useCallback(() => {
    const arScene = arSceneRef.current;
    const engine = gestureEngineRef.current;
    if (!arScene || !engine) return;
    const target = engine.getTargetCube();
    if (!target) return;
    engine.reset();
    const nextCount = arScene.removeBlock(target);
    blockCountRef.current = nextCount;
    setBlockCount(nextCount);
    saveScene(arScene);
  }, []);

  const handleRecenter = useCallback(() => {
    const arScene = arSceneRef.current;
    if (!arScene) return;
    arScene.recenter?.();
    saveScene(arScene);
  }, []);

  const handleReset = useCallback(() => {
    const arScene = arSceneRef.current;
    if (!arScene) return;
    gestureEngineRef.current?.reset();
    const nextCount = arScene.resetScene();
    blockCountRef.current = nextCount;
    setBlockCount(nextCount);
    saveScene(arScene);
  }, []);

  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
      if (e.key === "z" || e.key === "Z") handleUndo();
      if (e.key === "c" || e.key === "C") handleRecenter();
      if (e.key === "r" || e.key === "R") handleReset();
      if (e.key === "Delete" || e.key === "Backspace") handleDeleteTarget();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleUndo, handleRecenter, handleDeleteTarget, handleReset]);

  useEffect(() => {
    const container = containerRef.current;
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!container || !video || !canvas) return undefined;

    const abortController = new AbortController();
    const arScene = createARScene(container);
    const saved = loadSavedScene();
    if (saved && arScene.hydrate) {
      arScene.hydrate(saved);
    }

    const gestureEngine = createGestureEngine(arScene, {
      getSpawnVariant: (handedness) =>
        selectedColorRef.current === "auto" ? handedness : selectedColorRef.current,
      onSceneChange: () => saveScene(arScene),
    });
    arSceneRef.current = arScene;
    gestureEngineRef.current = gestureEngine;
    blockCountRef.current = arScene.cubes.length;
    setBlockCount(arScene.cubes.length);

    let tracker = null;
    let rafId = null;
    let lastVideoTime = -1;

    const syncViewportDimensions = () => {
      const vw = video.videoWidth;
      const vh = video.videoHeight;
      if (vw && vh) {
        container.style.setProperty("--video-ar", String(vw / vh));
        if (canvas.width !== vw || canvas.height !== vh) {
          canvas.width = vw;
          canvas.height = vh;
        }
      } else {
        const cw = container.clientWidth || 1280;
        const ch = container.clientHeight || 720;
        if (canvas.width !== cw || canvas.height !== ch) {
          canvas.width = cw;
          canvas.height = ch;
        }
      }
      arScene.resize();
    };

    video.addEventListener("resize", syncViewportDimensions);

    const tick = () => {
      if (abortController.signal.aborted) return;

      if (
        tracker?.handLandmarker &&
        video.readyState >= 2 &&
        video.currentTime !== lastVideoTime
      ) {
        lastVideoTime = video.currentTime;
        const ctx = canvas.getContext("2d");
        const W = canvas.width;
        const H = canvas.height;
        ctx.clearRect(0, 0, W, H);

        const nowPerf = performance.now();
        const nowMs = Date.now();
        const results = tracker.handLandmarker.detectForVideo(video, nowPerf);

        const nextHud = gestureEngine.processFrame(
          results,
          nowPerf,
          nowMs,
          (lm, handedness, isPinching) => {
            drawSkeleton(ctx, lm, W, H, handedness, isPinching);
          }
        );

        if (hasHudChanged(hudRef.current, nextHud)) {
          hudRef.current = nextHud;
          setHudState({ hands: nextHud });
        }

        if (arScene.cubes.length !== blockCountRef.current) {
          blockCountRef.current = arScene.cubes.length;
          setBlockCount(arScene.cubes.length);
          saveScene(arScene);
        }
      }

      arScene.render();
      rafId = requestAnimationFrame(tick);
    };

    const start = async () => {
      setStatus("loading");
      setErrorText("");
      setStatusText("Loading hand tracking model...");

      tracker = await initHandTracker(video, {
        signal: abortController.signal,
        onStatus: setStatusText,
      });

      if (abortController.signal.aborted) {
        tracker.dispose();
        return;
      }

      syncViewportDimensions();
      setStatus("ready");
      rafId = requestAnimationFrame(tick);
    };

    start().catch((err) => {
      if (err?.name === "AbortError" || abortController.signal.aborted) return;
      setStatus("error");
      setErrorText(err?.message || "Unable to start HandAR Blocks.");
    });

    return () => {
      abortController.abort();
      video.removeEventListener("resize", syncViewportDimensions);
      if (rafId !== null) cancelAnimationFrame(rafId);
      tracker?.dispose();
      arScene.dispose();
      arSceneRef.current = null;
      gestureEngineRef.current = null;
      hudRef.current = {};
    };
  }, [retryCount]);

  const hands = Object.entries(hudState.hands);

  return (
    <div className="app-root">
      <header className="hud-header">
        <div className="hud-title-group">
          <span className="hud-brand">HandAR Blocks v2.0</span>
          <span className="hud-count" aria-label="Block count">
            {blockCount} {blockCount === 1 ? "block" : "blocks"}
          </span>
        </div>

        <div className="hud-controls">
          <div className="hud-palette" role="group" aria-label="Block color">
            {PALETTE_COLORS.map((c) => (
              <button
                key={c.id}
                type="button"
                className={`palette-swatch ${selectedColor === c.id ? "is-active" : ""}`}
                style={{ background: c.css }}
                onClick={() => handleSelectColor(c.id)}
                title={`Color: ${c.label}`}
                aria-label={`Color ${c.label}`}
                aria-pressed={selectedColor === c.id}
              />
            ))}
          </div>

          <div className="hud-pills">
            {hands.length === 0 ? (
              <span className="pill pill-off">No hands detected</span>
            ) : (
              hands.map(([hn, st]) => (
                <span
                  key={hn}
                  className={`pill ${
                    st.pinch ? "pill-pinch" : st.rotate ? "pill-rotate" : "pill-on"
                  }`}
                >
                  {hn}:{" "}
                  {st.pinch
                    ? `PINCH${st.mode ? ` · ${st.mode.toUpperCase()}` : ""}`
                    : st.rotate
                    ? "ROTATE"
                    : "TRACKING"}
                </span>
              ))
            )}
          </div>

          <div className="hud-actions">
            <button
              type="button"
              className="hud-btn"
              onClick={handleUndo}
              disabled={blockCount <= 1}
              title="Undo last block (Z)"
            >
              Undo
            </button>
            <button
              type="button"
              className="hud-btn"
              onClick={handleDeleteTarget}
              disabled={blockCount <= 1}
              title="Delete targeted block (Del)"
            >
              Delete
            </button>
            <button
              type="button"
              className="hud-btn"
              onClick={handleRecenter}
              title="Re-center rotation (C)"
            >
              Re-center
            </button>
            <button
              type="button"
              className="hud-btn hud-btn-danger"
              onClick={handleReset}
              title="Reset scene (R)"
            >
              Reset
            </button>
          </div>
        </div>
      </header>

      <div className="ar-stage">
        <div id="ar-container" ref={containerRef}>
          <video ref={videoRef} autoPlay playsInline muted className="ar-video" />
          <canvas ref={canvasRef} className="ar-canvas" />

          {status === "loading" && (
            <div className="ar-overlay" role="status" aria-live="polite">
              <div className="ar-spinner" />
              <p className="ar-status-text">{statusText}</p>
            </div>
          )}

          {status === "error" && (
            <div className="ar-overlay ar-overlay-error" role="alert">
              <p className="ar-error-title">Camera or Tracking Unavailable</p>
              <p className="ar-status-text">{errorText}</p>
              <button
                type="button"
                className="ar-retry-btn"
                onClick={() => setRetryCount((c) => c + 1)}
              >
                Retry
              </button>
            </div>
          )}
        </div>
      </div>

      <footer className="hud-footer">
        <span>
          🤏 <b>Pinch</b> a block → hold to <b>MOVE</b>, drag to <b>SPAWN</b>
        </span>
        <span>
          🖐 <b>Open palm</b> + rotate wrist → <b>ROTATE</b> scene
        </span>
        <span>
          ⌨️ <b>Z</b> Undo · <b>Del</b> Delete · <b>C</b> Re-center · <b>R</b> Reset
        </span>
      </footer>
    </div>
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <HandARApp />
    </ErrorBoundary>
  );
}
