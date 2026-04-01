import { useRef, useEffect, useState } from "react";
import { HandLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import * as THREE from "three";
import "./App.css";

// Hand skeleton connections (MediaPipe standard)
const HAND_CONNECTIONS = [
  [0,1],[1,2],[2,3],[3,4],       // Thumb
  [0,5],[5,6],[6,7],[7,8],       // Index
  [0,9],[9,10],[10,11],[11,12],  // Middle
  [0,13],[13,14],[14,15],[15,16],// Ring
  [0,17],[17,18],[18,19],[19,20],// Pinky
  [5,9],[9,13],[13,17],          // Palm
];

const FINGER_COLORS = {
  thumb:  "#ff4d6d",
  index:  "#00f5d4",
  middle: "#fee440",
  ring:   "#a9def9",
  pinky:  "#e4c1f9",
  palm:   "rgba(255,255,255,0.4)",
};

const JOINT_GROUPS = [
  { name: "thumb",  indices: [1,2,3,4],     color: FINGER_COLORS.thumb  },
  { name: "index",  indices: [5,6,7,8],     color: FINGER_COLORS.index  },
  { name: "middle", indices: [9,10,11,12],  color: FINGER_COLORS.middle },
  { name: "ring",   indices: [13,14,15,16], color: FINGER_COLORS.ring   },
  { name: "pinky",  indices: [17,18,19,20], color: FINGER_COLORS.pinky  },
  { name: "wrist",  indices: [0],           color: "white"              },
];

function App() {
  const videoRef      = useRef(null);
  const canvasRef     = useRef(null);
  const sceneRef      = useRef(null);
  const handLandRef   = useRef(null);
  const rendererRef   = useRef(null);
  const cameraRef     = useRef(null);
  const startedRef    = useRef(false);
  const cubesRef      = useRef([]);
  const handStatesRef = useRef({});
  const sgroupRef     = useRef(null);

  const pinchIndicatorsRef = useRef({});  // per-hand pinch dots
  const anchorHLRef        = useRef(null);
  const hoverHLRef         = useRef(null);
  const rotationHLRef      = useRef(null);

  const [hudState, setHudState] = useState({ hands: {} });

  // ── Tunable constants ──────────────────────────────────────────────
  const PINCH_START  = 0.055;   // tighter = harder to trigger
  const PINCH_STOP   = 0.075;
  const REF_SIZE     = 0.18;
  const SEL_RADIUS   = 1.2;
  const GRID         = 1;
  const DWELL        = 3;
  const SMOOTH_GEN   = 0.35;
  const SMOOTH_TIP   = 0.25;
  const MAX_VEL      = 0.12;
  const PINCH_FRAMES = 2;
  const PINCH_CD     = 120;     // ms
  const PRED_FACTOR  = 0.15;
  const HOLD_MS      = 250;
  const DEAD_ZONE_MV = 0.08;
  const OPEN_THRESH      = 0.11;
  const FLICK_VEL_SMOOTH = 0.65;  // Higher = more weight on recent frame, less delay on flick
  const FLICK_THRESHOLD  = 0.12;  // Increased from 0.045 to 0.12 to ignore slow movements
  const FLICK_SENSITIVITY = 1.4;  // Adjusted for new threshold
  const FLICK_DECAY      = 0.70;  // Keep decay relatively fast

  useEffect(() => {
    if (startedRef.current) return;
    startedRef.current = true;

    // ── Three.js scene setup ─────────────────────────────────────────
    const scene    = new THREE.Scene();
    sceneRef.current = scene;

    const sgroup   = new THREE.Group();
    sgroupRef.current = sgroup;
    scene.add(sgroup);

    const camera   = new THREE.PerspectiveCamera(75, 16/9, 0.1, 1000);
    camera.position.z = 5;
    cameraRef.current = camera;

    const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
    renderer.setSize(1280, 720);
    rendererRef.current = renderer;
    renderer.domElement.style.position = "absolute";
    renderer.domElement.style.top      = "0";
    renderer.domElement.style.left     = "0";
    renderer.domElement.style.width    = "100%";
    renderer.domElement.style.height   = "100%";
    renderer.domElement.style.zIndex   = "2";

    const container = document.getElementById("ar-container");
    if (container) container.appendChild(renderer.domElement);

    // Shared geometry/material for outlines
    const outlineGeo = new THREE.BoxGeometry(1.05, 1.05, 1.05);
    const outlineMat = new THREE.MeshBasicMaterial({ color: 0xffffff, wireframe: true });

    const makeBlock = (color) => {
      const mesh = new THREE.Mesh(
        new THREE.BoxGeometry(1,1,1),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.82 })
      );
      mesh.add(new THREE.Mesh(outlineGeo, outlineMat));
      return mesh;
    };

    // Starter block
    const starter = makeBlock(0x00ff88);
    starter.userData.isOriginal = true;
    sgroup.add(starter);
    cubesRef.current.push(starter);

    // Per-hand pinch indicators (2 hands max)
    ['Left','Right'].forEach(h => {
      const dot = new THREE.Mesh(
        new THREE.SphereGeometry(0.08, 16, 16),
        new THREE.MeshBasicMaterial({ color: h === 'Left' ? 0xe040fb : 0x00e5ff })
      );
      dot.visible = false;
      scene.add(dot);
      pinchIndicatorsRef.current[h] = dot;
    });

    // Highlights
    const makeHL = (color, size, opacity=0.8) => {
      const m = new THREE.Mesh(
        new THREE.BoxGeometry(size,size,size),
        new THREE.MeshBasicMaterial({ color, wireframe:true, transparent:true, opacity })
      );
      m.visible = false;
      scene.add(m);
      return m;
    };
    anchorHLRef.current   = makeHL(0xffff00, 1.12, 0.9);
    hoverHLRef.current    = makeHL(0x00ffff, 1.09, 0.6);
    rotationHLRef.current = makeHL(0xffffff, 1.18, 0.25);

    const animate = () => { requestAnimationFrame(animate); renderer.render(scene, camera); };
    animate();

    // ── Helpers ──────────────────────────────────────────────────────
    const dist3 = (a,b) => {
      const dx=a.x-b.x, dy=a.y-b.y, dz=a.z-b.z;
      return Math.sqrt(dx*dx+dy*dy+dz*dz);
    };

    const initHS = (handedness) => ({
      handedness,
      smoothed: {
        indexTip: new THREE.Vector3(), thumbTip: new THREE.Vector3(),
        wrist:    new THREE.Vector3(), middleMCP: new THREE.Vector3(),
        indexMCP: new THREE.Vector3(), pinkyMCP:  new THREE.Vector3(),
      },
      prevSmoothed: null, lastUpdateTime: performance.now(),
      pinchState: 'idle', pinchFrameCount: 0, cooldownUntil: 0,
      isDragging: false,  interactionMode: null,
      selectedCube: null, dragOffset: null,
      pinchStartWorldPos: new THREE.Vector3(), pinchStartTime: 0,
      holdTimerActive: false, lastSpawnedCube: null,
      spawnAccumX: 0, spawnAccumY: 0, spawnLastPos: new THREE.Vector3(),
      anchorCandidate: { cube: null, hitCount: 0 },
      framesLost: 0,
      rotationState: 'idle', rotationFrameCount: 0,
      smoothedYaw: 0, prevYaw: 0,
      rotationReference: 0,
      smoothedYawVel: 0,   // NEW: tracks angular velocity for flick detection
      rawLandmarks: null,  // Store for canvas drawing
    });

    const smooth = (s, r, a) => s ? new THREE.Vector3().lerpVectors(s, r, a) : r.clone();

    const isOutlier = (prev, raw, dt) => {
      if (!prev) return false;
      return prev.distanceTo(raw) > MAX_VEL * (dt / 33);
    };

    const toWorld = (pos) => {
      // Precise calculation for FOV 75 at distance 5
      // h = 2 * tan(75/2) * 5 = 7.673
      // w = h * (16/9) = 13.641
      return new THREE.Vector3(
        (1 - pos.x - 0.5) * 13.641,
        -(pos.y - 0.5) * 7.673,
        0
      );
    };

    const isHandOpen = (lm) => {
      const wrist = new THREE.Vector3(lm[0].x, lm[0].y, lm[0].z);
      const mcp   = new THREE.Vector3(lm[9].x, lm[9].y, lm[9].z);
      const palm  = new THREE.Vector3().lerpVectors(wrist, mcp, 0.5);
      let open = 0;
      [4,8,12,16,20].forEach(i => {
        if (dist3(palm, {x:lm[i].x,y:lm[i].y,z:lm[i].z}) > OPEN_THRESH) open++;
      });
      return open >= 3;
    };

    const isGridOccupied = (pos, exclude=null) => {
      for (const c of cubesRef.current) {
        if (c === exclude) continue;
        if (c.position.distanceTo(pos) < 0.1) return true;
      }
      return false;
    };

    // ── Canvas skeleton drawing ───────────────────────────────────────
    const drawSkeleton = (ctx, lm, w, h, handedness) => {
      const COLORS = ['Left','Right'];
      const baseColor = handedness === 'Left' ? '#e040fb' : '#00e5ff';

      // Draw connections
      HAND_CONNECTIONS.forEach(([a,b]) => {
        ctx.beginPath();
        ctx.moveTo((1-lm[a].x)*w, lm[a].y*h);
        ctx.lineTo((1-lm[b].x)*w, lm[b].y*h);
        ctx.strokeStyle = baseColor;
        ctx.lineWidth = 2;
        ctx.shadowColor = baseColor;
        ctx.shadowBlur = 6;
        ctx.stroke();
      });

      // Draw joints
      JOINT_GROUPS.forEach(group => {
        group.indices.forEach(idx => {
          const lp = lm[idx];
          ctx.beginPath();
          ctx.arc((1-lp.x)*w, lp.y*h, idx === 0 ? 6 : 4, 0, 2*Math.PI);
          ctx.fillStyle = group.color;
          ctx.shadowColor = group.color;
          ctx.shadowBlur = 10;
          ctx.fill();
        });
      });

      // Pinch indicator line (index tip ↔ thumb tip)
      const it = lm[8], th = lm[4];
      const pinchDist = dist3(
        {x:it.x,y:it.y,z:it.z},
        {x:th.x,y:th.y,z:th.z}
      );
      const pinchColor = pinchDist < 0.065 ? '#ff4444' : '#44ff44';
      ctx.beginPath();
      ctx.moveTo((1-it.x)*w, it.y*h);
      ctx.lineTo((1-th.x)*w, th.y*h);
      ctx.strokeStyle = pinchColor;
      ctx.lineWidth = pinchDist < 0.065 ? 4 : 2;
      ctx.shadowColor = pinchColor;
      ctx.shadowBlur = 12;
      ctx.stroke();
    };

    // ── Main prediction loop ──────────────────────────────────────────
    const predict = () => {
      if (!canvasRef.current || !videoRef.current) { requestAnimationFrame(predict); return; }

      const canvas = canvasRef.current;
      const ctx    = canvas.getContext("2d");
      const W = canvas.width, H = canvas.height;

      ctx.clearRect(0, 0, W, H);

      // Mirror the video feed
      ctx.save();
      ctx.scale(-1, 1);
      ctx.drawImage(videoRef.current, -W, 0, W, H);
      ctx.restore();

      if (!handLandRef.current) { requestAnimationFrame(predict); return; }

      const results     = handLandRef.current.detectForVideo(videoRef.current, performance.now());
      const presentHands = new Set();
      rotationHLRef.current.visible = false;

      // Determine if any hand is currently dragging
      const anyDragging = Object.values(handStatesRef.current).some(h => h.isDragging);

      if (results.landmarks && results.handedness) {
        results.landmarks.forEach((lm, idx) => {
          const hn = results.handedness[idx][0].categoryName;
          presentHands.add(hn);
          if (!handStatesRef.current[hn]) handStatesRef.current[hn] = initHS(hn);
          const hs = handStatesRef.current[hn];
          hs.rawLandmarks = lm;

          // ── Smooth landmarks ────────────────────────────────────────
          const keys = {
            indexTip: [8], thumbTip: [4], wrist: [0],
            middleMCP: [9], indexMCP: [5], pinkyMCP: [17]
          };
          const now = performance.now();
          const dt  = now - hs.lastUpdateTime;
          const prev = hs.prevSmoothed;

          for (const [key, [i]] of Object.entries(keys)) {
            const raw = new THREE.Vector3(lm[i].x, lm[i].y, lm[i].z);
            const isTip = key.includes('Tip');
            const a = isTip ? SMOOTH_TIP : SMOOTH_GEN;
            const prevVal = prev ? prev[key] : null;
            hs.smoothed[key] = prevVal && isOutlier(prevVal, raw, dt)
              ? prevVal.clone()
              : smooth(prevVal, raw, a);
          }
          hs.prevSmoothed  = Object.fromEntries(Object.keys(keys).map(k=>[k,hs.smoothed[k].clone()]));
          hs.lastUpdateTime = now;
          hs.framesLost     = 0;

          // ── Pinch detection ─────────────────────────────────────────
          const handSize = hs.smoothed.wrist.distanceTo(hs.smoothed.middleMCP);
          const scale    = handSize / REF_SIZE;
          const pStart   = PINCH_START * scale;
          const pStop    = PINCH_STOP  * scale;
          const pdist    = hs.smoothed.indexTip.distanceTo(hs.smoothed.thumbTip);
          const rawPinch = pdist < pStart;
          const nowMs    = Date.now();
          let   pinchActive = false;

          if (hs.pinchState === 'idle') {
            if (rawPinch) { hs.pinchState = 'pending'; hs.pinchFrameCount = 1; }
          } else if (hs.pinchState === 'pending') {
            if (rawPinch) {
              hs.pinchFrameCount++;
              if (hs.pinchFrameCount >= PINCH_FRAMES) hs.pinchState = 'active';
            } else { hs.pinchState = 'idle'; }
          } else if (hs.pinchState === 'active') {
            if (pdist < pStop) pinchActive = true;
            else { hs.pinchState = 'cooldown'; hs.cooldownUntil = nowMs + PINCH_CD; }
          } else if (hs.pinchState === 'cooldown') {
            if (nowMs >= hs.cooldownUntil) hs.pinchState = 'idle';
          }
          if (hs.pinchState === 'active') pinchActive = true;

          // World positions
          const wIdx   = toWorld(hs.smoothed.indexTip);
          const wThumb = toWorld(hs.smoothed.thumbTip);
          const wPinch = new THREE.Vector3().lerpVectors(wIdx, wThumb, 0.5);

          // Pinch indicator sphere
          const pi = pinchIndicatorsRef.current[hn];
          if (pi) { pi.position.copy(wPinch); pi.visible = pinchActive; }

          // ── Palm rotation (FLICK-based) ──────────────────────────────
          const wWrist = toWorld(hs.smoothed.wrist);
          const wMid   = toWorld(hs.smoothed.middleMCP);
          const palmDir = new THREE.Vector3().subVectors(wMid, wWrist).normalize();
          const rawYaw  = Math.atan2(palmDir.x, palmDir.z);

          // Per-frame angular delta (handles wrap-around)
          let dyaw = rawYaw - hs.prevYaw;
          if (dyaw >  Math.PI) dyaw -= 2*Math.PI;
          if (dyaw < -Math.PI) dyaw += 2*Math.PI;
          hs.prevYaw = rawYaw;

          const handOpen = isHandOpen(lm);
          let rotActive  = false;

          if (!pinchActive && handOpen) {
            // Smooth the angular velocity estimate
            hs.smoothedYawVel = hs.smoothedYawVel * (1 - FLICK_VEL_SMOOTH) + dyaw * FLICK_VEL_SMOOTH;

            const absVel = Math.abs(hs.smoothedYawVel);
            // Higher threshold for "flick" detection
            if (absVel > FLICK_THRESHOLD) {
              const sign = Math.sign(hs.smoothedYawVel);
              const overshoot = absVel - FLICK_THRESHOLD;
              
              // Non-linear sensitivity: small overshoot = slow, large overshoot = snap!
              // This makes slow movements near the threshold extremely subtle
              const snapBoost = 15; 
              sgroupRef.current.rotation.y += sign * Math.pow(overshoot, 1.5) * FLICK_SENSITIVITY * snapBoost;
              
              rotActive = true;
              rotationHLRef.current.visible = true;
              rotationHLRef.current.position.copy(sgroupRef.current.position);
            } else {
              rotationHLRef.current.visible = false;
            }
          } else {
            // Hand closed or pinching — fast-decay velocity so it won't carry over
            hs.smoothedYawVel *= FLICK_DECAY;
            rotationHLRef.current.visible = false;
          }


          // ── Selection (independent per hand) ────────────────────────
          if (pinchActive && !hs.isDragging) {
            let closest=null, closestD=Infinity;
            cubesRef.current.forEach(c => {
              const wp = c.getWorldPosition(new THREE.Vector3());
              const d  = wp.distanceTo(wIdx);
              if (d < SEL_RADIUS && d < closestD) { closestD=d; closest=c; }
            });
            if (closest) {
              if (hs.anchorCandidate.cube === closest) {
                hs.anchorCandidate.hitCount++;
                if (hs.anchorCandidate.hitCount >= DWELL) {
                  hs.selectedCube = closest;
                  hs.isDragging = true;
                  hs.interactionMode = null;
                  hs.pinchStartWorldPos.copy(wPinch);
                  hs.pinchStartTime = performance.now();
                  hs.holdTimerActive = true;
                  anchorHLRef.current.position.copy(closest.position);
                  anchorHLRef.current.visible = true;
                  hs.anchorCandidate = { cube:null, hitCount:0 };
                }
              } else {
                hs.anchorCandidate = { cube:closest, hitCount:1 };
              }
            } else {
              hs.anchorCandidate = { cube:null, hitCount:0 };
            }
          }

          // ── Determine interaction mode ───────────────────────────────
          if (pinchActive && hs.isDragging && hs.interactionMode === null) {
            const elapsed  = performance.now() - hs.pinchStartTime;
            const movement = wPinch.distanceTo(hs.pinchStartWorldPos);
            if (movement > DEAD_ZONE_MV) {
              hs.interactionMode  = 'spawn';
              hs.holdTimerActive  = false;
              hs.lastSpawnedCube  = hs.selectedCube;
              hs.spawnAccumX = 0; hs.spawnAccumY = 0;
              hs.spawnLastPos.copy(wPinch);
            } else if (elapsed > HOLD_MS) {
              hs.interactionMode = 'move';
              hs.dragOffset = new THREE.Vector3().subVectors(hs.selectedCube.position, wPinch);
              hs.holdTimerActive = false;
            }
          }

          // ── Drag / spawn ─────────────────────────────────────────────
          if (pinchActive && hs.isDragging && hs.interactionMode) {
            if (hs.interactionMode === 'move') {
              const desired = new THREE.Vector3().copy(wPinch).add(hs.dragOffset);
              const snapped = new THREE.Vector3(
                Math.round(desired.x/GRID)*GRID,
                Math.round(desired.y/GRID)*GRID,
                hs.selectedCube.position.z
              );
              if (!isGridOccupied(snapped, hs.selectedCube)) {
                hs.selectedCube.position.copy(snapped);
                anchorHLRef.current.position.copy(snapped);
              }
            } else if (hs.interactionMode === 'spawn') {
              const dx = wPinch.x - hs.spawnLastPos.x;
              const dy = wPinch.y - hs.spawnLastPos.y;
              hs.spawnAccumX += dx; hs.spawnAccumY += dy;
              hs.spawnLastPos.copy(wPinch);

              [['x','spawnAccumX'],['y','spawnAccumY']].forEach(([axis,accKey]) => {
                while (Math.abs(hs[accKey]) >= GRID) {
                  const dir    = Math.sign(hs[accKey]);
                  const newPos = hs.lastSpawnedCube.position.clone();
                  newPos[axis] += dir * GRID;
                  if (!isGridOccupied(newPos)) {
                    const nb = new THREE.Mesh(
                      new THREE.BoxGeometry(1,1,1),
                      new THREE.MeshBasicMaterial({
                        color: hn === 'Left' ? 0xe040fb : 0x0088ff,
                        transparent:true, opacity:0.82
                      })
                    );
                    nb.position.copy(newPos);
                    nb.add(new THREE.Mesh(outlineGeo, outlineMat));
                    sgroupRef.current.add(nb);
                    cubesRef.current.push(nb);
                    hs.lastSpawnedCube = nb;
                  }
                  hs[accKey] -= dir * GRID;
                }
              });
            }
          }

          // ── Release ─────────────────────────────────────────────────
          if (!pinchActive && hs.isDragging) {
            hs.isDragging = false; hs.interactionMode = null;
            hs.selectedCube = null; hs.dragOffset = null;
            hs.holdTimerActive = false; hs.lastSpawnedCube = null;
            hs.spawnAccumX = 0; hs.spawnAccumY = 0;
            hs.anchorCandidate = { cube:null, hitCount:0 };
            anchorHLRef.current.visible = false;
          }

          // ── Draw skeleton on canvas ──────────────────────────────────
          drawSkeleton(ctx, lm, W, H, hn);
        });

        // ── Hover highlight (closest hand tip) ──────────────────────
        let hoverCube=null, minD=Infinity;
        Object.values(handStatesRef.current).forEach(hs => {
          if (!hs.isDragging) {
            const wt = toWorld(hs.smoothed.indexTip);
            cubesRef.current.forEach(c => {
              const d = c.getWorldPosition(new THREE.Vector3()).distanceTo(wt);
              if (d < SEL_RADIUS && d < minD) { minD=d; hoverCube=c; }
            });
          }
        });
        if (hoverCube) {
          hoverHLRef.current.position.copy(hoverCube.position);
          hoverHLRef.current.visible = true;
        } else { hoverHLRef.current.visible = false; }
      } else {
        // No hands detected
        Object.values(handStatesRef.current).forEach(hs => {
          const pi = pinchIndicatorsRef.current[hs.handedness];
          if (pi) pi.visible = false;
        });
        hoverHLRef.current.visible = false;
      }

      // ── Handle hands that went out of frame ─────────────────────────
      Object.keys(handStatesRef.current).forEach(hn => {
        if (!presentHands.has(hn)) {
          const hs = handStatesRef.current[hn];
          hs.framesLost++;
          if (hs.framesLost > 15) {
            if (hs.isDragging) anchorHLRef.current.visible = false;
            const pi = pinchIndicatorsRef.current[hn];
            if (pi) pi.visible = false;
            delete handStatesRef.current[hn];
          }
        }
      });

      // Update React HUD state
      const hudHands = {};
      Object.values(handStatesRef.current).forEach(hs => {
        hudHands[hs.handedness] = {
          pinch:    hs.pinchState === 'active',
          rotate:   hs.rotationState === 'active',
          dragging: hs.isDragging,
          mode:     hs.interactionMode,
        };
      });
      setHudState({ hands: hudHands });

      requestAnimationFrame(predict);
    };

    // ── Initialise MediaPipe ──────────────────────────────────────────
    const run = async () => {
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.32/wasm"
      );
      handLandRef.current = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          delegate: "GPU"
        },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.5,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence:     0.5,
      });

      const stream = await navigator.mediaDevices.getUserMedia({ video: true });
      videoRef.current.srcObject = stream;
      videoRef.current.onloadedmetadata = () => {
        videoRef.current.play();
        requestAnimationFrame(predict);
      };
    };

    run().catch(console.error);

    return () => {
      renderer.dispose();
    };
  }, []);

  const hands = Object.entries(hudState.hands);

  return (
    <div className="app-root">
      {/* ── Header HUD ── */}
      <header className="hud-header">
        <span className="hud-brand">HandAR Blocks v2.0</span>
        <div className="hud-pills">
          {hands.length === 0
            ? <span className="pill pill-off">No hands detected</span>
            : hands.map(([hn, st]) => (
              <span
                key={hn}
                className={`pill ${
                  st.pinch  ? 'pill-pinch'  :
                  st.rotate ? 'pill-rotate' : 'pill-on'
                }`}
              >
                {hn}: {
                  st.pinch  ? `PINCH${st.mode ? ` · ${st.mode.toUpperCase()}` : ''}` :
                  st.rotate ? 'ROTATE' : 'TRACKING'
                }
              </span>
            ))
          }
        </div>
      </header>

      {/* ── AR viewport ── */}
      <div id="ar-container">
        <video ref={videoRef} autoPlay playsInline muted className="ar-video" />
        <canvas ref={canvasRef} width={640} height={480} className="ar-canvas" />
        {/* Three.js renderer is appended here by useEffect */}
      </div>

      {/* ── Footer instructions ── */}
      <footer className="hud-footer">
        <span>🤏 <b>Pinch</b> a block → hold to <b>MOVE</b>, drag to <b>SPAWN</b></span>
        <span>🖐 <b>Open palm</b> + rotate wrist → <b>ROTATE</b> scene</span>
        <span>✌️ <b>Both hands</b> work at the same time</span>
      </footer>
    </div>
  );
}

export default App;