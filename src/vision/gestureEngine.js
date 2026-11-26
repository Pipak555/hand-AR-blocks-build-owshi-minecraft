import * as THREE from "three";
import { GESTURE_CONFIG } from "../constants/handConfig";

const LANDMARK_KEYS = [
  ["indexTip", 8, true],
  ["thumbTip", 4, true],
  ["wrist", 0, false],
  ["middleMCP", 9, false],
];

const MAX_CONSECUTIVE_OUTLIERS = 3;

export function dist3(a, b) {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

export function isOutlier(prev, raw, dt, maxVel = GESTURE_CONFIG.MAX_VEL) {
  if (!prev) return false;
  const safeDt = Math.max(dt, 1);
  return prev.distanceTo(raw) > maxVel * (safeDt / 33);
}

export function smoothVector(prev, raw, alpha, target = new THREE.Vector3()) {
  if (!prev) return target.copy(raw);
  return target.lerpVectors(prev, raw, alpha);
}

export function isHandOpen(lm, openThresh = GESTURE_CONFIG.OPEN_THRESH) {
  const palm = {
    x: (lm[0].x + lm[9].x) * 0.5,
    y: (lm[0].y + lm[9].y) * 0.5,
    z: (lm[0].z + lm[9].z) * 0.5,
  };

  let open = 0;
  const tips = [4, 8, 12, 16, 20];
  for (let i = 0; i < tips.length; i++) {
    if (dist3(palm, lm[tips[i]]) > openThresh) open++;
  }
  return open >= 3;
}

/**
 * Compute palm yaw angle from 3D wrist -> middleMCP vector (using actual z depth).
 */
export function computePalmYaw(wrist3D, middleMCP3D) {
  const dx = -(middleMCP3D.x - wrist3D.x);
  const dz = -(middleMCP3D.z - wrist3D.z);
  return Math.atan2(dx, dz);
}

export function isGridOccupied(cubes, localPos, exclude = null) {
  for (let i = 0; i < cubes.length; i++) {
    const c = cubes[i];
    if (c === exclude) continue;
    if (c.position.distanceTo(localPos) < 0.1) return true;
  }
  return false;
}

export function createHandState(handedness) {
  return {
    handedness,
    smoothed: {
      indexTip: new THREE.Vector3(),
      thumbTip: new THREE.Vector3(),
      wrist: new THREE.Vector3(),
      middleMCP: new THREE.Vector3(),
    },
    prevSmoothed: null,
    prevRaw: null,
    outlierCounts: {
      indexTip: 0,
      thumbTip: 0,
      wrist: 0,
      middleMCP: 0,
    },
    lastUpdateTime: performance.now(),
    pinchState: "idle",
    pinchFrameCount: 0,
    cooldownUntil: 0,
    isDragging: false,
    interactionMode: null,
    selectedCube: null,
    dragOffset: new THREE.Vector3(),
    dragPlaneWorldPoint: new THREE.Vector3(),
    pinchStartWorldPos: new THREE.Vector3(),
    pinchStartTime: 0,
    lastSpawnedCube: null,
    spawnAccumX: 0,
    spawnAccumY: 0,
    spawnAccumZ: 0,
    spawnLastLocalPos: new THREE.Vector3(),
    anchorCandidate: { cube: null, hitCount: 0 },
    framesLost: 0,
    rotationState: "idle",
    prevYaw: 0,
    hasPrevYaw: false,
    smoothedYawVel: 0,
  };
}

export function updatePinchState(hs, pdist, handSize, nowMs, cfg = GESTURE_CONFIG) {
  const scale = Math.max(handSize / cfg.REF_SIZE, 0.25);
  const pStart = cfg.PINCH_START * scale;
  const pStop = cfg.PINCH_STOP * scale;
  const rawPinch = pdist < pStart;

  if (hs.pinchState === "idle") {
    if (rawPinch) {
      hs.pinchState = "pending";
      hs.pinchFrameCount = 1;
    }
  } else if (hs.pinchState === "pending") {
    if (rawPinch) {
      hs.pinchFrameCount++;
      if (hs.pinchFrameCount >= cfg.PINCH_FRAMES) {
        hs.pinchState = "active";
      }
    } else {
      hs.pinchState = "idle";
    }
  } else if (hs.pinchState === "active") {
    if (pdist >= pStop) {
      hs.pinchState = "cooldown";
      hs.cooldownUntil = nowMs + cfg.PINCH_CD;
    }
  } else if (hs.pinchState === "cooldown") {
    if (nowMs >= hs.cooldownUntil) {
      hs.pinchState = "idle";
    }
  }

  return hs.pinchState === "active";
}

export function hasHudChanged(prevHands, nextHands) {
  const prevKeys = Object.keys(prevHands);
  const nextKeys = Object.keys(nextHands);
  if (prevKeys.length !== nextKeys.length) return true;

  for (let i = 0; i < nextKeys.length; i++) {
    const k = nextKeys[i];
    const a = prevHands[k];
    const b = nextHands[k];
    if (!a || !b) return true;
    if (
      a.pinch !== b.pinch ||
      a.rotate !== b.rotate ||
      a.dragging !== b.dragging ||
      a.mode !== b.mode
    ) {
      return true;
    }
  }
  return false;
}

/**
 * Stateful gesture engine that processes MediaPipe hand landmarks,
 * updates Three.js scene blocks/highlights, and returns HUD snapshots.
 */
export function createGestureEngine(arScene, { getSpawnVariant, onSceneChange } = {}) {
  const handStates = {};
  let activeRotatingHand = null;
  let lastHoveredCube = null;
  let wasRotating = false;

  // Pre-allocated temporaries to avoid per-frame GC allocations
  const _rawVec = new THREE.Vector3();
  const _normPinch = new THREE.Vector3();
  const _wIdx = new THREE.Vector3();
  const _wThumb = new THREE.Vector3();
  const _wPinch = new THREE.Vector3();
  const _planeWorldHit = new THREE.Vector3();
  const _localPinch = new THREE.Vector3();
  const _desiredLocal = new THREE.Vector3();
  const _snappedLocal = new THREE.Vector3();
  const _newSpawnPos = new THREE.Vector3();

  const clearHandInteraction = (hs) => {
    hs.isDragging = false;
    hs.interactionMode = null;
    hs.selectedCube = null;
    hs.lastSpawnedCube = null;
    hs.spawnAccumX = 0;
    hs.spawnAccumY = 0;
    hs.spawnAccumZ = 0;
    hs.anchorCandidate = { cube: null, hitCount: 0 };
    const anchorHL = arScene.anchorHLs[hs.handedness];
    if (anchorHL) anchorHL.visible = false;
  };

  const updateLandmarks = (hs, lm, nowPerf) => {
    const dt = nowPerf - hs.lastUpdateTime;
    const prevSmoothed = hs.prevSmoothed;
    const prevRaw = hs.prevRaw;

    if (!hs.prevSmoothed) {
      hs.prevSmoothed = {
        indexTip: new THREE.Vector3(),
        thumbTip: new THREE.Vector3(),
        wrist: new THREE.Vector3(),
        middleMCP: new THREE.Vector3(),
      };
    }
    if (!hs.prevRaw) {
      hs.prevRaw = {
        indexTip: new THREE.Vector3(),
        thumbTip: new THREE.Vector3(),
        wrist: new THREE.Vector3(),
        middleMCP: new THREE.Vector3(),
      };
    }

    for (let k = 0; k < LANDMARK_KEYS.length; k++) {
      const [key, lmIdx, isTip] = LANDMARK_KEYS[k];
      _rawVec.set(lm[lmIdx].x, lm[lmIdx].y, lm[lmIdx].z);
      const alpha = isTip ? GESTURE_CONFIG.SMOOTH_TIP : GESTURE_CONFIG.SMOOTH_GEN;
      const prevSmoothVal = prevSmoothed ? prevSmoothed[key] : null;
      const prevRawVal = prevRaw ? prevRaw[key] : null;

      if (prevRawVal && isOutlier(prevRawVal, _rawVec, dt)) {
        hs.outlierCounts[key]++;
        if (hs.outlierCounts[key] >= MAX_CONSECUTIVE_OUTLIERS) {
          // Hand moved intentionally fast; snap/recover instead of freezing
          hs.outlierCounts[key] = 0;
          hs.smoothed[key].copy(_rawVec);
          hs.prevRaw[key].copy(_rawVec);
        } else {
          hs.smoothed[key].copy(prevSmoothVal);
        }
      } else {
        hs.outlierCounts[key] = 0;
        smoothVector(prevSmoothVal, _rawVec, alpha, hs.smoothed[key]);
        hs.prevRaw[key].copy(_rawVec);
      }
      hs.prevSmoothed[key].copy(hs.smoothed[key]);
    }

    hs.lastUpdateTime = nowPerf;
    hs.framesLost = 0;
  };

  const updatePalmRotation = (hs, lm, pinchActive) => {
    const hn = hs.handedness;
    const rawYaw = computePalmYaw(hs.smoothed.wrist, hs.smoothed.middleMCP);
    let dyaw = 0;
    if (hs.hasPrevYaw) {
      dyaw = rawYaw - hs.prevYaw;
      if (dyaw > Math.PI) dyaw -= 2 * Math.PI;
      if (dyaw < -Math.PI) dyaw += 2 * Math.PI;
    } else {
      hs.hasPrevYaw = true;
    }
    hs.prevYaw = rawYaw;

    const handOpen = isHandOpen(lm);
    const canRotate =
      !pinchActive && handOpen && (activeRotatingHand === null || activeRotatingHand === hn);

    if (canRotate) {
      hs.smoothedYawVel =
        hs.smoothedYawVel * (1 - GESTURE_CONFIG.FLICK_VEL_SMOOTH) +
        dyaw * GESTURE_CONFIG.FLICK_VEL_SMOOTH;

      const absVel = Math.abs(hs.smoothedYawVel);
      if (absVel > GESTURE_CONFIG.FLICK_THRESHOLD) {
        activeRotatingHand = hn;
        const sign = Math.sign(hs.smoothedYawVel);
        const overshoot = absVel - GESTURE_CONFIG.FLICK_THRESHOLD;
        arScene.sgroup.rotation.y +=
          sign *
          Math.pow(overshoot, 1.5) *
          GESTURE_CONFIG.FLICK_SENSITIVITY *
          GESTURE_CONFIG.FLICK_SNAP_BOOST;
        hs.rotationState = "active";
        return true;
      }
      hs.rotationState = "idle";
      if (activeRotatingHand === hn) activeRotatingHand = null;
      return false;
    }

    hs.smoothedYawVel *= GESTURE_CONFIG.FLICK_DECAY;
    hs.rotationState = "idle";
    if (activeRotatingHand === hn) activeRotatingHand = null;
    return false;
  };

  const updateSelection = (hs, nowPerf) => {
    const closest = arScene.raycastCube(hs.smoothed.indexTip);
    if (!closest) {
      hs.anchorCandidate = { cube: null, hitCount: 0 };
      return;
    }

    if (hs.anchorCandidate.cube === closest) {
      hs.anchorCandidate.hitCount++;
      if (hs.anchorCandidate.hitCount >= GESTURE_CONFIG.DWELL) {
        hs.selectedCube = closest;
        hs.isDragging = true;
        hs.interactionMode = null;
        closest.getWorldPosition(hs.dragPlaneWorldPoint);
        arScene.projectToPlane(_normPinch, hs.dragPlaneWorldPoint, hs.pinchStartWorldPos);
        hs.pinchStartTime = nowPerf;
        const anchorHL = arScene.anchorHLs[hs.handedness];
        if (anchorHL) {
          anchorHL.position.copy(closest.position);
          anchorHL.visible = true;
        }
        hs.anchorCandidate = { cube: null, hitCount: 0 };
      }
    } else {
      hs.anchorCandidate = { cube: closest, hitCount: 1 };
    }
  };

  const updateDragOrSpawn = (hs, nowPerf) => {
    arScene.sgroup.updateMatrixWorld();
    arScene.projectToPlane(_normPinch, hs.dragPlaneWorldPoint, _planeWorldHit);

    const pi = arScene.pinchIndicators[hs.handedness];
    if (pi) {
      pi.position.copy(_planeWorldHit);
    }

    if (hs.interactionMode === null) {
      const elapsed = nowPerf - hs.pinchStartTime;
      const movement = _planeWorldHit.distanceTo(hs.pinchStartWorldPos);

      if (movement > GESTURE_CONFIG.DEAD_ZONE_MV) {
        hs.interactionMode = "spawn";
        hs.lastSpawnedCube = hs.selectedCube;
        hs.spawnAccumX = 0;
        hs.spawnAccumY = 0;
        hs.spawnAccumZ = 0;
        _localPinch.copy(_planeWorldHit);
        arScene.sgroup.worldToLocal(_localPinch);
        hs.spawnLastLocalPos.copy(_localPinch);
      } else if (elapsed > GESTURE_CONFIG.HOLD_MS) {
        hs.interactionMode = "move";
        _localPinch.copy(_planeWorldHit);
        arScene.sgroup.worldToLocal(_localPinch);
        hs.dragOffset.subVectors(hs.selectedCube.position, _localPinch);
      }
    }

    if (hs.interactionMode === "move" && hs.selectedCube) {
      _localPinch.copy(_planeWorldHit);
      arScene.sgroup.worldToLocal(_localPinch);

      _desiredLocal.copy(_localPinch).add(hs.dragOffset);
      _snappedLocal.set(
        Math.round(_desiredLocal.x / GESTURE_CONFIG.GRID) * GESTURE_CONFIG.GRID,
        Math.round(_desiredLocal.y / GESTURE_CONFIG.GRID) * GESTURE_CONFIG.GRID,
        Math.round(_desiredLocal.z / GESTURE_CONFIG.GRID) * GESTURE_CONFIG.GRID
      );

      if (!isGridOccupied(arScene.cubes, _snappedLocal, hs.selectedCube)) {
        if (!hs.selectedCube.position.equals(_snappedLocal)) {
          hs.selectedCube.position.copy(_snappedLocal);
          const anchorHL = arScene.anchorHLs[hs.handedness];
          if (anchorHL) anchorHL.position.copy(_snappedLocal);
          hs.didMoveBlock = true;
        }
      }
    } else if (hs.interactionMode === "spawn" && hs.lastSpawnedCube) {
      _localPinch.copy(_planeWorldHit);
      arScene.sgroup.worldToLocal(_localPinch);

      hs.spawnAccumX += _localPinch.x - hs.spawnLastLocalPos.x;
      hs.spawnAccumY += _localPinch.y - hs.spawnLastLocalPos.y;
      hs.spawnAccumZ += _localPinch.z - hs.spawnLastLocalPos.z;
      hs.spawnLastLocalPos.copy(_localPinch);

      const axes = [
        ["x", "spawnAccumX"],
        ["y", "spawnAccumY"],
        ["z", "spawnAccumZ"],
      ];
      for (let a = 0; a < axes.length; a++) {
        const [axis, accKey] = axes[a];
        while (Math.abs(hs[accKey]) >= GESTURE_CONFIG.GRID) {
          const dir = Math.sign(hs[accKey]);
          _newSpawnPos.copy(hs.lastSpawnedCube.position);
          _newSpawnPos[axis] += dir * GESTURE_CONFIG.GRID;
          if (!isGridOccupied(arScene.cubes, _newSpawnPos)) {
            const variant = getSpawnVariant?.(hs.handedness) || hs.handedness;
            hs.lastSpawnedCube = arScene.spawnBlock(variant, _newSpawnPos);
          }
          hs[accKey] -= dir * GESTURE_CONFIG.GRID;
        }
      }
    }
  };

  const pruneLostHands = (presentHands) => {
    const trackedKeys = Object.keys(handStates);
    for (let i = 0; i < trackedKeys.length; i++) {
      const hn = trackedKeys[i];
      if (!presentHands.has(hn)) {
        const hs = handStates[hn];
        hs.framesLost++;
        const pi = arScene.pinchIndicators[hn];
        if (pi) pi.visible = false;
        hs.rotationState = "idle";
        if (activeRotatingHand === hn) activeRotatingHand = null;

        if (hs.framesLost > GESTURE_CONFIG.MAX_LOST_FRAMES) {
          clearHandInteraction(hs);
          delete handStates[hn];
        }
      }
    }
  };

  const isCubeSelectedByAnyHand = (cube) => {
    const states = Object.values(handStates);
    for (let i = 0; i < states.length; i++) {
      if (states[i].isDragging && states[i].selectedCube === cube) return true;
    }
    return false;
  };

  const processFrame = (results, nowPerf, nowMs, onDrawHand) => {
    const presentHands = new Set();
    let anyRotatingThisFrame = false;

    if (results?.landmarks && results?.handedness) {
      for (let idx = 0; idx < results.landmarks.length; idx++) {
        const lm = results.landmarks[idx];
        const hn = results.handedness[idx]?.[0]?.categoryName;
        if (!hn) continue;

        presentHands.add(hn);
        if (!handStates[hn]) handStates[hn] = createHandState(hn);
        const hs = handStates[hn];

        updateLandmarks(hs, lm, nowPerf);

        const handSize = hs.smoothed.wrist.distanceTo(hs.smoothed.middleMCP);
        const pdist = hs.smoothed.indexTip.distanceTo(hs.smoothed.thumbTip);
        const pinchActive = updatePinchState(hs, pdist, handSize, nowMs);

        _normPinch.lerpVectors(hs.smoothed.indexTip, hs.smoothed.thumbTip, 0.5);

        const pi = arScene.pinchIndicators[hn];
        if (pi) {
          if (!hs.isDragging && pinchActive) {
            arScene.toWorld(hs.smoothed.indexTip, _wIdx);
            arScene.toWorld(hs.smoothed.thumbTip, _wThumb);
            _wPinch.lerpVectors(_wIdx, _wThumb, 0.5);
            pi.position.copy(_wPinch);
          }
          pi.visible = pinchActive;
        }

        if (updatePalmRotation(hs, lm, pinchActive)) {
          anyRotatingThisFrame = true;
        }

        if (pinchActive && !hs.isDragging) {
          updateSelection(hs, nowPerf);
        }

        if (pinchActive && hs.isDragging) {
          updateDragOrSpawn(hs, nowPerf);
        }

        if (!pinchActive && hs.isDragging) {
          const moved = Boolean(hs.didMoveBlock);
          hs.didMoveBlock = false;
          clearHandInteraction(hs);
          if (moved) onSceneChange?.();
        }

        onDrawHand?.(lm, hn, pinchActive);
      }

      // Hover highlight via raycaster for closest non-dragging hand,
      // skipping any cube currently selected by another hand.
      let hoverCube = null;
      const allHands = Object.values(handStates);
      for (let i = 0; i < allHands.length; i++) {
        const hs = allHands[i];
        if (!presentHands.has(hs.handedness) || hs.isDragging) continue;
        const hit = arScene.raycastCube(hs.smoothed.indexTip);
        if (hit && !isCubeSelectedByAnyHand(hit)) {
          hoverCube = hit;
          break;
        }
      }
      lastHoveredCube = hoverCube;
      if (hoverCube) {
        arScene.hoverHL.position.copy(hoverCube.position);
        arScene.hoverHL.visible = true;
      } else {
        arScene.hoverHL.visible = false;
      }
    } else {
      lastHoveredCube = null;
      arScene.hoverHL.visible = false;
    }

    arScene.rotationHL.visible = anyRotatingThisFrame;
    if (anyRotatingThisFrame) {
      arScene.rotationHL.position.copy(arScene.sgroup.position);
    } else if (wasRotating) {
      onSceneChange?.();
    }
    wasRotating = anyRotatingThisFrame;

    pruneLostHands(presentHands);

    const hudHands = {};
    const activeStates = Object.values(handStates);
    for (let i = 0; i < activeStates.length; i++) {
      const hs = activeStates[i];
      hudHands[hs.handedness] = {
        pinch: hs.pinchState === "active",
        rotate: hs.rotationState === "active",
        dragging: hs.isDragging,
        mode: hs.interactionMode,
      };
    }
    return hudHands;
  };

  const getTargetCube = () => {
    const states = Object.values(handStates);
    for (let i = 0; i < states.length; i++) {
      if (states[i].isDragging && states[i].selectedCube) {
        return states[i].selectedCube;
      }
    }
    return lastHoveredCube;
  };

  const reset = () => {
    Object.values(handStates).forEach((hs) => clearHandInteraction(hs));
    activeRotatingHand = null;
    lastHoveredCube = null;
    arScene.hoverHL.visible = false;
  };

  return { processFrame, getTargetCube, reset };
}
