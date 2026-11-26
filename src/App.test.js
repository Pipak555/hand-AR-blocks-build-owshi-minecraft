import { render, screen, fireEvent, waitFor } from "@testing-library/react";
import * as THREE from "three";
import App, { ErrorBoundary } from "./App";
import {
  computePalmYaw,
  createGestureEngine,
  createHandState,
  hasHudChanged,
  isGridOccupied,
  isOutlier,
  updatePinchState,
} from "./vision/gestureEngine";
import { drawSkeleton } from "./vision/skeletonRenderer";
import { createARScene } from "./scene/arScene";
import { initHandTracker } from "./vision/handTracker";

jest.mock("./scene/arScene", () => ({
  createARScene: jest.fn(),
}));

jest.mock("./vision/handTracker", () => {
  const actual = jest.requireActual("./vision/handTracker");
  return {
    ...actual,
    initHandTracker: jest.fn(),
  };
});

function makeMockARScene() {
  const sgroup = new THREE.Group();
  const starter = new THREE.Object3D();
  starter.position.set(0, 0, 0);
  sgroup.add(starter);
  const cubes = [starter];

  const camera = new THREE.PerspectiveCamera(75, 16 / 9, 0.1, 1000);
  camera.position.z = 5;
  camera.updateMatrixWorld();

  const arScene = {
    scene: new THREE.Scene(),
    sgroup,
    camera,
    renderer: {},
    cubes,
    pinchIndicators: {
      Left: { position: new THREE.Vector3(), visible: false },
      Right: { position: new THREE.Vector3(), visible: false },
    },
    anchorHLs: {
      Left: { position: new THREE.Vector3(), visible: false },
      Right: { position: new THREE.Vector3(), visible: false },
    },
    hoverHL: { position: new THREE.Vector3(), visible: false },
    rotationHL: { position: new THREE.Vector3(), visible: false },
    spawnBlock: jest.fn((variant, pos) => {
      const b = new THREE.Object3D();
      if (pos) b.position.copy(pos);
      sgroup.add(b);
      cubes.push(b);
      return b;
    }),
    toWorld: jest.fn((pos, target = new THREE.Vector3()) =>
      target.set((1 - pos.x - 0.5) * 10, -(pos.y - 0.5) * 6, 0)
    ),
    raycastCube: jest.fn(() => cubes[0]),
    projectToPlane: jest.fn((normPos, planePoint, target = new THREE.Vector3()) =>
      target.set((1 - normPos.x - 0.5) * 10, -(normPos.y - 0.5) * 6, planePoint.z)
    ),
    undoLastBlock: jest.fn(() => {
      if (cubes.length > 1) {
        const c = cubes.pop();
        sgroup.remove(c);
      }
      return cubes.length;
    }),
    removeBlock: jest.fn((cube) => {
      const idx = cubes.indexOf(cube);
      if (idx > 0) {
        cubes.splice(idx, 1);
        sgroup.remove(cube);
      }
      return cubes.length;
    }),
    resetScene: jest.fn(() => {
      while (cubes.length > 1) {
        sgroup.remove(cubes.pop());
      }
      cubes[0].position.set(0, 0, 0);
      sgroup.rotation.set(0, 0, 0);
      return cubes.length;
    }),
    recenter: jest.fn(() => {
      sgroup.rotation.set(0, 0, 0);
    }),
    serialize: jest.fn(() => ({ rotationY: 0, blocks: [{ x: 0, y: 0, z: 0, colorKey: "Starter" }] })),
    hydrate: jest.fn(() => cubes.length),
    resize: jest.fn(),
    render: jest.fn(),
    dispose: jest.fn(),
  };

  return arScene;
}

function makeFakeLandmarks({ indexTip = { x: 0.5, y: 0.5, z: 0 }, thumbTip = { x: 0.5, y: 0.5, z: 0 } } = {}) {
  const lm = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5, z: 0 }));
  lm[0] = { x: 0.5, y: 0.7, z: 0 };
  lm[9] = { x: 0.5, y: 0.52, z: -0.05 };
  lm[4] = thumbTip;
  lm[8] = indexTip;
  return lm;
}

describe("gestureEngine helpers", () => {
  test("isOutlier handles dt <= 0 without freezing landmarks", () => {
    const prev = new THREE.Vector3(0, 0, 0);
    const smallMove = new THREE.Vector3(0.001, 0, 0);
    const hugeJump = new THREE.Vector3(0.5, 0, 0);

    expect(isOutlier(prev, smallMove, 0)).toBe(false);
    expect(isOutlier(prev, hugeJump, 0)).toBe(true);
  });

  test("computePalmYaw uses 3D z depth smoothly", () => {
    const wrist = { x: 0.5, y: 0.5, z: 0 };
    const forward = { x: 0.5, y: 0.3, z: -0.2 };
    const tiltedRight = { x: 0.6, y: 0.3, z: -0.2 };

    expect(computePalmYaw(wrist, forward)).toBeCloseTo(0, 5);
    expect(computePalmYaw(wrist, tiltedRight)).toBeLessThan(0);
  });

  test("updatePinchState transitions idle -> pending -> active -> cooldown -> idle", () => {
    const hs = createHandState("Right");
    const handSize = 0.18;

    expect(updatePinchState(hs, 0.04, handSize, 100)).toBe(false);
    expect(hs.pinchState).toBe("pending");

    expect(updatePinchState(hs, 0.04, handSize, 116)).toBe(true);
    expect(hs.pinchState).toBe("active");

    expect(updatePinchState(hs, 0.065, handSize, 132)).toBe(true);

    expect(updatePinchState(hs, 0.09, handSize, 150)).toBe(false);
    expect(hs.pinchState).toBe("cooldown");

    expect(updatePinchState(hs, 0.09, handSize, 280)).toBe(false);
    expect(hs.pinchState).toBe("idle");
  });

  test("isGridOccupied detects occupied positions and excludes target cube", () => {
    const cubeA = new THREE.Object3D();
    cubeA.position.set(1, 2, 0);
    const cubes = [cubeA];

    expect(isGridOccupied(cubes, new THREE.Vector3(1, 2, 0))).toBe(true);
    expect(isGridOccupied(cubes, new THREE.Vector3(1, 2, 0), cubeA)).toBe(false);
    expect(isGridOccupied(cubes, new THREE.Vector3(2, 2, 0))).toBe(false);
  });

  test("hasHudChanged only returns true when hand states actually change", () => {
    const a = { Left: { pinch: false, rotate: false, dragging: false, mode: null } };
    const b = { Left: { pinch: false, rotate: false, dragging: false, mode: null } };
    const c = { Left: { pinch: true, rotate: false, dragging: true, mode: "move" } };

    expect(hasHudChanged(a, b)).toBe(false);
    expect(hasHudChanged(a, c)).toBe(true);
    expect(hasHudChanged({}, a)).toBe(true);
  });
});

describe("gestureEngine processFrame integration", () => {
  test("processes dwell -> pinch -> hold -> move -> release -> lost hand", () => {
    const arScene = makeMockARScene();
    const onSceneChange = jest.fn();
    const engine = createGestureEngine(arScene, { onSceneChange });

    const pinchLm = makeFakeLandmarks({
      indexTip: { x: 0.5, y: 0.5, z: 0 },
      thumbTip: { x: 0.5, y: 0.5, z: 0 },
    });
    const pinchResult = {
      landmarks: [pinchLm],
      handedness: [[{ categoryName: "Right" }]],
    };

    let hud = {};
    for (let i = 0; i < 4; i++) {
      hud = engine.processFrame(pinchResult, 100 + i * 33, 100 + i * 33);
    }
    expect(hud.Right.pinch).toBe(true);
    expect(hud.Right.dragging).toBe(true);
    expect(arScene.anchorHLs.Right.visible).toBe(true);
    expect(engine.getTargetCube()).toBe(arScene.cubes[0]);

    // Hold > HOLD_MS (250ms) without moving enters 'move' mode
    hud = engine.processFrame(pinchResult, 500, 500);
    expect(hud.Right.mode).toBe("move");

    // Move block > 1 grid unit while in 'move' mode
    for (let step = 1; step <= 10; step++) {
      const movedLm = makeFakeLandmarks({
        indexTip: { x: 0.5 - step * 0.015, y: 0.5, z: 0 },
        thumbTip: { x: 0.5 - step * 0.015, y: 0.5, z: 0 },
      });
      engine.processFrame(
        { landmarks: [movedLm], handedness: [[{ categoryName: "Right" }]] },
        500 + step * 33,
        500 + step * 33
      );
    }

    // Release pinch across 3 frames (even with a fast jump, outlier recovery snaps!)
    const openLm = makeFakeLandmarks({
      indexTip: { x: 0.35, y: 0.35, z: 0 },
      thumbTip: { x: 0.5, y: 0.55, z: 0 },
    });
    for (let i = 1; i <= 4; i++) {
      hud = engine.processFrame(
        { landmarks: [openLm], handedness: [[{ categoryName: "Right" }]] },
        850 + i * 33,
        850 + i * 33
      );
    }
    expect(hud.Right.pinch).toBe(false);
    expect(hud.Right.dragging).toBe(false);
    expect(arScene.anchorHLs.Right.visible).toBe(false);
    expect(onSceneChange).toHaveBeenCalledTimes(1);

    // Lose hand for > MAX_LOST_FRAMES (15) prunes state
    for (let i = 0; i < 17; i++) {
      hud = engine.processFrame({ landmarks: [], handedness: [] }, 1050 + i * 33, 1050 + i * 33);
    }
    expect(hud.Right).toBeUndefined();
  });

  test("processes drag-spawn across grid units", () => {
    const arScene = makeMockARScene();
    const engine = createGestureEngine(arScene);

    const startLm = makeFakeLandmarks({
      indexTip: { x: 0.5, y: 0.5, z: 0 },
      thumbTip: { x: 0.5, y: 0.5, z: 0 },
    });
    for (let i = 0; i < 4; i++) {
      engine.processFrame(
        { landmarks: [startLm], handedness: [[{ categoryName: "Left" }]] },
        100 + i * 33,
        100 + i * 33
      );
    }

    for (let step = 1; step <= 14; step++) {
      const x = 0.5 - step * 0.015;
      const moveLm = makeFakeLandmarks({
        indexTip: { x, y: 0.5, z: 0 },
        thumbTip: { x, y: 0.5, z: 0 },
      });
      engine.processFrame(
        { landmarks: [moveLm], handedness: [[{ categoryName: "Left" }]] },
        200 + step * 33,
        200 + step * 33
      );
    }

    expect(arScene.spawnBlock).toHaveBeenCalled();
    expect(arScene.cubes.length).toBeGreaterThan(1);
  });
});

describe("skeletonRenderer", () => {
  test("draws bones, joints, and pinch line with color switching", () => {
    const strokeColors = [];
    const ctx = {
      beginPath: jest.fn(),
      moveTo: jest.fn(),
      lineTo: jest.fn(),
      arc: jest.fn(),
      fill: jest.fn(),
      stroke: jest.fn(() => {
        strokeColors.push(ctx.strokeStyle);
      }),
      strokeStyle: "",
      fillStyle: "",
      lineWidth: 1,
    };

    const lm = makeFakeLandmarks();
    drawSkeleton(ctx, lm, 1280, 720, "Left", true);
    expect(strokeColors).toContain("#e040fb");
    expect(strokeColors).toContain("#ff4444");

    strokeColors.length = 0;
    drawSkeleton(ctx, lm, 1280, 720, "Right", false);
    expect(strokeColors).toContain("#00e5ff");
    expect(strokeColors).toContain("#44ff44");
  });
});

describe("handTracker", () => {
  test("throws friendly error when mediaDevices is unavailable", async () => {
    const actualInit = jest.requireActual("./vision/handTracker").initHandTracker;
    const origMediaDevices = navigator.mediaDevices;
    Object.defineProperty(navigator, "mediaDevices", {
      value: undefined,
      configurable: true,
    });

    const videoEl = document.createElement("video");
    await expect(actualInit(videoEl)).rejects.toThrow(/not supported/i);

    Object.defineProperty(navigator, "mediaDevices", {
      value: origMediaDevices,
      configurable: true,
    });
  });

  test("rejects with AbortError when signal is already aborted", async () => {
    const actualInit = jest.requireActual("./vision/handTracker").initHandTracker;
    const origMediaDevices = navigator.mediaDevices;
    Object.defineProperty(navigator, "mediaDevices", {
      value: { getUserMedia: jest.fn() },
      configurable: true,
    });

    const controller = new AbortController();
    controller.abort();
    const videoEl = document.createElement("video");

    await expect(actualInit(videoEl, { signal: controller.signal })).rejects.toMatchObject({
      name: "AbortError",
    });

    Object.defineProperty(navigator, "mediaDevices", {
      value: origMediaDevices,
      configurable: true,
    });
  });
});

describe("App component & ErrorBoundary", () => {
  let mockScene;

  beforeEach(() => {
    jest.clearAllMocks();
    mockScene = makeMockARScene();
    createARScene.mockImplementation(() => mockScene);
  });

  test("renders HUD header, block count, controls, and loading state", () => {
    initHandTracker.mockImplementation(() => new Promise(() => {}));

    render(<App />);

    expect(screen.getByText(/HandAR Blocks v2\.0/i)).toBeInTheDocument();
    expect(screen.getByText(/1 block/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Undo/i })).toBeDisabled();
    expect(screen.getByRole("button", { name: /Reset/i })).toBeInTheDocument();
    expect(screen.getByText(/No hands detected/i)).toBeInTheDocument();
    expect(screen.getByText(/Loading hand tracking model/i)).toBeInTheDocument();
  });

  test("Reset and Re-center buttons call arScene methods and palette updates selection", () => {
    initHandTracker.mockImplementation(() => new Promise(() => {}));
    render(<App />);

    fireEvent.click(screen.getByRole("button", { name: /Re-center/i }));
    expect(mockScene.recenter).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole("button", { name: /Reset/i }));
    expect(mockScene.resetScene).toHaveBeenCalledTimes(1);

    const goldBtn = screen.getByRole("button", { name: /Color Gold/i });
    fireEvent.click(goldBtn);
    expect(goldBtn).toHaveAttribute("aria-pressed", "true");
  });

  test("renders error state and retries initialization on click", async () => {
    initHandTracker
      .mockRejectedValueOnce(new Error("Camera permission was denied."))
      .mockImplementationOnce(() => new Promise(() => {}));

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/Camera or Tracking Unavailable/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Camera permission was denied\./i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Retry/i }));

    await waitFor(() => {
      expect(initHandTracker).toHaveBeenCalledTimes(2);
    });
  });

  test("ErrorBoundary catches render errors and shows recovery UI", () => {
    const spy = jest.spyOn(console, "error").mockImplementation(() => {});
    const Boom = () => {
      throw new Error("WebGL context lost");
    };

    render(
      <ErrorBoundary>
        <Boom />
      </ErrorBoundary>
    );

    expect(screen.getByText(/Something went wrong/i)).toBeInTheDocument();
    expect(screen.getByText(/WebGL context lost/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Reload App/i })).toBeInTheDocument();

    spy.mockRestore();
  });
});
