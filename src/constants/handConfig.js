// MediaPipe HandLandmarker standard 21-point skeleton connections
export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],         // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],         // Index
  [0, 9], [9, 10], [10, 11], [11, 12],    // Middle
  [0, 13], [13, 14], [14, 15], [15, 16],  // Ring
  [0, 17], [17, 18], [18, 19], [19, 20],  // Pinky
  [5, 9], [9, 13], [13, 17],              // Palm
];

export const FINGER_COLORS = {
  thumb:  "#ff4d6d",
  index:  "#00f5d4",
  middle: "#fee440",
  ring:   "#a9def9",
  pinky:  "#e4c1f9",
};

export const JOINT_GROUPS = [
  { name: "thumb",  indices: [1, 2, 3, 4],     color: FINGER_COLORS.thumb },
  { name: "index",  indices: [5, 6, 7, 8],     color: FINGER_COLORS.index },
  { name: "middle", indices: [9, 10, 11, 12],  color: FINGER_COLORS.middle },
  { name: "ring",   indices: [13, 14, 15, 16], color: FINGER_COLORS.ring },
  { name: "pinky",  indices: [17, 18, 19, 20], color: FINGER_COLORS.pinky },
  { name: "wrist",  indices: [0],              color: "#ffffff" },
];

export const HAND_COLORS = {
  Left:  { css: "#e040fb", hex: 0xe040fb },
  Right: { css: "#00e5ff", hex: 0x00e5ff },
};

export const BLOCK_COLORS = {
  Starter: 0x00ff88,
  Left:    0xe040fb,
  Right:   0x0088ff,
  mint:    0x00ff88,
  cyan:    0x00e5ff,
  magenta: 0xe040fb,
  gold:    0xfee440,
  coral:   0xff4d6d,
};

export const PALETTE_COLORS = [
  { id: "auto",    label: "Auto",    css: "linear-gradient(135deg, #e040fb, #0088ff)" },
  { id: "mint",    label: "Mint",    css: "#00ff88" },
  { id: "cyan",    label: "Cyan",    css: "#00e5ff" },
  { id: "magenta", label: "Magenta", css: "#e040fb" },
  { id: "gold",    label: "Gold",    css: "#fee440" },
  { id: "coral",   label: "Coral",   css: "#ff4d6d" },
];

export const GESTURE_CONFIG = {
  PINCH_START: 0.055,
  PINCH_STOP: 0.075,
  REF_SIZE: 0.18,
  SEL_RADIUS: 1.2,
  GRID: 1,
  DWELL: 3,
  SMOOTH_GEN: 0.35,
  SMOOTH_TIP: 0.25,
  MAX_VEL: 0.12,
  PINCH_FRAMES: 2,
  PINCH_CD: 120,
  HOLD_MS: 250,
  DEAD_ZONE_MV: 0.08,
  OPEN_THRESH: 0.11,
  FLICK_VEL_SMOOTH: 0.65,
  FLICK_THRESHOLD: 0.12,
  FLICK_SENSITIVITY: 1.4,
  FLICK_DECAY: 0.70,
  FLICK_SNAP_BOOST: 15,
  MAX_LOST_FRAMES: 15,
};

export const MEDIAPIPE_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.32/wasm";

export const HAND_LANDMARKER_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

