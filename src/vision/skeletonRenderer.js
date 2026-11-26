import { HAND_COLORS, HAND_CONNECTIONS, JOINT_GROUPS } from "../constants/handConfig";

/**
 * Render the 2D hand skeleton overlay onto a transparent canvas.
 * The underlying <video> element displays the camera feed directly.
 */
export function drawSkeleton(ctx, lm, width, height, handedness, isPinching) {
  const baseColor = HAND_COLORS[handedness]?.css || "#00e5ff";

  // Draw bone connections
  ctx.strokeStyle = baseColor;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < HAND_CONNECTIONS.length; i++) {
    const [a, b] = HAND_CONNECTIONS[i];
    ctx.moveTo((1 - lm[a].x) * width, lm[a].y * height);
    ctx.lineTo((1 - lm[b].x) * width, lm[b].y * height);
  }
  ctx.stroke();

  // Draw finger joints grouped by color
  for (let g = 0; g < JOINT_GROUPS.length; g++) {
    const group = JOINT_GROUPS[g];
    ctx.fillStyle = group.color;
    for (let j = 0; j < group.indices.length; j++) {
      const idx = group.indices[j];
      const lp = lm[idx];
      ctx.beginPath();
      ctx.arc((1 - lp.x) * width, lp.y * height, idx === 0 ? 6 : 4, 0, 2 * Math.PI);
      ctx.fill();
    }
  }

  // Pinch indicator line (index tip <-> thumb tip)
  const it = lm[8];
  const th = lm[4];
  ctx.strokeStyle = isPinching ? "#ff4444" : "#44ff44";
  ctx.lineWidth = isPinching ? 4 : 2;
  ctx.beginPath();
  ctx.moveTo((1 - it.x) * width, it.y * height);
  ctx.lineTo((1 - th.x) * width, th.y * height);
  ctx.stroke();
}

