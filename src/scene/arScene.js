import * as THREE from "three";
import { BLOCK_COLORS, GESTURE_CONFIG, HAND_COLORS } from "../constants/handConfig";

/**
 * Create and manage the Three.js AR overlay scene, lighting, shared geometries/materials,
 * per-hand highlights, raycast/plane projection helpers, and disposal lifecycle.
 */
export function createARScene(container) {
  const scene = new THREE.Scene();
  const sgroup = new THREE.Group();
  scene.add(sgroup);

  const initialW = container.clientWidth || 1280;
  const initialH = container.clientHeight || 720;

  const camera = new THREE.PerspectiveCamera(75, initialW / initialH, 0.1, 1000);
  camera.position.z = 5;

  const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(initialW, initialH, false);
  renderer.domElement.className = "ar-webgl";
  container.appendChild(renderer.domElement);

  // Lighting for 3D depth perception
  const ambientLight = new THREE.AmbientLight(0xffffff, 0.7);
  const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
  keyLight.position.set(4, 8, 10);
  const fillLight = new THREE.DirectionalLight(0x88ccff, 0.35);
  fillLight.position.set(-5, -3, 6);
  scene.add(ambientLight, keyLight, fillLight);

  // Shared geometries & materials
  const boxGeo = new THREE.BoxGeometry(1, 1, 1);
  const edgesGeo = new THREE.EdgesGeometry(boxGeo);
  const edgesMat = new THREE.LineBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.72,
  });

  const blockMaterials = {};
  const getBlockMaterial = (variant) => {
    const key = BLOCK_COLORS[variant] !== undefined ? variant : "Right";
    if (!blockMaterials[key]) {
      blockMaterials[key] = new THREE.MeshStandardMaterial({
        color: BLOCK_COLORS[key],
        transparent: true,
        opacity: 0.88,
        roughness: 0.35,
        metalness: 0.1,
      });
    }
    return { key, material: blockMaterials[key] };
  };

  const cubes = [];

  const spawnBlock = (variant, localPos) => {
    const { key, material } = getBlockMaterial(variant);
    const mesh = new THREE.Mesh(boxGeo, material);
    mesh.userData.colorKey = key;
    if (localPos) mesh.position.copy(localPos);

    const edges = new THREE.LineSegments(edgesGeo, edgesMat);
    edges.scale.setScalar(1.005);
    mesh.add(edges);

    sgroup.add(mesh);
    cubes.push(mesh);
    return mesh;
  };

  // Starter block at origin
  spawnBlock("Starter");

  // Per-hand pinch indicators (world space)
  const pinchGeo = new THREE.SphereGeometry(0.08, 16, 16);
  const pinchMaterials = {
    Left: new THREE.MeshBasicMaterial({ color: HAND_COLORS.Left.hex }),
    Right: new THREE.MeshBasicMaterial({ color: HAND_COLORS.Right.hex }),
  };
  const pinchIndicators = {};
  ["Left", "Right"].forEach((hand) => {
    const dot = new THREE.Mesh(pinchGeo, pinchMaterials[hand]);
    dot.visible = false;
    scene.add(dot);
    pinchIndicators[hand] = dot;
  });

  // Per-hand anchor highlights parented inside sgroup
  const anchorMaterials = {
    Left: new THREE.LineBasicMaterial({ color: 0xffff00, transparent: true, opacity: 0.95 }),
    Right: new THREE.LineBasicMaterial({ color: 0xffe066, transparent: true, opacity: 0.95 }),
  };
  const anchorHLs = {};
  ["Left", "Right"].forEach((hand) => {
    const hl = new THREE.LineSegments(edgesGeo, anchorMaterials[hand]);
    hl.scale.setScalar(1.12);
    hl.visible = false;
    sgroup.add(hl);
    anchorHLs[hand] = hl;
  });

  // Hover highlight parented inside sgroup
  const hoverMat = new THREE.LineBasicMaterial({
    color: 0x00ffff,
    transparent: true,
    opacity: 0.75,
  });
  const hoverHL = new THREE.LineSegments(edgesGeo, hoverMat);
  hoverHL.scale.setScalar(1.09);
  hoverHL.visible = false;
  sgroup.add(hoverHL);

  // Rotation indicator around scene origin
  const rotationMat = new THREE.LineBasicMaterial({
    color: 0xffffff,
    transparent: true,
    opacity: 0.35,
  });
  const rotationHL = new THREE.LineSegments(edgesGeo, rotationMat);
  rotationHL.scale.setScalar(1.22);
  rotationHL.visible = false;
  scene.add(rotationHL);

  // Raycaster & reusable projection temporaries
  const raycaster = new THREE.Raycaster();
  const _ndc = new THREE.Vector2();
  const _dragPlane = new THREE.Plane();
  const _camForward = new THREE.Vector3();
  const _cubeWorldPos = new THREE.Vector3();

  let worldHeight = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) * camera.position.z;
  let worldWidth = worldHeight * camera.aspect;

  const resize = () => {
    const w = container.clientWidth;
    const h = container.clientHeight;
    if (!w || !h) return;
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    worldHeight = 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2) * camera.position.z;
    worldWidth = worldHeight * camera.aspect;
    renderer.setSize(w, h, false);
  };

  let resizeObserver = null;
  if (typeof ResizeObserver !== "undefined") {
    resizeObserver = new ResizeObserver(resize);
    resizeObserver.observe(container);
  } else {
    window.addEventListener("resize", resize);
  }

  const toNDC = (normPos) => {
    _ndc.set((1 - normPos.x) * 2 - 1, -(normPos.y * 2 - 1));
    return _ndc;
  };

  /**
   * Map normalized mirrored MediaPipe coordinates [0..1] to the z=0 world plane.
   */
  const toWorld = (pos, target = new THREE.Vector3()) => {
    return target.set(
      (1 - pos.x - 0.5) * worldWidth,
      -(pos.y - 0.5) * worldHeight,
      0
    );
  };

  /**
   * Raycast from camera through mirrored normalized coordinates onto cubes.
   * Falls back to ray-proximity check within SEL_RADIUS so thin edges are forgiving.
   */
  const raycastCube = (normPos) => {
    sgroup.updateMatrixWorld();
    raycaster.setFromCamera(toNDC(normPos), camera);

    const hits = raycaster.intersectObjects(cubes, false);
    if (hits.length > 0) {
      return hits[0].object;
    }

    let closest = null;
    let minRayDist = Infinity;
    for (let i = 0; i < cubes.length; i++) {
      const c = cubes[i];
      c.getWorldPosition(_cubeWorldPos);
      const d = raycaster.ray.distanceToPoint(_cubeWorldPos);
      if (d < GESTURE_CONFIG.SEL_RADIUS * 0.75 && d < minRayDist) {
        minRayDist = d;
        closest = c;
      }
    }
    return closest;
  };

  /**
   * Intersect camera ray through mirrored normalized coordinates with a camera-facing
   * plane passing through `planePointWorld`.
   */
  const projectToPlane = (normPos, planePointWorld, target = new THREE.Vector3()) => {
    raycaster.setFromCamera(toNDC(normPos), camera);
    camera.getWorldDirection(_camForward);
    _dragPlane.setFromNormalAndCoplanarPoint(_camForward, planePointWorld);
    const hit = raycaster.ray.intersectPlane(_dragPlane, target);
    if (!hit) {
      return toWorld(normPos, target);
    }
    return target;
  };

  const undoLastBlock = () => {
    if (cubes.length <= 1) return cubes.length;
    const removed = cubes.pop();
    sgroup.remove(removed);
    return cubes.length;
  };

  const removeBlock = (cube) => {
    if (!cube || cube === cubes[0]) return cubes.length;
    const idx = cubes.indexOf(cube);
    if (idx === -1) return cubes.length;
    cubes.splice(idx, 1);
    sgroup.remove(cube);
    return cubes.length;
  };

  const resetScene = () => {
    while (cubes.length > 1) {
      const removed = cubes.pop();
      sgroup.remove(removed);
    }
    if (cubes[0]) {
      cubes[0].position.set(0, 0, 0);
    }
    sgroup.rotation.set(0, 0, 0);
    Object.values(anchorHLs).forEach((hl) => {
      hl.visible = false;
    });
    Object.values(pinchIndicators).forEach((dot) => {
      dot.visible = false;
    });
    hoverHL.visible = false;
    rotationHL.visible = false;
    return cubes.length;
  };

  const recenter = () => {
    sgroup.rotation.set(0, 0, 0);
  };

  const serialize = () => ({
    rotationY: sgroup.rotation.y,
    blocks: cubes.map((c, idx) => ({
      x: c.position.x,
      y: c.position.y,
      z: c.position.z,
      colorKey: c.userData.colorKey || (idx === 0 ? "Starter" : "Right"),
    })),
  });

  const hydrate = (data) => {
    if (!data || !Array.isArray(data.blocks) || data.blocks.length === 0) {
      return cubes.length;
    }
    resetScene();
    const first = data.blocks[0];
    if (cubes[0] && first) {
      cubes[0].position.set(Number(first.x) || 0, Number(first.y) || 0, Number(first.z) || 0);
    }
    const pos = new THREE.Vector3();
    for (let i = 1; i < data.blocks.length; i++) {
      const b = data.blocks[i];
      pos.set(Number(b.x) || 0, Number(b.y) || 0, Number(b.z) || 0);
      spawnBlock(b.colorKey || "Right", pos);
    }
    if (typeof data.rotationY === "number" && Number.isFinite(data.rotationY)) {
      sgroup.rotation.y = data.rotationY;
    }
    return cubes.length;
  };

  const render = () => {
    renderer.render(scene, camera);
  };

  const dispose = () => {
    if (resizeObserver) {
      resizeObserver.disconnect();
    } else {
      window.removeEventListener("resize", resize);
    }

    boxGeo.dispose();
    edgesGeo.dispose();
    edgesMat.dispose();
    Object.values(blockMaterials).forEach((m) => m.dispose());

    pinchGeo.dispose();
    Object.values(pinchMaterials).forEach((m) => m.dispose());

    Object.values(anchorMaterials).forEach((m) => m.dispose());
    hoverMat.dispose();
    rotationMat.dispose();

    renderer.dispose();
    if (renderer.domElement.parentNode === container) {
      container.removeChild(renderer.domElement);
    }
  };

  return {
    scene,
    sgroup,
    camera,
    renderer,
    cubes,
    pinchIndicators,
    anchorHLs,
    hoverHL,
    rotationHL,
    spawnBlock,
    toWorld,
    raycastCube,
    projectToPlane,
    undoLastBlock,
    removeBlock,
    resetScene,
    recenter,
    serialize,
    hydrate,
    resize,
    render,
    dispose,
  };
}
