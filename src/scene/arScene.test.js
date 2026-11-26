import * as THREE from "three";
import { createARScene } from "./arScene";

jest.mock("three", () => {
  const actual = jest.requireActual("three");
  return {
    ...actual,
    WebGLRenderer: jest.fn(),
  };
});

describe("arScene", () => {
  let container;

  beforeEach(() => {
    THREE.WebGLRenderer.mockImplementation(() => ({
      domElement: document.createElement("canvas"),
      setPixelRatio: jest.fn(),
      setSize: jest.fn(),
      render: jest.fn(),
      dispose: jest.fn(),
    }));
    container = document.createElement("div");
    Object.defineProperty(container, "clientWidth", { value: 1280, configurable: true });
    Object.defineProperty(container, "clientHeight", { value: 720, configurable: true });
  });

  test("spawns, undoes, removes with starter protection, recenters, and resets", () => {
    const ar = createARScene(container);
    expect(ar.cubes).toHaveLength(1);
    expect(container.querySelector("canvas.ar-webgl")).not.toBeNull();

    const starter = ar.cubes[0];
    // Starter block cannot be removed
    expect(ar.removeBlock(starter)).toBe(1);

    const b1 = ar.spawnBlock("mint", new THREE.Vector3(1, 0, 0));
    const b2 = ar.spawnBlock("gold", new THREE.Vector3(2, 0, 0));
    expect(ar.cubes).toHaveLength(3);
    expect(b1.userData.colorKey).toBe("mint");

    expect(ar.removeBlock(b1)).toBe(2);
    expect(ar.cubes).not.toContain(b1);

    expect(ar.undoLastBlock()).toBe(1);
    expect(ar.cubes).not.toContain(b2);

    ar.sgroup.rotation.y = 1.25;
    ar.recenter();
    expect(ar.sgroup.rotation.y).toBe(0);

    ar.spawnBlock("coral", new THREE.Vector3(0, 1, 0));
    ar.sgroup.rotation.y = 0.8;
    expect(ar.resetScene()).toBe(1);
    expect(ar.sgroup.rotation.y).toBe(0);

    ar.dispose();
    expect(ar.renderer.dispose).toHaveBeenCalledTimes(1);
    expect(container.querySelector("canvas.ar-webgl")).toBeNull();
  });

  test("serializes and hydrates blocks and rotation", () => {
    const ar = createARScene(container);
    ar.spawnBlock("cyan", new THREE.Vector3(1, 2, -1));
    ar.sgroup.rotation.y = 0.75;

    const snapshot = ar.serialize();
    expect(snapshot.rotationY).toBeCloseTo(0.75, 5);
    expect(snapshot.blocks).toHaveLength(2);
    expect(snapshot.blocks[1]).toEqual({ x: 1, y: 2, z: -1, colorKey: "cyan" });

    const ar2 = createARScene(container);
    expect(ar2.hydrate(snapshot)).toBe(2);
    expect(ar2.sgroup.rotation.y).toBeCloseTo(0.75, 5);
    expect(ar2.cubes[1].position.toArray()).toEqual([1, 2, -1]);
    expect(ar2.cubes[1].userData.colorKey).toBe("cyan");

    ar.dispose();
    ar2.dispose();
  });
});
