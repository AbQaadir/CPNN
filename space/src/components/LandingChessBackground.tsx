import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { Reflector } from "three/examples/jsm/objects/Reflector.js";
import {
  buildStauntonPiece,
  createStauntonGeometrySet,
  disposeStauntonGeometrySet,
  getSideRestHeight,
  type PieceType,
} from "./chess3d/stauntonGeometry";

interface LandingChessBackgroundProps {
  /** Optional pause toggle for the 3D background animation loop */
  paused?: boolean;
}

type PieceColor = "white" |"black";

interface StandingAnchorSpec {
  type: PieceType;
  color: PieceColor;
  col: number;
  row: number;
  facing?: number;
}

interface FallingPieceSlot {
  type: PieceType;
  color: PieceColor;
  /** Spawn point high above/beside the board for gentle slow-motion toss arc */
  spawnPos: [number, number, number];
  /** Landing target (x, z) in boardGroup coordinates (spaced clear of standing anchors!) */
  landXZ: [number, number];
  /** Gentle post-impact lateral slide vector */
  slideXZ: [number, number];
  /** Initial mid-air orientation */
  initRot: [number, number, number];
  /** Angular velocity (rad/s) during slow-motion fall */
  tumbleVel: [number, number, number];
  /** Side resting orientation (lies cleanly on its side on the board) */
  restRotY: number;
  restSideSign: 1 | -1;
  /** Timing parameters (seconds) */
  fallDur: number;
  bounceH1: number;
  bounceH2: number;
  restDur: number;
  fadeDur: number;
  phaseOffset: number;
  scale: number;
  desktopOnly?: boolean;
}

const TILE_SIZE = 1.04;
const BOUNCE1_DUR = 0.85;
const BOUNCE2_DUR = 0.5;
const SETTLE_DUR = 0.3;
const TOTAL_BOUNCE_DUR = BOUNCE1_DUR + BOUNCE2_DUR + SETTLE_DUR;
const INITIAL_TIME_OFFSET = 4.2; // Pre-warm so pieces are already falling gracefully on load!

function boardPos(col: number, row: number, y = 0.02): THREE.Vector3 {
  return new THREE.Vector3((col - 3.5) * TILE_SIZE, y, (row - 3.5) * TILE_SIZE);
}

function easeOutCubic(t: number): number {
  return 1 - Math.pow(1 - t, 3);
}

function easeOutQuad(t: number): number {
  return 1 - (1 - t) * (1 - t);
}

function lerpAngle(a: number, b: number, t: number): number {
  const diff = ((b - a + Math.PI * 3) % (Math.PI * 2)) - Math.PI;
  return a + diff * t;
}

/** Generates a subtle procedural stone/matte micro-grain roughness map in memory */
function createMicroGrainTexture(lightTile: boolean): THREE.CanvasTexture {
  const cv = document.createElement("canvas");
  cv.width = 256;
  cv.height = 256;
  const ctx = cv.getContext("2d");
  if (ctx) {
    ctx.fillStyle = lightTile ? "#7a7a7a" : "#626262";
    ctx.fillRect(0, 0, 256, 256);
    for (let i = 0; i < 360; i++) {
      const x = (i * 97) % 256;
      const y = (i * 53) % 256;
      const alpha = lightTile ? 0.05 : 0.04;
      ctx.fillStyle = i % 2 === 0 ? `rgba(255,255,255,${alpha})` : `rgba(0,0,0,${alpha})`;
      ctx.beginPath();
      ctx.arc(x, y, 5 + (i % 16), 0, Math.PI * 2);
      ctx.fill();
    }
  }
  const tex = new THREE.CanvasTexture(cv);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 2);
  return tex;
}

/** Generates a soft neutral white dust-mote glow sprite */
function createSoftDustTexture(): THREE.CanvasTexture {
  const cv = document.createElement("canvas");
  cv.width = 64;
  cv.height = 64;
  const ctx = cv.getContext("2d");
  if (ctx) {
    const grad = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
    grad.addColorStop(0,"rgba(255, 255, 255, 1.0)");
    grad.addColorStop(0.35,"rgba(235, 240, 248, 0.42)");
    grad.addColorStop(1,"rgba(235, 240, 248, 0.0)");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, 64, 64);
  }
  return new THREE.CanvasTexture(cv);
}

// Serene stationary Black & White royal pillars (ZERO sliding moves!)
const STANDING_ANCHORS: StandingAnchorSpec[] = [
  // Foreground standing White King & White Bishop (directly echoing the chiaroscuro still-life photo!)
  { type: "k", color: "white", col: 5, row: 5 },
  { type: "b", color: "white", col: 4, row: 5 },
  { type: "p", color: "white", col: 3, row: 6 },
  // Serene standing Black royal anchors on the back rank
  { type: "k", color: "black", col: 5, row: 1 },
  { type: "q", color: "black", col: 6, row: 2 },
  { type: "r", color: "black", col: 2, row: 1 },
];

// 7 evenly staggered slow-motion falling / gently tossed Black & White chess pieces
// With fallDur (~4.2s) = 50% of total cycle (~8.4s), 3-4 pieces are ALWAYS visibly tumbling mid-air!
const FALLING_SLOTS: FallingPieceSlot[] = [
  // 1. White Knight gently tossed from upper-center, tumbling onto mid-left dark squares
  {
    type: "n",
    color: "white",
    spawnPos: [-0.9, 4.9, -0.5],
    landXZ: [-0.55, 0.65],
    slideXZ: [0.28, 0.2],
    initRot: [0.35, -0.6, 0.45],
    tumbleVel: [0.38, 0.5, 0.58],
    restRotY: 0.4,
    restSideSign: 1,
    fallDur: 4.3,
    bounceH1: 0.65,
    bounceH2: 0.18,
    restDur: 1.6,
    fadeDur: 0.85,
    phaseOffset: 0.0,
    scale: 1.06,
  },
  // 2. White Rook dropping inverted in slow motion on the right (echoing chiaroscuro reference!)
  {
    type: "r",
    color: "white",
    spawnPos: [3.6, 4.8, -1.3],
    landXZ: [2.75, -0.45],
    slideXZ: [-0.25, 0.22],
    initRot: [0.42, 0.2, 2.75],
    tumbleVel: [-0.32, -0.42, 0.48],
    restRotY: -0.75,
    restSideSign: -1,
    fallDur: 4.2,
    bounceH1: 0.6,
    bounceH2: 0.16,
    restDur: 1.7,
    fadeDur: 0.85,
    phaseOffset: 1.2,
    scale: 1.02,
  },
  // 3. Black Queen gracefully arcing down toward mid-left
  {
    type: "q",
    color: "black",
    spawnPos: [-0.2, 5.0, -2.0],
    landXZ: [-1.15, -0.35],
    slideXZ: [-0.22, 0.28],
    initRot: [-0.3, 0.5, -0.4],
    tumbleVel: [0.34, 0.44, -0.52],
    restRotY: 1.1,
    restSideSign: -1,
    fallDur: 4.4,
    bounceH1: 0.68,
    bounceH2: 0.19,
    restDur: 1.5,
    fadeDur: 0.85,
    phaseOffset: 2.4,
    scale: 1.02,
  },
  // 4. White Pawn gently tossed onto right-foreground beside standing White King
  {
    type: "p",
    color: "white",
    spawnPos: [4.2, 4.6, 0.9],
    landXZ: [2.75, 1.75],
    slideXZ: [-0.32, 0.18],
    initRot: [0.4, 0.1, -0.65],
    tumbleVel: [0.45, -0.38, -0.64],
    restRotY: 0.55,
    restSideSign: -1,
    fallDur: 4.1,
    bounceH1: 0.56,
    bounceH2: 0.15,
    restDur: 1.8,
    fadeDur: 0.85,
    phaseOffset: 3.6,
    scale: 1.0,
  },
  // 5. Black Knight gently tumbling into upper-right quadrant
  {
    type: "n",
    color: "black",
    spawnPos: [3.9, 5.0, -2.1],
    landXZ: [2.95, -1.75],
    slideXZ: [-0.28, 0.22],
    initRot: [0.25, 0.9, 0.55],
    tumbleVel: [-0.36, 0.55, 0.46],
    restRotY: -1.15,
    restSideSign: 1,
    fallDur: 4.3,
    bounceH1: 0.64,
    bounceH2: 0.17,
    restDur: 1.6,
    fadeDur: 0.85,
    phaseOffset: 4.8,
    scale: 1.04,
    desktopOnly: true,
  },
  // 6. Black Pawn cascading down near foreground-center
  {
    type: "p",
    color: "black",
    spawnPos: [-0.7, 4.6, 1.9],
    landXZ: [0.05, 2.35],
    slideXZ: [0.3, 0.14],
    initRot: [-0.45, 0.3, 0.7],
    tumbleVel: [0.48, 0.42, 0.62],
    restRotY: -0.4,
    restSideSign: 1,
    fallDur: 4.15,
    bounceH1: 0.54,
    bounceH2: 0.15,
    restDur: 1.75,
    fadeDur: 0.85,
    phaseOffset: 6.0,
    scale: 0.98,
    desktopOnly: true,
  },
  // 7. White Bishop falling in serene slow motion toward center-back
  {
    type: "b",
    color: "white",
    spawnPos: [1.5, 5.1, -2.5],
    landXZ: [0.75, -2.05],
    slideXZ: [-0.2, 0.24],
    initRot: [0.2, -0.4, 0.35],
    tumbleVel: [0.3, -0.46, 0.44],
    restRotY: 0.85,
    restSideSign: 1,
    fallDur: 4.35,
    bounceH1: 0.62,
    bounceH2: 0.16,
    restDur: 1.55,
    fadeDur: 0.85,
    phaseOffset: 7.2,
    scale: 1.0,
    desktopOnly: true,
  },
];

const LandingChessBackground: React.FC<LandingChessBackgroundProps> = ({ paused = false }) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [ready, setReady] = useState(false);
  const [failed, setFailed] = useState(false);
  const pausedRef = useRef(paused);
  pausedRef.current = paused;

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const prefersReducedMotion =
      typeof window !== "undefined" &&
      window.matchMedia?.("(prefers-reduced-motion: reduce)")?.matches;

    const isMobile = () => window.innerWidth < 768;
    const mobileInitial = isMobile();

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: "high-performance",
      });
    } catch {
      setFailed(true);
      return;
    }

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, mobileInitial ? 1.25 : 2));
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.12;
    if (!mobileInitial) {
      renderer.shadowMap.enabled = true;
      renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    }

    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x05070c, mobileInitial ? 0.032 : 0.035);

    // Neutral Studio Environment Map (RoomEnvironment IBL for natural glossy porcelain & piano-black speculars!)
    const pmrem = new THREE.PMREMGenerator(renderer);
    const roomEnv = new RoomEnvironment();
    const envRT = pmrem.fromScene(roomEnv, 0.04);
    scene.environment = envRT.texture;
    roomEnv.dispose();
    pmrem.dispose();

    const camera = new THREE.PerspectiveCamera(mobileInitial ? 38 : 34, width / height, 0.1, 80);

    // Pure Neutral Monochrome Chiaroscuro Lighting (Zero green/teal tint on white pieces!)
    const hemi = new THREE.HemisphereLight(0xf1f5f9, 0x07090f, 0.45);
    scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xffffff, 2.45);
    keyLight.position.set(5.4, 11.8, 6.2);
    if (!mobileInitial) {
      keyLight.castShadow = true;
      keyLight.shadow.mapSize.set(1024, 1024);
      keyLight.shadow.camera.near = 2;
      keyLight.shadow.camera.far = 28;
      keyLight.shadow.camera.left = -7;
      keyLight.shadow.camera.right = 7;
      keyLight.shadow.camera.top = 7;
      keyLight.shadow.camera.bottom = -7;
      keyLight.shadow.bias = -0.0005;
    }
    scene.add(keyLight);

    // Crisp pure-white chiaroscuro back-rim light separating glossy black & white silhouettes cleanly!
    const rimLight = new THREE.DirectionalLight(0xf4f7ff, 2.2);
    rimLight.position.set(-7.2, 7.5, -6.8);
    scene.add(rimLight);

    // Soft neutral fill from lower-front-right so piano-black curves stay dimensional
    const fillLight = new THREE.PointLight(0xeef2f7, 0.65, 22);
    fillLight.position.set(4.5, 2.4, 5.2);
    scene.add(fillLight);

    // Master World Stage Group (asymmetric hero framing toward right/lower-right)
    const worldGroup = new THREE.Group();
    worldGroup.position.set(mobileInitial ? 0.35 : 1.75, mobileInitial ? -2.05 : -1.55, 0);
    worldGroup.rotation.y = mobileInitial ? -0.28 : -0.36;
    scene.add(worldGroup);

    const darkGrainTex = createMicroGrainTexture(false);
    const lightGrainTex = createMicroGrainTexture(true);
    const dustTex = createSoftDustTexture();

    const disposableGeos: THREE.BufferGeometry[] = [];
    const disposableMats: THREE.Material[] = [];

    // Pure Porcelain-White & Mirror Piano-Black Material Factories (ZERO metallic silver tint!)
    const createPieceMaterial = (color: PieceColor, transparent: boolean) => {
      const mat =
        color === "white"
          ? new THREE.MeshPhysicalMaterial({
              color: 0xf8f9fb,
              metalness: 0.02,
              roughness: 0.13,
              clearcoat: 0.96,
              clearcoatRoughness: 0.07,
              envMapIntensity: 0.95,
              transparent,
              opacity: 1,
            })
          : new THREE.MeshPhysicalMaterial({
              color: 0x0b0e15,
              metalness: 0.06,
              roughness: 0.09,
              clearcoat: 1.0,
              clearcoatRoughness: 0.05,
              envMapIntensity: 1.45,
              transparent,
              opacity: 1,
            });
      disposableMats.push(mat);
      return mat;
    };

    const whiteSolidMat = createPieceMaterial("white", false);
    const blackSolidMat = createPieceMaterial("black", false);

    // === 1. MONOCHROME REFLECTIVE 3D CHESSBOARD ===
    const boardGroup = new THREE.Group();
    worldGroup.add(boardGroup);

    const gridSpan = TILE_SIZE * 8;
    const plinthSize = gridSpan + 0.84;

    const plinthGeo = new THREE.BoxGeometry(plinthSize, 0.34, plinthSize);
    const plinthMat = new THREE.MeshPhysicalMaterial({
      color: 0x06080d,
      metalness: 0.15,
      roughness: 0.24,
      clearcoat: 0.85,
      clearcoatRoughness: 0.14,
      envMapIntensity: 0.9,
    });
    disposableGeos.push(plinthGeo);
    disposableMats.push(plinthMat);
    const plinth = new THREE.Mesh(plinthGeo, plinthMat);
    plinth.position.y = -0.19;
    plinth.receiveShadow = true;
    boardGroup.add(plinth);

    // Subtle matte-graphite hairline frame around the 8x8 playing field
    const trimMat = new THREE.MeshStandardMaterial({
      color: 0x4b5563,
      metalness: 0.35,
      roughness: 0.35,
    });
    disposableMats.push(trimMat);
    const trimLen = gridSpan + 0.1;
    const trimGeoH = new THREE.BoxGeometry(trimLen, 0.03, 0.04);
    const trimGeoV = new THREE.BoxGeometry(0.04, 0.03, trimLen);
    disposableGeos.push(trimGeoH, trimGeoV);
    const edgeOffset = gridSpan / 2 + 0.035;
    const tN = new THREE.Mesh(trimGeoH, trimMat);
    tN.position.set(0, 0.02, -edgeOffset);
    const tS = new THREE.Mesh(trimGeoH, trimMat);
    tS.position.set(0, 0.02, edgeOffset);
    const tW = new THREE.Mesh(trimGeoV, trimMat);
    tW.position.set(-edgeOffset, 0.02, 0);
    const tE = new THREE.Mesh(trimGeoV, trimMat);
    tE.position.set(edgeOffset, 0.02, 0);
    boardGroup.add(tN, tS, tW, tE);

    // Desktop real-time planar Reflector beneath translucent glazed dark monochrome tiles
    let reflector: Reflector | null = null;
    if (!mobileInitial) {
      const reflGeo = new THREE.PlaneGeometry(gridSpan - 0.04, gridSpan - 0.04);
      disposableGeos.push(reflGeo);
      reflector = new Reflector(reflGeo, {
        clipBias: 0.004,
        textureWidth: 512,
        textureHeight: 512,
        color: 0x474e5c,
      });
      reflector.rotation.x = -Math.PI / 2;
      reflector.position.y = -0.004;
      boardGroup.add(reflector);
    }

    const tileGeo = new THREE.BoxGeometry(TILE_SIZE - 0.014, 0.03, TILE_SIZE - 0.014);
    disposableGeos.push(tileGeo);

    const darkTileMat = new THREE.MeshPhysicalMaterial({
      color: 0x080a0f,
      metalness: 0.18,
      roughness: 0.16,
      roughnessMap: darkGrainTex,
      clearcoat: 0.96,
      clearcoatRoughness: 0.08,
      envMapIntensity: 1.1,
      transparent: !mobileInitial,
      opacity: mobileInitial ? 1.0 : 0.78,
    });
    const lightTileMat = new THREE.MeshPhysicalMaterial({
      color: 0x2f3542,
      metalness: 0.22,
      roughness: 0.2,
      roughnessMap: lightGrainTex,
      clearcoat: 0.75,
      clearcoatRoughness: 0.12,
      envMapIntensity: 1.05,
      transparent: !mobileInitial,
      opacity: mobileInitial ? 1.0 : 0.84,
    });
    disposableMats.push(darkTileMat, lightTileMat);

    const darkTiles = new THREE.InstancedMesh(tileGeo, darkTileMat, 32);
    const lightTiles = new THREE.InstancedMesh(tileGeo, lightTileMat, 32);
    darkTiles.receiveShadow = true;
    lightTiles.receiveShadow = true;

    const dummy = new THREE.Object3D();
    let dIdx = 0;
    let lIdx = 0;
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const pos = boardPos(c, r, 0.006);
        dummy.position.copy(pos);
        dummy.rotation.set(0, 0, 0);
        dummy.scale.set(1, 1, 1);
        dummy.updateMatrix();
        if ((r + c) % 2 === 0) {
          lightTiles.setMatrixAt(lIdx++, dummy.matrix);
        } else {
          darkTiles.setMatrixAt(dIdx++, dummy.matrix);
        }
      }
    }
    darkTiles.instanceMatrix.needsUpdate = true;
    lightTiles.instanceMatrix.needsUpdate = true;
    boardGroup.add(darkTiles, lightTiles);

    // === 2. STATIONARY ROYAL ANCHOR PIECES (ZERO SLIDING MOVES) ===
    const geos = createStauntonGeometrySet();

    for (const spec of STANDING_ANCHORS) {
      const piece = buildStauntonPiece(
        spec.type,
        geos,
        spec.color === "white" ? whiteSolidMat : blackSolidMat,
        !mobileInitial,
        spec.facing ?? 0,
        false
      );
      piece.position.copy(boardPos(spec.col, spec.row, 0.022));
      boardGroup.add(piece);
    }

    // === 3. SLOW-MOTION FALLING & GENTLY TOSSED BLACK & WHITE PIECES ===
    const fallingGroup = new THREE.Group();
    boardGroup.add(fallingGroup);

    interface FallingInstance {
      group: THREE.Group;
      mat: THREE.MeshPhysicalMaterial;
      slot: FallingPieceSlot;
      restY: number;
      cycleDur: number;
    }

    const fallingInstances: FallingInstance[] = [];
    for (const slot of FALLING_SLOTS) {
      if (mobileInitial && slot.desktopOnly) continue;
      const mat = createPieceMaterial(slot.color, true);
      const piece = buildStauntonPiece(
        slot.type,
        geos,
        mat,
        !mobileInitial,
        slot.type === "n" ? 0.35 : 0,
        true // Center-of-mass pivot for physically authentic mid-air tumbling!
      );
      piece.scale.setScalar(slot.scale);
      fallingGroup.add(piece);
      const restY = getSideRestHeight(slot.type) * slot.scale + 0.025;
      const cycleDur = slot.fallDur + TOTAL_BOUNCE_DUR + slot.restDur + slot.fadeDur;
      fallingInstances.push({ group: piece, mat, slot, restY, cycleDur });
    }

    // === 4. SUBTLE NEUTRAL STUDIO DUST MOTES ===
    const moteCount = mobileInitial ? 18 : 42;
    const motePositions = new Float32Array(moteCount * 3);
    const moteSpeeds = new Float32Array(moteCount);
    for (let i = 0; i < moteCount; i++) {
      const s1 = Math.sin(i * 12.9898) * 43758.5453;
      const s2 = Math.sin(i * 78.233 + 1.7) * 24634.6345;
      const s3 = Math.sin(i * 39.425 + 4.1) * 19532.1823;
      const r1 = s1 - Math.floor(s1);
      const r2 = s2 - Math.floor(s2);
      const r3 = s3 - Math.floor(s3);
      motePositions[i * 3] = (r1 - 0.35) * 11.5;
      motePositions[i * 3 + 1] = -0.6 + r2 * 6.4;
      motePositions[i * 3 + 2] = (r3 - 0.5) * 9.5;
      moteSpeeds[i] = 0.028 + r2 * 0.045;
    }
    const moteGeo = new THREE.BufferGeometry();
    moteGeo.setAttribute("position", new THREE.BufferAttribute(motePositions, 3));
    const moteMat = new THREE.PointsMaterial({
      size: 0.068,
      map: dustTex,
      transparent: true,
      opacity: 0.24,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      color: 0xffffff,
    });
    disposableGeos.push(moteGeo);
    disposableMats.push(moteMat);
    const motes = new THREE.Points(moteGeo, moteMat);
    worldGroup.add(motes);

    // === 5. CALM POISED CAMERA + SUBTLE DAMPED PARALLAX + FALLING PHYSICS LOOP ===
    const pointerTarget = { x: 0, y: 0 };
    const pointerSmooth = { x: 0, y: 0 };

    const onPointerMove = (e: PointerEvent) => {
      if (prefersReducedMotion || isMobile()) return;
      pointerTarget.x = (e.clientX / Math.max(1, window.innerWidth)) * 2 - 1;
      pointerTarget.y = (e.clientY / Math.max(1, window.innerHeight)) * 2 - 1;
    };
    window.addEventListener("pointermove", onPointerMove, { passive: true });

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      const mob = isMobile();
      camera.fov = mob ? 38 : 34;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, mob ? 1.25 : 2));
      renderer.setSize(w, h);
      worldGroup.position.set(mob ? 0.35 : 1.75, mob ? -2.05 : -1.55, 0);
    };
    window.addEventListener("resize", onResize);

    let tabHidden = document.hidden;
    const onVisibility = () => {
      tabHidden = document.hidden;
    };
    document.addEventListener("visibilitychange", onVisibility);

    const renderFrame = (elapsedSec: number) => {
      const mob = isMobile();
      const entranceT = prefersReducedMotion ? 1 : Math.min(1, elapsedSec / 1.6);
      const easeIn = easeOutCubic(entranceT);

      pointerSmooth.x += (pointerTarget.x - pointerSmooth.x) * 0.035;
      pointerSmooth.y += (pointerTarget.y - pointerSmooth.y) * 0.035;

      // Calm, poised camera with only very gentle breathing & mouse parallax (never swinging!)
      const breatheY = prefersReducedMotion ? 0 : Math.sin(elapsedSec * 0.25) * 0.1;

      const restX = mob ? 0.55 : 2.3;
      const restY = mob ? 5.25 : 4.15;
      const restZ = mob ? 15.2 : 12.15;

      camera.position.set(
        THREE.MathUtils.lerp(restX + 0.7, restX, easeIn) + pointerSmooth.x * 0.52,
        THREE.MathUtils.lerp(restY + 0.75, restY, easeIn) + breatheY - pointerSmooth.y * 0.26,
        THREE.MathUtils.lerp(restZ + 1.2, restZ, easeIn)
      );
      camera.lookAt(mob ? 0.35 : -0.38, mob ? -0.42 : 0.32, 0);

      const baseYaw = mob ? -0.28 : -0.36;
      worldGroup.rotation.y = baseYaw + pointerSmooth.x * 0.032;
      worldGroup.rotation.x = pointerSmooth.y * 0.018;

      // Update every falling / gently tossed Black & White chess piece!
      const simTime = elapsedSec + INITIAL_TIME_OFFSET;
      for (const inst of fallingInstances) {
        const { group, mat, slot, restY, cycleDur } = inst;
        const localT = (simTime + slot.phaseOffset) % cycleDur;

        const [sx, sy, sz] = slot.spawnPos;
        const [lx, lz] = slot.landXZ;
        const [slx, slz] = slot.slideXZ;
        const restZ = slot.restSideSign * 1.44;

        // Precompute final tumble orientation right at impact so bounce smoothly eases from it
        const impRotX = slot.initRot[0] + slot.tumbleVel[0] * slot.fallDur;
        const impRotY = slot.initRot[1] + slot.tumbleVel[1] * slot.fallDur;
        const impRotZ = slot.initRot[2] + slot.tumbleVel[2] * slot.fallDur;

        if (localT < slot.fallDur) {
          // PHASE 1: Pure downward slow-motion gravity acceleration (zero off-screen upward kick!) + gentle toss drift + 3D tumble
          const p = localT / slot.fallDur;
          const x = THREE.MathUtils.lerp(sx, lx, p);
          const z = THREE.MathUtils.lerp(sz, lz, p);
          const y = sy - (sy - restY) * Math.pow(p, 1.65);

          group.position.set(x, Math.max(restY, y), z);
          group.rotation.set(
            slot.initRot[0] + slot.tumbleVel[0] * localT,
            slot.initRot[1] + slot.tumbleVel[1] * localT,
            slot.initRot[2] + slot.tumbleVel[2] * localT
          );

          const fadeIn = Math.min(1, localT / 0.65);
          mat.opacity = easeOutQuad(fadeIn);
          group.visible = mat.opacity > 0.01;
        } else if (localT < slot.fallDur + TOTAL_BOUNCE_DUR) {
          // PHASE 2: Weighted 2-stage damped bounce + gentle lateral slide + tip-over onto side!
          const bt = localT - slot.fallDur;
          const totalBp = Math.min(1, bt / TOTAL_BOUNCE_DUR);
          const slideEase = easeOutCubic(totalBp);
          const x = lx + slx * slideEase;
          const z = lz + slz * slideEase;

          let bounceY = 0;
          if (bt < BOUNCE1_DUR) {
            const p1 = bt / BOUNCE1_DUR;
            bounceY = Math.sin(p1 * Math.PI) * slot.bounceH1;
          } else if (bt < BOUNCE1_DUR + BOUNCE2_DUR) {
            const p2 = (bt - BOUNCE1_DUR) / BOUNCE2_DUR;
            bounceY = Math.sin(p2 * Math.PI) * slot.bounceH2;
          } else {
            const p3 = (bt - BOUNCE1_DUR - BOUNCE2_DUR) / SETTLE_DUR;
            bounceY = Math.sin(p3 * Math.PI) * 0.035;
          }

          const rotEase = easeOutCubic(Math.min(1, bt / (BOUNCE1_DUR + BOUNCE2_DUR)));
          group.position.set(x, restY + bounceY, z);
          group.rotation.set(
            lerpAngle(impRotX, 0, rotEase),
            lerpAngle(impRotY, slot.restRotY, rotEase),
            lerpAngle(impRotZ, restZ, rotEase)
          );
          mat.opacity = 1;
          group.visible = true;
        } else if (localT < slot.fallDur + TOTAL_BOUNCE_DUR + slot.restDur) {
          // PHASE 3: Calm still-life rest on the reflective chessboard
          group.position.set(lx + slx, restY, lz + slz);
          group.rotation.set(0, slot.restRotY, restZ);
          mat.opacity = 1;
          group.visible = true;
        } else {
          // PHASE 4: Graceful dissolve before cycling back cleanly to spawn above
          const ft = (localT - (slot.fallDur + TOTAL_BOUNCE_DUR + slot.restDur)) / slot.fadeDur;
          group.position.set(lx + slx, restY, lz + slz);
          group.rotation.set(0, slot.restRotY, restZ);
          mat.opacity = Math.max(0, 1 - easeOutQuad(Math.min(1, ft)));
          group.visible = mat.opacity > 0.01;
        }
      }

      // Subtle slow drifting dust motes
      if (!prefersReducedMotion) {
        const posAttr = moteGeo.getAttribute("position") as THREE.BufferAttribute;
        for (let i = 0; i < moteCount; i++) {
          let y = posAttr.getY(i) - moteSpeeds[i] * 0.014;
          if (y < -0.6) y = 5.8;
          posAttr.setY(i, y);
        }
        posAttr.needsUpdate = true;
      }

      renderer.render(scene, camera);
    };

    renderFrame(0);
    setReady(true);

    let rafId = 0;
    let lastTimeMs = performance.now();
    let elapsedSec = 0;

    if (!prefersReducedMotion) {
      const tick = (nowMs: number) => {
        rafId = requestAnimationFrame(tick);
        const dt = Math.min(0.05, (nowMs - lastTimeMs) / 1000);
        lastTimeMs = nowMs;
        if (pausedRef.current || tabHidden) return;
        elapsedSec += dt;
        renderFrame(elapsedSec);
      };
      rafId = requestAnimationFrame(tick);
    }

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("pointermove", onPointerMove);
      window.removeEventListener("resize", onResize);
      document.removeEventListener("visibilitychange", onVisibility);

      disposeStauntonGeometrySet(geos);
      disposableGeos.forEach((g) => g.dispose());
      disposableMats.forEach((m) => m.dispose());
      darkGrainTex.dispose();
      lightGrainTex.dispose();
      dustTex.dispose();
      envRT.dispose();
      if (reflector) {
        reflector.dispose();
      }
      renderer.dispose();
      container.innerHTML = "";
    };
  }, []);

  if (failed) return null;

  return (
    <div
      aria-hidden="true"
      className={`fixed inset-0 z-0 overflow-hidden pointer-events-none select-none transition-opacity duration-1000 ease-out ${
        ready ? "opacity-100" : "opacity-0"
      }`}
    >
      {/* Pure monochrome velvet-black chiaroscuro studio gradient */}
      <div
        className="absolute inset-0"
        style={{
          background:
            "radial-gradient(ellipse 70% 62% at 72% 46%, rgba(36, 42, 54, 0.30), transparent 68%), linear-gradient(180deg, #040508 0%, #07090f 55%, #040509 100%)",
        }}
      />

      {/* Full-viewport 3D Black & White Falling Chess Studio */}
      <div ref={mountRef} className="absolute inset-0 w-full h-full" />

      {/* Desktop directional readability scrim */}
      <div
        className="absolute inset-0 hidden md:block"
        style={{
          background:
            "linear-gradient(90deg, rgba(4, 6, 11, 0.90) 0%, rgba(4, 6, 11, 0.72) 40%, rgba(4, 6, 11, 0.14) 70%, rgba(4, 6, 11, 0.32) 100%)",
        }}
      />
      {/* Mobile vertical readability scrim */}
      <div
        className="absolute inset-0 md:hidden"
        style={{
          background:
            "linear-gradient(180deg, rgba(4, 6, 11, 0.84) 0%, rgba(4, 6, 11, 0.68) 54%, rgba(4, 6, 11, 0.36) 82%, rgba(4, 6, 11, 0.76) 100%)",
        }}
      />
      <div
        className="absolute inset-0"
        style={{
          background:
            "radial-gradient(ellipse 100% 42% at 50% 100%, rgba(4, 5, 9, 0.68) 0%, transparent 70%)",
        }}
      />
    </div>
  );
};

export default LandingChessBackground;
