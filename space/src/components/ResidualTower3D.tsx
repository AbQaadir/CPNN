import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { RotateCcw, Pause, Play, Lightbulb } from "lucide-react";
import type { ReproBundle } from "../types";

interface Props {
  bundle: ReproBundle;
  selectedLayerIdx: number;
  onSelectLayer: (idx: number) => void;
  alpha: number;
  /** Movie mode: smoothly tracks selectedLayerIdx vertically with 3D camera */
  movieMode?: boolean;
  /** Highlight tone for active slab during Scene 2 brain scan */
  activeTone?:"slate" |"teal" |"coral";
  /** Optional 16-layer boolean array highlighting layers where internal lens solved the puzzle */
  solvedMask?: boolean[];
  /** Beginner-friendly plain-English labels (Simple mode) vs ML jargon (Technical mode) */
  simpleMode?: boolean;
  /** Custom height tailwind class */
  heightClass?: string;
}

export const ResidualTower3D: React.FC<Props> = ({
  bundle,
  selectedLayerIdx,
  onSelectLayer,
  alpha,
  movieMode = false,
  activeTone = "teal",
  solvedMask,
  simpleMode = false,
  heightClass = "h-[410px]",
}) => {
  const mountRef = useRef<HTMLDivElement | null>(null);
  const [autoRotate, setAutoRotate] = useState(true);
  const [webglError, setWebglError] = useState(false);

  const selectedRef = useRef(selectedLayerIdx);
  const alphaRef = useRef(alpha);
  const autoRotateRef = useRef(autoRotate);
  const onSelectRef = useRef(onSelectLayer);
  const activeToneRef = useRef(activeTone);
  const lookAtYRef = useRef(0.0);
  const cameraAngleRef = useRef({ theta: 0.52, phi: 0.22, radius: movieMode ? 15.2 : 14.4 });

  useEffect(() => {
    selectedRef.current = selectedLayerIdx;
  }, [selectedLayerIdx]);

  useEffect(() => {
    alphaRef.current = alpha;
  }, [alpha]);

  useEffect(() => {
    autoRotateRef.current = autoRotate;
  }, [autoRotate]);

  useEffect(() => {
    onSelectRef.current = onSelectLayer;
  }, [onSelectLayer]);

  useEffect(() => {
    activeToneRef.current = activeTone;
  }, [activeTone]);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    } catch {
      setWebglError(true);
      return;
    }

    const width = container.clientWidth || 520;
    const height = container.clientHeight || 410;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(36, width / height, 0.1, 100);

    // Rich studio lighting
    scene.add(new THREE.AmbientLight(0xdbeafe, 0.85));
    const dirLight = new THREE.DirectionalLight(0xffffff, 1.25);
    dirLight.position.set(8, 14, 10);
    scene.add(dirLight);
    const tealLight = new THREE.PointLight(0x00e5b8, 2.8, 24);
    tealLight.position.set(-6, 2, 6);
    scene.add(tealLight);
    const coralLight = new THREE.PointLight(0xfb7185, 2.2, 18);
    coralLight.position.set(5, 6.5, 4);
    scene.add(coralLight);

    const towerGroup = new THREE.Group();
    scene.add(towerGroup);

    const prefs = bundle.figure6.preferences["threats_opponent_ph"].means_cp;
    const labels = bundle.meta.layer_labels;
    const slabMeshes: THREE.Mesh[] = [];
    const slabMaterials: THREE.MeshPhysicalMaterial[] = [];
    const edgeLines: THREE.LineSegments[] = [];
    const spriteTextures: THREE.CanvasTexture[] = [];
    const labelSprites: Array<{ sprite: THREE.Sprite; y: number }> = [];

    const ySpacing = 0.46;
    const yOffset = -((15 * ySpacing) / 2);

    // Subtle 8x8 chess grid texture
    const gridCanvas = document.createElement("canvas");
    gridCanvas.width = 256;
    gridCanvas.height = 256;
    const gctx = gridCanvas.getContext("2d");
    if (gctx) {
      for (let r = 0; r < 8; r++) {
        for (let c = 0; c < 8; c++) {
          gctx.fillStyle = (r + c) % 2 === 0 ? "rgba(255,255,255,0.22)" : "rgba(15,23,42,0.58)";
          gctx.fillRect(c * 32, r * 32, 32, 32);
        }
      }
    }
    const chessTex = new THREE.CanvasTexture(gridCanvas);

    // 4 Vertical Residual-Stream Conduit Pillars connecting all 16 layers
    const conduitH = 15.6 * ySpacing;
    const conduitGeo = new THREE.CylinderGeometry(0.025, 0.025, conduitH, 10);
    const conduitMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: 0.24,
    });
    for (const [cx, cz] of [
      [-1.35, -1.35],
      [1.35, -1.35],
      [-1.35, 1.35],
      [1.35, 1.35],
    ]) {
      const pillar = new THREE.Mesh(conduitGeo, conduitMat);
      pillar.position.set(cx, 0, cz);
      towerGroup.add(pillar);
    }

    // Helper for crisp 3D floating layer floor badges
    const addFloorLabel = (text: string, y: number, colorHex: string) => {
      const cv = document.createElement("canvas");
      cv.width = 160;
      cv.height = 56;
      const ctx = cv.getContext("2d");
      if (ctx) {
        ctx.fillStyle = "rgba(7, 11, 18, 0.78)";
        ctx.strokeStyle = colorHex;
        ctx.lineWidth = 2.5;
        ctx.beginPath();
        ctx.roundRect(6, 6, 148, 44, 12);
        ctx.fill();
        ctx.stroke();
        ctx.fillStyle = colorHex;
        ctx.font = "700 24px 'Ubuntu Mono', monospace";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(text, 80, 29);
      }
      const tex = new THREE.CanvasTexture(cv);
      spriteTextures.push(tex);
      const sp = new THREE.Sprite(new THREE.SpriteMaterial({ map: tex, transparent: true, opacity: 0.94 }));
      sp.scale.set(1.22, 0.42, 1);
      sp.position.set(-3.2, y, 0);
      towerGroup.add(sp);
      labelSprites.push({ sprite: sp, y });
    };

    for (let i = 0; i < 16; i++) {
      const isOverrideZone = i >= 14;
      const isSolvedLayer = solvedMask ? Boolean(solvedMask[i]) : i >= 3 && i <= 13;

      let baseColor: THREE.Color;
      if (solvedMask) {
        baseColor = isOverrideZone
          ? new THREE.Color(i === 14 ? 0xf59e0b : 0xf43f5e) // L13 amber alarm -> Final coral override
          : isSolvedLayer
            ? new THREE.Color(0x00d9ad) // Glowing emerald solved stack
            : new THREE.Color(0x475569); // Early parsing slate
      } else {
        const cp = prefs[i] ?? 0;
        const tNorm = Math.min(1, Math.max(0, (cp + 23) / 25));
        baseColor = new THREE.Color().lerpColors(
          new THREE.Color(0x00c89f),
          new THREE.Color(0xf59e0b),
          Math.pow(tNorm, 1.35)
        );
      }

      const scaleXZ = isOverrideZone ? 3.45 : isSolvedLayer ? 3.32 : 3.08;
      const geo = new THREE.BoxGeometry(scaleXZ, 0.16, scaleXZ);
      const mat = new THREE.MeshPhysicalMaterial({
        color: baseColor,
        map: chessTex,
        emissive: baseColor.clone().multiplyScalar(isOverrideZone ? 0.42 : isSolvedLayer ? 0.34 : 0.12),
        roughness: 0.24,
        metalness: 0.16,
        transparent: true,
        opacity: isOverrideZone ? 0.88 : isSolvedLayer ? 0.78 : 0.58,
      });

      const yPos = yOffset + i * ySpacing;
      const mesh = new THREE.Mesh(geo, mat);
      mesh.position.y = yPos;
      mesh.userData = { layerIdx: i };
      towerGroup.add(mesh);
      slabMeshes.push(mesh);
      slabMaterials.push(mat);

      const edges = new THREE.EdgesGeometry(geo);
      const lineMat = new THREE.LineBasicMaterial({
        color: isOverrideZone ? 0xfb7185 : isSolvedLayer ? 0x5eead4 : 0x64748b,
        transparent: true,
        opacity: isOverrideZone ? 0.9 : isSolvedLayer ? 0.55 : 0.3,
      });
      const line = new THREE.LineSegments(edges, lineMat);
      mesh.add(line);
      edgeLines.push(line);

      // Add landmark 3D floating floor labels on key layers so the stack reads immediately
      if ([0, 3, 7, 13, 14, 15].includes(i)) {
        const lbl = labels[i] === "Input" ? "INPUT" : labels[i] === "Final" ? "FINAL" : `L${labels[i]}`;
        const badgeColor = isOverrideZone ? "#FDA4AF" : isSolvedLayer ? "#5EEAD4" : "#94A3B8";
        addFloorLabel(lbl, yPos, badgeColor);
      }
    }

    // Dual glowing 3D Scanner Halo tracking active layer
    const scanRingGeo = new THREE.TorusGeometry(2.58, 0.06, 16, 64);
    const scanRingMat = new THREE.MeshStandardMaterial({
      color: 0x00e5b8,
      emissive: 0x00e5b8,
      emissiveIntensity: 1.5,
      transparent: true,
      opacity: 0.95,
    });
    const scanRing = new THREE.Mesh(scanRingGeo, scanRingMat);
    scanRing.rotation.x = Math.PI / 2;
    scanRing.position.y = yOffset + selectedRef.current * ySpacing;
    towerGroup.add(scanRing);

    // Outer ghost shockwave ring
    const outerRingMat = new THREE.MeshBasicMaterial({
      color: 0x00e5b8,
      transparent: true,
      opacity: 0.32,
      side: THREE.DoubleSide,
    });
    const outerRing = new THREE.Mesh(new THREE.RingGeometry(2.68, 2.86, 48), outerRingMat);
    outerRing.rotation.x = Math.PI / 2;
    outerRing.position.y = scanRing.position.y;
    towerGroup.add(outerRing);

    // Rising neural thought particles
    const nParticles = 84;
    const pPos = new Float32Array(nParticles * 3);
    const pSpeed = new Float32Array(nParticles);
    for (let i = 0; i < nParticles; i++) {
      const ang = Math.random() * Math.PI * 2;
      const rad = 0.5 + Math.random() * 1.48;
      pPos[i * 3] = Math.cos(ang) * rad;
      pPos[i * 3 + 1] = yOffset + Math.random() * 15 * ySpacing;
      pPos[i * 3 + 2] = Math.sin(ang) * rad;
      pSpeed[i] = 0.011 + Math.random() * 0.016;
    }
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
    const pMat = new THREE.PointsMaterial({
      color: 0x5eead4,
      size: 0.09,
      transparent: true,
      opacity: 0.8,
    });
    towerGroup.add(new THREE.Points(pGeo, pMat));

    // Orbit drag & click raycasting
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let dragging = false;
    let moved = false;
    let lastX = 0;
    let lastY = 0;

    const onDown = (e: PointerEvent) => {
      dragging = true;
      moved = false;
      lastX = e.clientX;
      lastY = e.clientY;
    };
    const onMove = (e: PointerEvent) => {
      if (!dragging) return;
      const dx = e.clientX - lastX;
      const dy = e.clientY - lastY;
      if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
      lastX = e.clientX;
      lastY = e.clientY;
      cameraAngleRef.current.theta -= dx * 0.008;
      cameraAngleRef.current.phi = Math.max(-0.35, Math.min(0.88, cameraAngleRef.current.phi + dy * 0.006));
    };
    const onUp = (e: PointerEvent) => {
      if (!moved && dragging) {
        const rect = renderer.domElement.getBoundingClientRect();
        pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
        pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
        raycaster.setFromCamera(pointer, camera);
        const hits = raycaster.intersectObjects(slabMeshes, false);
        if (hits.length > 0) {
          const idx = hits[0].object.userData.layerIdx as number;
          if (typeof idx === "number") onSelectRef.current(idx);
        }
      }
      dragging = false;
    };

    const dom = renderer.domElement;
    dom.style.cursor = "grab";
    dom.addEventListener("pointerdown", onDown);
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || 520;
      const h = container.clientHeight || 410;
      if (w < 10 || h < 10) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener("resize", onResize);
    const ro = new ResizeObserver(() => onResize());
    ro.observe(container);
    // Re-measure right after initial flex layout settles
    requestAnimationFrame(onResize);

    let rafId = 0;
    const clock = new THREE.Clock();

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();

      if (autoRotateRef.current && !dragging) {
        cameraAngleRef.current.theta += 0.0032;
      }

      const selIdx = selectedRef.current;
      const targetRingY = yOffset + selIdx * ySpacing;
      scanRing.position.y += (targetRingY - scanRing.position.y) * 0.14;
      outerRing.position.y = scanRing.position.y;

      const desiredLookY = movieMode ? targetRingY * 0.16 : 0.0;
      lookAtYRef.current += (desiredLookY - lookAtYRef.current) * 0.08;

      const { theta, phi, radius } = cameraAngleRef.current;
      camera.position.set(
        radius * Math.cos(phi) * Math.sin(theta),
        radius * Math.sin(phi) + lookAtYRef.current + 0.15,
        radius * Math.cos(phi) * Math.cos(theta)
      );
      camera.lookAt(0, lookAtYRef.current, 0);

      // Keep 3D floor labels pinned cleanly to camera-left outside the scanner ring!
      const leftX = -Math.cos(theta) * 3.35;
      const leftZ = Math.sin(theta) * 3.35;
      for (const item of labelSprites) {
        item.sprite.position.set(leftX, item.y, leftZ);
      }

      const toneHex =
        activeToneRef.current === "coral"
          ? 0xfb7185
          : activeToneRef.current === "teal"
            ? 0x00e5b8
            : 0xe2e8f0;

      scanRingMat.color.setHex(toneHex);
      scanRingMat.emissive.setHex(toneHex);
      scanRingMat.emissiveIntensity = 1.25 + Math.sin(t * 5) * 0.35;
      outerRingMat.color.setHex(toneHex);
      outerRing.scale.setScalar(1.0 + Math.sin(t * 4) * 0.06);
      outerRingMat.opacity = 0.25 + Math.sin(t * 4) * 0.15;

      for (let i = 0; i < 16; i++) {
        const isSel = i === selIdx;
        const isOverride = i >= 14;
        slabMaterials[i].opacity = isSel ? 0.99 : isOverride ? 0.82 : 0.58;
        const edgeMat = edgeLines[i].material as THREE.LineBasicMaterial;
        edgeMat.color.setHex(isSel ? 0xffffff : isOverride ? 0xfb7185 : 0x5eead4);
        edgeMat.opacity = isSel ? 1.0 : isOverride ? 0.72 : 0.34;
        const targetScale = isSel ? 1.13 : 1.0;
        slabMeshes[i].scale.x += (targetScale - slabMeshes[i].scale.x) * 0.14;
        slabMeshes[i].scale.z += (targetScale - slabMeshes[i].scale.z) * 0.14;
      }

      const attr = pGeo.getAttribute("position") as THREE.BufferAttribute;
      for (let i = 0; i < nParticles; i++) {
        let py = attr.getY(i) + pSpeed[i];
        if (py > yOffset + 15.4 * ySpacing) py = yOffset - 0.3;
        attr.setY(i, py);
      }
      attr.needsUpdate = true;

      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      dom.removeEventListener("pointerdown", onDown);
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      window.removeEventListener("resize", onResize);
      ro.disconnect();
      spriteTextures.forEach((tx) => tx.dispose());
      chessTex.dispose();
      renderer.dispose();
    };
  }, [bundle, movieMode, solvedMask]);

  const layerLabel = bundle.meta.layer_labels[selectedLayerIdx] ?? "13";
  const cpVal = bundle.figure6.preferences["threats_opponent_ph"].means_cp[selectedLayerIdx];
  const floorName =
    layerLabel === "Input"
      ? simpleMode
        ? "Ground Lobby"
        : "Input"
      : layerLabel === "Final"
        ? simpleMode
          ? "Top Floor (Output)"
          : "Final"
        : simpleMode
          ? `Floor ${layerLabel}`
          : `Layer ${layerLabel}`;

  return (
    <div className="relative h-full flex flex-col rounded-2xl border border-slate-800/90 bg-[radial-gradient(circle_at_50%_40%,#121C2E_0%,#080D17_78%)] overflow-hidden shadow-2xl">
      <div className="shrink-0 flex items-center justify-between px-4 py-2 border-b border-slate-800/80 bg-[#0A0F1B]/90">
        <div className="flex items-center gap-2">
          <Lightbulb className="w-4 h-4 text-teal-400" />
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            {simpleMode ? "15-Floor Thinking Building" : "3D Residual Stream · 16 Neural Cuts"}
          </span>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            onClick={() => setAutoRotate((v) => !v)}
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-[11px] bg-slate-800/80 hover:bg-slate-700/80 text-slate-300 transition cursor-pointer"
          >
            {autoRotate ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
            {autoRotate ? "Pause" : "Orbit"}
          </button>
          <button
            onClick={() => {
              cameraAngleRef.current = { theta: 0.52, phi: 0.22, radius: movieMode ? 15.2 : 14.4 };
              onSelectLayer(14);
            }}
            className="inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] bg-slate-800/80 hover:bg-slate-700/80 text-slate-300 transition cursor-pointer"
            title="Focus Layer 13"
          >
            <RotateCcw className="w-3 h-3" />
            L13
          </button>
        </div>
      </div>

      {webglError ? (
        <div className={`${heightClass} flex-1 min-h-0 flex flex-col items-center justify-center p-6 text-center text-slate-400`}>
          <p className="text-sm font-medium text-slate-200 mb-3">16 Residual Layers (Click to inspect)</p>
          <div className="grid grid-cols-4 gap-2 max-w-sm">
            {bundle.meta.layer_labels.map((lbl, idx) => (
              <button
                key={lbl}
                onClick={() => onSelectLayer(idx)}
                className={`px-3 py-1.5 rounded-lg text-xs font-mono-code border cursor-pointer ${
                  idx === selectedLayerIdx
                    ? "bg-teal-500/20 border-teal-400 text-teal-200"
                    : "bg-slate-900 border-slate-700 text-slate-400"
                }`}
              >
                {lbl}
              </button>
            ))}
          </div>
        </div>
      ) : (
        <div ref={mountRef} className={`${heightClass} flex-1 min-h-[200px] sm:min-h-[260px] w-full select-none overflow-hidden`} />
      )}

      {/* Compact inline legend on mobile so it never covers the 3D tower */}
      <div className="sm:hidden shrink-0 px-3 py-1.5 border-t border-slate-800/60 bg-[#070B12]/90 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono-code">
        <span className="inline-flex items-center gap-1 text-rose-200">
          <span className="w-2 h-2 rounded-full bg-rose-400" />
          {simpleMode ? "Safety Veto" : "Override"}
        </span>
        <span className="inline-flex items-center gap-1 text-teal-200">
          <span className="w-2 h-2 rounded-full bg-teal-400" />
          {simpleMode ? "Found Mate" : "Solved"}
        </span>
        <span className="inline-flex items-center gap-1 text-slate-400">
          <span className="w-2 h-2 rounded-full bg-slate-500" />
          {simpleMode ? "Reading" : "Early"}
        </span>
      </div>

      <div className="shrink-0 px-3.5 sm:px-4 py-2 border-t border-slate-800/80 bg-[#0A0F1A]/90 flex flex-wrap items-center justify-between gap-2 text-xs font-mono-code">
        <span className="text-slate-300">
          {simpleMode ? "Peeking into" : "Scanner at"}{" "}
          <strong className="text-white">{floorName}</strong>{" "}
          <span className="text-slate-500 hidden sm:inline">· Click any floor</span>
        </span>
        <span className={cpVal < -10 ? "text-teal-300" : "text-amber-300"}>
          {simpleMode
            ? cpVal < -10
              ? "Mood: Bold Tactician"
              : "Mood: Cautious Guard"
            : `Threat Δc: ${cpVal >= 0 ? "+" : ""}${cpVal.toFixed(1)} cp`}
        </span>
      </div>

      {/* Compact color-coded legend (floating overlay on tablet/desktop only) */}
      <div className="pointer-events-none hidden sm:flex absolute top-11 right-3 flex-col gap-1 text-[10px] font-mono-code bg-[#070B12]/80 backdrop-blur-sm px-2.5 py-1.5 rounded-lg border border-slate-800/80">
        <div className="flex items-center gap-1.5">
          <span className="w-2 h-2 rounded-full bg-rose-400" />
          <span className="text-rose-200">{simpleMode ? "Top Floors: Safety Veto" : "L13–Final: Override"}</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="w-2 h-2 rounded-full bg-teal-400" />
          <span className="text-teal-200">{simpleMode ? "Green Floors: Found Mate!" : "Tuned Lens: Solved"}</span>
        </div>
        <div className="flex items-center gap-1.5">
          <span className="w-2 h-2 rounded-full bg-slate-500" />
          <span className="text-slate-400">{simpleMode ? "Lobby: Reading Board" : "In–L1: Early Parsing"}</span>
        </div>
      </div>
    </div>
  );
};
