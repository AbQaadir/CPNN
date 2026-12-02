import * as THREE from "three";

export type PieceType = "p" | "r" | "n" | "b" | "q" | "k";

export interface StauntonGeometrySet {
  pawnBody: THREE.LatheGeometry;
  pawnHead: THREE.SphereGeometry;
  rookBody: THREE.LatheGeometry;
  rookMerlon: THREE.BoxGeometry;
  knightBase: THREE.LatheGeometry;
  knightHead: THREE.ExtrudeGeometry;
  bishopBody: THREE.LatheGeometry;
  bishopFinial: THREE.SphereGeometry;
  queenBody: THREE.LatheGeometry;
  queenPearl: THREE.SphereGeometry;
  queenOrb: THREE.SphereGeometry;
  kingBody: THREE.LatheGeometry;
  kingCrossV: THREE.BoxGeometry;
  kingCrossH: THREE.BoxGeometry;
  all: THREE.BufferGeometry[];
}

const SEG = 44;

function makeLathe(pts: Array<[number, number]>): THREE.LatheGeometry {
  const vecs = pts.map(([r, y]) => new THREE.Vector2(r, y));
  const geo = new THREE.LatheGeometry(vecs, SEG);
  geo.computeVertexNormals();
  return geo;
}

/** True physical center-of-mass height for natural 3D mid-air tumbling */
export function getPieceCenterY(type: PieceType): number {
  switch (type) {
    case "p":
      return 0.44;
    case "r":
      return 0.54;
    case "n":
      return 0.58;
    case "b":
      return 0.64;
    case "q":
      return 0.68;
    case "k":
      return 0.78;
  }
}

/** Exact resting center height above the board surface when a fallen piece lies on its side */
export function getSideRestHeight(type: PieceType): number {
  switch (type) {
    case "p":
      return 0.27;
    case "r":
      return 0.31;
    case "n":
      return 0.32;
    case "b":
      return 0.3;
    case "q":
      return 0.34;
    case "k":
      return 0.36;
  }
}

/**
 * Builds one shared set of high-segment luxury Staunton chess geometries.
 * Call disposeStauntonGeometrySet(set) on unmount for zero GPU leaks.
 */
export function createStauntonGeometrySet(): StauntonGeometrySet {
  const pawnBody = makeLathe([
    [0.0, 0.0],
    [0.34, 0.0],
    [0.345, 0.055],
    [0.32, 0.095],
    [0.265, 0.14],
    [0.245, 0.18],
    [0.215, 0.24],
    [0.155, 0.42],
    [0.118, 0.59],
    [0.195, 0.645],
    [0.195, 0.68],
    [0.125, 0.72],
    [0.095, 0.76],
    [0.0, 0.76],
  ]);
  const pawnHead = new THREE.SphereGeometry(0.19, 32, 24);

  const rookBody = makeLathe([
    [0.0, 0.0],
    [0.38, 0.0],
    [0.385, 0.06],
    [0.35, 0.11],
    [0.295, 0.17],
    [0.265, 0.23],
    [0.225, 0.34],
    [0.195, 0.62],
    [0.185, 0.8],
    [0.255, 0.87],
    [0.295, 0.94],
    [0.295, 1.07],
    [0.195, 1.07],
    [0.195, 0.98],
    [0.0, 0.98],
  ]);
  const rookMerlon = new THREE.BoxGeometry(0.115, 0.145, 0.095);

  const knightBase = makeLathe([
    [0.0, 0.0],
    [0.385, 0.0],
    [0.39, 0.06],
    [0.355, 0.115],
    [0.295, 0.18],
    [0.255, 0.25],
    [0.235, 0.3],
    [0.0, 0.3],
  ]);

  const horseShape = new THREE.Shape();
  horseShape.moveTo(-0.21, 0.26);
  horseShape.lineTo(0.22, 0.26);
  horseShape.bezierCurveTo(0.26, 0.48, 0.19, 0.68, 0.14, 0.81);
  horseShape.lineTo(0.32, 0.73);
  horseShape.bezierCurveTo(0.37, 0.77, 0.36, 0.88, 0.28, 0.95);
  horseShape.lineTo(0.11, 1.11);
  horseShape.lineTo(0.05, 1.28);
  horseShape.lineTo(-0.04, 1.17);
  horseShape.bezierCurveTo(-0.23, 1.12, -0.32, 0.86, -0.27, 0.56);
  horseShape.bezierCurveTo(-0.25, 0.42, -0.23, 0.32, -0.21, 0.26);
  horseShape.closePath();

  const knightHead = new THREE.ExtrudeGeometry(horseShape, {
    depth: 0.19,
    bevelEnabled: true,
    bevelThickness: 0.06,
    bevelSize: 0.045,
    bevelSegments: 6,
    curveSegments: 24,
  });
  knightHead.translate(0, 0, -0.095);
  knightHead.computeVertexNormals();

  const bishopBody = makeLathe([
    [0.0, 0.0],
    [0.375, 0.0],
    [0.38, 0.06],
    [0.345, 0.115],
    [0.285, 0.18],
    [0.245, 0.25],
    [0.19, 0.44],
    [0.145, 0.68],
    [0.235, 0.74],
    [0.235, 0.785],
    [0.155, 0.84],
    [0.225, 0.97],
    [0.23, 1.07],
    [0.17, 1.2],
    [0.08, 1.32],
    [0.0, 1.36],
  ]);
  const bishopFinial = new THREE.SphereGeometry(0.072, 24, 18);

  const queenBody = makeLathe([
    [0.0, 0.0],
    [0.405, 0.0],
    [0.41, 0.065],
    [0.375, 0.125],
    [0.31, 0.2],
    [0.265, 0.28],
    [0.2, 0.52],
    [0.15, 0.84],
    [0.265, 0.91],
    [0.265, 0.96],
    [0.175, 1.03],
    [0.215, 1.15],
    [0.305, 1.36],
    [0.255, 1.39],
    [0.19, 1.3],
    [0.11, 1.33],
    [0.0, 1.35],
  ]);
  const queenPearl = new THREE.SphereGeometry(0.048, 16, 14);
  const queenOrb = new THREE.SphereGeometry(0.092, 24, 18);

  const kingBody = makeLathe([
    [0.0, 0.0],
    [0.425, 0.0],
    [0.43, 0.07],
    [0.39, 0.135],
    [0.325, 0.21],
    [0.28, 0.3],
    [0.21, 0.56],
    [0.16, 0.92],
    [0.285, 0.99],
    [0.285, 1.045],
    [0.19, 1.12],
    [0.245, 1.26],
    [0.305, 1.44],
    [0.23, 1.5],
    [0.11, 1.53],
    [0.0, 1.54],
  ]);
  const kingCrossV = new THREE.BoxGeometry(0.072, 0.32, 0.072);
  const kingCrossH = new THREE.BoxGeometry(0.24, 0.07, 0.072);

  const all: THREE.BufferGeometry[] = [
    pawnBody,
    pawnHead,
    rookBody,
    rookMerlon,
    knightBase,
    knightHead,
    bishopBody,
    bishopFinial,
    queenBody,
    queenPearl,
    queenOrb,
    kingBody,
    kingCrossV,
    kingCrossH,
  ];

  return {
    pawnBody,
    pawnHead,
    rookBody,
    rookMerlon,
    knightBase,
    knightHead,
    bishopBody,
    bishopFinial,
    queenBody,
    queenPearl,
    queenOrb,
    kingBody,
    kingCrossV,
    kingCrossH,
    all,
  };
}

/**
 * Instantiates a single pure monochrome (porcelain-white or piano-black) 3D Staunton piece.
 * When centerPivot = true, offsets internal meshes by -centerOfMassY so mid-air tumbling
 * spins naturally around the piece's physical center of mass!
 */
export function buildStauntonPiece(
  type: PieceType,
  geos: StauntonGeometrySet,
  mat: THREE.Material,
  castShadow: boolean,
  facingAngle = 0,
  centerPivot = false
): THREE.Group {
  const root = new THREE.Group();
  const body = new THREE.Group();
  if (centerPivot) {
    body.position.y = -getPieceCenterY(type);
  }
  root.add(body);

  const add = (geo: THREE.BufferGeometry, y = 0, x = 0, z = 0) => {
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.set(x, y, z);
    mesh.castShadow = castShadow;
    mesh.receiveShadow = true;
    body.add(mesh);
    return mesh;
  };

  if (type === "p") {
    add(geos.pawnBody);
    add(geos.pawnHead, 0.91);
  } else if (type === "r") {
    add(geos.rookBody);
    for (let i = 0; i < 6; i++) {
      const a = (i / 6) * Math.PI * 2;
      const m = add(geos.rookMerlon, 1.12, Math.cos(a) * 0.235, Math.sin(a) * 0.235);
      m.rotation.y = -a;
    }
  } else if (type === "n") {
    add(geos.knightBase);
    const horse = add(geos.knightHead);
    horse.rotation.y = facingAngle;
  } else if (type === "b") {
    add(geos.bishopBody);
    add(geos.bishopFinial, 1.41);
  } else if (type === "q") {
    add(geos.queenBody);
    for (let i = 0; i < 8; i++) {
      const a = (i / 8) * Math.PI * 2;
      add(geos.queenPearl, 1.4, Math.cos(a) * 0.275, Math.sin(a) * 0.275);
    }
    add(geos.queenOrb, 1.46);
  } else if (type === "k") {
    add(geos.kingBody);
    add(geos.kingCrossV, 1.69);
    add(geos.kingCrossH, 1.72);
  }

  return root;
}

export function disposeStauntonGeometrySet(geos: StauntonGeometrySet): void {
  for (const g of geos.all) {
    g.dispose();
  }
}
