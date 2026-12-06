// Rubik's Cube solver for the make.fun bounty "Build the best Rubik's Cube
// solver, 6 December 2026".
//
// Method: Herbert Kociemba's two-phase algorithm, implemented here from the
// published description of the algorithm (phase 1: reach the subgroup
// <U, D, R2, F2, L2, B2>; phase 2: solve inside it), with branch-and-bound
// search that keeps looking for shorter solutions until a fixed node budget
// is spent. The search counts nodes, never the clock, so two executions
// write the same bytes.
//
// Input:  /input/<id>/cube.txt — a 54-letter facelet string, Kociemba order,
//         faces U, R, F, D, L, B.
// Output: /output/<id>/solution.txt — moves separated by spaces, each a face
//         letter with an optional 2 or ', in the half-turn metric.
//
// Coordinates (all 0 at the solved cube):
//   twist  0..2186  corner orientations, first 7 corners base 3
//   flip   0..2047  edge orientations, first 11 edges base 2
//   slice  0..11879 positions + order of the 4 middle-slice edges (FR, FL,
//          BL, BR); slice coordinate = slice / 24 (495 position sets,
//          mirrored so the solved set is 0), slice permutation = slice % 24
//   corner6 0..20159 positions + order of corners URF..DLF
//   edge6   0..20159 positions + order of edges UR..DF (only meaningful in
//          phase 2, where those edges stay on the U/D faces)
//   edge3a 0..1319 positions + order of edges UR, UF, UL
//   edge3b 0..1319 positions + order of edges UB, DR, DF
//   parity 0..1     parity of the corner permutation
// Pruning tables are built once at startup by breadth-first search.

import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

export const FACES = 'URFDLB';

// Corners: 0 URF, 1 UFL, 2 ULB, 3 UBR, 4 DFR, 5 DLF, 6 DBL, 7 DRB.
// Edges:   0 UR, 1 UF, 2 UL, 3 UB, 4 DR, 5 DF, 6 DL, 7 DB, 8 FR, 9 FL, 10 BL, 11 BR.
// A basic move lists, for each destination slot, which source cubie moves
// there and how much its orientation changes.
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

// Facelet positions (0..53) of each corner and edge, Kociemba order: faces
// U, R, F, D, L, B, nine facelets each, row by row as seen from outside.
const f = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [f('U', 9), f('R', 1), f('F', 3)], [f('U', 7), f('F', 1), f('L', 3)],
  [f('U', 1), f('L', 1), f('B', 3)], [f('U', 3), f('B', 1), f('R', 3)],
  [f('D', 3), f('F', 9), f('R', 7)], [f('D', 1), f('L', 9), f('F', 7)],
  [f('D', 7), f('B', 9), f('L', 7)], [f('D', 9), f('R', 9), f('B', 7)],
];
const EDGE_FACELET = [
  [f('U', 6), f('R', 2)], [f('U', 8), f('F', 2)], [f('U', 4), f('L', 2)], [f('U', 2), f('B', 2)],
  [f('D', 6), f('R', 8)], [f('D', 2), f('F', 8)], [f('D', 4), f('L', 8)], [f('D', 8), f('B', 8)],
  [f('F', 6), f('R', 4)], [f('F', 4), f('L', 6)], [f('B', 6), f('L', 4)], [f('B', 4), f('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

export class Cube {
  constructor() {
    this.cp = [0, 1, 2, 3, 4, 5, 6, 7];
    this.co = [0, 0, 0, 0, 0, 0, 0, 0];
    this.ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    this.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  }
  // Apply one basic face turn (face 0..5) a given number of quarter turns.
  turnFace(face, times) {
    const mv = BASIC[face];
    for (let k = 0; k < times; k++) {
      const cp = new Array(8);
      const co = new Array(8);
      for (let to = 0; to < 8; to++) {
        cp[to] = this.cp[mv.cp[to]];
        co[to] = (this.co[mv.cp[to]] + mv.co[to]) % 3;
      }
      const ep = new Array(12);
      const eo = new Array(12);
      for (let to = 0; to < 12; to++) {
        ep[to] = this.ep[mv.ep[to]];
        eo[to] = (this.eo[mv.ep[to]] + mv.eo[to]) % 2;
      }
      this.cp = cp;
      this.co = co;
      this.ep = ep;
      this.eo = eo;
    }
    return this;
  }
  // Apply move number m (face * 3 + power: 0 quarter, 1 half, 2 counter).
  turn(m) {
    return this.turnFace((m / 3) | 0, (m % 3) + 1);
  }
  apply(moves) {
    for (const m of moves) this.turn(m);
    return this;
  }
  isSolved() {
    for (let i = 0; i < 8; i++) if (this.cp[i] !== i || this.co[i] !== 0) return false;
    for (let i = 0; i < 12; i++) if (this.ep[i] !== i || this.eo[i] !== 0) return false;
    return true;
  }
  toFacelets() {
    const out = new Array(54);
    for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
    for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + this.co[i]) % 3]] = CORNER_COLOR[this.cp[i]][n];
    for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + this.eo[i]) % 2]] = EDGE_COLOR[this.ep[i]][n];
    return out.join('');
  }
  static fromFacelets(s) {
    if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
    for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
    const c = new Cube();
    const seenC = new Set();
    for (let i = 0; i < 8; i++) {
      let ori = 0;
      while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
      if (ori === 3) return null;
      const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
      const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
      const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
      if (j < 0 || seenC.has(j)) return null;
      seenC.add(j);
      c.cp[i] = j;
      c.co[i] = ori;
    }
    const seenE = new Set();
    for (let i = 0; i < 12; i++) {
      const a = s[EDGE_FACELET[i][0]];
      const b = s[EDGE_FACELET[i][1]];
      let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
      let o = 0;
      if (j < 0) {
        j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
        o = 1;
      }
      if (j < 0 || seenE.has(j)) return null;
      seenE.add(j);
      c.ep[i] = j;
      c.eo[i] = o;
    }
    if (c.toFacelets() !== s) return null;
    return c;
  }
}

export const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// Exported for local testing only; the grader runs main().
export { twistGet, twistSet, flipGet, flipSet, sliceGet, sliceSet, corner6Get, corner6Set, edge6Get, edge6Set, edge3Get, edge3Set, parityGet, partialCube, applyPartialMove, PARITY_MOVE, MOVES2, N_TWIST, N_FLIP, N_SLICE, N_CORNER6, N_EDGE6, N_EDGE3 };

// ------------------------------------------------------------------ combinatorics

const CNK = [];
for (let n = 0; n <= 12; n++) {
  CNK[n] = [];
  for (let k = 0; k <= n; k++) {
    if (k === 0 || k === n) CNK[n][k] = 1;
    else CNK[n][k] = CNK[n - 1][k - 1] + CNK[n - 1][k];
  }
}
const cnk = (n, k) => (k < 0 || k > n ? 0 : CNK[n][k]);
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];

// Rank of a sorted position set: sum of C(p_i, i + 1) over positions in
// ascending order. Solved sets rank 0 for the corner/edge coordinates.
function combRank(positions) {
  let r = 0;
  for (let i = 0; i < positions.length; i++) r += cnk(positions[i], i + 1);
  return r;
}
// Inverse: positions (ascending) of k items among n with the given rank.
function combUnrank(rank, k, n) {
  const positions = new Array(k);
  let r = rank;
  let p = n - 1;
  for (let i = k - 1; i >= 0; i--) {
    while (cnk(p, i + 1) > r) p--;
    positions[i] = p;
    r -= cnk(p, i + 1);
    p--;
  }
  return positions;
}
// Lehmer rank of an ordering of values 0..k-1.
function permRank(order) {
  let r = 0;
  for (let i = 0; i < order.length; i++) {
    let smaller = 0;
    for (let j = i + 1; j < order.length; j++) if (order[j] < order[i]) smaller++;
    r += smaller * FACT[order.length - 1 - i];
  }
  return r;
}
// Inverse: ordering of values 0..k-1 with the given Lehmer rank.
function permUnrank(rank, k) {
  const pool = [];
  for (let i = 0; i < k; i++) pool.push(i);
  const order = new Array(k);
  let r = rank;
  for (let i = 0; i < k; i++) {
    const f = FACT[k - 1 - i];
    const d = (r / f) | 0;
    r -= d * f;
    order[i] = pool.splice(d, 1)[0];
  }
  return order;
}

// ------------------------------------------------------- coordinate get / set
// A "partial cube" holds -1 for cubies a coordinate does not track; move
// application carries the -1s along, and get() only reads tracked cubies.

function partialCube() {
  return { cp: new Array(8).fill(-1), co: new Array(8).fill(0), ep: new Array(12).fill(-1), eo: new Array(12).fill(0) };
}
function applyPartial(c, face, times) {
  const mv = BASIC[face];
  for (let k = 0; k < times; k++) {
    const cp = new Array(8);
    const co = new Array(8);
    for (let to = 0; to < 8; to++) {
      const from = mv.cp[to];
      cp[to] = c.cp[from];
      co[to] = c.cp[from] < 0 ? 0 : (c.co[from] + mv.co[to]) % 3;
    }
    const ep = new Array(12);
    const eo = new Array(12);
    for (let to = 0; to < 12; to++) {
      const from = mv.ep[to];
      ep[to] = c.ep[from];
      eo[to] = c.ep[from] < 0 ? 0 : (c.eo[from] + mv.eo[to]) % 2;
    }
    c.cp = cp;
    c.co = co;
    c.ep = ep;
    c.eo = eo;
  }
}
function applyPartialMove(c, m) {
  applyPartial(c, (m / 3) | 0, (m % 3) + 1);
}

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 11880;
const N_SLICE_COORD = 495;
const N_CORNER6 = 20160;
const N_EDGE6 = 20160;
const N_EDGE3 = 1320;

function twistGet(cube) {
  let v = 0;
  for (let i = 0; i <= 6; i++) v = 3 * v + cube.co[i];
  return v;
}
function twistSet(c, t) {
  let parity = 0;
  for (let i = 6; i >= 0; i--) {
    c.co[i] = t % 3;
    t = (t / 3) | 0;
    parity += c.co[i];
  }
  c.co[7] = (3 - (parity % 3)) % 3;
  for (let i = 0; i < 8; i++) c.cp[i] = i;
}
function flipGet(cube) {
  let v = 0;
  for (let i = 0; i <= 10; i++) v = 2 * v + cube.eo[i];
  return v;
}
function flipSet(c, t) {
  let parity = 0;
  for (let i = 10; i >= 0; i--) {
    c.eo[i] = t % 2;
    t = (t / 2) | 0;
    parity += c.eo[i];
  }
  c.eo[11] = (2 - (parity % 2)) % 2;
  for (let i = 0; i < 12; i++) c.ep[i] = i;
}
// Slice coordinate: the 4 middle-slice edges (values 8..11). The position
// set is ranked mirrored, so the solved set {8,9,10,11} ranks 0.
function sliceGet(cube) {
  const positions = [];
  const values = [];
  for (let i = 0; i < 12; i++) {
    if (cube.ep[i] >= 8) {
      positions.push(i);
      values.push(cube.ep[i] - 8);
    }
  }
  // Mirror: q_j = 11 - p_{3-j}, then rank sum C(q_j, j+1).
  let comb = 0;
  for (let j = 0; j < 4; j++) comb += cnk(11 - positions[3 - j], j + 1);
  return comb * 24 + permRank(values);
}
function sliceSet(c, s) {
  const comb = (s / 24) | 0;
  const perm = s % 24;
  const q = combUnrank(comb, 4, 12);
  const positions = [11 - q[3], 11 - q[2], 11 - q[1], 11 - q[0]];
  const order = permUnrank(perm, 4);
  for (let i = 0; i < 4; i++) c.ep[positions[i]] = 8 + order[i];
}
// Corners URF..DLF (values 0..5): position set ranked directly.
function corner6Get(cube) {
  const positions = [];
  const values = [];
  for (let i = 0; i < 8; i++) {
    if (cube.cp[i] >= 0 && cube.cp[i] <= 5) {
      positions.push(i);
      values.push(cube.cp[i]);
    }
  }
  return combRank(positions) * 720 + permRank(values);
}
function corner6Set(c, s) {
  const comb = (s / 720) | 0;
  const perm = s % 720;
  const positions = combUnrank(comb, 6, 8);
  const order = permUnrank(perm, 6);
  for (let i = 0; i < 6; i++) c.cp[positions[i]] = order[i];
}
// Edges UR..DF (values 0..5), meaningful in phase 2 where they stay on the
// U/D faces (positions 0..7), so the position set ranks below 28.
function edge6Get(cube) {
  const positions = [];
  const values = [];
  for (let i = 0; i < 12; i++) {
    if (cube.ep[i] >= 0 && cube.ep[i] <= 5) {
      positions.push(i);
      values.push(cube.ep[i]);
    }
  }
  return combRank(positions) * 720 + permRank(values);
}
function edge6Set(c, s) {
  const comb = (s / 720) | 0;
  const perm = s % 720;
  const positions = combUnrank(comb, 6, 8);
  const order = permUnrank(perm, 6);
  for (let i = 0; i < 6; i++) c.ep[positions[i]] = order[i];
}
function edge3Get(cube, lo) {
  const positions = [];
  const values = [];
  for (let i = 0; i < 12; i++) {
    if (cube.ep[i] >= lo && cube.ep[i] <= lo + 2) {
      positions.push(i);
      values.push(cube.ep[i] - lo);
    }
  }
  return combRank(positions) * 6 + permRank(values);
}
function edge3Set(c, s, lo) {
  const comb = (s / 6) | 0;
  const perm = s % 6;
  const positions = combUnrank(comb, 3, 12);
  const order = permUnrank(perm, 3);
  for (let i = 0; i < 3; i++) c.ep[positions[i]] = lo + order[i];
}
function parityGet(cube) {
  let s = 0;
  for (let i = 7; i >= 1; i--) for (let j = i - 1; j >= 0; j--) if (cube.cp[j] > cube.cp[i]) s++;
  return s % 2;
}

// -------------------------------------------------------------------- tables

const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16]; // U, U2, U', R2, F2, D, D2, D', L2, B2
const IN_MOVES2 = new Uint8Array(18);
for (const m of MOVES2) IN_MOVES2[m] = 1;

// Moves allowed after a move of face `last` (6 = none yet): never the same
// face twice running, and opposite faces only in the order U D, R L, F B.
const NEXT1 = [];
for (let last = 0; last <= 6; last++) {
  const out = [];
  for (let face = 0; face < 6; face++) {
    if (last === 6 || (face !== last && face !== last - 3)) {
      for (let p = 0; p < 3; p++) out.push(face * 3 + p);
    }
  }
  NEXT1.push(out);
}
const NEXT2 = [];
for (let last = 0; last <= 6; last++) {
  NEXT2.push(MOVES2.filter((m) => last === 6 || (((m / 3) | 0) !== last && ((m / 3) | 0) !== last - 3)));
}

// A quarter turn flips corner parity, a half turn does not.
const PARITY_MOVE = [];
for (let p = 0; p < 2; p++) {
  PARITY_MOVE.push([]);
  for (let m = 0; m < 18; m++) PARITY_MOVE[p].push(p ^ (m % 3 === 1 ? 0 : 1));
}

function buildMoveTable(size, set, get) {
  const table = new Int32Array(size * 18);
  for (let i = 0; i < size; i++) {
    const fresh = partialCube();
    set(fresh, i);
    for (let m = 0; m < 18; m++) {
      const work = { cp: fresh.cp.slice(), co: fresh.co.slice(), ep: fresh.ep.slice(), eo: fresh.eo.slice() };
      applyPartialMove(work, m);
      table[i * 18 + m] = get(work);
    }
  }
  return table;
}

// Breadth-first distances from state 0 over the given moves.
function buildPruneTable(size, moves, next) {
  const table = new Int8Array(size).fill(-1);
  table[0] = 0;
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const i = queue[head++];
    const d = table[i] + 1;
    for (const m of moves) {
      const j = next(i, m);
      if (table[j] < 0) {
        table[j] = d;
        queue[tail++] = j;
      }
    }
  }
  return table;
}

let T = null;
export function initTables() {
  if (T) return T;
  const twistMove = buildMoveTable(N_TWIST, twistSet, twistGet);
  const flipMove = buildMoveTable(N_FLIP, flipSet, flipGet);
  const sliceMove = buildMoveTable(N_SLICE, sliceSet, sliceGet);
  const corner6Move = buildMoveTable(N_CORNER6, corner6Set, corner6Get);
  const edge6Move = buildMoveTable(N_EDGE6, edge6Set, edge6Get);
  const edge3aMove = buildMoveTable(N_EDGE3, (c, s) => edge3Set(c, s, 0), (c) => edge3Get(c, 0));
  const edge3bMove = buildMoveTable(N_EDGE3, (c, s) => edge3Set(c, s, 3), (c) => edge3Get(c, 3));
  // Merge the two 3-edge coordinates into the 6-edge coordinate (phase-2
  // start): -1 where the two partial cubes claim the same slot.
  const merge = new Int32Array(336 * 336).fill(-1);
  for (let x = 0; x < 336; x++) {
    for (let y = 0; y < 336; y++) {
      const a = partialCube();
      edge3Set(a, x, 0);
      const b = partialCube();
      edge3Set(b, y, 3);
      let ok = true;
      for (let i = 0; i < 12; i++) {
        if (a.ep[i] >= 0) {
          if (b.ep[i] >= 0) {
            ok = false;
            break;
          }
          b.ep[i] = a.ep[i];
        }
      }
      merge[x * 336 + y] = ok ? edge6Get(b) : -1;
    }
  }
  const allMoves = [];
  for (let m = 0; m < 18; m++) allMoves.push(m);
  const sliceTwist = buildPruneTable(N_SLICE_COORD * N_TWIST, allMoves, (i, m) => {
    const slice = i % N_SLICE_COORD;
    const twist = (i / N_SLICE_COORD) | 0;
    return twistMove[twist * 18 + m] * N_SLICE_COORD + ((sliceMove[(slice * 24) * 18 + m] / 24) | 0);
  });
  const sliceFlip = buildPruneTable(N_SLICE_COORD * N_FLIP, allMoves, (i, m) => {
    const slice = i % N_SLICE_COORD;
    const flip = (i / N_SLICE_COORD) | 0;
    return flipMove[flip * 18 + m] * N_SLICE_COORD + ((sliceMove[(slice * 24) * 18 + m] / 24) | 0);
  });
  const sliceCornerParity = buildPruneTable(24 * N_CORNER6 * 2, MOVES2, (i, m) => {
    const parity = i % 2;
    const slice = ((i / 2) | 0) % 24;
    const c = (i / 48) | 0;
    return (corner6Move[c * 18 + m] * 24 + (sliceMove[slice * 18 + m] % 24)) * 2 + PARITY_MOVE[parity][m];
  });
  const sliceEdgeParity = buildPruneTable(24 * N_EDGE6 * 2, MOVES2, (i, m) => {
    const parity = i % 2;
    const slice = ((i / 2) | 0) % 24;
    const c = (i / 48) | 0;
    return (edge6Move[c * 18 + m] * 24 + (sliceMove[slice * 18 + m] % 24)) * 2 + PARITY_MOVE[parity][m];
  });
  T = { twistMove, flipMove, sliceMove, corner6Move, edge6Move, edge3aMove, edge3bMove, merge, sliceTwist, sliceFlip, sliceCornerParity, sliceEdgeParity };
  return T;
}

// -------------------------------------------------------------------- search

// Fixed work budget per cube per frame: the search counts nodes, never the
// clock, so two executions write the same bytes.
const NODES_PER_FRAME = 10000000;

function solveFrame(cube, nodesBudget, maxLength) {
  initTables();
  const flip0 = flipGet(cube);
  const twist0 = twistGet(cube);
  const slice0 = (sliceGet(cube) / 24) | 0;
  const parity0 = parityGet(cube);
  const corner60 = corner6Get(cube);
  const edge3a0 = edge3Get(cube, 0);
  const edge3b0 = edge3Get(cube, 3);

  const path = new Int8Array(64);
  let best = null;
  let bestLen = maxLength + 1;
  let spent = 0;
  let stop = false;
  const seen = new Set();

  const dist1 = (flip, twist, slice) =>
    Math.max(T.sliceFlip[N_SLICE_COORD * flip + slice], T.sliceTwist[N_SLICE_COORD * twist + slice]);
  const dist2 = (edge6, corner6, slicePerm, parity) =>
    Math.max(
      T.sliceEdgeParity[(edge6 * 24 + slicePerm) * 2 + parity],
      T.sliceCornerParity[(corner6 * 24 + slicePerm) * 2 + parity],
    );

  function phase2(depth, togo, edge6, corner6, slicePerm, parity, last) {
    if (++spent > nodesBudget) {
      stop = true;
      return false;
    }
    if (togo === 0) return dist2(edge6, corner6, slicePerm, parity) === 0;
    if (dist2(edge6, corner6, slicePerm, parity) > togo) return false;
    const next = NEXT2[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      if (
        phase2(
          depth + 1,
          togo - 1,
          T.edge6Move[edge6 * 18 + m],
          T.corner6Move[corner6 * 18 + m],
          T.sliceMove[slicePerm * 18 + m] % 24,
          PARITY_MOVE[parity][m],
          (m / 3) | 0,
        )
      ) {
        return true;
      }
      if (stop) return false;
    }
    return false;
  }

  function startPhase2(d1) {
    let corner6 = corner60;
    let parity = parity0;
    let edge3a = edge3a0;
    let edge3b = edge3b0;
    // The slice coordinate must be replayed whole: its position-set part
    // does not follow from the permutation part alone.
    let sliceFull = sliceGet(cube);
    for (let i = 0; i < d1; i++) {
      const m = path[i];
      corner6 = T.corner6Move[corner6 * 18 + m];
      sliceFull = T.sliceMove[sliceFull * 18 + m];
      parity = PARITY_MOVE[parity][m];
      edge3a = T.edge3aMove[edge3a * 18 + m];
      edge3b = T.edge3bMove[edge3b * 18 + m];
    }
    const slicePerm = sliceFull % 24;
    const edge6 = T.merge[edge3a * 336 + edge3b];
    if (edge6 < 0) return;
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    const key = ((((edge6 * 24 + slicePerm) * 2 + parity) * N_CORNER6 + corner6) * 6 + last);
    if (seen.has(key)) return;
    seen.add(key);
    const d2min = dist2(edge6, corner6, slicePerm, parity);
    for (let d2 = d2min; d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, edge6, corner6, slicePerm, parity, last)) {
        best = Array.from(path.subarray(0, d1 + d2));
        bestLen = d1 + d2;
        return;
      }
      if (stop) return;
    }
  }

  function phase1(depth, togo, flip, twist, slice, last) {
    if (++spent > nodesBudget) {
      stop = true;
      return;
    }
    if (togo === 0) {
      if (dist1(flip, twist, slice) === 0 && (depth === 0 || !IN_MOVES2[path[depth - 1]])) startPhase2(depth);
      return;
    }
    if (dist1(flip, twist, slice) > togo) return;
    const next = NEXT1[last];
    for (let k = 0; k < next.length; k++) {
      const m = next[k];
      path[depth] = m;
      phase1(
        depth + 1,
        togo - 1,
        T.flipMove[flip * 18 + m],
        T.twistMove[twist * 18 + m],
        (T.sliceMove[(slice * 24) * 18 + m] / 24) | 0,
        (m / 3) | 0,
      );
      if (stop) return;
    }
  }

  for (let d1 = 0; d1 < bestLen && !stop; d1++) phase1(0, d1, flip0, twist0, slice0, 6);
  return { moves: best, nodes: Math.min(spent, nodesBudget) };
}

// ------------------------------------------------------- rotated frames
// The two-phase search targets the U/D slice axis. Solving the same cube
// described in a rotated frame targets a different slice axis (F/B, R/L),
// and the shortest of the three searches wins. A frame is a rigid rotation
// of the whole cube: facelet positions and normals rotate together, and
// face names follow the rotated normals, so the transformed string is the
// same physical cube in a rotated frame and the solver's U/D axis means a
// different physical axis. A solution found in a rotated frame maps back
// through the inverse face map, same powers.

const FACE_NORMALS = { U: [0, 1, 0], R: [1, 0, 0], F: [0, 0, 1], D: [0, -1, 0], L: [-1, 0, 0], B: [0, 0, -1] };
function faceletPosition(face, n) {
  const r = ((n - 1) / 3) | 0;
  const c = (n - 1) % 3;
  switch (face) {
    case 'U': return [c - 1, 1, r - 1];
    case 'R': return [1, 1 - r, 1 - c];
    case 'F': return [c - 1, 1 - r, 1];
    case 'D': return [c - 1, -1, 1 - r];
    case 'L': return [-1, 1 - r, c - 1];
    case 'B': return [1 - c, 1 - r, -1];
    default: throw new Error(face);
  }
}
const NORMAL_TO_FACE = new Map(Object.entries(FACE_NORMALS).map(([f, n]) => [n.join(','), f]));
const FACELET_INDEX = new Map();
for (let f = 0; f < 6; f++) {
  for (let n = 1; n <= 9; n++) {
    FACELET_INDEX.set(faceletPosition(FACES[f], n).join(',') + '|' + FACE_NORMALS[FACES[f]].join(','), f * 9 + (n - 1));
  }
}
function makeFrame(rot) {
  const perm = new Array(54);
  const rename = new Array(6);
  for (let f = 0; f < 6; f++) rename[f] = NORMAL_TO_FACE.get(rot(FACE_NORMALS[FACES[f]]).join(','));
  for (let f = 0; f < 6; f++) {
    for (let n = 1; n <= 9; n++) {
      const i = f * 9 + (n - 1);
      perm[i] = FACELET_INDEX.get(rot(faceletPosition(FACES[f], n)).join(',') + '|' + rot(FACE_NORMALS[FACES[f]]).join(','));
    }
  }
  const inv = new Array(6);
  for (let f = 0; f < 6; f++) inv[FACES.indexOf(rename[f])] = f;
  return {
    apply(str) {
      const out = new Array(54);
      for (let i = 0; i < 54; i++) out[perm[i]] = rename[FACES.indexOf(str[i])];
      return out.join('');
    },
    // Map a move found in this frame back to the original frame.
    unmap(m) {
      return inv[(m / 3) | 0] * 3 + (m % 3);
    },
  };
}
const FRAMES = [
  null, // the cube as given: U/D axis
  makeFrame((v) => [v[0], -v[2], v[1]]), // U -> F: F/B axis
  makeFrame((v) => [v[1], -v[0], v[2]]), // U -> R: R/L axis
];

// Solve in all three frames with a fixed node budget each; keep the
// shortest solution. `options` overrides the budgets (tests only).
export function solve(cube, options = {}) {
  const nodesBudget = options.nodes ?? NODES_PER_FRAME;
  const maxLength = options.maxLength ?? 22;
  let best = null;
  let totalNodes = 0;
  for (const frame of FRAMES) {
    const target = frame ? Cube.fromFacelets(frame.apply(cube.toFacelets())) : cube;
    const { moves, nodes } = solveFrame(target, nodesBudget, maxLength);
    totalNodes += nodes;
    if (!moves) continue;
    const unmapped = frame ? moves.map((m) => frame.unmap(m)) : moves;
    if (!best || unmapped.length < best.length) best = unmapped;
  }
  return { moves: best, nodes: totalNodes };
}

// -------------------------------------------------------------------- entry

function main() {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  initTables();
  for (const id of readdirSync(I).sort()) {
    const dir = join(I, id);
    let st;
    try {
      st = statSync(dir);
    } catch {
      continue;
    }
    if (!st.isDirectory()) continue;
    const cube = Cube.fromFacelets(readFileSync(join(dir, 'cube.txt'), 'utf8').trim());
    if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
    const { moves } = solve(cube);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), (moves ?? []).map(moveName).join(' ') + '\n');
  }
}

const isMain = process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href;
if (isMain) main();
