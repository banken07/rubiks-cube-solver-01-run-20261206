// main.ts — Rubik's Cube solver v2 (run 20261206), written from scratch.
//
// Two-phase Kociemba, own code, stdlib only. Design verified by spike5
// (6 Dec 2026, 2 independent sessions + Legend first-hand):
//   - combined phase-1 pruning tables: TwistFlip (2187x2048),
//     UDSliceTwist (495x2187), UDSliceFlip (495x2048), BFS at runtime;
//   - P1_CAP 30000 phase-1 candidates per depth, streaming phase-1
//     (phase-2 runs on each phase-1 solution as found);
//   - phase-2 transposition table as a hash-table array (2^21 slots);
//   - 3 orientations (identity, -90deg about X, +90deg about Z);
//   - D1_MAX 12, D2_MAX 18, node budget 10M per cube.
// All move/pruning tables are generated at runtime from 3D geometry, so
// nothing is copied from any existing solver. Deterministic: fixed node
// budgets, fixed move order, no clock, no randomness.
//
// IO contract: reads MAKEFUN_INPUT_DIR/<id>/cube.txt (54-letter facelet
// string, Kociemba order U,R,F,D,L,B), writes
// MAKEFUN_OUTPUT_DIR/<id>/solution.txt (space-separated moves).
// argv[2]/argv[3] are a manual fallback for local testing.
import { readFileSync, writeFileSync, mkdirSync } from "node:fs";

// ---------------------------------------------------------------------------
// Facelet geometry
// ---------------------------------------------------------------------------
// Face ids: 0=U, 1=R, 2=F, 3=D, 4=L, 5=B. Facelet i (0..53) is on face
// floor(i/9); inside a face, j = i%9, row = floor(j/3), col = j%3.
const FACE_OF = "URFDLB";
const FACE_ID: Record<string, number> = { U: 0, R: 1, F: 2, D: 3, L: 4, B: 5 };

// 3D sticker positions. Axes: +X=R, +Y=U, +Z=F. Net orientation fixes each
// sticker's (x, y, z): U rows run B->F, R rows U->D, F rows U->D,
// D rows F->B, L rows U->D, B rows U->D (cols as drawn in the net).
const POS: Array<[number, number, number]> = [];
const NRM: Array<[number, number, number]> = [];
for (let i = 0; i < 54; i++) {
  const f = (i / 9) | 0;
  const j = i % 9;
  const r = (j / 3) | 0;
  const c = j % 3;
  if (f === 0) { POS.push([c - 1, 1, r - 1]); NRM.push([0, 1, 0]); }
  else if (f === 1) { POS.push([1, 1 - r, 1 - c]); NRM.push([1, 0, 0]); }
  else if (f === 2) { POS.push([c - 1, 1 - r, 1]); NRM.push([0, 0, 1]); }
  else if (f === 3) { POS.push([c - 1, -1, 1 - r]); NRM.push([0, -1, 0]); }
  else if (f === 4) { POS.push([-1, 1 - r, c - 1]); NRM.push([-1, 0, 0]); }
  else { POS.push([1 - c, 1 - r, -1]); NRM.push([0, 0, -1]); }
}
function stickerKey(p: [number, number, number], n: [number, number, number]): string {
  return p[0] + "," + p[1] + "," + p[2] + "|" + n[0] + "," + n[1] + "," + n[2];
}
const STICKER_AT = new Map<string, number>();
for (let i = 0; i < 54; i++) STICKER_AT.set(stickerKey(POS[i], NRM[i]), i);

// A clockwise turn seen from outside the face is a -90deg rotation about
// the face's outward normal (right-hand rule).
type Rot3 = (x: number, y: number, z: number) => [number, number, number];
const FACE_ROT: Rot3[] = [
  (x, y, z) => [-z, y, x],   // U
  (x, y, z) => [x, z, -y],   // R
  (x, y, z) => [y, -x, z],   // F
  (x, y, z) => [z, y, -x],   // D
  (x, y, z) => [x, -z, y],   // L
  (x, y, z) => [-y, x, z],   // B
];
// The position component that must equal +/-1 for a sticker to turn
// with the face (U: y=1, R: x=1, F: z=1, D: y=-1, L: x=-1, B: z=-1).
const FACE_AXIS = [1, 0, 2, 1, 0, 2];
const FACE_SIGN = [1, 1, 1, -1, -1, -1];

// FACE_PERM[f][j] = i: after a clockwise turn of face f, the sticker now
// at position j came from position i (new[j] = old[perm[j]]).
const FACE_PERM: number[][] = [];
for (let f = 0; f < 6; f++) {
  const perm = new Array<number>(54);
  const rot = FACE_ROT[f];
  const ax = FACE_AXIS[f];
  const sg = FACE_SIGN[f];
  for (let i = 0; i < 54; i++) {
    const p = POS[i];
    let j = i;
    if (p[ax] === sg) {
      const p2 = rot(p[0], p[1], p[2]);
      const n2 = rot(NRM[i][0], NRM[i][1], NRM[i][2]);
      j = STICKER_AT.get(stickerKey(p2, n2))!;
    }
    perm[j] = i;
  }
  FACE_PERM.push(perm);
}
function composePerm(a: number[], b: number[]): number[] {
  const out = new Array<number>(54);
  for (let j = 0; j < 54; j++) out[j] = a[b[j]];
  return out;
}
// 18 moves: for face f, variants [clockwise, half, prime].
const MOVE_FACELET_PERM: number[][] = [];
for (let f = 0; f < 6; f++) {
  const p1 = FACE_PERM[f];
  const p2 = composePerm(p1, p1);
  const p3 = composePerm(p2, p1);
  MOVE_FACELET_PERM.push(p1, p2, p3);
}
const MOVE_NAMES = [
  "U", "U2", "U'", "R", "R2", "R'", "F", "F2", "F'",
  "D", "D2", "D'", "L", "L2", "L'", "B", "B2", "B'",
];
// Phase-2 moves (G1 subgroup): U,U',U2,D,D',D2,R2,L2,F2,B2 in 18-move indexing.
const G1_MOVES = [0, 2, 1, 9, 11, 10, 4, 13, 7, 16];

function applyFaceletPerm(s: string, perm: number[]): string {
  const out = new Array<string>(54);
  for (let j = 0; j < 54; j++) out[j] = s[perm[j]];
  return out.join("");
}
const SOLVED_FACELETS = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB";

// ---------------------------------------------------------------------------
// Cubie model
// ---------------------------------------------------------------------------
// Corners 0..7: URF UFL ULB UBR DFR DLF DBL DRB. Edges 0..11:
// UR UF UL UB DR DF DL DB FR FL BL BR.
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
// Piece colours, primary colour first (U/D for corners and U/D edges,
// F/B for middle-slice edges).
const CORNER_COLOR = [
  [0, 1, 2], [0, 2, 4], [0, 4, 5], [0, 5, 1],
  [3, 2, 1], [3, 4, 2], [3, 5, 4], [3, 1, 5],
];
const EDGE_COLOR = [
  [0, 1], [0, 2], [0, 4], [0, 5], [3, 1], [3, 2],
  [3, 4], [3, 5], [2, 1], [2, 4], [5, 4], [5, 1],
];
function colorKey2(a: number, b: number): string { return a < b ? a + "," + b : b + "," + a; }
function colorKey3(a: number, b: number, c: number): string {
  return [a, b, c].sort((x, y) => x - y).join(",");
}
const EDGE_PIECE_BY_COLORS = new Map<string, number>();
for (let k = 0; k < 12; k++) EDGE_PIECE_BY_COLORS.set(colorKey2(EDGE_COLOR[k][0], EDGE_COLOR[k][1]), k);
const CORNER_PIECE_BY_COLORS = new Map<string, number>();
for (let k = 0; k < 8; k++) CORNER_PIECE_BY_COLORS.set(colorKey3(CORNER_COLOR[k][0], CORNER_COLOR[k][1], CORNER_COLOR[k][2]), k);

interface Cubie { cp: number[]; co: number[]; ep: number[]; eo: number[]; }

function faceletsToCubie(s: string): Cubie {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) {
    const fl = CORNER_FACELET[i];
    const cols = [FACE_ID[s[fl[0]]], FACE_ID[s[fl[1]]], FACE_ID[s[fl[2]]]];
    cp[i] = CORNER_PIECE_BY_COLORS.get(colorKey3(cols[0], cols[1], cols[2]))!;
    const primary = CORNER_COLOR[cp[i]][0];
    // Orientation = index of the facelet holding the piece's primary colour.
    co[i] = cols[0] === primary ? 0 : cols[1] === primary ? 1 : 2;
  }
  for (let i = 0; i < 12; i++) {
    const fl = EDGE_FACELET[i];
    const cols = [FACE_ID[s[fl[0]]], FACE_ID[s[fl[1]]]];
    ep[i] = EDGE_PIECE_BY_COLORS.get(colorKey2(cols[0], cols[1]))!;
    const primary = EDGE_COLOR[ep[i]][0];
    eo[i] = cols[0] === primary ? 0 : 1;
  }
  return { cp, co, ep, eo };
}

function cubieToFacelets(c: Cubie): string {
  const out = new Array<string>(54);
  // Centres never move.
  out[4] = "U"; out[13] = "R"; out[22] = "F"; out[31] = "D"; out[40] = "L"; out[49] = "B";
  for (let i = 0; i < 8; i++) {
    const piece = c.cp[i];
    const cols = CORNER_COLOR[piece];
    const fl = CORNER_FACELET[i];
    for (let k = 0; k < 3; k++) out[fl[(k + c.co[i]) % 3]] = FACE_OF[cols[k]];
  }
  for (let i = 0; i < 12; i++) {
    const piece = c.ep[i];
    const cols = EDGE_COLOR[piece];
    const fl = EDGE_FACELET[i];
    if (c.eo[i] === 0) { out[fl[0]] = FACE_OF[cols[0]]; out[fl[1]] = FACE_OF[cols[1]]; }
    else { out[fl[0]] = FACE_OF[cols[1]]; out[fl[1]] = FACE_OF[cols[0]]; }
  }
  return out.join("");
}
function solvedCubie(): Cubie {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
           ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}
function isSolvedCubie(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// Cubie move tables, derived from the facelet permutations: apply each move
// to the solved cube at facelet level, convert to cubies, and record how
// every piece moved. MOVE_CP[m][i] = the piece now at position i came from
// MOVE_CP[m][i]; orientation deltas are stored the same way.
const MOVE_CP: number[][] = [];
const MOVE_CO: number[][] = [];
const MOVE_EP: number[][] = [];
const MOVE_EO: number[][] = [];
for (let m = 0; m < 18; m++) {
  const moved = faceletsToCubie(applyFaceletPerm(SOLVED_FACELETS, MOVE_FACELET_PERM[m]));
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) { cp[i] = moved.cp[i]; co[i] = moved.co[i]; }
  for (let i = 0; i < 12; i++) { ep[i] = moved.ep[i]; eo[i] = moved.eo[i]; }
  MOVE_CP.push(cp); MOVE_CO.push(co); MOVE_EP.push(ep); MOVE_EO.push(eo);
}
// Reusable temp arrays for applyMoveInPlace (no allocation in the hot path).
const TMP_CP = new Array<number>(8);
const TMP_CO = new Array<number>(8);
const TMP_EP = new Array<number>(12);
const TMP_EO = new Array<number>(12);
// Apply move m to cubie c in place (no allocation; used on a scratch cubie
// in the hot path). new cp[i] = old cp[MOVE_CP[m][i]], etc.
function applyMoveInPlace(c: Cubie, m: number): void {
  const mcp = MOVE_CP[m], mco = MOVE_CO[m], mep = MOVE_EP[m], meo = MOVE_EO[m];
  const ocp = c.cp, oco = c.co, oep = c.ep, oeo = c.eo;
  for (let i = 0; i < 8; i++) { TMP_CP[i] = ocp[mcp[i]]; TMP_CO[i] = (oco[mcp[i]] + mco[i]) % 3; }
  for (let i = 0; i < 12; i++) { TMP_EP[i] = oep[mep[i]]; TMP_EO[i] = oeo[mep[i]] ^ meo[i]; }
  for (let i = 0; i < 8; i++) { c.cp[i] = TMP_CP[i]; c.co[i] = TMP_CO[i]; }
  for (let i = 0; i < 12; i++) { c.ep[i] = TMP_EP[i]; c.eo[i] = TMP_EO[i]; }
}
function copyCubie(dst: Cubie, src: Cubie): void {
  for (let i = 0; i < 8; i++) { dst.cp[i] = src.cp[i]; dst.co[i] = src.co[i]; }
  for (let i = 0; i < 12; i++) { dst.ep[i] = src.ep[i]; dst.eo[i] = src.eo[i]; }
}
function applyMoves(c: Cubie, moves: number[]): Cubie {
  // Pure version (allocates), used only for final verification by replay.
  let cur = c;
  for (const m of moves) {
    const next = solvedCubie();
    copyCubie(next, cur);
    applyMoveInPlace(next, m);
    cur = next;
  }
  return cur;
}

// ---------------------------------------------------------------------------
// Coordinates
// ---------------------------------------------------------------------------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const Cnk: number[][] = [];
for (let n = 0; n <= 12; n++) {
  Cnk.push([]);
  for (let k = 0; k <= 4; k++) {
    if (k === 0) Cnk[n][k] = 1;
    else if (k > n) Cnk[n][k] = 0;
    else Cnk[n][k] = Cnk[n - 1][k - 1] + Cnk[n - 1][k];
  }
}
function twistIdx(co: number[]): number {
  let idx = 0;
  for (let i = 0; i < 7; i++) idx += co[i] * (3 ** i);
  return idx;
}
function flipIdx(eo: number[]): number {
  let idx = 0;
  for (let i = 0; i < 11; i++) idx += eo[i] * (2 ** i);
  return idx;
}
function sliceIdx(ep: number[]): number {
  // Sorted positions of the 4 slice pieces (8..11); combinadic index,
  // inverted so the solved arrangement (slice pieces in slots 8..11) is 0.
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return 494 - (Cnk[pos[0]][1] + Cnk[pos[1]][2] + Cnk[pos[2]][3] + Cnk[pos[3]][4]);
}
function permIdx8(p: number[]): number {
  let idx = 0;
  for (let i = 0; i < 7; i++) {
    let smaller = 0;
    for (let j = i + 1; j < 8; j++) if (p[j] < p[i]) smaller++;
    idx += smaller * FACT[7 - i];
  }
  return idx;
}
function slicePermIdx(ep: number[]): number {
  // Order of the 4 slice pieces inside slots 8..11, factorial index.
  const q = [ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8];
  let idx = 0;
  for (let i = 0; i < 3; i++) {
    let smaller = 0;
    for (let j = i + 1; j < 4; j++) if (q[j] < q[i]) smaller++;
    idx += smaller * FACT[3 - i];
  }
  return idx;
}
interface Coords { tw: number; fl: number; sl: number; cp: number; ep: number; sp: number; }
function coordsOf(c: Cubie): Coords {
  return {
    tw: twistIdx(c.co), fl: flipIdx(c.eo), sl: sliceIdx(c.ep),
    cp: permIdx8(c.cp), ep: permIdx8(c.ep.slice(0, 8)), sp: slicePermIdx(c.ep),
  };
}

// Representative cubie states realising each coordinate value (used to
// build the coordinate move tables by direct application of the moves).
function repTwist(v: number): Cubie {
  const co = [0, 0, 0, 0, 0, 0, 0, 0];
  let sum = 0;
  for (let i = 0; i < 7; i++) { co[i] = v % 3; v = (v / 3) | 0; sum += co[i]; }
  co[7] = (3 - (sum % 3)) % 3;
  const c = solvedCubie(); c.co = co; return c;
}
function repFlip(v: number): Cubie {
  const eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
  let sum = 0;
  for (let i = 0; i < 11; i++) { eo[i] = v % 2; v = (v / 2) | 0; sum += eo[i]; }
  eo[11] = sum % 2;
  const c = solvedCubie(); c.eo = eo; return c;
}
function decodeSlice(v: number): number[] {
  const pos = [0, 0, 0, 0];
  let rem = v;
  for (let k = 4; k >= 1; k--) {
    let n = k - 1;
    while (Cnk[n + 1][k] <= rem) n++;
    pos[k - 1] = n;
    rem -= Cnk[n][k];
  }
  return pos;
}
function repSlice(v: number): Cubie {
  const pos = decodeSlice(494 - v);
  const ep = new Array<number>(12);
  const rest = [0, 1, 2, 3, 4, 5, 6, 7];
  let r = 0;
  for (let i = 0; i < 12; i++) {
    if (pos.includes(i)) ep[i] = 8 + pos.indexOf(i);
    else ep[i] = rest[r++];
  }
  const c = solvedCubie(); c.ep = ep; return c;
}
function decodePerm8(v: number): number[] {
  const items = [0, 1, 2, 3, 4, 5, 6, 7];
  const out = new Array<number>(8);
  let rem = v;
  for (let i = 0; i < 8; i++) {
    const f = FACT[7 - i];
    const k = (rem / f) | 0;
    rem -= k * f;
    out[i] = items.splice(k, 1)[0];
  }
  return out;
}
function repCornerPerm(v: number): Cubie {
  const c = solvedCubie(); c.cp = decodePerm8(v); return c;
}
function repEdgePerm8(v: number): Cubie {
  const c = solvedCubie();
  const p = decodePerm8(v);
  for (let i = 0; i < 8; i++) c.ep[i] = p[i];
  return c;
}
function repSlicePerm(v: number): Cubie {
  const items = [8, 9, 10, 11];
  const out = new Array<number>(4);
  let rem = v;
  for (let i = 0; i < 4; i++) {
    const f = FACT[3 - i];
    const k = (rem / f) | 0;
    rem -= k * f;
    out[i] = items.splice(k, 1)[0];
  }
  const c = solvedCubie();
  for (let i = 0; i < 4; i++) c.ep[8 + i] = out[i];
  return c;
}

// ---------------------------------------------------------------------------
// Coordinate move tables + pruning tables (generated at runtime by BFS)
// ---------------------------------------------------------------------------
function buildCoordMoveTable(
  size: number, moves: number[], rep: (v: number) => Cubie,
  read: (c: Cubie) => number,
): Uint16Array {
  const tab = new Uint16Array(size * moves.length);
  for (let v = 0; v < size; v++) {
    const base = rep(v);
    for (let mi = 0; mi < moves.length; mi++) {
      const next = solvedCubie();
      copyCubie(next, base);
      applyMoveInPlace(next, moves[mi]);
      tab[v * moves.length + mi] = read(next);
    }
  }
  return tab;
}
function buildPruneTable(size: number, nMoves: number, moveTab: Uint16Array): Uint8Array {
  const pr = new Uint8Array(size).fill(255);
  pr[0] = 0;
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const v = queue[head++];
    const d = pr[v];
    for (let mi = 0; mi < nMoves; mi++) {
      const w = moveTab[v * nMoves + mi];
      if (pr[w] === 255) { pr[w] = d + 1; queue[tail++] = w; }
    }
  }
  return pr;
}
const ALL18 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
const TW_MOVE = buildCoordMoveTable(2187, ALL18, repTwist, (c) => twistIdx(c.co));
const FL_MOVE = buildCoordMoveTable(2048, ALL18, repFlip, (c) => flipIdx(c.eo));
const SL_MOVE = buildCoordMoveTable(495, ALL18, repSlice, (c) => sliceIdx(c.ep));
const CP_MOVE = buildCoordMoveTable(40320, G1_MOVES, repCornerPerm, (c) => permIdx8(c.cp));
const EP_MOVE = buildCoordMoveTable(40320, G1_MOVES, repEdgePerm8, (c) => permIdx8(c.ep.slice(0, 8)));
const SP_MOVE = buildCoordMoveTable(24, G1_MOVES, repSlicePerm, (c) => slicePermIdx(c.ep));
const TW_PRUNE = buildPruneTable(2187, 18, TW_MOVE);
const FL_PRUNE = buildPruneTable(2048, 18, FL_MOVE);
const SL_PRUNE = buildPruneTable(495, 18, SL_MOVE);
const CP_PRUNE = buildPruneTable(40320, 10, CP_MOVE);
const EP_PRUNE = buildPruneTable(40320, 10, EP_MOVE);
const SP_PRUNE = buildPruneTable(24, 10, SP_MOVE);

// ---------------------------------------------------------------------------
// Combined phase-1 pruning tables (the v2 upgrade)
// ---------------------------------------------------------------------------
// TwistFlip (2187x2048), UDSliceTwist (495x2187), UDSliceFlip (495x2048):
// each is the exact distance-to-G1 in the joint coordinate, so the max of
// the three is always >= max(TW, FL, SL) and prunes far harder. Built by
// BFS over the joint state using the single-coordinate move tables.
function buildCombined(
  size: number,
  decodeA: (v: number) => number,
  decodeB: (v: number) => number,
  step: (a: number, b: number, m: number) => number,
): Uint8Array {
  const pr = new Uint8Array(size).fill(255);
  pr[0] = 0;
  const queue = new Int32Array(size);
  let head = 0, tail = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const v = queue[head++];
    const d = pr[v];
    const a = decodeA(v), b = decodeB(v);
    for (let m = 0; m < 18; m++) {
      const w = step(a, b, m);
      if (pr[w] === 255) { pr[w] = d + 1; queue[tail++] = w; }
    }
  }
  return pr;
}
const TF_PRUNE = buildCombined(2187 * 2048, (v) => v >>> 11, (v) => v & 2047,
  (tw, fl, m) => TW_MOVE[tw * 18 + m] * 2048 + FL_MOVE[fl * 18 + m]);
const UST_PRUNE = buildCombined(495 * 2187, (v) => (v / 2187) | 0, (v) => v % 2187,
  (sl, tw, m) => SL_MOVE[sl * 18 + m] * 2187 + TW_MOVE[tw * 18 + m]);
const USF_PRUNE = buildCombined(495 * 2048, (v) => (v / 2048) | 0, (v) => v % 2048,
  (sl, fl, m) => SL_MOVE[sl * 18 + m] * 2048 + FL_MOVE[fl * 18 + m]);

// Combined phase-1 heuristic: max of the three joint distances.
function hCombined(tw: number, fl: number, sl: number): number {
  const a = TF_PRUNE[tw * 2048 + fl];
  const b = UST_PRUNE[sl * 2187 + tw];
  const c = USF_PRUNE[sl * 2048 + fl];
  return a > b ? (a > c ? a : c) : (b > c ? b : c);
}

// ---------------------------------------------------------------------------
// Whole-cube rotations (multi-orientation search)
// ---------------------------------------------------------------------------
// Rotate every sticker (no layer test). rotX maps F -> U, rotZ maps R -> U.
function rotationPerm(rot: Rot3): number[] {
  const perm = new Array<number>(54);
  for (let i = 0; i < 54; i++) {
    const p2 = rot(POS[i][0], POS[i][1], POS[i][2]);
    const n2 = rot(NRM[i][0], NRM[i][1], NRM[i][2]);
    perm[STICKER_AT.get(stickerKey(p2, n2))!] = i;
  }
  return perm;
}
function invertPerm(p: number[]): number[] {
  const inv = new Array<number>(54);
  for (let j = 0; j < 54; j++) inv[p[j]] = j;
  return inv;
}
const ROT_PERMS: number[][] = [
  (() => { const id = new Array<number>(54); for (let i = 0; i < 54; i++) id[i] = i; return id; })(),
  rotationPerm((x, y, z) => [x, z, -y]),   // -90deg about X: F -> U
  rotationPerm((x, y, z) => [-y, x, z]),   // +90deg about Z: R -> U
];
// ROT_MOVE_MAP[o][m] = the original-frame move equal to move m in
// orientation o. Conjugation: conj[j] = rot[m[rotInv[j]]].
const ROT_MOVE_MAP: number[][] = ROT_PERMS.map((rot) => {
  const rinv = invertPerm(rot);
  const map = new Array<number>(18);
  for (let m = 0; m < 18; m++) {
    const mp = MOVE_FACELET_PERM[m];
    const conj = new Array<number>(54);
    for (let j = 0; j < 54; j++) conj[j] = rot[mp[rinv[j]]];
    let found = -1;
    for (let k = 0; k < 18; k++) {
      let same = true;
      for (let j = 0; j < 54; j++) if (MOVE_FACELET_PERM[k][j] !== conj[j]) { same = false; break; }
      if (same) { found = k; break; }
    }
    map[m] = found;
  }
  return map;
});
function orientFacelets(s: string, o: number): string {
  return o === 0 ? s : applyFaceletPerm(s, ROT_PERMS[o]);
}

// ---------------------------------------------------------------------------
// IDA* search (coordinate based, deterministic: fixed order, node budget)
// ---------------------------------------------------------------------------
let NODE_COUNT = 0;
let NODE_LIMIT = 0;
let ABORTED = false;
const OPPOSITE = [3, 4, 5, 0, 1, 2]; // opposite face of 0..5

// Phase-2 transposition table as a hash-table array (2^21 slots, stamp per
// depth iteration). A state key includes prevFace because the allowed moves
// depend on it. Revisiting a state at >= depth cannot find anything the
// earlier visit missed, so the subtree is pruned.
const TT_SIZE = 1 << 21;
const TT_MASK = TT_SIZE - 1;
const TT_HI = new Int32Array(TT_SIZE);
const TT_LO = new Int32Array(TT_SIZE);
const TT_DEP = new Int8Array(TT_SIZE);
const TT_STAMP = new Int32Array(TT_SIZE);
let TT_CUR = 1;

// Scratch cubie reused by the phase-1 callback (no allocation in the hot
// path): the mid-cube after a phase-1 prefix is built here by copying the
// oriented start cube and applying the prefix moves in place.
const SCRATCH = solvedCubie();

interface Dfs1Ctx {
  onFound: (p1: Int8Array, d1: number) => boolean;
}
// Recursive phase-1 DFS with the combined heuristic inlined. path is a
// flat Int8Array shared down the recursion; cap stops enumeration after
// P1_CAP phase-1 solutions at this depth.
function dfs1Fast(
  tw: number, fl: number, sl: number, depth: number, maxDepth: number,
  prevFace: number, path: Int8Array, cap: { n: number; cap: number }, ctx: Dfs1Ctx,
): boolean {
  if (ABORTED || cap.n >= cap.cap) return false;
  NODE_COUNT++;
  if (NODE_COUNT > NODE_LIMIT) { ABORTED = true; return false; }
  if (depth === maxDepth) {
    if (tw === 0 && fl === 0 && sl === 0) { cap.n++; return ctx.onFound(path, depth); }
    return false;
  }
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (f === prevFace) continue;
    if (prevFace >= 0 && OPPOSITE[f] === prevFace && f < prevFace) continue; // opposite faces commute
    const ntw = TW_MOVE[tw * 18 + m];
    const nfl = FL_MOVE[fl * 18 + m];
    const nsl = SL_MOVE[sl * 18 + m];
    const a = TF_PRUNE[ntw * 2048 + nfl];
    const b = UST_PRUNE[nsl * 2187 + ntw];
    const c = USF_PRUNE[nsl * 2048 + nfl];
    const hb = a > b ? (a > c ? a : c) : (b > c ? b : c);
    if (depth + 1 + hb > maxDepth) continue;
    path[depth] = m;
    if (dfs1Fast(ntw, nfl, nsl, depth + 1, maxDepth, f, path, cap, ctx)) return true;
    if (ABORTED || cap.n >= cap.cap) return false;
  }
  return false;
}

function dfs2(
  cp: number, ep: number, sp: number, depth: number, maxDepth: number,
  prevFace: number, path: number[],
): boolean {
  NODE_COUNT++;
  if (NODE_COUNT > NODE_LIMIT) { ABORTED = true; return false; }
  if (depth === maxDepth) return cp === 0 && ep === 0 && sp === 0;
  if (depth + Math.max(CP_PRUNE[cp], EP_PRUNE[ep], SP_PRUNE[sp]) > maxDepth) return false;
  // Exact-key TT probe (up to 8 slots, linear probing).
  const key = ((cp * 40320 + ep) * 24 + sp) * 7 + (prevFace + 1);
  const khi = (key / 4294967296) | 0;
  const klo = key >>> 0;
  const h = (Math.imul(cp, 40503) ^ Math.imul(ep, 8803) ^ Math.imul(sp, 97) ^ (prevFace + 1)) & TT_MASK;
  for (let probe = 0; probe < 8; probe++) {
    const idx = (h + probe) & TT_MASK;
    if (TT_STAMP[idx] !== TT_CUR) {
      TT_STAMP[idx] = TT_CUR; TT_HI[idx] = khi; TT_LO[idx] = klo; TT_DEP[idx] = depth + 1;
      break;
    }
    if (TT_HI[idx] === khi && TT_LO[idx] === klo) {
      if (TT_DEP[idx] - 1 <= depth) return false;
      TT_DEP[idx] = depth + 1;
      break;
    }
  }
  for (let mi = 0; mi < 10; mi++) {
    const m = G1_MOVES[mi];
    const f = (m / 3) | 0;
    if (f === prevFace) continue;
    if (prevFace >= 0 && OPPOSITE[f] === prevFace && f < prevFace) continue;
    const ncp = CP_MOVE[cp * 10 + mi];
    const nep = EP_MOVE[ep * 10 + mi];
    const nsp = SP_MOVE[sp * 10 + mi];
    if (depth + 1 + Math.max(CP_PRUNE[ncp], EP_PRUNE[nep], SP_PRUNE[nsp]) > maxDepth) continue;
    path.push(m);
    if (dfs2(ncp, nep, nsp, depth + 1, maxDepth, f, path)) return true;
    path.pop();
    if (ABORTED) return false;
  }
  return false;
}
function phase2Solve(cp: number, ep: number, sp: number, limit: number): number[] | null {
  const lb = Math.max(CP_PRUNE[cp], EP_PRUNE[ep], SP_PRUNE[sp]);
  for (let d = lb; d <= limit; d++) {
    TT_CUR++;
    if (TT_CUR > 2000000000) { TT_STAMP.fill(0); TT_CUR = 1; }
    const path: number[] = [];
    if (dfs2(cp, ep, sp, 0, d, -1, path)) return path;
    if (ABORTED) return null;
  }
  return null;
}

const D1_MAX = 12;
const D2_MAX = 18;
const P1_CAP = 30000;

function solveOne(facelets: string, nodeLimit: number): { moves: number[]; nodes: number } {
  NODE_COUNT = 0;
  NODE_LIMIT = nodeLimit;
  ABORTED = false;
  let best: number[] | null = null;
  let bestLen = Infinity;
  const path = new Int8Array(13);
  for (let o = 0; o < ROT_PERMS.length; o++) {
    if (ABORTED) break;
    const c0 = faceletsToCubie(orientFacelets(facelets, o));
    const co = coordsOf(c0);
    const lb1 = hCombined(co.tw, co.fl, co.sl);
    const ctx: Dfs1Ctx = {
      onFound: (p1arr, d1) => {
        // Mid-cube after the phase-1 prefix, built on the scratch cubie.
        copyCubie(SCRATCH, c0);
        for (let i = 0; i < d1; i++) applyMoveInPlace(SCRATCH, p1arr[i]);
        const c2 = coordsOf(SCRATCH);
        const lb2 = Math.max(CP_PRUNE[c2.cp], EP_PRUNE[c2.ep], SP_PRUNE[c2.sp]);
        if (d1 + lb2 < bestLen) {
          const lim = bestLen === Infinity ? D2_MAX : Math.min(D2_MAX, bestLen - 1 - d1);
          if (lim >= lb2) {
            const p2 = phase2Solve(c2.cp, c2.ep, c2.sp, lim);
            if (p2 !== null && d1 + p2.length < bestLen) {
              bestLen = d1 + p2.length;
              const total: number[] = [];
              for (let i = 0; i < d1; i++) total.push(ROT_MOVE_MAP[o][p1arr[i]]);
              for (const m of p2) total.push(ROT_MOVE_MAP[o][m]);
              best = total;
            }
          }
        }
        return d1 >= bestLen || ABORTED;
      },
    };
    // Stream phase-1 solutions: run phase-2 on each one as soon as it is
    // found, instead of collecting them all first.
    for (let d1 = lb1; d1 <= D1_MAX && d1 < bestLen && !ABORTED; d1++) {
      const cap = { n: 0, cap: P1_CAP };
      dfs1Fast(co.tw, co.fl, co.sl, 0, d1, -1, path, cap, ctx);
    }
  }
  return { moves: best ?? [], nodes: NODE_COUNT };
}

// ---------------------------------------------------------------------------
// IO
// ---------------------------------------------------------------------------
function main(): void {
  // Interface: the harness sets MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR
  // (temp dirs in grade-local, /input and /output mounts on the server).
  // argv[2]/argv[3] are a manual fallback.
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? process.argv[2] ?? "/input";
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? process.argv[3] ?? "/output";
  // Node budget per cube (spike-verified): the combined search finishes
  // before the budget on the practice set (~37.6M of 100M total).
  const NODE_BUDGET_PER_CUBE = 10_000_000;
  for (let k = 1; k <= 10; k++) {
    const id = "i" + String(k).padStart(3, "0");
    const facelets = readFileSync(`${inputDir}/${id}/cube.txt`, "utf8").trim();
    const cubie = faceletsToCubie(facelets);
    let r = solveOne(facelets, NODE_BUDGET_PER_CUBE);
    let moves = r.moves;
    // Verify by replay; a single bounded retry (3x budget) if the first
    // attempt found nothing. Any unsolved cube fails the all-10 gate, so a
    // failed cube is worth the extra time.
    if (!isSolvedCubie(applyMoves(cubie, moves))) {
      const r2 = solveOne(facelets, NODE_BUDGET_PER_CUBE * 3);
      if (r2.moves.length > 0 && isSolvedCubie(applyMoves(cubie, r2.moves))) {
        moves = r2.moves;
      }
    }
    mkdirSync(`${outputDir}/${id}`, { recursive: true });
    writeFileSync(`${outputDir}/${id}/solution.txt`, moves.map((m) => MOVE_NAMES[m]).join(" ") + "\n", "utf8");
  }
}
main();
