// Exact nonogram solver for make.fun's "Build the best nonogram solver" bounty.
//
// Reads every /input/<id>/puzzle.txt and writes /output/<id>/solution.txt:
// one line a row, '#' filled, '.' empty.
//
// Method (written from scratch for this entry):
//  1. Exact line solving: for each row/column, forward/backward dynamic
//     programming over its block clues computes, for every cell, whether it
//     can be filled and whether it can be empty in some placement consistent
//     with the cells already known. Cells forced one way in every placement
//     are fixed; a line with no consistent placement is a contradiction.
//     Lines are re-solved to a fixed point through a work queue, seeded
//     only with the lines a change touches (incremental propagation).
//  2. Agreement probing ("fully probing"): for an unknown cell, run both
//     values through propagation. If one contradicts, the cell is fixed to
//     the other; if both succeed, every cell fixed identically in both
//     branches is a deduction. Rounds of this over the whole grid collapse
//     most puzzles; what is left is finished by exact backtracking.
//  3. Branching is guided by belief propagation: each line's marginals
//     (share of its consistent placements filling each cell, counted by
//     forward/backward DP) are combined over rows and columns, and the
//     most confident unknown cell is tried likely-first.
//  4. All budgets are counted in search nodes and probes, never in
//     wall-clock time, so two executions write byte-identical output. A
//     puzzle whose budget runs out is answered with its best-effort grid
//     (unknown cells as '.') so the run still completes and the other
//     puzzles still score.
//
// Node 22, erasable TypeScript only; no dependencies, no network, no clock.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;

// Deterministic work budgets (counted, never timed).
const NODES_PER_PUZZLE = 1000;
const NODES_TOTAL = 5000;
const PROBES_PER_PUZZLE = 40000;
const PROBES_TOTAL = 200000;
const AGREE_ROUNDS = 4;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  for (let r = 0; r < height!; r++) rows.push(clue(lines[1 + r]));
  const cols: number[][] = [];
  for (let c = 0; c < width!; c++) cols.push(clue(lines[1 + height! + c]));
  return { width: width!, height: height!, rows, cols };
}

// ---------------------------------------------------------------------------
// Exact line solving by forward/backward DP, with prefix sums so every
// "does this span hold a known cell" test is O(1).
// line: Int8Array of UNKNOWN/EMPTY/FILLED, clue: block lengths.
// Returns -1 contradiction, 0 no change, 1 changed (line mutated in place).
// ---------------------------------------------------------------------------

let dpPre = new Uint8Array(0);
let dpSuf = new Uint8Array(0);
let dpCapN = 0;
let dpCapK = 0;
const preEmpty = new Int32Array(256);
const preFilled = new Int32Array(256);

function dpAlloc(n: number, k: number): void {
  if (n > dpCapN || k > dpCapK) {
    dpCapN = Math.max(n, dpCapN);
    dpCapK = Math.max(k, dpCapK);
    dpPre = new Uint8Array((dpCapN + 1) * (dpCapK + 1));
    dpSuf = new Uint8Array((dpCapN + 1) * (dpCapK + 1));
  }
}

function buildPrefix(line: Int8Array): void {
  const n = line.length;
  preEmpty[0] = 0;
  preFilled[0] = 0;
  for (let i = 0; i < n; i++) {
    preEmpty[i + 1] = preEmpty[i]! + (line[i] === EMPTY ? 1 : 0);
    preFilled[i + 1] = preFilled[i]! + (line[i] === FILLED ? 1 : 0);
  }
}

function solveLine(line: Int8Array, clue: number[]): number {
  const n = line.length;
  const k = clue.length;
  dpAlloc(n, k);
  const W = dpCapK + 1;
  const at = (i: number, j: number): number => i * W + j;
  buildPrefix(line);

  // pre[i][j]: first j blocks fit inside the first i cells.
  dpPre.fill(0, 0, (n + 1) * W);
  dpPre[at(0, 0)] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let v = 0;
      // Cell i-1 stays empty.
      if (line[i - 1] !== FILLED && dpPre[at(i - 1, j)]) v = 1;
      // Block j-1 ends at cell i-1.
      if (j > 0) {
        const c = clue[j - 1]!;
        const s = i - c;
        if (s >= 0 && preEmpty[i]! - preEmpty[s]! === 0) {
          if (s === 0) { if (dpPre[at(0, j - 1)]) v = 1; }
          else if (line[s - 1] !== FILLED && dpPre[at(s - 1, j - 1)]) v = 1;
        }
      }
      dpPre[at(i, j)] = v;
    }
  }
  if (!dpPre[at(n, k)]) return -1;

  // suf[i][j]: blocks j..k-1 fit inside cells i..n-1.
  dpSuf.fill(0, 0, (n + 1) * W);
  dpSuf[at(n, k)] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let v = 0;
      // Cell i stays empty.
      if (line[i] !== FILLED && dpSuf[at(i + 1, j)]) v = 1;
      // Block j starts at cell i.
      if (j < k) {
        const c = clue[j]!;
        const e = i + c;
        if (e <= n && preEmpty[e]! - preEmpty[i]! === 0) {
          if (e === n) { if (dpSuf[at(n, j + 1)]) v = 1; }
          else if (line[e] !== FILLED && dpSuf[at(e + 1, j + 1)]) v = 1;
        }
      }
      dpSuf[at(i, j)] = v;
    }
  }

  let changed = 0;
  for (let i = 0; i < n; i++) {
    if (line[i] !== UNKNOWN) continue;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (dpPre[at(i, j)] && dpSuf[at(i + 1, j)]) { canEmpty = true; break; }
    }
    let canFill = false;
    for (let j = 0; j < k && !canFill; j++) {
      const c = clue[j]!;
      const sMin = Math.max(0, i - c + 1);
      const sMax = Math.min(i, n - c);
      for (let s = sMin; s <= sMax; s++) {
        if (preEmpty[s + c]! - preEmpty[s]! !== 0) continue;
        if (s > 0 && line[s - 1] === FILLED) continue;
        if (s + c < n && line[s + c] === FILLED) continue;
        const preOk = s === 0 ? j === 0 : !!dpPre[at(s - 1, j)];
        const sufOk = s + c === n ? j + 1 === k : !!dpSuf[at(s + c + 1, j + 1)];
        if (preOk && sufOk) { canFill = true; break; }
      }
    }
    if (!canFill && !canEmpty) return -1;
    if (!canFill) { line[i] = EMPTY; changed = 1; }
    else if (!canEmpty) { line[i] = FILLED; changed = 1; }
  }
  return changed;
}

// ---------------------------------------------------------------------------
// Belief propagation marginals: per line, the share of its consistent
// placements filling each cell, by forward/backward counting DP in doubles.
// Combined over rows and columns, they rank the branching cells.
// ---------------------------------------------------------------------------

let dpF = new Float64Array(0);
let dpB = new Float64Array(0);

function lineMarginals(line: Int8Array, clue: number[]): Float64Array | null {
  const n = line.length;
  const k = clue.length;
  dpAlloc(n, k);
  const W = dpCapK + 1;
  const at = (i: number, j: number): number => i * W + j;
  buildPrefix(line);
  if (dpF.length < (dpCapN + 1) * (dpCapK + 1)) {
    dpF = new Float64Array((dpCapN + 1) * (dpCapK + 1));
    dpB = new Float64Array((dpCapN + 1) * (dpCapK + 1));
  }
  dpF.fill(0, 0, (n + 1) * W);
  dpB.fill(0, 0, (n + 1) * W);
  dpF[at(0, 0)] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= k; j++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += dpF[at(i - 1, j)];
      if (j > 0) {
        const c = clue[j - 1]!;
        const s = i - c;
        if (s >= 0 && preEmpty[i]! - preEmpty[s]! === 0) {
          if (s === 0) v += dpF[at(0, j - 1)];
          else if (line[s - 1] !== FILLED) v += dpF[at(s - 1, j - 1)];
        }
      }
      dpF[at(i, j)] = v;
    }
  }
  const total = dpF[at(n, k)];
  if (total === 0) return null;
  dpB[at(n, k)] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = k; j >= 0; j--) {
      let v = 0;
      if (line[i] !== FILLED) v += dpB[at(i + 1, j)];
      if (j < k) {
        const c = clue[j]!;
        const e = i + c;
        if (e <= n && preEmpty[e]! - preEmpty[i]! === 0) {
          if (e === n) v += dpB[at(n, j + 1)];
          else if (line[e] !== FILLED) v += dpB[at(e + 1, j + 1)];
        }
      }
      dpB[at(i, j)] = v;
    }
  }
  const marg = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    if (line[i] === FILLED) { marg[i] = 1; continue; }
    if (line[i] === EMPTY) { marg[i] = 0; continue; }
    let fill = 0;
    for (let j = 0; j < k; j++) {
      const c = clue[j]!;
      const sMin = Math.max(0, i - c + 1);
      const sMax = Math.min(i, n - c);
      for (let s = sMin; s <= sMax; s++) {
        if (preEmpty[s + c]! - preEmpty[s]! !== 0) continue;
        if (s > 0 && line[s - 1] === FILLED) continue;
        if (s + c < n && line[s + c] === FILLED) continue;
        const pre = s === 0 ? (j === 0 ? 1 : 0) : dpF[at(s - 1, j)];
        const suf = s + c === n ? (j + 1 === k ? 1 : 0) : dpB[at(s + c + 1, j + 1)];
        fill += pre! * suf!;
      }
    }
    marg[i] = fill / total;
  }
  return marg;
}

function combinedMarginals(g: Grid): Float64Array {
  const { W, H } = g;
  const out = new Float64Array(W * H).fill(0.5);
  const lineBuf = new Int8Array(Math.max(W, H));
  const rowM: (Float64Array | null)[] = [];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) lineBuf[x] = g.cells[y * W + x]!;
    rowM.push(lineMarginals(lineBuf.subarray(0, W), g.rows[y]!));
  }
  const colM: (Float64Array | null)[] = [];
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) lineBuf[y] = g.cells[y * W + x]!;
    colM.push(lineMarginals(lineBuf.subarray(0, H), g.cols[x]!));
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const idx = y * W + x;
      if (g.cells[idx] !== UNKNOWN) { out[idx] = g.cells[idx] === FILLED ? 1 : 0; continue; }
      const a = rowM[y]![x]!;
      const b = colM[x]![y]!;
      const ab = a * b;
      const denom = ab + (1 - a) * (1 - b);
      out[idx] = denom > 0 ? ab / denom : 0.5;
    }
  }
  return out;
}

// ---------------------------------------------------------------------------
// Whole-grid solver: trail-based undo, incremental propagation, agreement
// probing rounds, belief-guided backtracking search.
// ---------------------------------------------------------------------------

class Grid {
  readonly W: number;
  readonly H: number;
  readonly rows: number[][];
  readonly cols: number[][];
  cells: Int8Array; // row-major, UNKNOWN/EMPTY/FILLED
  unknown: number;
  trail: number[] = []; // indices fixed since the last mark, for undo

  constructor(p: Puzzle, cells?: Int8Array) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.cells = cells ?? new Int8Array(this.W * this.H);
    let u = 0;
    for (let i = 0; i < this.cells.length; i++) if (this.cells[i] === UNKNOWN) u++;
    this.unknown = u;
  }

  mark(): number { return this.trail.length; }

  undoTo(m: number): void {
    while (this.trail.length > m) {
      const idx = this.trail.pop()!;
      this.cells[idx] = UNKNOWN;
      this.unknown++;
    }
  }

  // Propagate the given lines to a fixed point. Returns false on contradiction.
  // `seed` holds line ids: 0..H-1 rows, H..H+W-1 columns.
  propagate(seed: number[]): boolean {
    const { W, H } = this;
    const total = W + H;
    const queue: number[] = seed.slice();
    const inQueue = new Uint8Array(total);
    for (const l of queue) inQueue[l] = 1;
    const lineBuf = new Int8Array(Math.max(W, H));
    let head = 0;
    while (head < queue.length) {
      const l = queue[head++]!;
      inQueue[l] = 0;
      if (l < H) {
        const base = l * W;
        for (let x = 0; x < W; x++) lineBuf[x] = this.cells[base + x]!;
        const r = solveLine(lineBuf.subarray(0, W), this.rows[l]!);
        if (r === -1) return false;
        if (r === 1) {
          for (let x = 0; x < W; x++) {
            if (this.cells[base + x] !== lineBuf[x]) {
              this.cells[base + x] = lineBuf[x]!;
              this.trail.push(base + x);
              this.unknown--;
              const cl = H + x;
              if (!inQueue[cl]) { queue.push(cl); inQueue[cl] = 1; }
            }
          }
        }
      } else {
        const x = l - H;
        for (let y = 0; y < H; y++) lineBuf[y] = this.cells[y * W + x]!;
        const r = solveLine(lineBuf.subarray(0, H), this.cols[x]!);
        if (r === -1) return false;
        if (r === 1) {
          for (let y = 0; y < H; y++) {
            if (this.cells[y * W + x] !== lineBuf[y]) {
              this.cells[y * W + x] = lineBuf[y]!;
              this.trail.push(y * W + x);
              this.unknown--;
              if (!inQueue[y]) { queue.push(y); inQueue[y] = 1; }
            }
          }
        }
      }
    }
    return true;
  }
}

interface SearchState {
  nodes: number; // search nodes spent in this puzzle
  totalNodes: number; // search nodes spent across the whole set
  probes: number; // probes spent in this puzzle
  totalProbes: number; // probes spent across the whole set
  budget: number; // this puzzle's node budget
  totalBudget: number; // the set's node budget
  probeBudget: number; // this puzzle's probe budget
  totalProbeBudget: number; // the set's probe budget
}

function budgetLeft(st: SearchState): boolean {
  return st.nodes < st.budget && st.totalNodes < st.totalBudget &&
    st.probes < st.probeBudget && st.totalProbes < st.totalProbeBudget;
}

function allLines(g: Grid): number[] {
  const out: number[] = [];
  for (let l = 0; l < g.W + g.H; l++) out.push(l);
  return out;
}

// Probe one cell with one value through propagation, returning the cells it
// fixed (index -> value), or null on contradiction. The grid is unchanged.
function probeBranch(g: Grid, cell: number, value: number, st: SearchState): Map<number, number> | null {
  st.probes++;
  st.totalProbes++;
  const mark = g.mark();
  g.cells[cell] = value;
  g.trail.push(cell);
  g.unknown--;
  const ok = g.propagate([cell % g.W + g.H, Math.floor(cell / g.W)]);
  let vals: Map<number, number> | null = null;
  if (ok) {
    vals = new Map<number, number>();
    for (let t = mark; t < g.trail.length; t++) {
      const idx = g.trail[t]!;
      vals.set(idx, g.cells[idx]!);
    }
  }
  g.undoTo(mark);
  return vals;
}

// One agreement-probing round over every unknown cell, in row-major order.
// Returns false on contradiction, else the number of cells deduced.
function agreementRound(g: Grid, st: SearchState): number | false {
  const W = g.W;
  const H = g.H;
  let deduced = 0;
  for (let cell = 0; cell < W * H; cell++) {
    if (g.cells[cell] !== UNKNOWN) continue;
    if (!budgetLeft(st)) return deduced;
    const f = probeBranch(g, cell, FILLED, st);
    const e = probeBranch(g, cell, EMPTY, st);
    if (f === null && e === null) return false;
    if (f === null || e === null) {
      // One value contradicts: the cell must be the other.
      const v = f === null ? EMPTY : FILLED;
      const mark = g.mark();
      g.cells[cell] = v;
      g.trail.push(cell);
      g.unknown--;
      if (!g.propagate([cell % W + g.H, Math.floor(cell / W)])) {
        g.undoTo(mark);
        return false;
      }
      deduced++;
      continue;
    }
    // Both branches succeed: fix cells set identically in both.
    const agree: [number, number][] = [];
    for (const [idx, val] of f) {
      if (idx === cell) continue;
      if (e.get(idx) === val) agree.push([idx, val]);
    }
    if (agree.length > 0) {
      const mark = g.mark();
      const seedLines: number[] = [];
      const seen = new Uint8Array(W + H);
      for (const [idx, val] of agree) {
        if (g.cells[idx] !== UNKNOWN) continue;
        g.cells[idx] = val;
        g.trail.push(idx);
        g.unknown--;
        const r = idx % W + H;
        const c = Math.floor(idx / W);
        if (!seen[r]) { seen[r] = 1; seedLines.push(r); }
        if (!seen[c]) { seen[c] = 1; seedLines.push(c); }
      }
      if (!g.propagate(seedLines)) {
        g.undoTo(mark);
        return false;
      }
      deduced += agree.length;
    }
  }
  return deduced;
}

function search(g: Grid, st: SearchState, seed: number[]): boolean {
  if (!budgetLeft(st)) return false;
  st.nodes++;
  st.totalNodes++;
  if (!g.propagate(seed)) return false;
  if (g.unknown === 0) return true;

  for (let round = 0; round < AGREE_ROUNDS; round++) {
    const d = agreementRound(g, st);
    if (d === false) return false;
    if (g.unknown === 0) return true;
    if (d === 0) break;
    if (!budgetLeft(st)) return false;
  }
  if (g.unknown === 0) return true;

  // Branch on the most confident unknown cell, likely value first.
  const marg = combinedMarginals(g);
  let best = -1;
  let bestD = -1;
  for (let i = 0; i < marg.length; i++) {
    if (g.cells[i] !== UNKNOWN) continue;
    const d = Math.max(marg[i]!, 1 - marg[i]!);
    if (d > bestD) { bestD = d; best = i; }
  }
  if (best === -1) return true;
  const p = marg[best]!;
  const order = p > 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const mark = g.mark();
    g.cells[best] = v;
    g.trail.push(best);
    g.unknown--;
    if (search(g, st, [best % g.W + g.H, Math.floor(best / g.W)])) return true;
    g.undoTo(mark);
    if (!budgetLeft(st)) return false;
  }
  return false;
}

function solvePuzzle(p: Puzzle, st: SearchState): Int8Array {
  const g = new Grid(p);
  search(g, st, allLines(g));
  return g.cells;
}

function render(cells: Int8Array, width: number, height: number): string {
  const lines: string[] = [];
  for (let y = 0; y < height; y++) {
    let s = '';
    for (let x = 0; x < width; x++) {
      s += cells[y * width + x] === FILLED ? '#' : '.';
    }
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  const st: SearchState = {
    nodes: 0, totalNodes: 0, probes: 0, totalProbes: 0,
    budget: NODES_PER_PUZZLE, totalBudget: NODES_TOTAL,
    probeBudget: PROBES_PER_PUZZLE, totalProbeBudget: PROBES_TOTAL,
  };
  for (const id of ids) {
    const text = readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    st.nodes = 0; // fresh per-puzzle node budget; total budgets still bind
    st.probes = 0;
    const cells = solvePuzzle(puzzle, st);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), render(cells, puzzle.width, puzzle.height));
  }
}

main();
