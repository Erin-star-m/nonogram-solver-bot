// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// One program answers 10 puzzles in a set. Small and mid puzzles are
// solved exactly: line solving to a fixed point, probing, and depth-first
// search over single-cell branches. Large dense puzzles (where that exact
// search cannot finish) go to a belief-propagation solver: BP over the
// line automata gives a near-solution grid, exact line re-optimization
// descends its min-flips energy, and an exact finisher search over the
// uncertain cells completes it, with seeded perturbation rounds between
// attempts. All budgets are fixed work counts (line solves, search
// nodes, iterations), never the clock, and the only randomness is a
// PRNG seeded from the puzzle's own clues, so two executions write the
// same bytes. A puzzle nothing completes is answered with the best grid
// found (or its line-solved partial), a valid answer in the stated
// format.
// Node 22, standard library only. Local run on the practice set:
//   MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=<out> node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

/** Parse puzzle.txt: "<width> <height>", then one clue line a row, then one a column. */
function parsePuzzle(text) {
  const lines = text.trimEnd().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const parse = (s) => (s === '0' ? [] : s.split(' ').map(Number));
  const rows = lines.slice(1, 1 + height).map(parse);
  const cols = lines.slice(1 + height, 1 + height + width).map(parse);
  return { width, height, rows, cols };
}

/**
 * One line solved exactly: `line` (cells) against `clue`. Writes the cells
 * every consistent arrangement agrees on into `out`, and answers true; or
 * answers false when no arrangement fits. Forward/backward dynamic
 * programming over the blocks: fwd[j][i] is whether the first j blocks fit
 * in the first i cells, bwd[j][i] whether blocks j.. fit from cell i on.
 */
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const fwd = new Uint8Array((k + 1) * (L + 1));
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * (L + 1) + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * (L + 1) + s - 1] === 1;
      }
      fwd[j * (L + 1) + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * (L + 1) + L] !== 1) return false;
  const bwd = new Uint8Array((k + 1) * (L + 2));
  for (let i = 0; i <= L; i++) bwd[k * (L + 2) + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * (L + 2) + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * (L + 2) + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * (L + 2) + e + 1] === 1;
      }
      bwd[j * (L + 2) + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * (L + 1) + c] === 1 && bwd[j * (L + 2) + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * (L + 1) + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * (L + 2) + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * (L + 2) + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const canBeEmpty = canEmpty[c] === 1;
    if (!canFill && !canBeEmpty) return false;
    out[c] = canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

/** The clues of one line of cells. */
function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

/** Whether a grid with no unknown cell satisfies every clue. */
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) if (!same(lineClue(Array.from({ length: H }, (_, y) => grid[y * W + x])), cols[x])) return false;
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place). Only the
 * dirty lines are revisited (all of them by default). Answers
 * {status: 'solved' | 'stuck' | 'contradiction', work} in line solves spent.
 */
function lineSolve(puzzle, grid, budget = Infinity, dirtyRows = null, dirtyCols = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

/** Line solving with one cell set, on a copy: the copy and its status. */
function trial(puzzle, grid, cell, value, budget) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = lineSolve(puzzle, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

/**
 * Probing on `grid` (changed in place): line solving, then each unknown cell
 * tried filled and empty. A value that contradicts is ruled out (the other
 * is set, with everything its trial settled); cells both trials agree on
 * are set; it goes on until a full pass moves nothing.
 */
function probe(puzzle, grid, budget = Infinity) {
  let work = 0;
  let r = lineSolve(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(puzzle, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = lineSolve(puzzle, grid, budget - work);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

/** The unknown cell to branch on: the first unknown cell of the line with the fewest unknown cells. */
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

/**
 * Depth-first search for one solution, within `budget` line solves.
 * Every node is settled by probing (line solving plus cell trials); the
 * branch cell is the first unknown cell of the line with the fewest
 * unknowns, filled tried first. {solution, work, complete}: complete when
 * the whole tree was searched (or a solution found) within the budget.
 */
function search(puzzle, budget) {
  let work = 0;
  let solution = null;
  let out = false;
  const settle = (grid) => {
    const r = probe(puzzle, grid, budget - work);
    work += r.work;
    if (work > budget) out = true;
    return r.status;
  };
  const visit = (grid) => {
    if (out || solution) return;
    const status = settle(grid);
    if (out || status === 'contradiction') return;
    if (status === 'solved') {
      solution = grid;
      return;
    }
    const cell = branchCell(puzzle, grid);
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      visit(g);
      if (out || solution) return;
    }
  };
  visit(new Int8Array(puzzle.width * puzzle.height));
  return { solution, work, complete: !out };
}

/** FNV-1a hash of a puzzle's clues: the seed source for the big solver. */
function hashPuzzle(p) {
  let h = 2166136261 >>> 0;
  const mix = (n) => {
    h ^= (n + 1) >>> 0;
    h = Math.imul(h, 16777619);
  };
  mix(p.width);
  mix(p.height);
  for (const clue of [...p.rows, ...p.cols]) {
    mix(clue.length);
    for (const v of clue) mix(v);
  }
  return h >>> 0;
}

/** mulberry32: a small seeded PRNG. The big solver's only randomness. */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * The run automaton of one clue: states are (block, offset in or after the
 * block). t0/t1 give the next state on an empty/filled cell (-1: none);
 * accept marks the states a complete line may end in.
 */
function buildAutomaton(clue) {
  const k = clue.length;
  const off = new Int32Array(k + 1);
  let S = 0;
  for (let j = 0; j < k; j++) {
    off[j] = S;
    S += clue[j] + 1;
  }
  off[k] = S;
  S += 1;
  const t0 = new Int32Array(S).fill(-1);
  const t1 = new Int32Array(S).fill(-1);
  for (let j = 0; j < k; j++) {
    const o = off[j];
    const len = clue[j];
    t0[o] = o;
    t1[o] = o + 1;
    for (let r = 1; r < len; r++) t1[o + r] = o + r + 1;
    t0[o + len] = off[j + 1];
  }
  t0[off[k]] = off[k];
  const accept = new Uint8Array(S);
  accept[off[k]] = 1;
  if (k > 0) accept[off[k - 1] + clue[k - 1]] = 1;
  return { S, t0, t1, accept, start: 0 };
}

const BP_F = new Float64Array(300 * 160);
const BP_B = new Float64Array(300 * 160);
const BP_N = new Float64Array(300 * 160);

/**
 * Posterior probability of each cell of a line being filled, given the
 * per-cell priors `p` and the line's clue automaton: forward/backward
 * passes over the automaton, each step renormalized. Writes into `out`;
 * answers the total weight of the line's arrangements (0: none fits).
 */
function linePosterior(auto, p, n, out) {
  const { S, t0, t1, accept } = auto;
  for (let s = 0; s < S; s++) BP_F[s] = 0;
  BP_F[auto.start] = 1;
  for (let i = 0; i < n; i++) {
    const cur = i * S;
    const nxt = (i + 1) * S;
    for (let s = 0; s < S; s++) BP_N[nxt + s] = 0;
    for (let s = 0; s < S; s++) {
      const f = BP_F[cur + s];
      if (f === 0) continue;
      const a = t0[s];
      if (a >= 0) BP_N[nxt + a] += f * (1 - p[i]);
      const b = t1[s];
      if (b >= 0) BP_N[nxt + b] += f * p[i];
    }
    let sum = 0;
    for (let s = 0; s < S; s++) sum += BP_N[nxt + s];
    if (sum === 0) return 0;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) BP_F[nxt + s] = BP_N[nxt + s] * inv;
  }
  let total = 0;
  for (let s = 0; s < S; s++) if (accept[s]) total += BP_F[n * S + s];
  if (total === 0) return 0;
  for (let s = 0; s < S; s++) BP_B[n * S + s] = accept[s];
  for (let i = n - 1; i >= 0; i--) {
    const cur = i * S;
    const nxt = (i + 1) * S;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let v = 0;
      const a = t0[s];
      if (a >= 0) v += (1 - p[i]) * BP_B[nxt + a];
      const b = t1[s];
      if (b >= 0) v += p[i] * BP_B[nxt + b];
      BP_B[cur + s] = v;
      sum += v;
    }
    const inv = sum > 0 ? 1 / sum : 0;
    for (let s = 0; s < S; s++) BP_B[cur + s] *= inv;
  }
  for (let i = 0; i < n; i++) {
    const cur = i * S;
    const nxt = (i + 1) * S;
    let num = 0;
    let den = 0;
    for (let s = 0; s < S; s++) {
      const f = BP_F[cur + s];
      if (f === 0) continue;
      const b = t1[s];
      if (b >= 0) num += f * p[i] * BP_B[nxt + b];
      const a = t0[s];
      if (a >= 0) den += f * (1 - p[i]) * BP_B[nxt + a];
    }
    den += num;
    out[i] = den > 0 ? num / den : p[i];
  }
  return total;
}

const BP_CLAMP = 25;
const clampL = (v) => Math.max(-BP_CLAMP, Math.min(BP_CLAMP, v));
const sigmoid = (l) => 1 / (1 + Math.exp(-l));

/**
 * Belief propagation over the grid: each line sends every cell the
 * extrinsic log-odds of it being filled (the line's posterior with the
 * cell's incoming message divided back out), damped, for a fixed number
 * of iterations. Answers the per-cell belief log-odds (row message +
 * column message + the density prior from the clues), or null if some
 * line's arrangements all die (not expected with soft priors).
 */
function bpBeliefs(puzzle, iters) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowAuto = rows.map(buildAutomaton);
  const colAuto = cols.map(buildAutomaton);
  let totalFilled = 0;
  for (const c of rows) for (const v of c) totalFilled += v;
  const priorL = Math.log(totalFilled / (W * H - totalFilled));
  const msgR = new Float64Array(W * H);
  const msgC = new Float64Array(W * H);
  const pLine = new Float64Array(Math.max(W, H));
  const qLine = new Float64Array(Math.max(W, H));
  const alpha = 0.6;
  for (let it = 0; it < iters; it++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) pLine[x] = sigmoid(msgC[y * W + x] + priorL);
      if (linePosterior(rowAuto[y], pLine, W, qLine) === 0) return null;
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        const inL = msgC[idx] + priorL;
        const postL = Math.log((qLine[x] + 1e-12) / (1 - qLine[x] + 1e-12));
        msgR[idx] = clampL((1 - alpha) * msgR[idx] + alpha * clampL(postL - inL));
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) pLine[y] = sigmoid(msgR[y * W + x] + priorL);
      if (linePosterior(colAuto[x], pLine, H, qLine) === 0) return null;
      for (let y = 0; y < H; y++) {
        const idx = y * W + x;
        const inL = msgR[idx] + priorL;
        const postL = Math.log((qLine[y] + 1e-12) / (1 - qLine[y] + 1e-12));
        msgC[idx] = clampL((1 - alpha) * msgC[idx] + alpha * clampL(postL - inL));
      }
    }
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) belief[i] = msgR[i] + msgC[i] + priorL;
  return belief;
}

const MF_F = new Int32Array(64 * 300);
const MF_PRE = new Int32Array(300);

/**
 * The min-flips cost of one line: the fewest cells of `get(0..n-1)` to
 * flip for the line to satisfy `clue`, by dynamic programming over the
 * blocks. `forcePos`/`forceVal` evaluate the line with one cell held to
 * a value, for the re-optimization weights.
 */
function lineMinFlips(get, n, clue, forcePos = -1, forceVal = 0) {
  const bit = (i) => (i === forcePos ? forceVal : get(i));
  MF_PRE[0] = 0;
  for (let i = 0; i < n; i++) MF_PRE[i + 1] = MF_PRE[i] + bit(i);
  const k = clue.length;
  const S = n + 1;
  for (let i = 0; i <= n; i++) MF_F[i] = MF_PRE[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * S;
    const prev = (j - 1) * S;
    for (let i = 0; i <= n; i++) {
      let best = 1e9;
      if (i > 0) {
        const c = MF_F[row + i - 1] + bit(i - 1);
        if (c < best) best = c;
      }
      const s = i - len;
      if (s >= 0) {
        const blockCost = len - (MF_PRE[i] - MF_PRE[s]);
        let cand = 1e9;
        if (j === 1) cand = MF_PRE[s] + blockCost;
        else if (s > 0) cand = MF_F[prev + s - 1] + bit(s - 1) + blockCost;
        if (cand < best) best = cand;
      }
      MF_F[row + i] = best;
    }
  }
  return MF_F[k * S + n];
}

const WP_F = new Float64Array(64 * 300);
const WP_CH = new Int8Array(64 * 300);

/**
 * The block starts of the placement of `clue` in a line of length `n`
 * minimizing the sum of `w` over the filled cells (weighted placement DP).
 */
function bestPlacement(clue, n, w) {
  const k = clue.length;
  const S = n + 1;
  if (k === 0) return [];
  for (let i = 0; i <= n; i++) {
    WP_F[i] = 0;
    WP_CH[i] = 0;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * S;
    const prev = (j - 1) * S;
    for (let i = 0; i <= n; i++) {
      let best = Infinity;
      let ch = 0;
      if (i > 0 && WP_F[row + i - 1] < Infinity) {
        best = WP_F[row + i - 1];
        ch = 0;
      }
      const s = i - len;
      if (s >= 0) {
        let bw = 0;
        for (let t = s; t < i; t++) bw += w[t];
        let cand = Infinity;
        if (j === 1) cand = bw;
        else if (s > 0 && WP_F[prev + s - 1] < Infinity) cand = WP_F[prev + s - 1] + bw;
        if (cand < best) {
          best = cand;
          ch = 1;
        }
      }
      WP_F[row + i] = best;
      WP_CH[row + i] = ch;
    }
  }
  const starts = new Array(k);
  let j = k;
  let i = n;
  while (j > 0) {
    const len = clue[j - 1];
    const row = j * S;
    if (WP_CH[row + i] === 0) {
      i--;
      continue;
    }
    const s = i - len;
    starts[j - 1] = s;
    i = j === 1 ? 0 : s - 1;
    j--;
  }
  return starts;
}

/** The rows and columns of a complete grid whose clues it breaks. */
function badLines(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const br = [];
  const bc = [];
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) br.push(y);
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) bc.push(x);
  }
  return { br, bc };
}

/**
 * Strict propagation for the finisher: like lineSolve, but every dirty
 * line is solved even when it has no unknown cell, so a completed line
 * that breaks its clue is a contradiction at once (lineSolve skips such
 * lines and would let the search below them run on). Seeded with the
 * rows/columns to start from (all of them by default).
 */
function propagateStrict(puzzle, grid, seedRows = null, seedCols = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (seedRows) for (const y of seedRows) rowDirty[y] = 1;
  else rowDirty.fill(1);
  if (seedCols) for (const x of seedCols) colDirty[x] = 1;
  else colDirty.fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          if (rowBuf[x] !== UNKNOWN) return 'contradiction';
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          if (colBuf[y] !== UNKNOWN) return 'contradiction';
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

/** Finisher node allowance shared across the whole set (a count, never the clock). */
const FIN_BUDGET = { left: 30000 };

/**
 * Exact finisher: depth-first search over the `freeSet` cells of a
 * near-solution `baseGrid` (all other cells held at its values), settled
 * by line solving at every node. Branch cells are the hot set's (broken
 * lines') least certain cells first, then any free cell's; values are
 * tried in belief order. `maxNodes` caps the search.
 */
function finisher(puzzle, baseGrid, belief, freeSet, hotSet, maxNodes) {
  const { width: W, height: H } = puzzle;
  const start = Int8Array.from(baseGrid);
  for (const i of freeSet) start[i] = UNKNOWN;
  const r0 = propagateStrict(puzzle, start);
  if (r0 === 'solved') return { solved: true, grid: start, nodes: 0 };
  if (r0 === 'contradiction') return { solved: false, nodes: 0 };
  let nodes = 0;
  const stack = [start];
  while (stack.length) {
    const grid = stack.pop();
    if (++nodes > maxNodes) return { solved: false, nodes, fail: 'budget' };
    let best = -1;
    let bestAbs = Infinity;
    for (let i = 0; i < W * H; i++) {
      if (grid[i] !== UNKNOWN || !hotSet.has(i)) continue;
      const a = Math.abs(belief[i]);
      if (a < bestAbs) {
        bestAbs = a;
        best = i;
      }
    }
    if (best < 0) {
      for (let i = 0; i < W * H; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const a = Math.abs(belief[i]);
        if (a < bestAbs) {
          bestAbs = a;
          best = i;
        }
      }
    }
    if (best < 0) continue;
    const bx = best % W;
    const by = (best / W) | 0;
    const order = belief[best] >= 0 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (let t = order.length - 1; t >= 0; t--) {
      const g2 = grid.slice();
      g2[best] = order[t];
      const r = propagateStrict(puzzle, g2, [by], [bx]);
      if (r === 'solved') return { solved: true, grid: g2, nodes };
      if (r === 'stuck') stack.push(g2);
    }
  }
  return { solved: false, nodes, fail: 'exhausted' };
}

/**
 * Solve a large puzzle (where the exact search of the small path cannot
 * finish): belief propagation gives a near-solution grid, exact line
 * re-optimization descends its min-flips energy, and an exact finisher
 * searches the cells the first two are unsure of, with iterated
 * perturbation rounds in between. Falls back to the best grid found
 * (valid format, unknown-free) when nothing completes.
 */
function solveBig(puzzle) {
  const { width: W, height: H, rows, cols } = puzzle;
  const belief = bpBeliefs(puzzle, 50);
  if (!belief) {
    const grid = new Int8Array(W * H);
    lineSolve(puzzle, grid);
    return grid;
  }
  const rand = mulberry32((hashPuzzle(puzzle) ^ 0x9e3779b9) >>> 0);
  const bits = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) bits[i] = belief[i] > 0 ? 1 : 0;
  const toGrid = (b) => {
    const g = new Int8Array(W * H);
    for (let i = 0; i < W * H; i++) g[i] = b[i] ? FILLED : EMPTY;
    return g;
  };
  if (verify(puzzle, toGrid(bits))) return toGrid(bits);
  const rowGet = (y) => (i) => bits[y * W + i];
  const colGet = (x) => (i) => bits[i * W + x];
  const rc = new Int32Array(H);
  const cc = new Int32Array(W);
  const recompute = () => {
    let e = 0;
    for (let y = 0; y < H; y++) {
      rc[y] = lineMinFlips(rowGet(y), W, rows[y]);
      e += rc[y];
    }
    for (let x = 0; x < W; x++) {
      cc[x] = lineMinFlips(colGet(x), H, cols[x]);
      e += cc[x];
    }
    return e;
  };
  let energy = recompute();
  const w = new Float64Array(Math.max(W, H));
  function reoptRow(y) {
    let base = 0;
    for (let x = 0; x < W; x++) {
      const cur = bits[y * W + x];
      const alt = lineMinFlips(colGet(x), H, cols[x], y, cur ^ 1);
      const filledCost = cur === 1 ? cc[x] : alt;
      const emptyCost = cur === 1 ? alt : cc[x];
      w[x] = filledCost - emptyCost;
      base += emptyCost;
    }
    const st = bestPlacement(rows[y], W, w);
    let newColSum = base;
    for (let j = 0; j < st.length; j++) for (let t = 0; t < rows[y][j]; t++) newColSum += w[st[j] + t];
    let colSum = 0;
    for (let x = 0; x < W; x++) colSum += cc[x];
    if (energy - rc[y] - colSum + newColSum >= energy) return false;
    for (let x = 0; x < W; x++) bits[y * W + x] = 0;
    for (let j = 0; j < st.length; j++) for (let t = 0; t < rows[y][j]; t++) bits[y * W + st[j] + t] = 1;
    energy = recompute();
    return true;
  }
  function reoptCol(x) {
    let base = 0;
    for (let y = 0; y < H; y++) {
      const cur = bits[y * W + x];
      const alt = lineMinFlips(rowGet(y), W, rows[y], x, cur ^ 1);
      const filledCost = cur === 1 ? rc[y] : alt;
      const emptyCost = cur === 1 ? alt : rc[y];
      w[y] = filledCost - emptyCost;
      base += emptyCost;
    }
    const st = bestPlacement(cols[x], H, w);
    let newRowSum = base;
    for (let j = 0; j < st.length; j++) for (let t = 0; t < cols[x][j]; t++) newRowSum += w[st[j] + t];
    let rowSum = 0;
    for (let y = 0; y < H; y++) rowSum += rc[y];
    if (energy - cc[x] - rowSum + newRowSum >= energy) return false;
    for (let y = 0; y < H; y++) bits[y * W + x] = 0;
    for (let j = 0; j < st.length; j++) for (let t = 0; t < cols[x][j]; t++) bits[(st[j] + t) * W + x] = 1;
    energy = recompute();
    return true;
  }
  function descend() {
    let improved = true;
    let guard = 0;
    while (improved && guard++ < 60 && energy > 0) {
      improved = false;
      for (let y = 0; y < H; y++) if (reoptRow(y)) improved = true;
      for (let x = 0; x < W; x++) if (reoptCol(x)) improved = true;
    }
  }
  let finCalls = 0;
  function tryFinish(b) {
    if (finCalls >= 4 || FIN_BUDGET.left <= 0) return null;
    const g = toGrid(b);
    const { br, bc } = badLines(puzzle, g);
    if (br.length === 0 && bc.length === 0) return g;
    const free = new Set();
    for (let i = 0; i < W * H; i++) {
      if (Math.abs(belief[i]) < 5) free.add(i);
      else if ((belief[i] > 0) !== (b[i] === 1)) free.add(i);
    }
    for (const y of br) {
      for (let dy = -2; dy <= 2; dy++) {
        const yy = y + dy;
        if (yy < 0 || yy >= H) continue;
        for (let x = 0; x < W; x++) free.add(yy * W + x);
      }
    }
    for (const x of bc) {
      for (let dx = -2; dx <= 2; dx++) {
        const xx = x + dx;
        if (xx < 0 || xx >= W) continue;
        for (let y = 0; y < H; y++) free.add(y * W + xx);
      }
    }
    const hot = new Set();
    for (const y of br) for (let x = 0; x < W; x++) hot.add(y * W + x);
    for (const x of bc) for (let y = 0; y < H; y++) hot.add(y * W + x);
    finCalls++;
    const r = finisher(puzzle, g, belief, free, hot, Math.min(12000, FIN_BUDGET.left));
    FIN_BUDGET.left -= r.nodes;
    return r.solved ? r.grid : null;
  }
  descend();
  let best = energy;
  let bestBits = bits.slice();
  let fin = tryFinish(bestBits);
  if (fin) return fin;
  for (let round = 1; round <= 10 && best > 0; round++) {
    bits.set(bestBits);
    const K = 4 + ((rand() * 14) | 0);
    for (let t = 0; t < K; t++) {
      let idx = (rand() * W * H) | 0;
      if (rand() < 0.7) {
        let tries = 0;
        while (Math.abs(belief[idx]) > 4 && tries++ < 20) idx = (rand() * W * H) | 0;
      }
      bits[idx] ^= 1;
    }
    energy = recompute();
    descend();
    if (energy <= best) {
      const isNew = energy < best;
      if (isNew) {
        best = energy;
        bestBits = bits.slice();
      }
      fin = tryFinish(isNew ? bestBits : bits.slice());
      if (fin) return fin;
    }
  }
  return toGrid(bestBits);
}

/**
 * Solve one puzzle. Small and mid puzzles (under 3000 cells) get the exact
 * search: a probe first (its partial grid is the fallback), then DFS. Large
 * puzzles go to the belief-propagation solver (solveBig).
 */
function solvePuzzle(puzzle) {
  const area = puzzle.width * puzzle.height;
  if (area >= 3000) return solveBig(puzzle);
  const grid = new Int8Array(area);
  const pr = probe(puzzle, grid, 40000);
  if (pr.status === 'solved') return grid;
  const s = search(puzzle, 100000);
  if (s.solution) return s.solution;
  return grid;
}

/** A grid as solution.txt: one line a row, '#' filled, '.' empty or unknown. */
function gridText(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const lines = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
