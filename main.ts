// Nonogram solver.
//
// Method: every row and column is solved exactly against its clue by a
// dynamic program over block placements (which cells can be filled, which
// can be empty, over all placements the line's known cells allow).
// Deductions are propagated across rows and columns to a fixed point.
// When propagation stalls, the solver probes: each unknown cell is tried
// both ways on a copy, a value that contradicts is ruled out, and cells
// both trials agree on are kept. When probing also stalls, it guesses the
// first unknown cell of the most constrained line (fewest unknowns),
// propagates and probes again, and backtracks on contradiction,
// depth-first, filled before empty.
//
// Everything is deterministic: fixed iteration orders everywhere, and the
// work is bounded by a budget counted in line solves, never by the clock,
// so two executions write identical bytes. A puzzle the budget cannot
// finish is answered with its propagated partial grid (unknown cells
// empty), which is well formed and simply earns nothing.
//
// Run locally on the kit's practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Line solves one puzzle may spend across propagation, probing and
// search, by the puzzle's area: the drawn tiers top out at 50 a side
// (2,500 cells), where probing and search are effective and get a
// generous budget, and at 60 to 70 a side (3,600+ cells), where drawn
// puzzles resist both and a smaller budget keeps four of them from
// eating the whole set's wall. One line solve is microseconds of work,
// so even every puzzle spending its full budget stays far inside the
// wall; ordinary puzzles use a fraction of theirs.
function lineBudget(puzzle) {
  return puzzle.width * puzzle.height > 3000 ? 45000 : 150000;
}

// Probing is quadratic in the unknown cells, so below the root it runs
// only once the unknown region is small; the root always probes.
const PROBE_UNKNOWN_LIMIT = 300;

// ---------------------------------------------------------------- puzzles

function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ------------------------------------------------------------- line solve
//
// Scratch shared by every line solve (single-threaded, never re-entered):
// prefix counts of the line being solved and the two DP tables.
let preE = new Int32Array(0);
let preF = new Int32Array(0);
let tabA = new Uint8Array(0);
let tabB = new Uint8Array(0);
let marks = new Int32Array(0);

function growScratch(n, k) {
  const need = (k + 1) * (n + 1);
  if (preE.length < n + 1) {
    preE = new Int32Array(n + 1);
    preF = new Int32Array(n + 1);
    marks = new Int32Array(n + 1);
  }
  if (tabA.length < need) {
    tabA = new Uint8Array(need);
    tabB = new Uint8Array(need);
  }
}

// Solve one line exactly: `cells` holds n values (UNKNOWN/FILLED/EMPTY),
// `clue` the block lengths. Writes into `out` every cell all valid
// placements agree on (a cell no placement can fill is EMPTY, one no
// placement can leave empty is FILLED, the rest stay UNKNOWN). Returns
// false when no placement fits the known cells: a contradiction.
function solveLine(cells, n, clue, out) {
  const k = clue.length;
  growScratch(n, k);
  for (let i = 0; i < n; i++) {
    preE[i + 1] = preE[i] + (cells[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (cells[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => preE[b] - preE[a] === 0;
  const stride = n + 1;

  // tabA[j * stride + i]: blocks 0..j-1 can be placed inside cells [0, i).
  tabA[0] = 1;
  for (let i = 1; i <= n; i++) tabA[i] = tabA[i - 1] === 1 && cells[i - 1] !== FILLED ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * stride;
    const prev = (j - 1) * stride;
    tabA[row] = 0;
    for (let i = 1; i <= n; i++) {
      let ok = tabA[row + i - 1] === 1 && cells[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          ok = s === 0 ? j === 1 : cells[s - 1] !== FILLED && tabA[prev + s - 1] === 1;
        }
      }
      tabA[row + i] = ok ? 1 : 0;
    }
  }
  if (tabA[k * stride + n] !== 1) return false;

  // tabB[j * stride + i]: blocks j..k-1 can be placed inside cells [i, n).
  tabB[k * stride + n] = 1;
  for (let i = n - 1; i >= 0; i--) tabB[k * stride + i] = tabB[k * stride + i + 1] === 1 && cells[i] !== FILLED ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * stride;
    const next = (j + 1) * stride;
    tabB[row + n] = 0;
    for (let i = n - 1; i >= 0; i--) {
      let ok = tabB[row + i + 1] === 1 && cells[i] !== FILLED;
      if (!ok) {
        const e = i + len;
        if (e <= n && noEmpty(i, e)) {
          ok = e === n ? j === k - 1 : cells[e] !== FILLED && tabB[next + e + 1] === 1;
        }
      }
      tabB[row + i] = ok ? 1 : 0;
    }
  }

  // Every placement of every block, marked on a difference array: a cell
  // covered by at least one feasible placement can be filled.
  marks.fill(0, 0, n + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    const rowA = j * stride;
    const rowB = (j + 1) * stride;
    for (let s = 0; s + len <= n; s++) {
      const e = s + len;
      if (!noEmpty(s, e)) continue;
      const left = s === 0 ? j === 0 : cells[s - 1] !== FILLED && tabA[rowA + s - 1] === 1;
      if (!left) continue;
      const right = e === n ? j === k - 1 : cells[e] !== FILLED && tabB[rowB + e + 1] === 1;
      if (!right) continue;
      marks[s] += 1;
      marks[e] -= 1;
    }
  }

  let cover = 0;
  for (let c = 0; c < n; c++) {
    cover += marks[c];
    const canFill = cover > 0;
    let canEmpty = false;
    if (cells[c] !== FILLED) {
      // Some split of the blocks around an empty cell c: j blocks fit in
      // [0, c) and blocks j..k-1 fit in [c + 1, n).
      for (let j = 0; j <= k; j++) {
        if (tabA[j * stride + c] === 1 && tabB[j * stride + c + 1] === 1) {
          canEmpty = true;
          break;
        }
      }
    }
    if (!canFill && !canEmpty) return false;
    out[c] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// ------------------------------------------------------------ propagation
//
// A solver state for one puzzle: the grid plus reusable work buffers.
// Lines are numbered 0..height-1 (rows) then height..height+width-1
// (columns); propagation keeps a stack of lines whose cells changed.

function makeState(puzzle) {
  const { width, height } = puzzle;
  return {
    puzzle,
    grid: new Int8Array(width * height),
    lineBuf: new Int8Array(Math.max(width, height)),
    lineOut: new Int8Array(Math.max(width, height)),
    stack: new Int32Array(width + height),
    queued: new Uint8Array(width + height),
    spent: 0,
    budget: lineBudget(puzzle),
  };
}

// Propagate line deductions on st.grid, starting from the given dirty
// lines. Returns 'solved', 'stuck', 'contradiction' or 'over' (budget
// spent). On 'solved' the grid is complete and consistent.
function propagate(st, dirty) {
  const { width: W, height: H, rows, cols } = st.puzzle;
  const grid = st.grid;
  const stack = st.stack;
  const queued = st.queued;
  let sp = 0;
  for (const id of dirty) {
    if (!queued[id]) {
      queued[id] = 1;
      stack[sp++] = id;
    }
  }
  const push = (id) => {
    if (!queued[id]) {
      queued[id] = 1;
      stack[sp++] = id;
    }
  };
  // An early return must leave no line marked queued: the state is
  // reused by the next propagation (a sibling branch of the search).
  const drain = () => {
    while (sp > 0) queued[stack[--sp]] = 0;
  };
  while (sp > 0) {
    const id = stack[--sp];
    queued[id] = 0;
    const isRow = id < H;
    const clue = isRow ? rows[id] : cols[id - H];
    const n = isRow ? W : H;
    const buf = st.lineBuf;
    const out = st.lineOut;
    if (isRow) {
      const base = id * W;
      for (let x = 0; x < W; x++) buf[x] = grid[base + x];
    } else {
      const x = id - H;
      for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    }
    if (++st.spent > st.budget) {
      drain();
      return 'over';
    }
    if (!solveLine(buf, n, clue, out)) {
      drain();
      return 'contradiction';
    }
    if (isRow) {
      const base = id * W;
      for (let x = 0; x < W; x++) {
        if (out[x] !== buf[x]) {
          grid[base + x] = out[x];
          push(H + x);
        }
      }
    } else {
      const x = id - H;
      for (let y = 0; y < H; y++) {
        if (out[y] !== buf[y]) {
          grid[y * W + x] = out[y];
          push(y);
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(st.puzzle, grid) ? 'solved' : 'contradiction';
}

// Whether a complete grid satisfies every clue.
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const match = (get, n, clue) => {
    let j = 0;
    let run = 0;
    for (let i = 0; i < n; i++) {
      if (get(i) === FILLED) {
        run++;
      } else if (run > 0) {
        if (clue[j] !== run) return false;
        j++;
        run = 0;
      }
    }
    if (run > 0) {
      if (clue[j] !== run) return false;
      j++;
    }
    return j === clue.length;
  };
  for (let y = 0; y < H; y++) if (!match((x) => grid[y * W + x], W, rows[y])) return false;
  for (let x = 0; x < W; x++) if (!match((y) => grid[y * W + x], H, cols[x])) return false;
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

// ---------------------------------------------------------------- probing
//
// One probing pass over the grid (at a propagation fixed point), repeated
// until a full pass forces nothing: every unknown cell is set filled on a
// copy of the grid and propagated, then set empty and propagated. A value
// whose trial contradicts is impossible, so the other value (and its
// propagated grid) is kept; cells both trials settle the same way are
// kept too and propagated. Returns propagate's status vocabulary.

function probe(st) {
  const { width: W, height: H } = st.puzzle;
  const grid = st.grid;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const row = (cell / W) | 0;
      const col = cell % W;
      const snap = grid.slice();

      grid[cell] = FILLED;
      const s1 = propagate(st, [row, H + col]);
      if (s1 === 'over') {
        grid.set(snap);
        return 'over';
      }
      const g1 = s1 === 'contradiction' ? null : grid.slice();
      grid.set(snap);
      if (s1 === 'solved') {
        grid.set(g1);
        return 'solved';
      }

      grid[cell] = EMPTY;
      const s2 = propagate(st, [row, H + col]);
      if (s2 === 'over') {
        grid.set(snap);
        return 'over';
      }
      const g2 = s2 === 'contradiction' ? null : grid.slice();
      grid.set(snap);

      if (s1 === 'contradiction' && s2 === 'contradiction') return 'contradiction';
      if (s1 === 'contradiction' || s2 === 'contradiction') {
        // The surviving trial's grid is already propagated to a fixed
        // point under the forced value: keep it whole.
        grid.set(s1 === 'contradiction' ? g2 : g1);
        if ((s1 === 'contradiction' ? s2 : s1) === 'solved') return 'solved';
        moved = true;
        continue;
      }

      // Consensus: a cell both trials settle identically is forced.
      let dirty = null;
      for (let i = 0; i < grid.length; i++) {
        if (snap[i] === UNKNOWN && g1[i] !== UNKNOWN && g1[i] === g2[i]) {
          grid[i] = g1[i];
          if (dirty === null) dirty = [];
          dirty.push((i / W) | 0, H + (i % W));
        }
      }
      if (dirty !== null) {
        const s = propagate(st, dirty);
        if (s !== 'stuck') return s;
        moved = true;
      }
    }
  }
  return countUnknown(grid) === 0 ? (verify(st.puzzle, grid) ? 'solved' : 'contradiction') : 'stuck';
}

// ----------------------------------------------------------------- search

// The first unknown cell of the line with the fewest unknown cells
// (rows scanned before columns, first line wins a tie), or -1.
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

// Depth-first search. `dirty` names the lines propagation must start
// from (all of them at the root); the grid is at a fixed point whenever
// search branches. Probing runs at the root and at any node whose
// unknown region is small. Returns a solved grid or null.
function search(st, dirty, isRoot) {
  let status = propagate(st, dirty);
  if (status === 'stuck' && (isRoot || countUnknown(st.grid) <= PROBE_UNKNOWN_LIMIT)) {
    status = probe(st);
  }
  if (status === 'solved') return st.grid;
  if (status !== 'stuck') return null;
  const { width: W, height: H } = st.puzzle;
  const cell = branchCell(st.puzzle, st.grid);
  const saved = st.grid.slice();
  for (const value of [FILLED, EMPTY]) {
    st.grid.set(saved);
    st.grid[cell] = value;
    const found = search(st, [(cell / W) | 0, H + (cell % W)], false);
    if (found) return found;
    if (st.spent > st.budget) return null;
  }
  st.grid.set(saved);
  return null;
}

// Solve one puzzle: a complete grid, or the best partial grid reached
// (unknown cells left UNKNOWN) when the budget ran out.
function solve(puzzle) {
  const st = makeState(puzzle);
  const all = [];
  for (let i = 0; i < puzzle.width + puzzle.height; i++) all.push(i);
  // A snapshot after plain propagation, kept as the fallback answer: the
  // search below may wander far from it before the budget runs out.
  const status = propagate(st, all);
  if (status === 'solved') return st.grid;
  const partial = st.grid.slice();
  if (status === 'stuck') {
    const found = search(st, [], true);
    if (found) return found;
  }
  return partial;
}

// -------------------------------------------------------------------- main

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const grid = solve(puzzle);
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
