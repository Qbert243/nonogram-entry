// Nonogram solver.
//
// Method: every row and column is solved exactly against its clue by a
// dynamic program over block placements (which cells can be filled, which
// can be empty, over all placements the line's known cells allow).
// Deductions are propagated across rows and columns to a fixed point.
// When propagation stalls, the solver probes: unknown cells, most
// constrained first, are tried both ways; a value that contradicts is
// ruled out, and cells both trials agree on are kept. When probing also
// stalls, it guesses an unknown cell of the most constrained lines,
// propagates and probes again, and backtracks on contradiction,
// depth-first. If the first search runs out of budget, a second search
// restarts from the root deductions with the opposite value order and a
// different branching rule.
//
// Every grid change is recorded on a trail, so a trial or a search
// branch is undone by restoring the trailed cells to unknown instead of
// copying the whole grid; probing and branching cost in proportion to
// the cells they actually touch.
//
// Everything is deterministic: fixed iteration orders everywhere, and
// the work is bounded by budgets counted in line solves, never by the
// clock, so two executions write identical bytes. A puzzle the budget
// cannot finish is answered with its propagated partial grid (unknown
// cells empty), which is well formed and simply earns nothing.
//
// Run locally on the kit's practice set:
//   mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Line-solve budgets per puzzle, by area. The drawn tiers: small
// puzzles (at most 30 a side) finish in propagation or a short search
// and never need much; the 40-to-50 tier is where search pays, so it
// gets the deep budget; the 60-to-70 tier (3,600+ cells) sits in the
// density regime where drawn puzzles resist probing and search alike,
// so it gets a shallow budget — propagation, probing while the unknown
// region is small, a brief search — and the set's time goes to the
// tier that can use it. A set-level cap backstops the sum.
function lineBudget(puzzle) {
  const area = puzzle.width * puzzle.height;
  if (area > 3000) return 15000;
  if (area > 1200) return 320000;
  return 60000;
}
const SET_BUDGET = 900000;

// Probing is quadratic in the unknown cells, so below the root it runs
// only once the unknown region is small, and at the root only when the
// region is not enormous (the largest tier starts with thousands of
// unknowns, where a probing pass cannot pay for itself).
const PROBE_UNKNOWN_LIMIT = 350;
const ROOT_PROBE_LIMIT = 2600;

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
// A solver state for one puzzle: the grid, reusable work buffers and a
// trail of every cell the current line of reasoning has set. Lines are
// numbered 0..height-1 (rows) then height..height+width-1 (columns);
// propagation keeps a stack of lines whose cells changed. Propagation
// only ever turns UNKNOWN cells into FILLED or EMPTY, so undoing to a
// trail mark is just setting the trailed cells back to UNKNOWN.

function makeState(puzzle, allowance) {
  const { width, height } = puzzle;
  return {
    puzzle,
    grid: new Int8Array(width * height),
    trail: new Int32Array(width * height),
    trailLen: 0,
    lineBuf: new Int8Array(Math.max(width, height)),
    lineOut: new Int8Array(Math.max(width, height)),
    stack: new Int32Array(width + height),
    queued: new Uint8Array(width + height),
    spent: 0,
    budget: Math.min(lineBudget(puzzle), allowance),
    hitCap: false,
  };
}

// Set an UNKNOWN cell, recording it on the trail.
function setCell(st, idx, value) {
  st.trail[st.trailLen++] = idx;
  st.grid[idx] = value;
}

// Undo every cell set since the trail held `mark` entries.
function undo(st, mark) {
  while (st.trailLen > mark) st.grid[st.trail[--st.trailLen]] = UNKNOWN;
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
      st.hitCap = true;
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
          setCell(st, base + x, out[x]);
          push(H + x);
        }
      }
    } else {
      const x = id - H;
      for (let y = 0; y < H; y++) {
        if (out[y] !== buf[y]) {
          setCell(st, y * W + x, out[y]);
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

// Unknown-cell counts of every row and column, in one pass.
function lineUnknowns(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  for (let y = 0; y < H; y++) {
    const base = y * W;
    for (let x = 0; x < W; x++) {
      if (grid[base + x] === UNKNOWN) {
        rowU[y]++;
        colU[x]++;
      }
    }
  }
  return { rowU, colU };
}

// ---------------------------------------------------------------- probing
//
// One probing pass over the grid (at a propagation fixed point),
// repeated until a full pass forces nothing: every unknown cell, most
// constrained (fewest unknowns in its row plus its column) first, is
// set filled on the trail and propagated, then set empty and
// propagated. A value whose trial contradicts is impossible, so the
// other trial's grid is kept whole; cells both trials settle the same
// way are kept too and propagated. A trial's assignments are exactly
// its trail segment, so no grid copies are made. Returns propagate's
// status vocabulary.

function probe(st) {
  const { width: W, height: H } = st.puzzle;
  const grid = st.grid;
  for (let moved = true; moved; ) {
    moved = false;
    const { rowU, colU } = lineUnknowns(st.puzzle, grid);
    const cells = [];
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] === UNKNOWN) cells.push(i);
    }
    cells.sort((a, b) => {
      const ka = rowU[(a / W) | 0] + colU[a % W];
      const kb = rowU[(b / W) | 0] + colU[b % W];
      return ka - kb || a - b;
    });
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      const row = (cell / W) | 0;
      const col = cell % W;
      const mark = st.trailLen;

      setCell(st, cell, FILLED);
      const s1 = propagate(st, [row, H + col]);
      if (s1 === 'over') {
        undo(st, mark);
        return 'over';
      }
      if (s1 === 'solved') return 'solved';
      let a1 = null;
      if (s1 === 'stuck') {
        // Trial 1's assignments: the trail segment since the mark,
        // with the values the grid now holds for them.
        a1 = [];
        for (let t = mark; t < st.trailLen; t++) {
          const idx = st.trail[t];
          a1.push(idx, grid[idx]);
        }
      }
      undo(st, mark);
      if (s1 === 'contradiction') {
        // Filled is impossible: keep the empty trial whole.
        setCell(st, cell, EMPTY);
        const s2 = propagate(st, [row, H + col]);
        if (s2 === 'over') {
          undo(st, mark);
          return 'over';
        }
        if (s2 === 'contradiction') return 'contradiction';
        if (s2 === 'solved') return 'solved';
        moved = true;
        continue;
      }

      setCell(st, cell, EMPTY);
      const s2 = propagate(st, [row, H + col]);
      if (s2 === 'over') {
        undo(st, mark);
        return 'over';
      }
      if (s2 === 'solved') return 'solved';
      if (s2 === 'contradiction') {
        // Empty is impossible: restore trial 1's grid whole (it was a
        // propagation fixed point, so reapplying its assignments is
        // the whole of it).
        undo(st, mark);
        for (let t = 0; t < a1.length; t += 2) setCell(st, a1[t], a1[t + 1]);
        moved = true;
        continue;
      }

      // Consensus: a cell both trials settle identically is forced.
      const inA1 = new Map();
      for (let t = 0; t < a1.length; t += 2) inA1.set(a1[t], a1[t + 1]);
      let consensus = null;
      for (let t = mark; t < st.trailLen; t++) {
        const idx = st.trail[t];
        if (inA1.get(idx) === grid[idx]) {
          if (consensus === null) consensus = [];
          consensus.push(idx, grid[idx]);
        }
      }
      undo(st, mark);
      if (consensus !== null) {
        const lines = [];
        const seen = new Set();
        for (let t = 0; t < consensus.length; t += 2) {
          const idx = consensus[t];
          setCell(st, idx, consensus[t + 1]);
          const r = (idx / W) | 0;
          const c = idx % W;
          if (!seen.has(r)) {
            seen.add(r);
            lines.push(r);
          }
          if (!seen.has(H + c)) {
            seen.add(H + c);
            lines.push(H + c);
          }
        }
        const s = propagate(st, lines);
        if (s !== 'stuck') return s;
        moved = true;
      }
    }
  }
  return countUnknown(grid) === 0 ? (verify(st.puzzle, grid) ? 'solved' : 'contradiction') : 'stuck';
}

// ----------------------------------------------------------------- search

// The unknown cell whose row and column hold the fewest unknowns
// between them ('sum'), or whose fuller line is the emptiest ('max');
// ties go to the smaller sum, then the lower index. -1 when none.
function branchCell(puzzle, grid, mode) {
  const { width: W, height: H } = puzzle;
  const { rowU, colU } = lineUnknowns(puzzle, grid);
  let best = -1;
  let bestKey = Infinity;
  let bestSum = Infinity;
  for (let y = 0; y < H; y++) {
    if (rowU[y] === 0) continue;
    const base = y * W;
    for (let x = 0; x < W; x++) {
      if (grid[base + x] !== UNKNOWN) continue;
      const sum = rowU[y] + colU[x];
      const key = mode === 'max' ? Math.max(rowU[y], colU[x]) : sum;
      if (key < bestKey || (key === bestKey && sum < bestSum)) {
        bestKey = key;
        bestSum = sum;
        best = base + x;
      }
    }
  }
  return best;
}

// Depth-first search. `dirty` names the lines propagation must start
// from (all of them at the root); the grid is at a fixed point whenever
// search branches. Probing runs at any node whose unknown region is
// small. `values` is the order cell values are tried and `mode` the
// branching rule; solve() runs a second search with both flipped when
// the first runs out of budget. Returns a solved grid or null.
function search(st, dirty, values, mode) {
  let status = propagate(st, dirty);
  if (status === 'stuck' && countUnknown(st.grid) <= PROBE_UNKNOWN_LIMIT) {
    status = probe(st);
  }
  if (status === 'solved') return st.grid;
  if (status !== 'stuck') return null;
  const { width: W, height: H } = st.puzzle;
  const cell = branchCell(st.puzzle, st.grid, mode);
  const mark = st.trailLen;
  for (const value of values) {
    undo(st, mark);
    setCell(st, cell, value);
    const found = search(st, [(cell / W) | 0, H + (cell % W)], values, mode);
    if (found) return found;
    if (st.hitCap) {
      undo(st, mark);
      return null;
    }
  }
  undo(st, mark);
  return null;
}

// Solve one puzzle: a complete grid, or the best partial grid reached
// (unknown cells left UNKNOWN) when the budget ran out. Also returns
// the line solves spent, so the caller can hold the set's cap.
function solve(puzzle, allowance) {
  const st = makeState(puzzle, allowance);
  const all = [];
  for (let i = 0; i < puzzle.width + puzzle.height; i++) all.push(i);
  // A snapshot after plain propagation, kept as the fallback answer:
  // the search below may wander far from it before the budget runs out.
  const status = propagate(st, all);
  if (status === 'solved') return { grid: st.grid, spent: st.spent };
  const partial = st.grid.slice();
  if (status === 'stuck') {
    let s = status;
    if (countUnknown(st.grid) <= ROOT_PROBE_LIMIT) s = probe(st);
    if (s === 'solved') return { grid: st.grid, spent: st.spent };
    if (s === 'stuck') {
      const rootMark = st.trailLen;
      const cap = Math.min(lineBudget(puzzle), allowance);
      // The first search gets three fifths of what is left; if it dies
      // of that share, a second search restarts from the root
      // deductions with the opposite value order, the other branching
      // rule and the rest of the budget.
      st.budget = Math.min(cap, st.spent + Math.floor(((cap - st.spent) * 3) / 5));
      let found = search(st, [], [FILLED, EMPTY], 'sum');
      if (!found && st.hitCap && st.spent < cap) {
        undo(st, rootMark);
        st.hitCap = false;
        st.budget = cap;
        found = search(st, [], [EMPTY, FILLED], 'max');
      }
      if (found) return { grid: found, spent: st.spent };
    }
  }
  return { grid: partial, spent: st.spent };
}

// -------------------------------------------------------------------- main

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

let setLeft = SET_BUDGET;
for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const { grid, spent } = solve(puzzle, Math.max(setLeft, 0));
  setLeft -= spent;
  const lines = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
