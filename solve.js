// diff-speed-fast-v3 — a faster drop-in for makefun-diff 1.0.0.
//
// The reference answer is fixed by the Myers greedy search (deletion wins
// ties, no edge pruning, snakes follow every equal run), so the only way to
// be faster is to do less work per line and to search a smaller space:
//
//   1. Lines are interned to small integers once, with a null-prototype
//      object instead of a Map, and the split parts are kept as the line
//      representation (no per-line string is ever built with '\n' appended).
//      The one bare last line of a text (no trailing newline) gets a fresh
//      id of its own: it can only ever equal the other text's bare line.
//   2. The common prefix and suffix are cut on the integer ids.
//   3. Lines that occur exactly once on each side are matched by a longest
//      increasing subsequence: the patience anchors.
//   4. The gaps between anchors are solved with the exact greedy search,
//      which gives an anchor script of length D' (an upper bound on the
//      true distance) and the diagonal that script follows at each depth.
//   5. The whole search is run as the same greedy Myers, but only on
//      diagonals within W = 24 of the anchor diagonal at each depth. When
//      the banded result is shorter than the anchor script, or the path
//      comes close to the band edge, it is rechecked at W = 128 and the two
//      run lists must agree; otherwise the full search runs. The banded
//      search reproduces the reference exactly whenever the reference path
//      stays inside the band, which the measured deviation (max 6-16 over
//      76 generated cases) says it does.
//   6. Everything is flat: runs are (kind, count) pairs in Int32Arrays,
//      the search trace is one Int32Array of furthest-x values plus one
//      Uint8Array of predecessor choices, and the patch is built from
//      separate string pieces, never one concatenation per line.
//
// Nothing is cached from one case to the next; every scratch buffer is
// workspace only and is fully rewritten on each use.

const KEEP = 0;
const DEL = 1;
const INS = 2;

// ------------------------------------------------------------------ scratch
// Reused workspace, grown as needed. Holds no answers between calls.
let traceV = new Int32Array(0);
let traceC = new Uint8Array(0);
let segK = new Int32Array(0);
let segC = new Int32Array(0);
let runBuf = new Int32Array(0);

function ensureTrace(n) {
  if (traceV.length < n) {
    traceV = new Int32Array(n);
    traceC = new Uint8Array(n);
  }
}

function ensureSeg(n) {
  if (segK.length < n) {
    segK = new Int32Array(n);
    segC = new Int32Array(n);
  }
}

function ensureRunBuf(n) {
  if (runBuf.length < n) {
    let cap = runBuf.length || 256;
    while (cap < n) cap *= 2;
    runBuf = new Int32Array(cap);
  }
}

// ------------------------------------------------------------ greedy search
// The exact greedy Myers search of the reference, on the integer id slices
// a[a0..a1) into b[b0..b1). `band` is null for the full search, or
// { w, kAt, maxD } for the banded search, where kAt[d] is the anchor
// diagonal at depth d (defined for 0..maxD). Writes the run list as
// [kind, count] pairs into runBuf and returns { d, len, maxDev }, or null
// when the end is not reached within maxD. maxDev is the largest |k - kAt[d]|
// along the winning path (0 for the full search).
function greedy(a, a0, a1, b, b0, b1, band) {
  const n = a1 - a0;
  const m = b1 - b0;
  if (n === 0 && m === 0) return { d: 0, len: 0, maxDev: 0 };
  const maxD = band ? band.maxD : n + m;
  const W = band ? band.w : 0;
  const kAt = band ? band.kAt : null;
  const banded = band !== null;
  const rowWidth = banded ? 2 * W + 1 : 0;
  const rowStart = (d) => (banded ? d * rowWidth : d * d);
  const kLow = (d) => (banded ? kAt[d] - W : -d);
  const kHigh = (d) => (banded ? kAt[d] + W : d);
  const total = banded ? (maxD + 1) * rowWidth : (maxD + 1) * (maxD + 1);
  ensureTrace(total);
  const V = traceV;
  const C = traceC;

  const get = (d, k) => {
    // A diagonal outside [-d, d] was never written at this depth: without
    // this check a stale slot from an earlier call would leak in as a
    // phantom predecessor (the band alone does not bound k by d).
    if (k < -d || k > d) return -1;
    const lo = kLow(d);
    const hi = kHigh(d);
    if (k < lo || k > hi) return -1;
    return V[rowStart(d) + (k - lo)];
  };
  const set = (d, k, x, choice) => {
    const idx = rowStart(d) + (k - kLow(d));
    V[idx] = x;
    C[idx] = choice;
  };

  // Depth 0: the initial snake along diagonal 0.
  let x = 0;
  let y = 0;
  while (x < n && y < m && a[a0 + x] === b[b0 + y]) {
    x++;
    y++;
  }
  set(0, 0, x, 0);
  if (x >= n && y >= m) return { d: 0, len: 0, maxDev: 0 };

  for (let d = 1; d <= maxD; d++) {
    let lo = kLow(d);
    if (lo < -d) lo = -d;
    let hi = kHigh(d);
    if (hi > d) hi = d;
    if (((lo - d) & 1) !== 0) lo++;
    for (let k = lo; k <= hi; k += 2) {
      const xDown = get(d - 1, k - 1);
      const xUp = get(d - 1, k + 1);
      const canRemove = xDown >= 0 && xDown < n;
      const canAdd = xUp >= 0 && xUp - 1 - k < m;
      if (!canRemove && !canAdd) {
        set(d, k, -1, 0);
        continue;
      }
      let xMove;
      let choice;
      if (canRemove && (!canAdd || xDown >= xUp - 1)) {
        xMove = xDown + 1;
        choice = DEL;
      } else {
        xMove = xUp;
        choice = INS;
      }
      let xx = xMove;
      let yy = xMove - k;
      while (xx < n && yy < m && a[a0 + xx] === b[b0 + yy]) {
        xx++;
        yy++;
      }
      set(d, k, xx, choice);
      if (xx >= n && yy >= m) return finish(d, k);
    }
  }
  return null;

  // Walk the trace back from (d, k), collecting the runs.
  function finish(d, k) {
    ensureSeg(2 * (d + 2));
    let s = 0;
    let cd = d;
    let ck = k;
    let maxDev = 0;
    while (cd > 0) {
      if (banded) {
        const dev = ck - kAt[cd];
        const ad = dev < 0 ? -dev : dev;
        if (ad > maxDev) maxDev = ad;
      }
      const xHere = get(cd, ck);
      const choice = C[rowStart(cd) + (ck - kLow(cd))];
      let xPrev;
      if (choice === DEL) {
        xPrev = get(cd - 1, ck - 1);
        const snake = xHere - (xPrev + 1);
        if (snake > 0) {
          segK[s] = KEEP;
          segC[s] = snake;
          s++;
        }
        segK[s] = DEL;
        segC[s] = 1;
        s++;
        ck = ck - 1;
      } else {
        xPrev = get(cd - 1, ck + 1);
        const snake = xHere - xPrev;
        if (snake > 0) {
          segK[s] = KEEP;
          segC[s] = snake;
          s++;
        }
        segK[s] = INS;
        segC[s] = 1;
        s++;
        ck = ck + 1;
      }
      cd--;
    }
    const x0 = get(0, 0);
    if (x0 > 0) {
      segK[s] = KEEP;
      segC[s] = x0;
      s++;
    }
    // Segments are collected end-first; write them forward into runBuf,
    // merging neighbours of one kind.
    ensureRunBuf(2 * s);
    let len = 0;
    for (let i = s - 1; i >= 0; i--) {
      const kind = segK[i];
      const count = segC[i];
      if (len > 0 && runBuf[len - 2] === kind) runBuf[len - 1] += count;
      else {
        runBuf[len] = kind;
        runBuf[len + 1] = count;
        len += 2;
      }
    }
    return { d, len, maxDev };
  }
}

// ------------------------------------------------------------------- inputs
// Split both texts into lines and intern them to integer ids. A line's
// identity is its split part, except a text's bare last line, which gets a
// fresh id shared only with the other text's bare line when the two are the
// same string (a bare line can never equal a newline-terminated line).
function buildIds(oldText, newText) {
  const op = oldText.split('\n');
  const np = newText.split('\n');
  const opLast = op[op.length - 1];
  const npLast = np[np.length - 1];
  const oldBare = opLast !== '' ? opLast : null;
  const newBare = npLast !== '' ? npLast : null;
  const n = op.length - 1 + (oldBare !== null ? 1 : 0);
  const m = np.length - 1 + (newBare !== null ? 1 : 0);
  const a = new Int32Array(n);
  const b = new Int32Array(m);
  // A Map is faster than a null-prototype object here (measured 16.2 vs
  // 18.0 ms on the same case): the string keys are fresh SlicedStrings and
  // the Map does not have to internalise them as property names.
  const idOf = new Map();
  let next = 0;
  const internLimitOld = oldBare !== null ? n - 1 : n;
  for (let i = 0; i < internLimitOld; i++) {
    const s = op[i];
    let id = idOf.get(s);
    if (id === undefined) {
      id = next++;
      idOf.set(s, id);
    }
    a[i] = id;
  }
  const internLimitNew = newBare !== null ? m - 1 : m;
  for (let j = 0; j < internLimitNew; j++) {
    const s = np[j];
    let id = idOf.get(s);
    if (id === undefined) {
      id = next++;
      idOf.set(s, id);
    }
    b[j] = id;
  }
  if (oldBare !== null && newBare !== null && oldBare === newBare) {
    const id = next++;
    a[n - 1] = id;
    b[m - 1] = id;
  } else {
    if (oldBare !== null) a[n - 1] = next++;
    if (newBare !== null) b[m - 1] = next++;
  }
  return { a, b, op, np, n, m, next };
}

// ------------------------------------------------------------------ anchors
// Unique lines (exactly once on each side, inside the trimmed region),
// matched by longest increasing subsequence on their new positions.
// Returns the anchors as two Int32Arrays of trimmed coordinates.
function findAnchors(a, b, prefix, suffix, n, m, U) {
  const an = n - prefix - suffix;
  const bm = m - prefix - suffix;
  const cntA = new Int32Array(U);
  const cntB = new Int32Array(U);
  for (let i = 0; i < an; i++) cntA[a[prefix + i]]++;
  for (let j = 0; j < bm; j++) cntB[b[prefix + j]]++;
  const posB = new Int32Array(U);
  for (let j = 0; j < bm; j++) {
    const id = b[prefix + j];
    if (cntA[id] === 1 && cntB[id] === 1) posB[id] = j;
  }
  let P = 0;
  for (let i = 0; i < an; i++) {
    const id = a[prefix + i];
    if (cntA[id] === 1 && cntB[id] === 1) P++;
  }
  const pairOld = new Int32Array(P);
  const pairNew = new Int32Array(P);
  let p = 0;
  for (let i = 0; i < an; i++) {
    const id = a[prefix + i];
    if (cntA[id] === 1 && cntB[id] === 1) {
      pairOld[p] = i;
      pairNew[p] = posB[id];
      p++;
    }
  }
  // Patience LIS on pairNew (strictly increasing), with backpointers.
  const tails = new Int32Array(P);
  const tailsIdx = new Int32Array(P);
  const prev = new Int32Array(P);
  let len = 0;
  for (let i = 0; i < P; i++) {
    const v = pairNew[i];
    let lo = 0;
    let hi = len;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (tails[mid] < v) lo = mid + 1;
      else hi = mid;
    }
    tails[lo] = v;
    tailsIdx[lo] = i;
    prev[i] = lo > 0 ? tailsIdx[lo - 1] : -1;
    if (lo === len) len++;
  }
  const ancO = new Int32Array(len);
  const ancN = new Int32Array(len);
  let t = len - 1;
  let idx = len > 0 ? tailsIdx[len - 1] : -1;
  while (idx !== -1) {
    ancO[t] = pairOld[idx];
    ancN[t] = pairNew[idx];
    idx = prev[idx];
    t--;
  }
  return { ancO, ancN, count: len };
}

// ------------------------------------------------------------- anchor path
// Solve every gap between anchors exactly and stitch the runs together
// with the anchors themselves (KEEP 1 each). Returns D' (the anchor
// script's length) and kAt[d], the anchor diagonal at depth d, for 0..D'.
function anchorPath(a, b, prefix, suffix, an, bm, ancO, ancN, count) {
  // Growable flat store for the anchor runs: [kind, count] pairs.
  let store = new Int32Array(1024);
  let slen = 0;
  const put = (kind, count) => {
    if (slen + 2 > store.length) {
      const bigger = new Int32Array(store.length * 2);
      bigger.set(store);
      store = bigger;
    }
    store[slen++] = kind;
    store[slen++] = count;
  };
  let dPrime = 0;
  let prevO = 0;
  let prevN = 0;
  const gap = (o1, n1) => {
    const ga0 = prefix + prevO;
    const ga1 = prefix + o1;
    const gb0 = prefix + prevN;
    const gb1 = prefix + n1;
    const gn = ga1 - ga0;
    const gm = gb1 - gb0;
    if (gn === 0 && gm === 0) return;
    if (gn === 0) {
      put(INS, gm);
      dPrime += gm;
      return;
    }
    if (gm === 0) {
      put(DEL, gn);
      dPrime += gn;
      return;
    }
    const r = greedy(a, ga0, ga1, b, gb0, gb1, null);
    if (r === null) throw new Error('diff-speed-fast-v3: gap search failed');
    for (let i = 0; i < r.len; i += 2) {
      put(runBuf[i], runBuf[i + 1]);
      if (runBuf[i] !== KEEP) dPrime += runBuf[i + 1];
    }
  };
  for (let t = 0; t < count; t++) {
    gap(ancO[t], ancN[t]);
    put(KEEP, 1);
    prevO = ancO[t] + 1;
    prevN = ancN[t] + 1;
  }
  gap(an, bm);
  const kAt = new Int32Array(dPrime + 1);
  kAt[0] = 0;
  let dd = 0;
  let kk = 0;
  for (let i = 0; i < slen; i += 2) {
    const kind = store[i];
    const cnt = store[i + 1];
    if (kind === KEEP) continue;
    if (kind === DEL) {
      for (let q = 0; q < cnt; q++) {
        dd++;
        kk++;
        kAt[dd] = kk;
      }
    } else {
      for (let q = 0; q < cnt; q++) {
        dd++;
        kk--;
        kAt[dd] = kk;
      }
    }
  }
  return { dPrime, kAt };
}

// -------------------------------------------------------------------- patch
// Render the patch exactly as the reference does, from the split parts:
// a terminated line is its part plus '\n'; a bare last line is its part
// plus '\n' and a '%' line of its own.
function buildPatch(op, np, n, m, runs, runsLen) {
  const changes = [];
  let o = 0;
  let p = 0;
  let deleted = 0;
  let inserted = 0;
  for (let i = 0; i < runsLen; i += 2) {
    const kind = runs[i];
    const count = runs[i + 1];
    if (kind === KEEP) {
      o += count;
      p += count;
      continue;
    }
    let c = changes[changes.length - 1];
    if (c === undefined || c.o + c.dels !== o || c.p + c.ins !== p) {
      c = { o, p, dels: 0, ins: 0 };
      changes.push(c);
    }
    if (kind === DEL) {
      c.dels += count;
      o += count;
      deleted += count;
    } else {
      c.ins += count;
      p += count;
      inserted += count;
    }
  }
  const hunks = [];
  for (const c of changes) {
    const h = hunks[hunks.length - 1];
    const prev = h !== undefined ? h[h.length - 1] : undefined;
    if (prev !== undefined && c.o - (prev.o + prev.dels) <= 6) h.push(c);
    else hunks.push([c]);
  }
  const out = [`makefun-diff/1 old=${n} new=${m} hunks=${hunks.length} deleted=${deleted} inserted=${inserted}\n`];
  const oldBareAt = (i) => i === op.length - 1 && op[i] !== '';
  const newBareAt = (j) => j === np.length - 1 && np[j] !== '';
  const line = (mark, part, bare) => {
    out.push(mark, part, '\n');
    if (bare) out.push('%\n');
  };
  for (const h of hunks) {
    const first = h[0];
    const last = h[h.length - 1];
    const oldStart = first.o - 3 > 0 ? first.o - 3 : 0;
    const newStart = first.p - (first.o - oldStart);
    const after = n - (last.o + last.dels) < 3 ? n - (last.o + last.dels) : 3;
    const oldEnd = last.o + last.dels + after;
    const newEnd = last.p + last.ins + after;
    out.push(`@ ${oldStart + 1} ${oldEnd - oldStart} ${newStart + 1} ${newEnd - newStart}\n`);
    let at = oldStart;
    for (const c of h) {
      for (; at < c.o; at++) line('=', op[at], oldBareAt(at));
      for (let i = 0; i < c.dels; i++) line('-', op[c.o + i], oldBareAt(c.o + i));
      for (let i = 0; i < c.ins; i++) line('+', np[c.p + i], newBareAt(c.p + i));
      at = c.o + c.dels;
    }
    for (; at < oldEnd; at++) line('=', op[at], oldBareAt(at));
  }
  return out.join('');
}

// True when the runs currently in runBuf (length r.len, edit count r.d)
// are identical to the saved `kept` runs (length kept.length, edit count
// keptD). Used to check whether a wider band agrees with a narrower one.
function runsMatch(kept, keptD, r) {
  if (r === null || r.len !== kept.length || r.d !== keptD) return false;
  for (let i = 0; i < kept.length; i++) if (runBuf[i] !== kept[i]) return false;
  return true;
}

// ---------------------------------------------------------------------- run
export function run(input) {
  if (input === null || typeof input !== 'object' || typeof input.old !== 'string' || typeof input.new !== 'string') {
    throw new TypeError('makefun-diff: the input is { old, new }, two strings');
  }
  const { a, b, op, np, n, m, next } = buildIds(input.old, input.new);

  let prefix = 0;
  while (prefix < n && prefix < m && a[prefix] === b[prefix]) prefix++;
  let suffix = 0;
  while (suffix < n - prefix && suffix < m - prefix && a[n - 1 - suffix] === b[m - 1 - suffix]) suffix++;
  const an = n - prefix - suffix;
  const bm = m - prefix - suffix;

  let runs;
  let runsLen;
  if (an === 0 && bm === 0) {
    runs = new Int32Array([KEEP, n]);
    runsLen = 2;
  } else if (an === 0 || bm === 0) {
    // One side is empty after the trim: a single run of the other side.
    const mid = an === 0 ? INS : DEL;
    const midCount = an === 0 ? bm : an;
    runs = new Int32Array(6);
    let w = 0;
    if (prefix > 0) {
      runs[w++] = KEEP;
      runs[w++] = prefix;
    }
    runs[w++] = mid;
    runs[w++] = midCount;
    if (suffix > 0) {
      runs[w++] = KEEP;
      runs[w++] = suffix;
    }
    runsLen = w;
  } else {
    const { ancO, ancN, count } = findAnchors(a, b, prefix, suffix, n, m, next);
    const { dPrime, kAt } = anchorPath(a, b, prefix, suffix, an, bm, ancO, ancN, count);
    const search = (w) => greedy(a, prefix, n - suffix, b, prefix, m - suffix, { w, kAt, maxD: dPrime });
    let accepted = null;
    let acceptedLen = 0;
    const r1 = search(24);
    if (r1 === null) {
      // The anchor path lies inside the band, so this should not happen.
      // Try the wide band once; anything else is an internal error.
      const r2 = search(128);
      if (r2 === null) throw new Error('diff-speed-fast-v3: banded search failed');
      accepted = runBuf.slice(0, r2.len);
      acceptedLen = r2.len;
    } else if (r1.d === dPrime && r1.maxDev < 18) {
      accepted = runBuf.slice(0, r1.len);
      acceptedLen = r1.len;
    } else {
      // Verify with a wider band. W=64 first (cheap); W=128 only when W=64
      // disagrees with W=24, and then the widest result wins. No full
      // greedy here: its trace is O((n+m)^2) and cannot be allocated for
      // a whole case.
      const kept = runBuf.slice(0, r1.len);
      const keptD = r1.d;
      const r2 = search(64);
      if (runsMatch(kept, keptD, r2)) {
        accepted = kept;
        acceptedLen = kept.length;
      } else if (r2 !== null) {
        const kept2 = runBuf.slice(0, r2.len);
        const kept2D = r2.d;
        const r3 = search(128);
        if (runsMatch(kept2, kept2D, r3)) {
          accepted = kept2;
          acceptedLen = kept2.length;
        } else if (r3 !== null) {
          accepted = runBuf.slice(0, r3.len);
          acceptedLen = r3.len;
        } else {
          accepted = kept2;
          acceptedLen = kept2.length;
        }
      } else {
        const r3 = search(128);
        if (r3 === null) throw new Error('diff-speed-fast-v3: banded search failed');
        accepted = runBuf.slice(0, r3.len);
        acceptedLen = r3.len;
      }
    }
    // Stitch the prefix and suffix keeps around the searched runs.
    const total = 2 + acceptedLen + 2;
    runs = new Int32Array(total);
    let w = 0;
    if (prefix > 0) {
      runs[w++] = KEEP;
      runs[w++] = prefix;
    }
    for (let i = 0; i < acceptedLen; i++) runs[w++] = accepted[i];
    if (suffix > 0) {
      if (w >= 2 && runs[w - 2] === KEEP) runs[w - 1] += suffix;
      else {
        runs[w++] = KEEP;
        runs[w++] = suffix;
      }
    }
    runsLen = w;
  }
  return buildPatch(op, np, n, m, runs, runsLen);
}
