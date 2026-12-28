//! Alpha-beta search with a shared transposition table.
use crate::nnue;
use crate::position::*;
use crate::settings::*;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock};
use std::time::Instant;

pub const INF: i32 = 32001;
pub const MATE: i32 = 32000;
pub const MATE_BOUND: i32 = MATE - 2 * MAX_PLY as i32;
const NO_EVAL: i32 = 32002;
const UPPER: u8 = 1;
const LOWER: u8 = 2;
const EXACT: u8 = 3;
const NONE_PC: usize = 12;
const FRAME0: usize = 6; // frames before the root, so looking back is always safe

static LMR: LazyLock<[[[i32; 64]; 64]; 2]> = LazyLock::new(|| {
    let mut t = [[[0; 64]; 64]; 2];
    for d in 1..64 {
        for m in 1..64 {
            t[0][d][m] = (LMR_Q_BASE as f64 + 102400.0 * (d as f64).ln() * (m as f64).ln() / LMR_Q_DIV as f64) as i32; // quiet moves
            t[1][d][m] = (LMR_C_BASE as f64 + 102400.0 * (d as f64).ln() * (m as f64).ln() / LMR_C_DIV as f64) as i32; // captures
        }
    }
    t
});

// ---------------------------------------------------------------- transposition table

#[derive(Clone, Copy, Default)]
struct Entry {
    mv: Move,
    score: i16,
    eval: i16,
    depth: u8,
    gen_bound: u8, // generation << 3 | was_pv << 2 | bound
}
impl Entry {
    fn pack(self) -> u64 {
        self.mv as u64 | (self.score as u16 as u64) << 16 | (self.eval as u16 as u64) << 32 | (self.depth as u64) << 48 | (self.gen_bound as u64) << 56
    }
    fn unpack(x: u64) -> Self {
        Self { mv: x as u16, score: (x >> 16) as i16, eval: (x >> 32) as i16, depth: (x >> 48) as u8, gen_bound: (x >> 56) as u8 }
    }
    fn bound(self) -> u8 { self.gen_bound & 3 }
}

#[derive(Default)]
#[repr(align(32))]
struct Cluster {
    data: [AtomicU64; 3],
    keys: [AtomicU16; 3],
}

pub struct TransTable {
    t: Vec<Cluster>,
    generation: u8,
}

#[derive(Clone, Copy)]
struct Slot(usize, usize);

impl TransTable {
    fn new(mb: usize) -> Self {
        let n = (mb * 1024 * 1024 / std::mem::size_of::<Cluster>()).max(1);
        Self { t: (0..n).map(|_| Cluster::default()).collect(), generation: 0 }
    }
    fn index(&self, key: u64) -> usize { ((key as u128 * self.t.len() as u128) >> 64) as usize }
    fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: prefetching never faults, and the index is in range.
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            _mm_prefetch(self.t.as_ptr().add(self.index(key)).cast(), _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }
    fn probe(&self, key: u64) -> (Slot, bool, Entry) {
        let c = self.index(key);
        let cl = &self.t[c];
        let e: [Entry; 3] = std::array::from_fn(|i| Entry::unpack(cl.data[i].load(Relaxed)));
        for i in 0..3 {
            if cl.keys[i].load(Relaxed) == key as u16 && e[i].bound() != 0 {
                return (Slot(c, i), true, e[i]);
            }
        }
        let worth = |x: Entry| x.depth as i32 - 4 * ((self.generation as i32 - (x.gen_bound >> 3) as i32) & 31) - if x.bound() != 0 { 0 } else { 1000 };
        let mut r = 0;
        for i in 1..3 {
            if worth(e[i]) < worth(e[r]) {
                r = i;
            }
        }
        (Slot(c, r), false, e[r])
    }
    #[allow(clippy::too_many_arguments)]
    fn store(&self, s: Slot, key: u64, m: Move, score: i32, eval: i32, depth: i32, bound: u8, pv: bool) {
        let cl = &self.t[s.0];
        let mut e = Entry::unpack(cl.data[s.1].load(Relaxed));
        let same = cl.keys[s.1].load(Relaxed) == key as u16;
        if m != 0 || !same {
            e.mv = m;
        }
        if bound == EXACT || !same || depth + 4 + 2 * pv as i32 > e.depth as i32 || e.gen_bound >> 3 != self.generation {
            cl.keys[s.1].store(key as u16, Relaxed);
            e.score = score as i16;
            e.eval = eval as i16;
            e.depth = depth.max(0) as u8;
            e.gen_bound = self.generation << 3 | (pv as u8) << 2 | bound;
        }
        cl.data[s.1].store(e.pack(), Relaxed);
    }
    fn hashfull(&self) -> usize {
        let full = self.t.iter().take(334).flat_map(|c| &c.data).map(|d| Entry::unpack(d.load(Relaxed)));
        full.filter(|e| e.bound() != 0 && e.gen_bound >> 3 == self.generation).count().min(1000)
    }
}

fn to_tt(s: i32, ply: usize) -> i32 { if s >= MATE_BOUND { s + ply as i32 } else if s <= -MATE_BOUND { s - ply as i32 } else { s } }
fn from_tt(s: i32, ply: usize) -> i32 { if s >= MATE_BOUND { s - ply as i32 } else if s <= -MATE_BOUND { s + ply as i32 } else { s } }

// ---------------------------------------------------------------- shared state

#[derive(Clone, Copy)]
pub struct Limits {
    pub depth: i32,
    pub movetime: i64,
    pub time: [i64; 2],
    pub inc: [i64; 2],
    pub movestogo: i64,
    pub nodes: u64,
}
impl Default for Limits {
    fn default() -> Self { Self { depth: MAX_PLY as i32 - 8, movetime: 0, time: [0; 2], inc: [0; 2], movestogo: 0, nodes: 0 } }
}

pub struct Shared {
    pub tt: TransTable,
    pub stop: Arc<AtomicBool>, // shared with the thread that reads commands
    lim: Limits,
    start: Instant,
    soft_ms: i64, // 0 means no limit
    hard_ms: i64,
    pub silent: bool,
    pub overhead: i64,
    nodes: Vec<AtomicU64>, // one counter per worker
}
impl Shared {
    fn elapsed_ms(&self) -> i64 { self.start.elapsed().as_millis() as i64 }
    pub fn total_nodes(&self) -> u64 { self.nodes.iter().map(|n| n.load(Relaxed)).sum() }
}

// ---------------------------------------------------------------- worker

type PieceTo = [[i16; 64]; 12];

struct Histories {
    quiet: [[[[i16; 4096]; 2]; 2]; 2], // side, origin attacked, target attacked, from-to
    capture: [[[i16; 7]; 64]; 12],     // piece, target, victim
    cont: [[PieceTo; 64]; 13],         // previous piece-to, this piece-to
    corr_pawn: [[i16; 16384]; 2],
    corr_np: [[[i16; 16384]; 2]; 2],
    corr_cont: [PieceTo; 2],
}

fn zeroed_histories() -> Box<Histories> {
    // SAFETY: Histories holds only i16 arrays, for which all zeros is valid. Built on the heap because it is large.
    unsafe { Box::<Histories>::new_zeroed().assume_init() }
}

#[derive(Clone, Copy)]
struct Frame {
    eval: i32,
    mv: Move,
    excluded: Move,
    piece: usize,
    to: usize,
    cutoffs: i32,
    tt_pv: bool,
}
const EMPTY: Frame = Frame { eval: NO_EVAL, mv: NO_MOVE, excluded: NO_MOVE, piece: NONE_PC, to: 0, cutoffs: 0, tt_pv: false };

pub struct Worker {
    id: usize,
    h: Box<Histories>,
    net: nnue::Stack,
    keys: Vec<u64>,
    fr: Vec<Frame>,
    nodes: u64,
    sel_depth: usize,
    root_depth: i32,
    nmp_min_ply: usize,
    pub best: Move,
    pub score: i32,
    pv: Vec<Vec<Move>>,
    move_nodes: Vec<u64>,
}

const VICTIM: [i32; 7] = [100, 320, 330, 500, 950, 0, 0];

struct QuietView<'a> {
    main: &'a [[[i16; 4096]; 2]; 2],
    c1: &'a PieceTo,
    c2: &'a PieceTo,
    c4: &'a PieceTo,
}
impl QuietView<'_> {
    /// Returns the combined history score and the main table's part of it.
    #[inline(always)]
    fn score(&self, p: &Position, m: Move, thr: u64) -> (i32, i32) {
        let (a, t) = (from_sq(m), to_sq(m));
        let pc = p.board[a] as usize;
        let main = self.main[(thr >> a & 1) as usize][(thr >> t & 1) as usize][(m & 4095) as usize] as i32;
        (main + self.c1[pc][t] as i32 + self.c2[pc][t] as i32 + self.c4[pc][t] as i32 / 2, main)
    }
}

fn gravity(e: &mut i16, bonus: i32) { *e = (*e as i32 + bonus - *e as i32 * bonus.abs() / 16384) as i16; }
fn corr_index(k: u64) -> usize { (k & 16383) as usize }

impl Worker {
    fn new(id: usize) -> Self {
        Self {
            id, h: zeroed_histories(), net: nnue::Stack::new(), keys: Vec::with_capacity(1024), fr: vec![EMPTY; MAX_PLY + 12], nodes: 0, sel_depth: 0,
            root_depth: 0, nmp_min_ply: 0, best: NO_MOVE, score: 0, pv: vec![Vec::with_capacity(MAX_PLY); MAX_PLY + 1], move_nodes: vec![0; 4096],
        }
    }

    pub fn evaluate(&mut self, p: &mut Position) -> i32 {
        let n = |t: usize| p.by_type[t].count_ones() as i32;
        let mat = 3 * n(KNIGHT) + 3 * n(BISHOP) + 5 * n(ROOK) + 9 * n(QUEEN);
        let v = self.net.evaluate(p) * (10 * MAT_BASE + MAT_MUL * mat) / 10240;
        (v * (220 - p.halfmove) / 220).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    fn corrected(&self, p: &Position, f: usize, raw: i32) -> i32 {
        let (h, s, prev) = (&self.h, p.stm, &self.fr[f - 1]);
        let mut c = CORR_PAWN * h.corr_pawn[s][corr_index(p.pawn_key)] as i32
            + CORR_NP * h.corr_np[s][0][corr_index(p.non_pawn_key[0])] as i32
            + CORR_NP * h.corr_np[s][1][corr_index(p.non_pawn_key[1])] as i32;
        if prev.piece < 12 {
            c += CORR_CONT * h.corr_cont[s][prev.piece][prev.to] as i32;
        }
        (raw + c / 65536).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }
    fn correct(&mut self, p: &Position, f: usize, diff: i32, depth: i32) {
        let bonus = (diff * depth / 8).clamp(-256, 256);
        let upd = |e: &mut i16| *e = (*e as i32 + bonus * 8 - *e as i32 * bonus.abs() / 1024) as i16;
        let (s, prev) = (p.stm, self.fr[f - 1]);
        upd(&mut self.h.corr_pawn[s][corr_index(p.pawn_key)]);
        upd(&mut self.h.corr_np[s][0][corr_index(p.non_pawn_key[0])]);
        upd(&mut self.h.corr_np[s][1][corr_index(p.non_pawn_key[1])]);
        if prev.piece < 12 {
            upd(&mut self.h.corr_cont[s][prev.piece][prev.to]);
        }
    }

    fn quiet_entry(&mut self, p: &Position, m: Move, thr: u64) -> &mut i16 {
        &mut self.h.quiet[p.stm][(thr >> from_sq(m) & 1) as usize][(thr >> to_sq(m) & 1) as usize][(m & 4095) as usize]
    }
    /// Looks up the history tables that apply at this node once, so scoring each move is cheap.
    #[inline(always)]
    fn quiet_view(&self, p: &Position, f: usize) -> QuietView<'_> {
        let cont = |i: usize| &self.h.cont[self.fr[f - i].piece][self.fr[f - i].to];
        QuietView { main: &self.h.quiet[p.stm], c1: cont(1), c2: cont(2), c4: cont(4) }
    }
    fn cont_bonus(&mut self, back: usize, pc: usize, to: usize, bonus: i32) {
        let x = self.fr[back];
        if x.piece < 12 {
            gravity(&mut self.h.cont[x.piece][x.to][pc][to], bonus);
        }
    }
    fn update_quiet(&mut self, p: &Position, f: usize, m: Move, thr: u64, bonus: i32) {
        gravity(self.quiet_entry(p, m, thr), bonus);
        for i in [1, 2, 4] {
            self.cont_bonus(f - i, p.board[from_sq(m)] as usize, to_sq(m), bonus);
        }
    }
    fn capture_history(&self, p: &Position, m: Move) -> i32 { self.h.capture[p.board[from_sq(m)] as usize][to_sq(m)][p.captured_type(m)] as i32 }
    fn capture_entry(&mut self, p: &Position, m: Move) -> &mut i16 { &mut self.h.capture[p.board[from_sq(m)] as usize][to_sq(m)][p.captured_type(m)] }

    fn do_move(&mut self, sh: &Shared, p: &Position, f: usize, m: Move) -> Position {
        let x = &mut self.fr[f];
        (x.mv, x.piece, x.to) = (m, p.board[from_sq(m)] as usize, to_sq(m));
        let mut q = *p;
        q.make(m);
        sh.tt.prefetch(q.key);
        self.net.push(&q);
        self.keys.push(q.key);
        self.nodes += 1;
        sh.nodes[self.id].store(self.nodes, Relaxed);
        q
    }
    fn undo_move(&mut self) {
        self.net.pop();
        self.keys.pop();
    }
    fn is_draw(&self, p: &Position, ply: usize) -> bool {
        if p.insufficient_material() {
            return true;
        }
        if p.halfmove >= 100 {
            return p.checkers == 0 || !p.legal_moves().is_empty();
        }
        let n = self.keys.len() - 1;
        let mut reps = 0;
        for i in (4..=n.min(p.halfmove as usize)).step_by(2) {
            if self.keys[n - i] == p.key {
                reps += 1;
                if i < ply || reps == 2 {
                    return true; // once inside the search, twice before it
                }
            }
        }
        false
    }
    fn stopped(&self, sh: &Shared) -> bool {
        if sh.stop.load(Relaxed) {
            return true;
        }
        if self.id != 0 || self.root_depth <= 1 {
            return false;
        }
        if (sh.lim.nodes != 0 && self.nodes >= sh.lim.nodes) || (self.nodes & 1023 == 0 && sh.hard_ms != 0 && sh.elapsed_ms() >= sh.hard_ms) {
            sh.stop.store(true, Relaxed);
            return true;
        }
        false
    }
    fn extend_pv(&mut self, ply: usize, m: Move) {
        let (a, b) = self.pv.split_at_mut(ply + 1);
        a[ply].clear();
        a[ply].push(m);
        a[ply].extend_from_slice(&b[0]);
    }

    fn qsearch<const PV: bool>(&mut self, sh: &Shared, p: &mut Position, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        let f = ply + FRAME0;
        if PV {
            self.pv[ply].clear();
        }
        if self.stopped(sh) || self.is_draw(p, ply) {
            return 0;
        }
        self.sel_depth = self.sel_depth.max(ply);
        if ply >= MAX_PLY - 4 {
            return if p.checkers != 0 { 0 } else { self.evaluate(p) };
        }
        let (slot, hit, tte) = sh.tt.probe(p.key);
        let (tts, bound) = if hit { (from_tt(tte.score as i32, ply), tte.bound()) } else { (0, 0) };
        if !PV && bound != 0 && (bound == EXACT || (bound == LOWER && tts >= beta) || (bound == UPPER && tts <= alpha)) {
            return tts;
        }
        let tt_pv = PV || (hit && tte.gen_bound & 4 != 0);
        self.fr[f].tt_pv = tt_pv;
        let in_check = p.checkers != 0;
        let (mut raw, mut best, mut futility) = (NO_EVAL, -MATE + ply as i32, -INF);
        if !in_check {
            raw = if hit && tte.eval as i32 != NO_EVAL { tte.eval as i32 } else { self.evaluate(p) };
            best = self.corrected(p, f, raw);
            self.fr[f].eval = best;
            if bound != 0 && tts.abs() < MATE_BOUND && (bound == EXACT || if bound == LOWER { tts > best } else { tts < best }) {
                best = tts;
            }
            if best >= beta {
                if !hit {
                    sh.tt.store(slot, p.key, NO_MOVE, to_tt(best, ply), raw, 0, LOWER, tt_pv);
                }
                return best;
            }
            alpha = alpha.max(best);
            futility = best + QS_FUT;
        }

        let mut l = MoveList::new();
        p.generate(&mut l, !in_check);
        let ttm = if hit { tte.mv } else { NO_MOVE };
        let prev = self.fr[f - 1];
        for (m, score) in l.items() {
            let m = *m;
            *score = if m == ttm {
                1 << 30
            } else if is_noisy(m) {
                (1 << 20) + 16 * VICTIM[p.captured_type(m)] + if is_promo(m) { 10000 } else { 0 } + self.capture_history(p, m)
            } else {
                self.h.cont[prev.piece][prev.to][p.board[from_sq(m)] as usize][to_sq(m)] as i32 - (1 << 16)
            };
        }

        let (mut best_move, mut legal) = (NO_MOVE, 0);
        for i in 0..l.len() {
            let m = l.pick(i);
            if !p.legal(m) {
                continue;
            }
            legal += 1;
            if best > -MATE_BOUND {
                if in_check && !is_noisy(m) {
                    break; // one safe evasion is enough
                }
                if !in_check {
                    if !is_promo(m) && to_sq(m) != prev.to {
                        if legal > 3 {
                            continue;
                        }
                        let hope = futility + VICTIM[p.captured_type(m)];
                        if hope <= alpha {
                            best = best.max(hope);
                            continue;
                        }
                    }
                    if !p.see(m, -QS_SEE) {
                        continue;
                    }
                }
            }
            let mut q = self.do_move(sh, p, f, m);
            let s = -self.qsearch::<PV>(sh, &mut q, ply + 1, -beta, -alpha);
            self.undo_move();
            if sh.stop.load(Relaxed) {
                return 0;
            }
            if s > best {
                best = s;
                if s > alpha {
                    best_move = m;
                    if PV {
                        self.extend_pv(ply, m);
                    }
                    if s >= beta {
                        break;
                    }
                    alpha = s;
                }
            }
        }
        if in_check && legal == 0 {
            return -MATE + ply as i32;
        }
        if best >= beta && best.abs() < MATE_BOUND {
            best = (best + beta) / 2;
        }
        sh.tt.store(slot, p.key, best_move, to_tt(best, ply), raw, 0, if best >= beta { LOWER } else { UPPER }, tt_pv);
        best
    }

    #[allow(clippy::too_many_arguments)]
    fn search<const PV: bool>(&mut self, sh: &Shared, p: &mut Position, ply: usize, mut alpha: i32, mut beta: i32, mut depth: i32, cut: bool) -> i32 {
        if depth <= 0 {
            return self.qsearch::<PV>(sh, p, ply, alpha, beta);
        }
        let f = ply + FRAME0;
        if PV {
            self.pv[ply].clear();
        }
        if self.stopped(sh) {
            return 0;
        }
        let root = ply == 0;
        self.sel_depth = self.sel_depth.max(ply);
        if !root {
            if self.is_draw(p, ply) {
                return (self.nodes & 2) as i32 - 1;
            }
            if ply >= MAX_PLY - 4 {
                return if p.checkers != 0 { 0 } else { self.evaluate(p) };
            }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
        }
        let excluded = self.fr[f].excluded;
        self.fr[f + 2].cutoffs = 0;

        let (slot, hit, tte) = sh.tt.probe(p.key);
        let ttm = if root && self.best != 0 { self.best } else if hit { tte.mv } else { NO_MOVE };
        let (tts, bound) = if hit { (from_tt(tte.score as i32, ply), tte.bound()) } else { (0, 0) };
        let tt_depth = tte.depth as i32;
        if excluded == 0 {
            self.fr[f].tt_pv = PV || (hit && tte.gen_bound & 4 != 0);
        }
        let tt_pv = self.fr[f].tt_pv;
        if !PV
            && excluded == 0
            && bound != 0
            && tt_depth >= depth + (tts >= beta) as i32
            && p.halfmove < 90
            && (cut == (tts >= beta) || depth <= 5)
            && (bound == EXACT || (bound == LOWER && tts >= beta) || (bound == UPPER && tts <= alpha))
        {
            return tts;
        }

        let in_check = p.checkers != 0;
        let (mut raw, mut eval, mut improving) = (NO_EVAL, 0, false);
        if in_check {
            self.fr[f].eval = NO_EVAL;
        } else if excluded != 0 {
            eval = self.fr[f].eval;
        } else {
            raw = if hit && tte.eval as i32 != NO_EVAL { tte.eval as i32 } else { self.evaluate(p) };
            eval = self.corrected(p, f, raw);
            self.fr[f].eval = eval;
            if bound != 0 && tts.abs() < MATE_BOUND && (bound == EXACT || if bound == LOWER { tts > eval } else { tts < eval }) {
                eval = tts;
            }
        }
        let stat = self.fr[f].eval;
        if !in_check {
            let (a, b) = (self.fr[f - 2].eval, self.fr[f - 4].eval);
            improving = if a != NO_EVAL { stat > a } else if b != NO_EVAL { stat > b } else { true };
        }

        if !PV && !in_check && excluded == 0 {
            // The position is so good that a shallow search is very unlikely to change the verdict.
            if depth <= 9 && beta.abs() < MATE_BOUND && eval < MATE_BOUND && eval - RFP_MUL * (depth - improving as i32) >= beta {
                return beta + (eval - beta) / 3;
            }
            // So bad that only tactics could save it.
            if depth <= 4 && eval + RAZOR_MUL * depth + RAZOR_ADD < alpha {
                let s = self.qsearch::<false>(sh, p, ply, alpha, alpha + 1);
                if s <= alpha {
                    return s;
                }
            }
            // Null move: if passing still fails high, a real move will too.
            if cut && self.fr[f - 1].mv != NULL_MOVE && eval >= beta && stat >= beta - NMP_STAT_MUL * depth + NMP_STAT_ADD && p.has_pieces(p.stm) && ply >= self.nmp_min_ply && beta > -MATE_BOUND {
                let r = (NMP_BASE + NMP_DEPTH * depth) / 1024 + ((eval - beta) / NMP_EVAL).min(3);
                let x = &mut self.fr[f];
                (x.mv, x.piece, x.to) = (NULL_MOVE, NONE_PC, 0);
                let mut q = *p;
                q.make_null();
                sh.tt.prefetch(q.key);
                self.net.push(&q);
                self.keys.push(q.key);
                let s = -self.search::<false>(sh, &mut q, ply + 1, -beta, -beta + 1, depth - r, false);
                self.undo_move();
                if sh.stop.load(Relaxed) {
                    return 0;
                }
                if s >= beta && s < MATE_BOUND {
                    if depth < 15 || self.nmp_min_ply != 0 {
                        return s;
                    }
                    // Verify at high depth to avoid zugzwang mistakes.
                    self.nmp_min_ply = ply + (3 * (depth - r) / 4) as usize;
                    let v = self.search::<false>(sh, p, ply, beta - 1, beta, depth - r, false);
                    self.nmp_min_ply = 0;
                    if v >= beta {
                        return s;
                    }
                }
            }
            // A good capture that beats beta by a margin at reduced depth is trusted.
            let pb = beta + PC_MARGIN - PC_IMPROVING * improving as i32;
            if depth >= 5 && beta.abs() < MATE_BOUND && !(bound != 0 && tt_depth >= depth - 3 && tts < pb) {
                let mut l = MoveList::new();
                p.generate(&mut l, true);
                for (m, score) in l.items() {
                    let m = *m;
                    *score = if m == ttm { 1 << 30 } else { 16 * VICTIM[p.captured_type(m)] + self.capture_history(p, m) };
                }
                for i in 0..l.len() {
                    let m = l.pick(i);
                    if !p.legal(m) || !p.see(m, pb - stat) {
                        continue;
                    }
                    let mut q = self.do_move(sh, p, f, m);
                    let mut s = -self.qsearch::<false>(sh, &mut q, ply + 1, -pb, -pb + 1);
                    if s >= pb {
                        s = -self.search::<false>(sh, &mut q, ply + 1, -pb, -pb + 1, depth - 4, !cut);
                    }
                    self.undo_move();
                    if sh.stop.load(Relaxed) {
                        return 0;
                    }
                    if s >= pb {
                        sh.tt.store(slot, p.key, m, to_tt(s, ply), raw, depth - 3, LOWER, tt_pv);
                        return if s.abs() < MATE_BOUND { s - (pb - beta) } else { s };
                    }
                }
            }
        }
        // Without a remembered move, a shallower search now will find one for next time.
        if depth >= 4 && ttm == 0 && (PV || cut) && excluded == 0 {
            depth -= 1;
        }

        let threats = p.threats()[p.stm ^ 1];
        let mut l = MoveList::new();
        p.generate(&mut l, false);
        let view = self.quiet_view(p, f);
        for (m, score) in l.items() {
            let m = *m;
            *score = if m == ttm {
                1 << 30
            } else if is_noisy(m) {
                let s = 16 * VICTIM[p.captured_type(m)] + self.capture_history(p, m) + if is_promo(m) { 12000 } else { 0 };
                if p.see(m, -s / 160) { (1 << 22) + s } else { -(1 << 22) + s }
            } else if is_promo(m) {
                -(1 << 23)
            } else {
                let (all, main) = view.score(p, m, threats);
                all + main
            };
        }

        let alpha0 = alpha;
        let (mut best_score, mut best_move, mut moves) = (-INF, NO_MOVE, 0);
        let (mut quiets, mut nq, mut caps, mut nc) = ([NO_MOVE; 64], 0, [NO_MOVE; 32], 0);
        let mut skip_quiets = false;
        for i in 0..l.len() {
            let m = l.pick(i);
            if m == excluded || !p.legal(m) {
                continue;
            }
            let noisy = is_noisy(m);
            if skip_quiets && !noisy {
                continue;
            }
            moves += 1;
            let hist = if noisy { self.capture_history(p, m) } else { self.quiet_view(p, f).score(p, m, threats).0 };
            let mut r = LMR[noisy as usize][depth.min(63) as usize][moves.min(63) as usize];

            if !root && best_score > -MATE_BOUND && p.has_pieces(p.stm) {
                let ld = (depth - (r - hist / 12) / 1024).max(0);
                if !noisy {
                    if moves >= (LMP_BASE + LMP_MUL * depth * depth) / if improving { 100 } else { 200 }
                        || (!in_check && ld <= 9 && stat + FUT_ADD + FUT_MUL * ld <= alpha)
                        || (ld <= 5 && hist < -HIST_PRUNE * depth)
                    {
                        skip_quiets = true;
                        continue;
                    }
                    if !p.see(m, -SEE_QUIET * ld * ld) {
                        continue;
                    }
                } else if (!in_check && ld <= 6 && stat + CFUT_ADD + CFUT_MUL * ld + VICTIM[p.captured_type(m)] + hist / 30 <= alpha) || !p.see(m, -SEE_CAP * depth) {
                    continue;
                }
            }

            // If every alternative is clearly worse than the remembered move, look deeper at it.
            let mut ext = 0;
            if !root && (ply as i32) < 2 * self.root_depth && m == ttm && excluded == 0 && depth >= 6 && bound & LOWER != 0 && tt_depth >= depth - 3 && tts.abs() < MATE_BOUND {
                let sb = tts - depth * (if tt_pv && !PV { 2 } else { 1 }) * SING_MUL / 100;
                self.fr[f].excluded = m;
                let s = self.search::<false>(sh, p, ply, sb - 1, sb, (depth - 1) / 2, cut);
                self.fr[f].excluded = NO_MOVE;
                if s < sb {
                    ext = 1 + (!PV && s < sb - SING_DOUBLE) as i32 + (!PV && !noisy && s < sb - SING_TRIPLE) as i32;
                } else if s >= beta && s.abs() < MATE_BOUND {
                    return s;
                } else if tts >= beta {
                    ext = -3 + PV as i32;
                } else if cut {
                    ext = -2;
                }
            }

            let before = self.nodes;
            let mut q = self.do_move(sh, p, f, m);
            let nd = depth - 1 + ext;
            let mut s = 0;
            if depth >= 2 && moves > 1 + root as i32 {
                r += R_CUT * cut as i32 - R_TTPV * tt_pv as i32 - R_PV * PV as i32 + R_WORSE * !improving as i32 - R_CHECK * (q.checkers != 0) as i32;
                r += if ttm != 0 && is_capture(ttm) && !noisy { R_TTCAP } else { 0 };
                r += if self.fr[f + 1].cutoffs > 3 { R_CUTOFFS } else { 0 };
                r -= hist * if noisy { HIST_C } else { HIST_Q } / 1024;
                let d = (nd - r / 1024).min(nd + (PV || cut) as i32).max(1);
                s = -self.search::<false>(sh, &mut q, ply + 1, -alpha - 1, -alpha, d, true);
                if s > alpha && d < nd {
                    let nd2 = nd + (s > best_score + DEEPER) as i32 - (s < best_score + SHALLOWER) as i32;
                    if nd2 > d {
                        s = -self.search::<false>(sh, &mut q, ply + 1, -alpha - 1, -alpha, nd2, !cut);
                    }
                    if !noisy {
                        let x = self.fr[f];
                        for k in [1, 2, 4] {
                            self.cont_bonus(f - k, x.piece, x.to, if s > alpha { 1200 } else { -800 });
                        }
                    }
                }
            } else if !PV || moves > 1 {
                s = -self.search::<false>(sh, &mut q, ply + 1, -alpha - 1, -alpha, nd, !cut);
            }
            if PV && (moves == 1 || s > alpha) {
                s = -self.search::<true>(sh, &mut q, ply + 1, -beta, -alpha, nd, false);
            }
            self.undo_move();
            if sh.stop.load(Relaxed) {
                return 0;
            }
            if root {
                self.move_nodes[(m & 4095) as usize] += self.nodes - before;
            }

            if s > best_score {
                best_score = s;
                if s > alpha {
                    best_move = m;
                    if root {
                        self.best = m;
                    }
                    if PV {
                        self.extend_pv(ply, m);
                    }
                    if s >= beta {
                        self.fr[f].cutoffs += 1;
                        break;
                    }
                    alpha = s;
                    if depth > 3 && depth < 14 && s.abs() < MATE_BOUND {
                        depth -= 1; // later moves are unlikely to be better still
                    }
                }
            }
            if m != best_move {
                if noisy {
                    if nc < 32 {
                        caps[nc] = m;
                        nc += 1;
                    }
                } else if nq < 64 {
                    quiets[nq] = m;
                    nq += 1;
                }
            }
        }
        if moves == 0 {
            return if excluded != 0 { alpha } else if in_check { -MATE + ply as i32 } else { 0 };
        }

        let prev = self.fr[f - 1];
        if best_score >= beta || best_move != 0 {
            if best_score >= beta {
                let (bonus, malus) = ((BONUS_MUL * depth - 60).min(BONUS_MAX), (MALUS_MUL * depth - 40).min(MALUS_MAX));
                if is_noisy(best_move) {
                    gravity(self.capture_entry(p, best_move), bonus);
                } else {
                    self.update_quiet(p, f, best_move, threats, bonus);
                    for &m in &quiets[..nq] {
                        self.update_quiet(p, f, m, threats, -malus);
                    }
                }
                for &m in &caps[..nc] {
                    gravity(self.capture_entry(p, m), -malus);
                }
            }
        } else if !root && prev.piece < 12 && !in_check && prev.mv != NULL_MOVE && !is_noisy(prev.mv) && self.fr[f - 2].piece < 12 {
            self.cont_bonus(f - 2, prev.piece, prev.to, (100 * depth).min(1000)); // the move leading here was good
        }
        if best_score >= beta && best_score.abs() < MATE_BOUND && alpha.abs() < MATE_BOUND {
            best_score = (best_score * depth + beta) / (depth + 1);
        }

        if excluded == 0 {
            let b = if best_score >= beta { LOWER } else if alpha > alpha0 { EXACT } else { UPPER };
            sh.tt.store(slot, p.key, best_move, to_tt(best_score, ply), raw, depth, b, tt_pv);
            if !in_check && (best_move == 0 || !is_noisy(best_move)) && best_score.abs() < MATE_BOUND && !(b == LOWER && best_score <= stat) && !(b == UPPER && best_score >= stat) {
                self.correct(p, f, best_score - stat, depth);
            }
        }
        best_score
    }

    fn iterate(&mut self, sh: &Shared, root: &Position) {
        let mut root = *root;
        self.fr.fill(EMPTY);
        self.nodes = 0;
        self.best = NO_MOVE;
        self.score = 0;
        self.nmp_min_ply = 0;
        self.move_nodes.fill(0);
        self.net.reset(&root);
        let (mut stable, mut prev_score, mut last_best) = (0, 0, NO_MOVE);
        for d in 1..=sh.lim.depth {
            self.root_depth = d;
            self.sel_depth = 0;
            let (mut delta, mut a, mut b, mut dd) = (ASPIRATION + self.score.abs() / 40, -INF, INF, d);
            if d >= 4 {
                a = (self.score - delta).max(-INF);
                b = (self.score + delta).min(INF);
            }
            loop {
                let s = self.search::<true>(sh, &mut root, 0, a, b, dd.max(1), false);
                if sh.stop.load(Relaxed) {
                    break;
                }
                if s <= a {
                    b = (a + b) / 2;
                    a = (s - delta).max(-INF);
                    dd = d;
                } else if s >= b {
                    b = (s + delta).min(INF);
                    if s.abs() < MATE_BOUND {
                        dd = (dd - 1).max(d - 3);
                    }
                } else {
                    self.score = s;
                    break;
                }
                delta += delta / 2;
                if delta > 800 {
                    (a, b) = (-INF, INF);
                }
            }
            if sh.stop.load(Relaxed) {
                break;
            }
            if self.id != 0 {
                continue;
            }
            if !sh.silent {
                let (ms, n) = (sh.elapsed_ms().max(1), sh.total_nodes());
                let line: Vec<String> = self.pv[0].iter().map(|&m| move_str(m)).collect();
                println!(
                    "info depth {d} seldepth {} score {} nodes {n} nps {} hashfull {} time {ms} pv {}",
                    self.sel_depth, score_str(self.score), n * 1000 / ms as u64, sh.tt.hashfull(), line.join(" ")
                );
            }
            stable = if self.best == last_best { (stable + 1).min(8) } else { 0 };
            last_best = self.best;
            if sh.soft_ms != 0 {
                // Spend less when the choice is settled, more when it is contested or the score drops.
                let share = self.move_nodes[(self.best & 4095) as usize] as f64 / self.nodes.max(1) as f64;
                let k = (if d >= 7 { 2.1 - 1.5 * share } else { 1.0 }) * (1.25 - 0.05 * stable as f64) * (1.0 + (prev_score - self.score) as f64 / 150.0).clamp(0.8, 1.5);
                if sh.elapsed_ms() >= (sh.soft_ms as f64 * k) as i64 {
                    break;
                }
            }
            prev_score = self.score;
        }
        if self.id == 0 {
            sh.stop.store(true, Relaxed);
        }
    }
}

fn score_str(s: i32) -> String {
    if s.abs() >= MATE_BOUND { format!("mate {}", if s > 0 { (MATE - s + 1) / 2 } else { -(MATE + s) / 2 }) } else { format!("cp {s}") }
}

// ---------------------------------------------------------------- engine

pub struct Engine {
    pub shared: Shared,
    pub workers: Vec<Worker>,
}

impl Engine {
    pub fn new(mb: usize, threads: usize) -> Self {
        let shared = Shared {
            tt: TransTable::new(mb), stop: Arc::new(AtomicBool::new(false)), lim: Limits::default(), start: Instant::now(), soft_ms: 0, hard_ms: 0, silent: false,
            overhead: 20, nodes: Vec::new(),
        };
        let mut e = Self { shared, workers: Vec::new() };
        e.set_threads(threads);
        e
    }
    pub fn set_hash(&mut self, mb: usize) { self.shared.tt = TransTable::new(mb); }
    pub fn set_threads(&mut self, n: usize) {
        self.workers = (0..n.max(1)).map(Worker::new).collect();
        self.shared.nodes = (0..n.max(1)).map(|_| AtomicU64::new(0)).collect();
    }
    pub fn new_game(&mut self) {
        self.shared.tt.t.iter_mut().for_each(|c| *c = Cluster::default());
        self.shared.tt.generation = 0;
        self.workers.iter_mut().for_each(|w| w.h = zeroed_histories());
    }
    /// Works out the time budget. Call before `go`, while the stop flag can still be cleared safely.
    pub fn prepare(&mut self, p: &Position, l: Limits) {
        let sh = &mut self.shared;
        sh.start = Instant::now();
        sh.lim = l;
        sh.lim.depth = l.depth.clamp(1, MAX_PLY as i32 - 8);
        (sh.soft_ms, sh.hard_ms) = (0, 0);
        if l.movetime > 0 {
            sh.hard_ms = (l.movetime - sh.overhead).max(1);
        } else if l.time[p.stm] > 0 {
            let (left, inc) = ((l.time[p.stm] - sh.overhead).max(1), l.inc[p.stm] as f64);
            let base = if l.movestogo > 0 { left as f64 / (l.movestogo + 1).min(40) as f64 + 0.7 * inc } else { left as f64 / 21.0 + 0.75 * inc };
            sh.hard_ms = ((base * 4.5).min(left as f64 * 0.6) as i64).max(1);
            sh.soft_ms = ((base * 0.72) as i64).min(sh.hard_ms).max(1);
        }
        sh.tt.generation = (sh.tt.generation + 1) & 31;
        sh.stop.store(false, Relaxed);
    }
    /// Searches until a limit or the stop flag ends it, then returns the best move.
    pub fn go(&mut self, p: &Position, keys: &[u64]) -> Move {
        let sh = &self.shared;
        for (w, n) in self.workers.iter_mut().zip(&sh.nodes) {
            w.keys.clear();
            w.keys.extend_from_slice(keys);
            n.store(0, Relaxed);
        }
        let (main, rest) = self.workers.split_first_mut().expect("at least one worker");
        std::thread::scope(|s| {
            for w in rest {
                std::thread::Builder::new().stack_size(32 << 20).spawn_scoped(s, move || w.iterate(sh, p)).expect("spawn");
            }
            main.iterate(sh, p);
        });
        if self.workers[0].best != 0 { self.workers[0].best } else { p.legal_moves().first().copied().unwrap_or(NO_MOVE) }
    }
}
