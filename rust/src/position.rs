//! Board representation, attack tables, move generation and make-move.
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicPtr, Ordering};

pub type Move = u16; // from | to << 6 | flag << 12

pub const WHITE: usize = 0;
pub const PAWN: usize = 0;
pub const KNIGHT: usize = 1;
pub const BISHOP: usize = 2;
pub const ROOK: usize = 3;
pub const QUEEN: usize = 4;
pub const KING: usize = 5;
pub const NO_TYPE: usize = 6;
pub const NO_PIECE: u8 = 12; // pieces are colour * 6 + type

const QUIET: usize = 0;
const DOUBLE_PUSH: usize = 1;
const CASTLE_K: usize = 2;
const CASTLE_Q: usize = 3;
const CAPTURE: usize = 4;
const EN_PASSANT: usize = 5;
const PROMO: usize = 8;
const PROMO_CAPTURE: usize = 12;

pub const NO_MOVE: Move = 0;
pub const NULL_MOVE: Move = 65;
pub const NO_SQ: usize = 64;
pub const MAX_PLY: usize = 128;
pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

const FILE_A: u64 = 0x0101_0101_0101_0101;
const FILE_H: u64 = FILE_A << 7;

pub fn from_sq(m: Move) -> usize { (m & 63) as usize }
pub fn to_sq(m: Move) -> usize { (m >> 6 & 63) as usize }
fn flag_of(m: Move) -> usize { (m >> 12) as usize }
pub fn is_capture(m: Move) -> bool { m >> 14 & 1 != 0 }
pub fn is_promo(m: Move) -> bool { m >> 15 != 0 }
pub fn promo_type(m: Move) -> usize { KNIGHT + (m >> 12 & 3) as usize }
pub fn is_noisy(m: Move) -> bool { is_capture(m) || (is_promo(m) && promo_type(m) == QUEEN) }
fn bit(s: usize) -> u64 { 1 << s }

/// Iterates over the squares in a bitboard.
pub struct Squares(pub u64);
impl Iterator for Squares {
    type Item = usize;
    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        if self.0 == 0 {
            return None;
        }
        let s = self.0.trailing_zeros() as usize;
        self.0 &= self.0 - 1;
        Some(s)
    }
}

/// Fixed-size move buffer. It is left uninitialised because clearing it at every node is slow.
pub struct MoveList {
    items: [MaybeUninit<(Move, i32)>; 256],
    n: usize,
}
impl MoveList {
    #[inline(always)]
    pub fn new() -> Self { Self { items: [MaybeUninit::uninit(); 256], n: 0 } }
    #[inline(always)]
    fn add(&mut self, f: usize, t: usize, fl: usize) {
        self.items[self.n].write(((f | t << 6 | fl << 12) as Move, 0));
        self.n += 1;
    }
    /// The moves added so far, each with its score.
    #[inline(always)]
    pub fn items(&mut self) -> &mut [(Move, i32)] {
        // SAFETY: `add` initialises every slot below `n`, and MaybeUninit<T> has the layout of T.
        unsafe { std::slice::from_raw_parts_mut(self.items.as_mut_ptr().cast(), self.n) }
    }
    pub fn len(&self) -> usize { self.n }
    /// Moves the best remaining move to slot `i` and returns it.
    #[inline(always)]
    pub fn pick(&mut self, i: usize) -> Move {
        let l = self.items();
        let mut b = i;
        for j in i + 1..l.len() {
            if l[j].1 > l[b].1 {
                b = j;
            }
        }
        l.swap(i, b);
        l[i].0
    }
}

#[derive(Clone, Copy, Default)]
struct Magic {
    mask: u64,
    magic: u64,
    offset: usize,
    shift: u32,
}

struct Tables {
    knight: [u64; 64],
    king: [u64; 64],
    pawn: [[u64; 64]; 2],
    between: [[u64; 64]; 64],
    line: [[u64; 64]; 64],
    bishop: [Magic; 64],
    rook: [Magic; 64],
    att: Vec<u64>,
    z_piece: [[u64; 64]; 12],
    z_castle: [u64; 16],
    z_ep: [u64; 8],
    z_stm: u64,
}

static TABLES: AtomicPtr<Tables> = AtomicPtr::new(std::ptr::null_mut());

#[inline(always)]
fn tables() -> &'static Tables {
    // SAFETY: init() runs first in main and in every test, and the pointer is never changed again.
    unsafe { &*TABLES.load(Ordering::Relaxed) }
}

fn magic_attacks(t: &Tables, m: &Magic, occ: u64) -> u64 {
    let i = m.offset + ((occ & m.mask).wrapping_mul(m.magic) >> m.shift) as usize;
    debug_assert!(i < t.att.len());
    // SAFETY: the shift keeps the index inside this square's slice of the table.
    unsafe { *t.att.get_unchecked(i) }
}
#[inline(always)]
pub fn bishop_attacks(s: usize, occ: u64) -> u64 { magic_attacks(tables(), &tables().bishop[s], occ) }
#[inline(always)]
pub fn rook_attacks(s: usize, occ: u64) -> u64 { magic_attacks(tables(), &tables().rook[s], occ) }

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ z >> 31
    }
}

fn ray_attacks(s: usize, occ: u64, dirs: &[(i32, i32); 4]) -> u64 {
    let mut a = 0;
    for &(df, dr) in dirs {
        let (mut f, mut r) = (s as i32 % 8 + df, s as i32 / 8 + dr);
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let b = bit((r * 8 + f) as usize);
            a |= b;
            if occ & b != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    a
}

fn find_magics(rng: &mut Rng, att: &mut Vec<u64>, dirs: &[(i32, i32); 4]) -> [Magic; 64] {
    let mut out = [Magic::default(); 64];
    for (s, m) in out.iter_mut().enumerate() {
        let edges = ((0xFF | 0xFF << 56) & !(0xFF << (s / 8 * 8))) | ((FILE_A | FILE_H) & !(FILE_A << (s % 8)));
        m.mask = ray_attacks(s, 0, dirs) & !edges;
        let size = 1usize << m.mask.count_ones();
        m.shift = 64 - m.mask.count_ones();
        m.offset = att.len();
        att.resize(m.offset + size, 0);
        let mut pairs = Vec::with_capacity(size);
        let mut b = 0u64;
        for _ in 0..size {
            pairs.push((b, ray_attacks(s, b, dirs)));
            b = b.wrapping_sub(m.mask) & m.mask;
        }
        let mut stamp = vec![0u32; size];
        for tries in 1.. {
            m.magic = rng.next() & rng.next() & rng.next();
            if (m.mask.wrapping_mul(m.magic) >> 56).count_ones() < 6 {
                continue;
            }
            let ok = pairs.iter().all(|&(occ, reference)| {
                let i = (occ.wrapping_mul(m.magic) >> m.shift) as usize;
                if stamp[i] != tries {
                    stamp[i] = tries;
                    att[m.offset + i] = reference;
                }
                att[m.offset + i] == reference
            });
            if ok {
                break;
            }
        }
    }
    out
}

/// Builds the lookup tables. Safe to call more than once.
pub fn init() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut att = Vec::new();
        let bishop = find_magics(&mut rng, &mut att, &[(1, 1), (1, -1), (-1, 1), (-1, -1)]);
        let rook = find_magics(&mut rng, &mut att, &[(1, 0), (-1, 0), (0, 1), (0, -1)]);
        let mut t = Box::new(Tables {
            knight: [0; 64], king: [0; 64], pawn: [[0; 64]; 2], between: [[0; 64]; 64], line: [[0; 64]; 64],
            bishop, rook, att, z_piece: [[0; 64]; 12], z_castle: [0; 16], z_ep: [0; 8], z_stm: 0,
        });
        let on = |f: i32, r: i32| if (0..8).contains(&f) && (0..8).contains(&r) { bit((r * 8 + f) as usize) } else { 0 };
        for s in 0..64 {
            let (f, r) = (s as i32 % 8, s as i32 / 8);
            for (df, dr) in [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)] {
                t.knight[s] |= on(f + df, r + dr);
            }
            for df in -1..=1 {
                for dr in -1..=1 {
                    if df != 0 || dr != 0 {
                        t.king[s] |= on(f + df, r + dr);
                    }
                }
            }
            t.pawn[0][s] = on(f - 1, r + 1) | on(f + 1, r + 1);
            t.pawn[1][s] = on(f - 1, r - 1) | on(f + 1, r - 1);
        }
        for a in 0..64 {
            for b in 0..64 {
                if a == b {
                    continue;
                }
                let (ba, bb) = (magic_attacks(&t, &t.bishop[a], 0), magic_attacks(&t, &t.bishop[b], 0));
                let (ra, rb) = (magic_attacks(&t, &t.rook[a], 0), magic_attacks(&t, &t.rook[b], 0));
                if ba & bit(b) != 0 {
                    t.line[a][b] = (ba & bb) | bit(a) | bit(b);
                    t.between[a][b] = magic_attacks(&t, &t.bishop[a], bit(b)) & magic_attacks(&t, &t.bishop[b], bit(a));
                }
                if ra & bit(b) != 0 {
                    t.line[a][b] = (ra & rb) | bit(a) | bit(b);
                    t.between[a][b] = magic_attacks(&t, &t.rook[a], bit(b)) & magic_attacks(&t, &t.rook[b], bit(a));
                }
            }
        }
        t.z_piece.iter_mut().flatten().for_each(|x| *x = rng.next());
        t.z_castle.iter_mut().for_each(|x| *x = rng.next());
        t.z_ep.iter_mut().for_each(|x| *x = rng.next());
        t.z_stm = rng.next();
        t.z_castle[0] = 0;
        TABLES.store(Box::leak(t), Ordering::Release);
    });
}

#[derive(Clone, Copy)]
pub struct Position {
    pub by_type: [u64; 6],
    pub by_color: [u64; 2],
    pub board: [u8; 64],
    pub key: u64,
    pub pawn_key: u64,
    pub non_pawn_key: [u64; 2],
    pub checkers: u64,
    pinned: u64,
    pub stm: usize,
    castling: usize,
    ep: usize,
    pub halfmove: i32,
    game_ply: i32,
    thr: [u64; 2], // squares attacked by each side
    thr_known: bool,
}

fn castle_mask(s: usize) -> usize {
    match s {
        0 => 15 & !2,
        7 => 15 & !1,
        4 => 15 & !3,
        56 => 15 & !8,
        63 => 15 & !4,
        60 => 15 & !12,
        _ => 15,
    }
}

impl Position {
    pub fn occ(&self) -> u64 { self.by_color[0] | self.by_color[1] }
    pub fn pieces(&self, c: usize, t: usize) -> u64 { self.by_color[c] & self.by_type[t] }
    pub fn king(&self, c: usize) -> usize { self.pieces(c, KING).trailing_zeros() as usize & 63 }
    pub fn has_pieces(&self, c: usize) -> bool { self.by_color[c] & !(self.by_type[PAWN] | self.by_type[KING]) != 0 }
    pub fn captured_type(&self, m: Move) -> usize {
        if flag_of(m) == EN_PASSANT { PAWN } else if is_capture(m) { self.board[to_sq(m)] as usize % 6 } else { NO_TYPE }
    }

    fn hash(&mut self, pc: usize, s: usize) {
        let z = tables().z_piece[pc][s];
        self.key ^= z;
        if pc % 6 == PAWN { self.pawn_key ^= z } else { self.non_pawn_key[pc / 6] ^= z }
    }
    fn put(&mut self, pc: usize, s: usize) {
        self.by_type[pc % 6] |= bit(s);
        self.by_color[pc / 6] |= bit(s);
        self.board[s] = pc as u8;
        self.hash(pc, s);
    }
    fn remove(&mut self, s: usize) {
        let pc = self.board[s] as usize;
        self.by_type[pc % 6] ^= bit(s);
        self.by_color[pc / 6] ^= bit(s);
        self.board[s] = NO_PIECE;
        self.hash(pc, s);
    }

    pub fn attackers(&self, s: usize, o: u64) -> u64 {
        let t = tables();
        (t.pawn[1][s] & self.pieces(0, PAWN))
            | (t.pawn[0][s] & self.pieces(1, PAWN))
            | (t.knight[s] & self.by_type[KNIGHT])
            | (t.king[s] & self.by_type[KING])
            | (bishop_attacks(s, o) & (self.by_type[BISHOP] | self.by_type[QUEEN]))
            | (rook_attacks(s, o) & (self.by_type[ROOK] | self.by_type[QUEEN]))
    }

    /// Every square attacked by each side, worked out on first use.
    #[inline(always)]
    pub fn threats(&mut self) -> [u64; 2] {
        if !self.thr_known {
            self.thr = [self.find_threats(0), self.find_threats(1)];
            self.thr_known = true;
        }
        self.thr
    }
    fn find_threats(&self, c: usize) -> u64 {
        let (o, p) = (self.occ(), self.pieces(c, PAWN));
        let (nl, nr) = (p & !FILE_A, p & !FILE_H);
        let mut a = if c == WHITE { nl << 7 | nr << 9 } else { nl >> 9 | nr >> 7 };
        for s in Squares(self.pieces(c, KNIGHT)) { a |= tables().knight[s]; }
        for s in Squares(self.by_color[c] & (self.by_type[BISHOP] | self.by_type[QUEEN])) { a |= bishop_attacks(s, o); }
        for s in Squares(self.by_color[c] & (self.by_type[ROOK] | self.by_type[QUEEN])) { a |= rook_attacks(s, o); }
        a | tables().king[self.king(c)]
    }

    fn update_checks(&mut self) {
        let (us, k) = (self.stm, self.king(self.stm));
        self.thr_known = false;
        self.checkers = self.attackers(k, self.occ()) & self.by_color[us ^ 1];
        self.pinned = 0;
        let snipers = ((bishop_attacks(k, 0) & (self.by_type[BISHOP] | self.by_type[QUEEN]))
            | (rook_attacks(k, 0) & (self.by_type[ROOK] | self.by_type[QUEEN])))
            & self.by_color[us ^ 1];
        for s in Squares(snipers) {
            let b = tables().between[k][s] & self.occ();
            if b.count_ones() == 1 {
                self.pinned |= b & self.by_color[us];
            }
        }
    }

    pub fn make(&mut self, m: Move) {
        let (us, f, t, fl) = (self.stm, from_sq(m), to_sq(m), flag_of(m));
        let pc = self.board[f] as usize;
        self.clear_ep();
        self.halfmove += 1;
        self.game_ply += 1;
        self.remove(f);
        if fl == EN_PASSANT { self.remove(t ^ 8) } else if is_capture(m) { self.remove(t) }
        self.put(if is_promo(m) { us * 6 + promo_type(m) } else { pc }, t);
        if fl == CASTLE_K {
            self.remove(t + 1);
            self.put(us * 6 + ROOK, t - 1);
        } else if fl == CASTLE_Q {
            self.remove(t - 2);
            self.put(us * 6 + ROOK, t + 1);
        }
        if is_capture(m) || pc % 6 == PAWN {
            self.halfmove = 0;
        }
        // Record en passant only when an enemy pawn can use it, so repetitions compare correctly.
        if fl == DOUBLE_PUSH && tables().pawn[us][t ^ 8] & self.pieces(us ^ 1, PAWN) != 0 {
            self.ep = t ^ 8;
            self.key ^= tables().z_ep[self.ep % 8];
        }
        let nc = self.castling & castle_mask(f) & castle_mask(t);
        self.key ^= tables().z_castle[self.castling] ^ tables().z_castle[nc];
        self.castling = nc;
        self.flip();
    }
    fn clear_ep(&mut self) {
        if self.ep != NO_SQ {
            self.key ^= tables().z_ep[self.ep % 8];
            self.ep = NO_SQ;
        }
    }
    fn flip(&mut self) {
        self.stm ^= 1;
        self.key ^= tables().z_stm;
        self.update_checks();
    }
    pub fn make_null(&mut self) {
        self.clear_ep();
        self.halfmove += 1;
        self.game_ply += 1;
        self.flip();
    }

    /// Is this pseudo-legal move, from `generate`, legal?
    pub fn legal(&self, m: Move) -> bool {
        let (us, f, t) = (self.stm, from_sq(m), to_sq(m));
        let k = self.king(us);
        if flag_of(m) == EN_PASSANT {
            let o = (self.occ() ^ bit(f) ^ bit(t ^ 8)) | bit(t);
            return self.attackers(k, o) & self.by_color[us ^ 1] & !bit(t ^ 8) == 0;
        }
        if f == k {
            return matches!(flag_of(m), CASTLE_K | CASTLE_Q) || self.attackers(t, self.occ() ^ bit(f)) & self.by_color[us ^ 1] == 0;
        }
        self.pinned & bit(f) == 0 || tables().line[k][f] & bit(t) != 0
    }

    pub fn generate(&self, l: &mut MoveList, noisy: bool) {
        let tb = tables();
        let us = self.stm;
        let k = self.king(us);
        let (o, enemy) = (self.occ(), self.by_color[us ^ 1]);
        let empty = !o;
        for t in Squares(tb.king[k] & enemy) { l.add(k, t, CAPTURE) }
        if !noisy {
            for t in Squares(tb.king[k] & empty) { l.add(k, t, QUIET) }
        }
        if self.checkers.count_ones() > 1 {
            return;
        }
        let target = if self.checkers != 0 { tb.between[k][self.checkers.trailing_zeros() as usize] | self.checkers } else { !0 };
        let (caps, quiets) = (enemy & target, if noisy { 0 } else { empty & target });

        let pawns = self.pieces(us, PAWN);
        let white = us == WHITE;
        let (last, third) = if white { (0xFF << 56, 0xFF << 16) } else { (0xFFu64, 0xFFu64 << 40) };
        let fwd = |b: u64| if white { b << 8 } else { b >> 8 };
        let back = |t: usize, n: usize| if white { t - 8 * n } else { t + 8 * n };
        let one = fwd(pawns) & empty;
        let two = fwd(one & third) & empty & target;
        for t in Squares(one & target & last) {
            l.add(back(t, 1), t, PROMO + 3);
            if !noisy {
                for i in 0..3 { l.add(back(t, 1), t, PROMO + i) }
            }
        }
        if !noisy {
            for t in Squares(one & target & !last) { l.add(back(t, 1), t, QUIET) }
            for t in Squares(two) { l.add(back(t, 2), t, DOUBLE_PUSH) }
        }
        for f in Squares(pawns) {
            for t in Squares(tb.pawn[us][f] & caps) {
                if bit(t) & last != 0 {
                    for i in (0..4).rev() { l.add(f, t, PROMO_CAPTURE + i) }
                } else {
                    l.add(f, t, CAPTURE);
                }
            }
        }
        if self.ep != NO_SQ && (self.checkers == 0 || target & (bit(self.ep) | bit(self.ep ^ 8)) != 0) {
            for f in Squares(tb.pawn[us ^ 1][self.ep] & pawns) { l.add(f, self.ep, EN_PASSANT) }
        }
        for pt in KNIGHT..=QUEEN {
            for f in Squares(self.pieces(us, pt)) {
                let a = match pt {
                    KNIGHT => tb.knight[f],
                    BISHOP => bishop_attacks(f, o),
                    ROOK => rook_attacks(f, o),
                    _ => bishop_attacks(f, o) | rook_attacks(f, o),
                };
                for t in Squares(a & caps) { l.add(f, t, CAPTURE) }
                for t in Squares(a & quiets) { l.add(f, t, QUIET) }
            }
        }
        if !noisy && self.checkers == 0 {
            let rights = self.castling >> (2 * us);
            let safe = |s: usize| self.attackers(s, o) & enemy == 0;
            if rights & 1 != 0 && o & (bit(k + 1) | bit(k + 2)) == 0 && safe(k + 1) && safe(k + 2) { l.add(k, k + 2, CASTLE_K) }
            if rights & 2 != 0 && o & (bit(k - 1) | bit(k - 2) | bit(k - 3)) == 0 && safe(k - 1) && safe(k - 2) { l.add(k, k - 2, CASTLE_Q) }
        }
    }

    /// Does the exchange started by `m` win at least `threshold`?
    pub fn see(&self, m: Move, threshold: i32) -> bool {
        const VAL: [i32; 7] = [100, 320, 330, 500, 950, 0, 0];
        let (f, t) = (from_sq(m), to_sq(m));
        let mut gain = VAL[self.captured_type(m)];
        let next = if is_promo(m) { promo_type(m) } else { self.board[f] as usize % 6 };
        if is_promo(m) {
            gain += VAL[next] - VAL[PAWN];
        }
        let mut bal = gain - threshold;
        if bal < 0 {
            return false;
        }
        bal -= VAL[next];
        if bal >= 0 {
            return true;
        }
        let mut o = (self.occ() ^ bit(f)) | bit(t);
        if flag_of(m) == EN_PASSANT {
            o ^= bit(t ^ 8);
        }
        let diag = self.by_type[BISHOP] | self.by_type[QUEEN];
        let orth = self.by_type[ROOK] | self.by_type[QUEEN];
        let mut att = self.attackers(t, o) & o;
        let mut side = self.stm ^ 1;
        loop {
            let mine = att & self.by_color[side];
            if mine == 0 {
                break;
            }
            let pt = (PAWN..=KING).find(|&p| mine & self.by_type[p] != 0).unwrap_or(KING);
            side ^= 1;
            bal = -bal - 1 - VAL[pt];
            if bal >= 0 {
                if pt == KING && att & self.by_color[side] != 0 {
                    side ^= 1; // the king cannot capture into check
                }
                break;
            }
            let from = mine & self.by_type[pt];
            o ^= from & from.wrapping_neg();
            if matches!(pt, PAWN | BISHOP | QUEEN) { att |= bishop_attacks(t, o) & diag }
            if matches!(pt, ROOK | QUEEN) { att |= rook_attacks(t, o) & orth }
            att &= o;
        }
        side != self.stm
    }

    pub fn insufficient_material(&self) -> bool {
        self.by_type[PAWN] | self.by_type[ROOK] | self.by_type[QUEEN] == 0 && self.occ().count_ones() <= 3
    }

    pub fn from_fen(fen: &str) -> Option<Self> {
        let mut p = Self {
            by_type: [0; 6], by_color: [0; 2], board: [NO_PIECE; 64], key: 0, pawn_key: 0, non_pawn_key: [0; 2],
            checkers: 0, pinned: 0, stm: 0, castling: 0, ep: NO_SQ, halfmove: 0, game_ply: 0, thr: [0; 2], thr_known: false,
        };
        let mut it = fen.split_whitespace();
        let (mut r, mut f) = (7i32, 0i32);
        for ch in it.next()?.chars() {
            if ch == '/' {
                r -= 1;
                f = 0;
            } else if let Some(d) = ch.to_digit(10) {
                f += d as i32;
            } else {
                let pc = "PNBRQKpnbrqk".find(ch)?;
                if f > 7 || r < 0 {
                    return None;
                }
                p.put(pc, (r * 8 + f) as usize);
                f += 1;
            }
        }
        if p.pieces(0, KING).count_ones() != 1 || p.pieces(1, KING).count_ones() != 1 {
            return None;
        }
        if it.next() == Some("b") {
            p.stm = 1;
            p.key ^= tables().z_stm;
        }
        for ch in it.next().unwrap_or("-").chars() {
            if let Some(i) = "KQkq".find(ch) {
                let (c, corner) = (i / 2, [7, 0, 63, 56][i]);
                if p.pieces(c, KING) & bit(4 + 56 * c) != 0 && p.pieces(c, ROOK) & bit(corner) != 0 {
                    p.castling |= 1 << i;
                }
            }
        }
        p.key ^= tables().z_castle[p.castling];
        if let [file @ b'a'..=b'h', rank @ (b'3' | b'6')] = it.next().unwrap_or("-").as_bytes() {
            let s = (rank - b'1') as usize * 8 + (file - b'a') as usize;
            if tables().pawn[p.stm ^ 1][s] & p.pieces(p.stm, PAWN) != 0 && p.board[s ^ 8] as usize == (p.stm ^ 1) * 6 + PAWN {
                p.ep = s;
                p.key ^= tables().z_ep[s % 8];
            }
        }
        p.halfmove = it.next().and_then(|x| x.parse().ok()).unwrap_or(0);
        p.game_ply = 2 * (it.next().and_then(|x| x.parse::<i32>().ok()).unwrap_or(1) - 1) + p.stm as i32;
        p.update_checks();
        Some(p)
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let mut l = MoveList::new();
        self.generate(&mut l, false);
        l.items().iter().map(|x| x.0).filter(|&m| self.legal(m)).collect()
    }
    pub fn parse_move(&self, s: &str) -> Option<Move> { self.legal_moves().into_iter().find(|&m| move_str(m) == s) }
}

pub fn move_str(m: Move) -> String {
    if m == NO_MOVE || m == NULL_MOVE {
        return "0000".into();
    }
    let sq = |s: usize| [(b'a' + (s % 8) as u8) as char, (b'1' + (s / 8) as u8) as char];
    let mut s: String = sq(from_sq(m)).into_iter().chain(sq(to_sq(m))).collect();
    if is_promo(m) {
        s.push([' ', 'n', 'b', 'r', 'q'][promo_type(m)]);
    }
    s
}

pub fn perft(p: &Position, depth: u32) -> u64 {
    let mut l = MoveList::new();
    p.generate(&mut l, false);
    let legal = l.items().iter().map(|x| x.0).filter(|&m| p.legal(m));
    if depth <= 1 {
        return legal.count() as u64;
    }
    legal.map(|m| { let mut q = *p; q.make(m); perft(&q, depth - 1) }).sum()
}
