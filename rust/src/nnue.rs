//! Neural-network evaluation: (3072 -> 384) x 2 -> 8 output buckets, squared clipped ReLU.
//! Inputs are piece, square and whether the piece is attacked and defended.
//! Each side sees the board from its own point of view, mirrored so its king is on files a-d.
use crate::position::{Position, Squares, MAX_PLY};

pub const HIDDEN: usize = 384;
const STATES: usize = 4;
const INPUTS: usize = 768 * STATES;
const BUCKETS: usize = 8;
const QA: i32 = 255;
const QB: i32 = 64;
const SCALE: i64 = 400;
const LOOK_BACK: usize = 6;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Row([i16; HIDDEN]);
const ZERO: Row = Row([0; HIDDEN]);

#[repr(C, align(64))]
struct Net {
    in_w: [Row; INPUTS],
    in_b: Row,
    out_w: [[Row; 2]; BUCKETS],
    out_b: [i16; BUCKETS],
}
const NET_BYTES: usize = 2 * ((INPUTS + 1) * HIDDEN + BUCKETS * (2 * HIDDEN + 1));

/// The file has the same layout as `Net` on little-endian machines, apart from padding at the end.
#[repr(C, align(64))]
struct Aligned([u8; std::mem::size_of::<Net>()]);
static BYTES: Aligned = {
    let file = include_bytes!("../../net/quanta.nnue");
    assert!(file.len() == NET_BYTES && cfg!(target_endian = "little"));
    let mut a = Aligned([0; std::mem::size_of::<Net>()]);
    // SAFETY: both pointers are valid for NET_BYTES, which the assert above checks.
    unsafe { std::ptr::copy_nonoverlapping(file.as_ptr(), a.0.as_mut_ptr(), NET_BYTES) };
    a
};
#[inline(always)]
fn net() -> &'static Net {
    // SAFETY: BYTES has the size and alignment of Net, and every bit pattern is a valid i16.
    unsafe { &*(&raw const BYTES).cast() }
}

/// Which squares hold each input: one set per state (attacked, defended) and piece.
type Sets = [u64; 12 * STATES];

fn find_sets(p: &mut Position) -> Sets {
    let thr = p.threats();
    let mut sets = [0; 12 * STATES];
    for pc in 0..12 {
        let (b, attacked, defended) = (p.pieces(pc / 6, pc % 6), thr[pc / 6 ^ 1], thr[pc / 6]);
        sets[pc] = b & !attacked & !defended;
        sets[12 + pc] = b & attacked & !defended;
        sets[24 + pc] = b & !attacked & defended;
        sets[36 + pc] = b & attacked & defended;
    }
    sets
}

/// Inputs that switched on or off between two boards.
struct Changes {
    on: [u16; 128],
    off: [u16; 128],
    n_on: usize,
    n_off: usize,
}
impl Changes {
    fn between(old: &Sets, now: &Sets) -> Self {
        let mut c = Self { on: [0; 128], off: [0; 128], n_on: 0, n_off: 0 };
        for (j, (&a, &b)) in old.iter().zip(now).enumerate() {
            if a == b {
                continue;
            }
            for s in Squares(b & !a) {
                c.on[c.n_on & 127] = (j * 64 + s) as u16;
                c.n_on += 1;
            }
            for s in Squares(a & !b) {
                c.off[c.n_off & 127] = (j * 64 + s) as u16;
                c.n_off += 1;
            }
        }
        c
    }
}

fn update(side: usize, mirror: bool, from: &Row, c: &Changes, to: &mut Row) {
    let flip = (56 * side) ^ (7 * mirror as usize);
    let row = |&i: &u16| {
        let i = i as usize;
        let i = if side == 1 { i / 768 * 768 + (i % 768 + 384) % 768 } else { i };
        &net().in_w[i ^ flip]
    };
    let (on, off) = (&c.on[..c.n_on.min(128)], &c.off[..c.n_off.min(128)]);
    // Work in blocks that fit in registers, so each block is loaded and stored once.
    const BLOCK: usize = HIDDEN / 2;
    for (i, (out, src)) in to.0.chunks_exact_mut(BLOCK).zip(from.0.chunks_exact(BLOCK)).enumerate() {
        let block = |x| -> &[i16; BLOCK] { row(x).0[i * BLOCK..][..BLOCK].try_into().expect("block size") };
        let mut r = [0i16; BLOCK];
        r.copy_from_slice(src);
        for w in on.iter().map(block) {
            for j in 0..BLOCK { r[j] = r[j].wrapping_add(w[j]); }
        }
        for w in off.iter().map(block) {
            for j in 0..BLOCK { r[j] = r[j].wrapping_sub(w[j]); }
        }
        out.copy_from_slice(&r);
    }
}

#[derive(Clone, Copy)]
struct Entry {
    acc: [Row; 2],
    sets: Sets,
    ready: [bool; 2],
    mirror: [bool; 2],
}

#[derive(Clone, Copy)]
struct Cache {
    acc: Row,
    sets: Sets,
}

/// Holds one accumulator per ply. An evaluation updates the nearest earlier one by the difference
/// between the two boards, so positions that are never evaluated cost almost nothing.
pub struct Stack {
    e: Vec<Entry>,
    cache: [[Cache; 2]; 2],
    top: usize,
}

impl Stack {
    pub fn new() -> Self {
        let e = Entry { acc: [ZERO; 2], sets: [0; 12 * STATES], ready: [false; 2], mirror: [false; 2] };
        Self { e: vec![e; MAX_PLY + 8], cache: [[Cache { acc: ZERO, sets: [0; 12 * STATES] }; 2]; 2], top: 0 }
    }
    pub fn reset(&mut self, p: &Position) {
        self.top = 0;
        self.cache = [[Cache { acc: net().in_b, sets: [0; 12 * STATES] }; 2]; 2];
        self.mark(p);
    }
    fn mark(&mut self, p: &Position) {
        let e = &mut self.e[self.top];
        e.mirror = [p.king(0) % 8 > 3, p.king(1) % 8 > 3];
        e.ready = [false; 2];
    }
    pub fn push(&mut self, after: &Position) {
        self.top += 1;
        self.mark(after);
    }
    pub fn pop(&mut self) { self.top -= 1; }

    /// Score in centipawns for the side to move.
    pub fn evaluate(&mut self, p: &mut Position) -> i32 {
        let top = self.top;
        if self.e[top].ready != [true; 2] {
            let now = find_sets(p);
            let (earlier, rest) = self.e.split_at_mut(top);
            let e = &mut rest[0];
            e.sets = now;
            let mut shared: Option<(usize, Changes)> = None;
            for s in 0..2 {
                if e.ready[s] {
                    continue;
                }
                let mir = e.mirror[s];
                let found = (top.saturating_sub(LOOK_BACK)..top).rev().find(|&i| earlier[i].ready[s] && earlier[i].mirror[s] == mir);
                if let Some(i) = found {
                    if shared.as_ref().map(|x| x.0) != Some(i) {
                        shared = Some((i, Changes::between(&earlier[i].sets, &now)));
                    }
                    if let Some((_, c)) = &shared {
                        update(s, mir, &earlier[i].acc[s], c, &mut e.acc[s]);
                    }
                } else {
                    let c = &mut self.cache[s][mir as usize];
                    let own = Changes::between(&c.sets, &now);
                    update(s, mir, &c.acc, &own, &mut e.acc[s]);
                    c.acc = e.acc[s];
                    c.sets = now;
                }
                e.ready[s] = true;
            }
        }
        let b = (p.occ().count_ones() as usize - 2) / 4;
        let acc = &self.e[top].acc;
        let raw = dot(&acc[p.stm], &net().out_w[b][0]) as i64 + dot(&acc[p.stm ^ 1], &net().out_w[b][1]) as i64;
        ((raw / QA as i64 + net().out_b[b] as i64) * SCALE / (QA * QB) as i64) as i32
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512bw"))]
fn dot(x: &Row, w: &Row) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: AVX-512BW is enabled for this build, and Row is 64-byte aligned.
    unsafe {
        let (zero, top) = (_mm512_setzero_si512(), _mm512_set1_epi16(QA as i16));
        let mut sum = zero;
        for i in (0..HIDDEN).step_by(32) {
            let v = _mm512_load_si512(x.0.as_ptr().add(i).cast());
            let v = _mm512_min_epi16(_mm512_max_epi16(v, zero), top);
            let u = _mm512_mullo_epi16(v, _mm512_load_si512(w.0.as_ptr().add(i).cast()));
            sum = _mm512_add_epi32(sum, _mm512_madd_epi16(v, u));
        }
        _mm512_reduce_add_epi32(sum)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(target_feature = "avx512bw")))]
fn dot(x: &Row, w: &Row) -> i32 {
    use std::arch::x86_64::*;
    // SAFETY: AVX2 is enabled for this build, and Row is 64-byte aligned.
    unsafe {
        let (zero, top) = (_mm256_setzero_si256(), _mm256_set1_epi16(QA as i16));
        let mut sum = zero;
        for i in (0..HIDDEN).step_by(16) {
            let v = _mm256_load_si256(x.0.as_ptr().add(i).cast());
            let v = _mm256_min_epi16(_mm256_max_epi16(v, zero), top);
            let u = _mm256_mullo_epi16(v, _mm256_load_si256(w.0.as_ptr().add(i).cast()));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(v, u));
        }
        let a = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
        let b = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
        _mm_cvtsi128_si32(_mm_add_epi32(b, _mm_shuffle_epi32(b, 0xB1)))
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
fn dot(x: &Row, w: &Row) -> i32 {
    x.0.iter().zip(&w.0).map(|(&x, &w)| { let v = (x as i32).clamp(0, QA); v * (v * w as i32) as i16 as i32 }).sum()
}
