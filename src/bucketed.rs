//! A king-bucketed evaluation network trained on Esper's own data with bullet
//! (`trainer/`), as an alternative to the Stockfish network:
//!
//!   768 inputs per perspective x INPUT_BUCKETS king buckets (the board mirrored
//!   left-right when the perspective's king is on files e-h)
//!   -> HL per perspective, clipped ReLU, the two halves multiplied pairwise
//!   -> 2 x HL/2 (side to move first) -> 16 -> 32 -> 1, squared clipped ReLU
//!   between, with one set of these layers per output bucket (8, by the number
//!   of pieces on the board).
//!
//! File layout (little endian), written by `esper-trainer pack`:
//!
//!   8 bytes  "ESPRBKT1"
//!   u32 x 7  HL, L2 (16), L3 (32), OUTPUT_BUCKETS (8), INPUT_BUCKETS, Q0, SCALE
//!   u8 x 32  king bucket of each square of files a-d, from the perspective's
//!            own first rank up
//!   i16      feature weights, 768 * INPUT_BUCKETS rows of HL, scaled by Q0
//!   i16      feature biases, HL, scaled by Q0
//!   i8       layer 1 weights, OUTPUT_BUCKETS * L2 rows of HL
//!   f32      layer 1 steps, one per row: a weight is its i8 value times the step
//!   f32      layer 1 biases, OUTPUT_BUCKETS * L2
//!   f32      layer 2 weights, OUTPUT_BUCKETS * L3 rows of L2; biases, OUTPUT_BUCKETS * L3
//!   f32      layer 3 weights, OUTPUT_BUCKETS rows of L3; biases, OUTPUT_BUCKETS
//!
//! The network's output times SCALE is the evaluation in centipawns.
//!
//! Accumulators are kept per search ply and brought up to date lazily, like
//! `small.rs`. When a king move changes its side's bucket or mirroring, that
//! perspective is rebuilt from a per-bucket cache of the last accumulator seen
//! there, which only needs the pieces that moved since.

use crate::bitboard::popcount;
use crate::position::*;

pub const MAGIC: &[u8; 8] = b"ESPRBKT1";
const L2: usize = 16;
const L3: usize = 32;
const OUTPUT_BUCKETS: usize = 8;
const HEADER: usize = 8 + 4 * 7 + 32;
/// Internal score units per pawn (search::NORMALIZE_PAWN), over centipawns.
const INTERNAL_PER_100CP: f32 = 290.0;
/// Pairwise products of two clipped activations (each up to Q0) are shifted
/// right by this for the first layer's i16 inputs; with i8 weights a row's sum
/// stays far inside i32 (1016 * 127 * 4096 < 2^31).
const PRODUCT_SHIFT: u32 = 6;

pub struct BucketNet {
    hl: usize,
    q0: i32,
    input_buckets: usize,
    /// King bucket by square, the square seen from the perspective.
    bucket: [u8; 64],
    /// `768 * input_buckets` rows of `hl`.
    ft_w: Vec<i16>,
    ft_b: Vec<i16>,
    /// Layer 1 weights by input: `[output bucket][input][L2]`, so each nonzero
    /// input adds one 16-byte row to the bucket's 16 sums.
    l1_t: Vec<i8>,
    l1_b: Vec<f32>,
    /// Per row: converts a layer 1 integer sum to the float the trainer computes.
    l1_mul: Vec<f32>,
    l2_w: Vec<f32>,
    l2_b: Vec<f32>,
    l3_w: Vec<f32>,
    l3_b: Vec<f32>,
    /// Network output to internal score units.
    out_mul: f32,
}

impl BucketNet {
    pub fn is_bucketed_file(data: &[u8]) -> bool {
        data.len() >= 8 && &data[..8] == MAGIC
    }

    pub fn from_bytes(data: &[u8]) -> Result<BucketNet, String> {
        if !BucketNet::is_bucketed_file(data) || data.len() < HEADER {
            return Err("not a bucketed network file".into());
        }
        let u32_at = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
        let [hl, l2, l3, ob, ib, q0, scale] = std::array::from_fn(|k| u32_at(8 + 4 * k));
        if hl == 0 || hl % 64 != 0 || hl > 4096 {
            return Err(format!("bucketed network: unsupported hidden size {hl}"));
        }
        if l2 != L2 || l3 != L3 || ob != OUTPUT_BUCKETS {
            return Err(format!("bucketed network: layers {l2}/{l3}/{ob} buckets, this build reads {L2}/{L3}/{OUTPUT_BUCKETS}"));
        }
        if ib == 0 || ib > 32 || q0 == 0 || q0 > 255 || scale == 0 || scale > 10_000 {
            return Err("bucketed network header out of range".into());
        }
        let layout = &data[HEADER - 32..HEADER];
        if layout.iter().any(|&b| b as usize >= ib) {
            return Err("bucketed network: king bucket out of range".into());
        }
        let mut bucket = [0u8; 64];
        for (sq, b) in bucket.iter_mut().enumerate() {
            let file = sq % 8;
            *b = layout[(sq / 8) * 4 + if file < 4 { file } else { 7 - file }];
        }
        let need = HEADER
            + 2 * (768 * ib * hl + hl)
            + ob * L2 * hl
            + 4 * (ob * L2 + ob * L2 + ob * L3 * L2 + ob * L3 + ob * L3 + ob);
        if data.len() < need {
            return Err(format!("bucketed network file too short: {} bytes, need {need}", data.len()));
        }
        let mut at = HEADER;
        let mut take = |n: usize| {
            let s = &data[at..at + n];
            at += n;
            s
        };
        let i16s = |s: &[u8]| s.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>();
        let f32s = |s: &[u8]| s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let ft_w = i16s(take(2 * 768 * ib * hl));
        let ft_b = i16s(take(2 * hl));
        let l1_w: Vec<i8> = take(ob * L2 * hl).iter().map(|&b| b as i8).collect();
        let mut l1_t = vec![0i8; ob * hl * L2];
        for b in 0..ob {
            for j in 0..L2 {
                for i in 0..hl {
                    l1_t[(b * hl + i) * L2 + j] = l1_w[(b * L2 + j) * hl + i];
                }
            }
        }
        let l1_step = f32s(take(4 * ob * L2));
        let l1_b = f32s(take(4 * ob * L2));
        let l2_w = f32s(take(4 * ob * L3 * L2));
        let l2_b = f32s(take(4 * ob * L3));
        let l3_w = f32s(take(4 * ob * L3));
        let l3_b = f32s(take(4 * ob));
        let product_scale = (q0 * q0) as f32 / (1u32 << PRODUCT_SHIFT) as f32;
        Ok(BucketNet {
            hl,
            q0: q0 as i32,
            input_buckets: ib,
            bucket,
            ft_w,
            ft_b,
            l1_t,
            l1_b,
            l1_mul: l1_step.iter().map(|s| s / product_scale).collect(),
            l2_w,
            l2_b,
            l3_w,
            l3_b,
            out_mul: scale as f32 * INTERNAL_PER_100CP / 100.0,
        })
    }

    pub fn description(&self) -> String {
        format!(
            "bucketed network, (768x{} -> {})x2 -> {L2} -> {L3} -> 1, {OUTPUT_BUCKETS} output buckets",
            self.input_buckets, self.hl
        )
    }

    #[inline(always)]
    fn row(&self, feature: usize) -> &[i16] {
        &self.ft_w[feature * self.hl..(feature + 1) * self.hl]
    }

    /// The perspective's king bucket and mirroring, as one number:
    /// `bucket * 2 + mirrored`.
    #[inline(always)]
    fn king_key(&self, pos: &Position, persp: usize) -> usize {
        let ksq = (pos.by_color[persp] & pos.by_type[KING]).trailing_zeros() as usize ^ (56 * persp);
        self.bucket[ksq] as usize * 2 + (ksq % 8 > 3) as usize
    }
}

/// Input index of piece `pc` on `sq`, seen from `persp` whose king key is `key`.
#[inline(always)]
fn feature(persp: usize, key: usize, pc: u8, sq: usize) -> usize {
    let rel = piece_color(pc) ^ persp;
    let flip = if key & 1 != 0 { 7 } else { 0 };
    (key >> 1) * 768 + rel * 384 + (piece_type(pc) - 1) * 64 + (sq ^ (56 * persp) ^ flip)
}

#[inline(always)]
fn add_row(dst: &mut [i16], w: &[i16]) {
    for (d, w) in dst.iter_mut().zip(w) {
        *d = d.wrapping_add(*w);
    }
}

#[inline(always)]
fn sub_row(dst: &mut [i16], w: &[i16]) {
    for (d, w) in dst.iter_mut().zip(w) {
        *d = d.wrapping_sub(*w);
    }
}

// One pass over the accumulator for the usual moves: a quiet move (one row in,
// one out), a capture (one in, two out) and castling (two in, two out).
#[inline(always)]
fn update_1_1(dst: &mut [i16], src: &[i16], a: &[i16], s: &[i16]) {
    let n = dst.len();
    let (src, a, s) = (&src[..n], &a[..n], &s[..n]);
    for i in 0..n {
        dst[i] = src[i].wrapping_add(a[i]).wrapping_sub(s[i]);
    }
}

#[inline(always)]
fn update_1_2(dst: &mut [i16], src: &[i16], a: &[i16], s1: &[i16], s2: &[i16]) {
    let n = dst.len();
    let (src, a, s1, s2) = (&src[..n], &a[..n], &s1[..n], &s2[..n]);
    for i in 0..n {
        dst[i] = src[i].wrapping_add(a[i]).wrapping_sub(s1[i]).wrapping_sub(s2[i]);
    }
}

#[inline(always)]
fn update_2_2(dst: &mut [i16], src: &[i16], a1: &[i16], a2: &[i16], s1: &[i16], s2: &[i16]) {
    let n = dst.len();
    let (src, a1, a2, s1, s2) = (&src[..n], &a1[..n], &a2[..n], &s1[..n], &s2[..n]);
    for i in 0..n {
        dst[i] = src[i].wrapping_add(a1[i]).wrapping_add(a2[i]).wrapping_sub(s1[i]).wrapping_sub(s2[i]);
    }
}

/// For each 8-bit mask, the positions of its set bits, in order.
#[cfg(target_arch = "aarch64")]
#[repr(align(16))]
struct NnzTable([[u16; 8]; 256]);

#[cfg(target_arch = "aarch64")]
static NNZ_TABLE: NnzTable = {
    let mut t = [[0u16; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let mut n = 0;
        let mut b = 0;
        while b < 8 {
            if m & (1 << b) != 0 {
                t[m][n] = b as u16;
                n += 1;
            }
            b += 1;
        }
        m += 1;
    }
    NnzTable(t)
};

/// Layer 1 inputs from the two accumulators (side to move first): the clipped
/// halves multiplied pairwise and shifted; also lists the nonzero inputs.
/// Returns how many there are.
#[cfg(target_arch = "aarch64")]
fn activate(us: &[i16], them: &[i16], q0: i32, x: &mut [i16], nnz: &mut [u16]) -> usize {
    use std::arch::aarch64::*;
    let half = us.len() / 2;
    let mut n = 0;
    // SAFETY: NEON is always present on aarch64; every index is below `hl`,
    // a multiple of 64, and `x` and `nnz` hold `hl` entries.
    unsafe {
        let zero = vdupq_n_s16(0);
        let max = vdupq_n_s16(q0 as i16);
        let bits: uint16x8_t = vld1q_u16([1u16, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        for (h, acc) in [us, them].into_iter().enumerate() {
            let base = h * half;
            for k in (0..half).step_by(8) {
                let a = vminq_s16(vmaxq_s16(vld1q_s16(acc.as_ptr().add(k)), zero), max);
                let b = vminq_s16(vmaxq_s16(vld1q_s16(acc.as_ptr().add(half + k)), zero), max);
                let lo = vshrn_n_s32::<6>(vmull_s16(vget_low_s16(a), vget_low_s16(b)));
                let hi = vshrn_n_s32::<6>(vmull_high_s16(a, b));
                let r = vcombine_s16(lo, hi);
                vst1q_s16(x.as_mut_ptr().add(base + k), r);
                // Branch-free: write all 8 candidate indices, keep as many as are set.
                let m = vaddvq_u16(vandq_u16(vtstq_s16(r, r), bits)) as usize;
                let idx = vaddq_u16(vld1q_u16(NNZ_TABLE.0[m].as_ptr()), vdupq_n_u16((base + k) as u16));
                vst1q_u16(nnz.as_mut_ptr().add(n), idx);
                n += m.count_ones() as usize;
            }
        }
    }
    n
}

#[cfg(not(target_arch = "aarch64"))]
fn activate(us: &[i16], them: &[i16], q0: i32, x: &mut [i16], nnz: &mut [u16]) -> usize {
    let half = us.len() / 2;
    let mut n = 0;
    for (h, acc) in [us, them].into_iter().enumerate() {
        let (a, b) = acc.split_at(half);
        for (k, (&a, &b)) in a.iter().zip(b).enumerate() {
            let v = ((a as i32).clamp(0, q0) * (b as i32).clamp(0, q0)) >> PRODUCT_SHIFT;
            x[h * half + k] = v as i16;
            if v != 0 {
                nnz[n] = (h * half + k) as u16;
                n += 1;
            }
        }
    }
    n
}

/// Layer 1 sums of one output bucket over the nonzero inputs; `w` is the
/// bucket's `[input][L2]` weights.
#[cfg(target_arch = "aarch64")]
fn layer1(x: &[i16], nnz: &[u16], w: &[i8], out: &mut [i32; L2]) {
    use std::arch::aarch64::*;
    // SAFETY: NEON is always present on aarch64; every index in `nnz` is an
    // input below `x.len()`, and `w` holds `x.len() * L2` weights.
    unsafe {
        let mut acc = [vdupq_n_s32(0); 8];
        let mut pairs = nnz.chunks_exact(2);
        for p in &mut pairs {
            let (i, k) = (p[0] as usize, p[1] as usize);
            let (xi, xk) = (*x.get_unchecked(i), *x.get_unchecked(k));
            let wi = vld1q_s8(w.as_ptr().add(i * L2));
            let wk = vld1q_s8(w.as_ptr().add(k * L2));
            let (il, ih) = (vmovl_s8(vget_low_s8(wi)), vmovl_high_s8(wi));
            let (kl, kh) = (vmovl_s8(vget_low_s8(wk)), vmovl_high_s8(wk));
            acc[0] = vmlal_n_s16(acc[0], vget_low_s16(il), xi);
            acc[1] = vmlal_high_n_s16(acc[1], il, xi);
            acc[2] = vmlal_n_s16(acc[2], vget_low_s16(ih), xi);
            acc[3] = vmlal_high_n_s16(acc[3], ih, xi);
            acc[4] = vmlal_n_s16(acc[4], vget_low_s16(kl), xk);
            acc[5] = vmlal_high_n_s16(acc[5], kl, xk);
            acc[6] = vmlal_n_s16(acc[6], vget_low_s16(kh), xk);
            acc[7] = vmlal_high_n_s16(acc[7], kh, xk);
        }
        if let [i] = pairs.remainder() {
            let i = *i as usize;
            let xi = *x.get_unchecked(i);
            let wi = vld1q_s8(w.as_ptr().add(i * L2));
            let (il, ih) = (vmovl_s8(vget_low_s8(wi)), vmovl_high_s8(wi));
            acc[0] = vmlal_n_s16(acc[0], vget_low_s16(il), xi);
            acc[1] = vmlal_high_n_s16(acc[1], il, xi);
            acc[2] = vmlal_n_s16(acc[2], vget_low_s16(ih), xi);
            acc[3] = vmlal_high_n_s16(acc[3], ih, xi);
        }
        for q in 0..4 {
            vst1q_s32(out.as_mut_ptr().add(4 * q), vaddq_s32(acc[q], acc[q + 4]));
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn layer1(x: &[i16], nnz: &[u16], w: &[i8], out: &mut [i32; L2]) {
    *out = [0; L2];
    for &i in nnz {
        let i = i as usize;
        for (o, &w) in out.iter_mut().zip(&w[i * L2..(i + 1) * L2]) {
            *o += x[i] as i32 * w as i32;
        }
    }
}

/// The last accumulator computed for one perspective and king key, and the
/// pieces it was computed for.
struct CacheEntry {
    acc: Vec<i16>,
    by_color: [u64; 2],
    by_type: [u64; 7],
}

/// Per-thread accumulators for a `BucketNet`, one pair per search ply.
pub struct BucketState {
    hl: usize,
    /// `[ply][perspective]`, each `hl` wide, in one allocation.
    acc: Vec<i16>,
    key: Vec<[usize; 2]>,
    ok: Vec<bool>,
    /// `[perspective][king key]`.
    cache: Vec<CacheEntry>,
    keys: usize,
    /// Layer 1 inputs and the indices of the nonzero ones.
    x: Vec<i16>,
    nnz: Vec<u16>,
}

impl BucketState {
    pub fn new(net: &BucketNet, max_ply: usize) -> BucketState {
        let keys = net.input_buckets * 2;
        let cache = (0..2 * keys)
            .map(|_| CacheEntry { acc: net.ft_b.clone(), by_color: [0; 2], by_type: [0; 7] })
            .collect();
        BucketState {
            hl: net.hl,
            acc: vec![0; max_ply * 2 * net.hl],
            key: vec![[0; 2]; max_ply],
            ok: vec![false; max_ply],
            cache,
            keys,
            x: vec![0; net.hl],
            // Room for a full group of 8 written past the last nonzero input.
            nnz: vec![0; net.hl + 8],
        }
    }

    /// Start a new stack: the position at ply 0 is unrelated to anything before.
    pub fn reset(&mut self) {
        self.ok[0] = false;
    }

    /// Register the position at ply `j`: its accumulators are not computed yet.
    #[inline(always)]
    pub fn push(&mut self, j: usize) {
        self.ok[j] = false;
    }

    /// Perspective `persp` of ply `ply` from the cache entry for its king key.
    fn refresh(&mut self, net: &BucketNet, pos: &Position, ply: usize, persp: usize) {
        let key = net.king_key(pos, persp);
        let hl = self.hl;
        let e = &mut self.cache[persp * self.keys + key];
        for c in 0..2 {
            for pt in PAWN..=KING {
                let now = pos.by_color[c] & pos.by_type[pt];
                let was = e.by_color[c] & e.by_type[pt];
                let pc = make_piece(c, pt);
                let mut gone = was & !now;
                while gone != 0 {
                    let sq = gone.trailing_zeros() as usize;
                    gone &= gone - 1;
                    sub_row(&mut e.acc, net.row(feature(persp, key, pc, sq)));
                }
                let mut new = now & !was;
                while new != 0 {
                    let sq = new.trailing_zeros() as usize;
                    new &= new - 1;
                    add_row(&mut e.acc, net.row(feature(persp, key, pc, sq)));
                }
            }
        }
        e.by_color = pos.by_color;
        e.by_type = pos.by_type;
        let at = (ply * 2 + persp) * hl;
        self.acc[at..at + hl].copy_from_slice(&e.acc);
        self.key[ply][persp] = key;
    }

    /// Ply `j` from ply `j - 1`: only the squares the move touched differ,
    /// unless a king move changed its side's bucket or mirroring.
    fn step(&mut self, net: &BucketNet, p0: &Position, p1: &Position, j: usize) {
        let hl = self.hl;
        let mut changed = (p0.by_color[0] ^ p1.by_color[0]) | (p0.by_color[1] ^ p1.by_color[1]);
        for pt in PAWN..=KING {
            changed |= p0.by_type[pt] ^ p1.by_type[pt];
        }
        for persp in 0..2 {
            let key = self.key[j - 1][persp];
            if net.king_key(p1, persp) != key {
                self.refresh(net, p1, j, persp);
                continue;
            }
            self.key[j][persp] = key;
            let (lo, hi) = self.acc.split_at_mut(j * 2 * hl);
            let prev = &lo[((j - 1) * 2 + persp) * hl..((j - 1) * 2 + persp + 1) * hl];
            let dst = &mut hi[persp * hl..(persp + 1) * hl];
            let (mut adds, mut subs) = ([0usize; 4], [0usize; 4]);
            let (mut na, mut ns) = (0, 0);
            let mut c = changed;
            while c != 0 {
                let sq = c.trailing_zeros() as usize;
                c &= c - 1;
                let (old, new) = (p0.board[sq], p1.board[sq]);
                if old != 0 && ns < 4 {
                    subs[ns] = feature(persp, key, old, sq);
                    ns += 1;
                }
                if new != 0 && na < 4 {
                    adds[na] = feature(persp, key, new, sq);
                    na += 1;
                }
            }
            let row = |f: usize| net.row(f);
            match (na, ns) {
                (1, 1) => update_1_1(dst, prev, row(adds[0]), row(subs[0])),
                (1, 2) => update_1_2(dst, prev, row(adds[0]), row(subs[0]), row(subs[1])),
                (2, 2) => update_2_2(dst, prev, row(adds[0]), row(adds[1]), row(subs[0]), row(subs[1])),
                _ => {
                    dst.copy_from_slice(prev);
                    adds[..na].iter().for_each(|&f| add_row(dst, row(f)));
                    subs[..ns].iter().for_each(|&f| sub_row(dst, row(f)));
                }
            }
        }
        self.ok[j] = true;
    }

    /// Network output for `stack[ply]` from the side to move's point of view, in
    /// the search's internal score units.
    pub fn evaluate(&mut self, net: &BucketNet, stack: &[Position], ply: usize) -> i32 {
        let mut k = ply;
        while !self.ok[k] && k > 0 {
            k -= 1;
        }
        if !self.ok[k] {
            self.refresh(net, &stack[k], k, WHITE);
            self.refresh(net, &stack[k], k, BLACK);
            self.ok[k] = true;
        }
        for j in k + 1..=ply {
            self.step(net, &stack[j - 1], &stack[j], j);
        }
        let pos = &stack[ply];
        let out = self.forward(net, ply, pos.stm, (popcount(pos.by_color[0] | pos.by_color[1]) as usize - 2) / 4);
        (out * net.out_mul).round().clamp(-30_000.0, 30_000.0) as i32
    }

    /// The network's float output for the accumulators of `ply`.
    fn forward(&mut self, net: &BucketNet, ply: usize, stm: usize, ob: usize) -> f32 {
        let hl = self.hl;
        let us = &self.acc[(ply * 2 + stm) * hl..(ply * 2 + stm + 1) * hl];
        let them = &self.acc[(ply * 2 + (stm ^ 1)) * hl..(ply * 2 + (stm ^ 1) + 1) * hl];
        let n = activate(us, them, net.q0, &mut self.x, &mut self.nnz);
        let mut sums = [0i32; L2];
        layer1(&self.x, &self.nnz[..n], &net.l1_t[ob * hl * L2..(ob + 1) * hl * L2], &mut sums);
        let mut h1 = [0f32; L2];
        for (j, o) in h1.iter_mut().enumerate() {
            let row = ob * L2 + j;
            let v = (sums[j] as f32 * net.l1_mul[row] + net.l1_b[row]).clamp(0.0, 1.0);
            *o = v * v;
        }
        let mut h2 = [0f32; L3];
        for (k, o) in h2.iter_mut().enumerate() {
            let row = ob * L3 + k;
            let w = &net.l2_w[row * L2..(row + 1) * L2];
            let v = (h1.iter().zip(w).map(|(a, b)| a * b).sum::<f32>() + net.l2_b[row]).clamp(0.0, 1.0);
            *o = v * v;
        }
        let w = &net.l3_w[ob * L3..(ob + 1) * L3];
        h2.iter().zip(w).map(|(a, b)| a * b).sum::<f32>() + net.l3_b[ob]
    }

    /// The network output in centipawns for the position alone.
    #[cfg(test)]
    fn eval_cp(&mut self, net: &BucketNet, pos: &Position) -> f32 {
        self.reset();
        let stack = [pos.clone()];
        self.evaluate(net, &stack, 0);
        let ob = (popcount(pos.by_color[0] | pos.by_color[1]) as usize - 2) / 4;
        self.forward(net, 0, pos.stm, ob) * net.out_mul * 100.0 / INTERNAL_PER_100CP
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::legal_moves;

    /// A network with pseudo-random weights, in file form.
    fn random_net(hl: usize) -> Vec<u8> {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = move |range: i32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 20) as i32).rem_euclid(2 * range + 1) - range
        };
        let ib = 10;
        let mut d = MAGIC.to_vec();
        for v in [hl, L2, L3, OUTPUT_BUCKETS, ib, 255, 400] {
            d.extend((v as u32).to_le_bytes());
        }
        d.extend([0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9]);
        for _ in 0..768 * ib * hl {
            d.extend((rnd(40) as i16).to_le_bytes());
        }
        for _ in 0..hl {
            d.extend((rnd(40) as i16 + 120).to_le_bytes());
        }
        for _ in 0..OUTPUT_BUCKETS * L2 * hl {
            d.push(rnd(60) as i8 as u8);
        }
        for _ in 0..OUTPUT_BUCKETS * L2 {
            d.extend((1.0f32 / 64.0).to_le_bytes());
        }
        let n = OUTPUT_BUCKETS * L2 + OUTPUT_BUCKETS * L3 * L2 + OUTPUT_BUCKETS * L3 + OUTPUT_BUCKETS * L3 + OUTPUT_BUCKETS;
        for _ in 0..n {
            d.extend((rnd(1000) as f32 / 1000.0).to_le_bytes());
        }
        d
    }

    #[test]
    fn incremental_matches_refresh() {
        crate::bitboard::init();
        let net = BucketNet::from_bytes(&random_net(128)).unwrap();
        let mut inc = BucketState::new(&net, 300);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut values = std::collections::HashSet::new();
        for _ in 0..30 {
            let mut stack = vec![Position::startpos()];
            inc.reset();
            for ply in 0..250 {
                let moves = legal_moves(&stack[ply]);
                if moves.is_empty() {
                    break;
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                stack.push(stack[ply].make(moves[(seed % moves.len() as u64) as usize]));
                inc.push(ply + 1);
                // Skip some plies so multi-ply catch-up is exercised.
                if seed & 0x300 != 0 {
                    let a = inc.evaluate(&net, &stack, ply + 1);
                    // A fresh state: no cache entries to build on.
                    let mut fresh = BucketState::new(&net, 2);
                    let b = fresh.evaluate(&net, &stack[ply + 1..], 0);
                    assert_eq!(a, b, "{}", stack[ply + 1].to_fen());
                    values.insert(a);
                }
            }
        }
        assert!(values.len() > 100, "evaluations should vary");
    }

    #[test]
    fn mirrored_positions_agree() {
        crate::bitboard::init();
        let net = BucketNet::from_bytes(&random_net(64)).unwrap();
        let mut s = BucketState::new(&net, 2);
        let expand = |rank: &str| {
            rank.chars().flat_map(|c| match c.to_digit(10) {
                Some(n) => vec!['.'; n as usize],
                None => vec![c],
            })
            .collect::<String>()
        };
        let compress = |rank: String| {
            let mut out = String::new();
            let mut gap = 0;
            for c in rank.chars() {
                if c == '.' {
                    gap += 1;
                } else {
                    if gap > 0 {
                        out.push_str(&gap.to_string());
                    }
                    gap = 0;
                    out.push(c);
                }
            }
            if gap > 0 {
                out.push_str(&gap.to_string());
            }
            out
        };
        let fens = [
            "r3k2r/pp1n1ppp/2p1pn2/q7/1bPP4/2N1PN2/PP1B1PPP/R2QKB1R w - - 0 1",
            "8/5pk1/6p1/3R4/1r6/6PP/5PK1/8 b - - 0 1",
            "2kr3r/ppq2ppp/2n1b3/3pP3/3P4/2PB1N2/P4PPP/R2Q1RK1 w - - 0 1",
        ];
        for fen in fens {
            let board = fen.split(' ').next().unwrap();
            let stm = fen.split(' ').nth(1).unwrap();
            let a = Position::from_fen(fen).unwrap();
            // Left-right mirror image: the same evaluation.
            let mirrored: Vec<String> =
                board.split('/').map(|r| compress(expand(r).chars().rev().collect())).collect();
            let b = Position::from_fen(&format!("{} {stm} - - 0 1", mirrored.join("/"))).unwrap();
            assert_eq!(s.eval_cp(&net, &a), s.eval_cp(&net, &b), "{fen}");
            // Colours swapped, board flipped, other side to move: the same.
            let flipped: Vec<String> = board
                .split('/')
                .rev()
                .map(|r| r.chars().map(|c| if c.is_ascii_uppercase() { c.to_ascii_lowercase() } else { c.to_ascii_uppercase() }).collect())
                .collect();
            let other = if stm == "w" { "b" } else { "w" };
            let c = Position::from_fen(&format!("{} {other} - - 0 1", flipped.join("/"))).unwrap();
            assert_eq!(s.eval_cp(&net, &a), s.eval_cp(&net, &c), "{fen}");
        }
    }

    #[test]
    fn rejects_bad_files() {
        assert!(BucketNet::from_bytes(b"ESPRBKT1").is_err());
        assert!(BucketNet::from_bytes(&random_net(64)[..5000]).is_err());
        assert!(!BucketNet::is_bucketed_file(b"not a net"));
    }
}
