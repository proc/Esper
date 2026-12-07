//! A small evaluation network that can be trained on Esper's own games with
//! `tools/train.py` (data from `esper datagen`), as an alternative to the
//! Stockfish network.
//!
//!   768 inputs per perspective (colour relative to the perspective x piece
//!   type x square, the board flipped vertically for Black)
//!   -> H hidden units per perspective, squared clipped ReLU
//!   -> one output from both perspectives, side to move first.
//!
//! File layout (little endian), written by `tools/train.py`:
//!
//!   8 bytes  "ESPRNET1"
//!   u32      H        hidden units per perspective
//!   u32      QA       scale of the first layer (activations clip at QA)
//!   u32      QB       scale of the output weights
//!   u32      SCALE    centipawns per unit of network output
//!   i16      feature weights, 768 rows of H
//!   i16      feature biases, H
//!   i16      output weights, 2 * H
//!   i32      output bias, in units of QA * QB
//!
//! The accumulators are kept per search ply and updated lazily: a position that
//! is never evaluated costs nothing, and one that is evaluated is brought up to
//! date from the nearest computed ancestor, a few rows per move.

use crate::position::*;
#[cfg_attr(not(any(target_arch = "x86_64", target_arch = "aarch64")), allow(unused_imports))]
use crate::simd::{self, Level};

pub const MAGIC: &[u8; 8] = b"ESPRNET1";
const INPUTS: usize = 768;
/// Internal score units per pawn (search::NORMALIZE_PAWN), over centipawns.
const INTERNAL_PER_100CP: i64 = 290;

pub struct SmallNet {
    hidden: usize,
    qa: i32,
    /// Output numerator and denominator: `raw = t * mul / div`.
    mul: i64,
    div: i64,
    /// `INPUTS` rows of `hidden`.
    ft_w: Vec<i16>,
    ft_b: Vec<i16>,
    out_w: Vec<i16>,
    out_b: i64,
}

impl SmallNet {
    pub fn is_small_file(data: &[u8]) -> bool {
        data.len() >= 8 && &data[..8] == MAGIC
    }

    pub fn from_bytes(data: &[u8]) -> Result<SmallNet, String> {
        if !SmallNet::is_small_file(data) || data.len() < 24 {
            return Err("not a small network file".into());
        }
        let u32_at = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
        let (hidden, qa, qb, scale) = (u32_at(8) as usize, u32_at(12), u32_at(16), u32_at(20));
        if hidden == 0 || hidden > 8192 || qa == 0 || qa > 255 || qb == 0 || qb > 4096 || scale == 0 || scale > 10_000 {
            return Err("small network header out of range".into());
        }
        let need = 24 + 2 * (INPUTS * hidden + hidden + 2 * hidden) + 4;
        if data.len() < need {
            return Err(format!("small network file too short: {} bytes, need {need}", data.len()));
        }
        let mut at = 24;
        let mut i16s = |n: usize| {
            let v: Vec<i16> =
                data[at..at + 2 * n].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
            at += 2 * n;
            v
        };
        let ft_w = i16s(INPUTS * hidden);
        let ft_b = i16s(hidden);
        let out_w = i16s(2 * hidden);
        let out_b = i32::from_le_bytes(data[need - 4..need].try_into().unwrap()) as i64;
        Ok(SmallNet {
            hidden,
            qa: qa as i32,
            mul: scale as i64 * INTERNAL_PER_100CP,
            div: qa as i64 * qb as i64 * 100,
            ft_w,
            ft_b,
            out_w,
            out_b,
        })
    }

    pub fn description(&self) -> String {
        format!("small network, 768 -> {}x2 -> 1", self.hidden)
    }

}

/// Input index of piece `pc` on `sq`, seen from `persp`.
#[inline(always)]
fn feature(persp: usize, pc: u8, sq: usize) -> usize {
    let rel = piece_color(pc) ^ persp;
    let rsq = if persp == WHITE { sq } else { sq ^ 56 };
    rel * 384 + (piece_type(pc) - 1) * 64 + rsq
}

/// Per-thread accumulators for a `SmallNet`, one pair per search ply.
pub struct SmallState {
    hidden: usize,
    /// `[ply][perspective]`, each `hidden` wide, in one allocation.
    acc: Vec<i16>,
    ok: Vec<bool>,
}

impl SmallState {
    pub fn new(net: &SmallNet, max_ply: usize) -> SmallState {
        SmallState { hidden: net.hidden, acc: vec![0; max_ply * 2 * net.hidden], ok: vec![false; max_ply] }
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

    fn refresh(&mut self, net: &SmallNet, pos: &Position, ply: usize) {
        let h = self.hidden;
        for persp in 0..2 {
            let mut adds = [0usize; 32];
            let mut n = 0;
            let mut occ = pos.by_color[WHITE] | pos.by_color[BLACK];
            while occ != 0 {
                let sq = occ.trailing_zeros() as usize;
                occ &= occ - 1;
                adds[n] = feature(persp, pos.board[sq], sq);
                n += 1;
            }
            let dst = &mut self.acc[(ply * 2 + persp) * h..(ply * 2 + persp + 1) * h];
            apply(dst, &net.ft_b, &net.ft_w, &adds[..n], &[]);
        }
        self.ok[ply] = true;
    }

    /// Ply `j` from ply `j - 1`: only the squares the move touched differ, and
    /// their rows are applied in the same pass that copies the parent's sums.
    fn step(&mut self, net: &SmallNet, p0: &Position, p1: &Position, j: usize) {
        let h = self.hidden;
        let mut changed = (p0.by_color[0] ^ p1.by_color[0]) | (p0.by_color[1] ^ p1.by_color[1]);
        for pt in PAWN..=KING {
            changed |= p0.by_type[pt] ^ p1.by_type[pt];
        }
        let (lo, hi) = self.acc.split_at_mut(j * 2 * h);
        let prev = &lo[(j - 1) * 2 * h..];
        for persp in 0..2 {
            // A move changes at most four squares (castling), but any two
            // positions are handled: neither has more than 32 pieces.
            let (mut adds, mut subs) = ([0usize; 32], [0usize; 32]);
            let (mut na, mut ns) = (0, 0);
            let mut c = changed;
            while c != 0 {
                let sq = c.trailing_zeros() as usize;
                c &= c - 1;
                let (old, new) = (p0.board[sq], p1.board[sq]);
                if old != 0 {
                    subs[ns] = feature(persp, old, sq);
                    ns += 1;
                }
                if new != 0 {
                    adds[na] = feature(persp, new, sq);
                    na += 1;
                }
            }
            let dst = &mut hi[persp * h..(persp + 1) * h];
            apply(dst, &prev[persp * h..(persp + 1) * h], &net.ft_w, &adds[..na], &subs[..ns]);
        }
        self.ok[j] = true;
    }

    /// Network output for `stack[ply]` from the side to move's point of view, in
    /// the search's internal score units.
    pub fn evaluate(&mut self, net: &SmallNet, stack: &[Position], ply: usize) -> i32 {
        let mut k = ply;
        while !self.ok[k] && k > 0 {
            k -= 1;
        }
        if !self.ok[k] {
            self.refresh(net, &stack[k], k);
        }
        for j in k + 1..=ply {
            self.step(net, &stack[j - 1], &stack[j], j);
        }
        let h = self.hidden;
        let stm = stack[ply].stm;
        let mut sum = 0i64;
        for (half, persp) in [stm, stm ^ 1].into_iter().enumerate() {
            let acc = &self.acc[(ply * 2 + persp) * h..(ply * 2 + persp + 1) * h];
            sum += screlu_dot(acc, &net.out_w[half * h..(half + 1) * h], net.qa);
        }
        let t = sum / net.qa as i64 + net.out_b;
        (t * net.mul / net.div).clamp(-30_000, 30_000) as i32
    }
}

// ---------------------------------------------------------------------------
// Kernels. Every path gives exactly the same result: the accumulators wrap as
// i16 (so the order rows are applied in does not matter) and the output is an
// exact 64-bit sum. `tools/train.py` checks the engine against its own integer
// arithmetic, so nothing here may round differently.
// ---------------------------------------------------------------------------

/// `dst = src + rows(adds) - rows(subs)`, each row `dst.len()` wide in `table`.
#[inline]
pub(crate) fn apply(dst: &mut [i16], src: &[i16], table: &[i16], adds: &[usize], subs: &[usize]) {
    let h = dst.len();
    debug_assert!(src.len() == h && adds.iter().chain(subs).all(|&f| (f + 1) * h <= table.len()));
    if adds.is_empty() && subs.is_empty() {
        dst.copy_from_slice(src);
        return;
    }
    match simd::level() {
        // SAFETY: `level()` only reports a path this CPU can run; the rows are in
        // bounds (each feature index is within `table.len() / h`).
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 | Level::Avx512Vnni => unsafe { x86::apply_avx512(dst, src, table, adds, subs) },
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 | Level::Avx2Vnni => unsafe { x86::apply_avx2(dst, src, table, adds, subs) },
        #[cfg(target_arch = "aarch64")]
        Level::Neon | Level::NeonDot => unsafe { arm::apply_neon(dst, src, table, adds, subs) },
        _ => apply_scalar(dst, src, table, adds, subs),
    }
}

/// One-pass cache refresh: `cache = cache + rows(adds) - rows(subs)` and
/// `dst = cache`, avoiding a second 2 KB copy pass.
#[inline]
pub(crate) fn apply_refresh(dst: &mut [i16], cache: &mut [i16], table: &[i16], adds: &[usize], subs: &[usize]) {
    let h = dst.len();
    debug_assert!(cache.len() == h && adds.iter().chain(subs).all(|&f| (f + 1) * h <= table.len()));
    if adds.is_empty() && subs.is_empty() {
        dst.copy_from_slice(cache);
        return;
    }
    match simd::level() {
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 | Level::Avx512Vnni => unsafe { x86::apply_refresh_avx512(dst, cache, table, adds, subs) },
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 | Level::Avx2Vnni => unsafe { x86::apply_refresh_avx2(dst, cache, table, adds, subs) },
        #[cfg(target_arch = "aarch64")]
        Level::Neon | Level::NeonDot => unsafe { arm::apply_refresh_neon(dst, cache, table, adds, subs) },
        _ => {
            apply_scalar(dst, cache, table, adds, subs);
            cache.copy_from_slice(dst);
        }
    }
}

/// Prefetch the first 256 bytes of a weight row into L1d.
#[inline(always)]
pub(crate) fn prefetch_row_head(p: *const i16) {
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{p}]",
            "prfm pldl1keep, [{p}, #128]",
            p = in(reg) p,
            options(nostack, preserves_flags, readonly),
        );
    }
    #[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{p}]",
            "prfm pldl1keep, [{p}, #64]",
            "prfm pldl1keep, [{p}, #128]",
            "prfm pldl1keep, [{p}, #192]",
            p = in(reg) p,
            options(nostack, preserves_flags, readonly),
        );
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let p = p as *const i8;
        _mm_prefetch(p, _MM_HINT_T0);
        _mm_prefetch(p.add(64), _MM_HINT_T0);
        _mm_prefetch(p.add(128), _MM_HINT_T0);
        _mm_prefetch(p.add(192), _MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}

/// Prefetch one cache line ahead inside a streaming loop.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline(always)]
unsafe fn prefetch_ahead(p: *const i16) {
    #[cfg(target_arch = "aarch64")]
    std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, preserves_flags, readonly));
    #[cfg(target_arch = "x86_64")]
    std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0);
}

fn apply_scalar(dst: &mut [i16], src: &[i16], table: &[i16], adds: &[usize], subs: &[usize]) {
    let h = dst.len();
    dst.copy_from_slice(src);
    for &f in adds {
        for (d, w) in dst.iter_mut().zip(&table[f * h..(f + 1) * h]) {
            *d = d.wrapping_add(*w);
        }
    }
    for &f in subs {
        for (d, w) in dst.iter_mut().zip(&table[f * h..(f + 1) * h]) {
            *d = d.wrapping_sub(*w);
        }
    }
}

/// `sum(clamp(acc, 0, qa)^2 * w)`, exactly.
#[inline]
fn screlu_dot(acc: &[i16], w: &[i16], qa: i32) -> i64 {
    debug_assert_eq!(acc.len(), w.len());
    match simd::level() {
        // SAFETY: as in `apply`; both slices have the same length.
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 | Level::Avx512Vnni => unsafe { x86::screlu_dot_avx512(acc, w, qa) },
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 | Level::Avx2Vnni => unsafe { x86::screlu_dot_avx2(acc, w, qa) },
        #[cfg(target_arch = "aarch64")]
        Level::Neon | Level::NeonDot => unsafe { arm::screlu_dot_neon(acc, w, qa) },
        _ => screlu_dot_scalar(acc, w, qa),
    }
}

fn screlu_dot_scalar(acc: &[i16], w: &[i16], qa: i32) -> i64 {
    let mut sum = 0i64;
    for (&x, &y) in acc.iter().zip(w) {
        let v = (x as i32).clamp(0, qa);
        sum += (v * v) as i64 * y as i64;
    }
    sum
}

/// The row update for one vector type.
///
/// Common move patterns — quiet (1 add, 1 sub), capture (1 add, 2 subs), and
/// castling (2 adds, 2 subs) — use dedicated single-pass streaming loops with
/// 4x vector unrolling and direct row pointers (no inner slice loops, no tile
/// spills). General multi-row updates (refreshes) precompute row pointers once
/// and keep `$tile` running sums in registers per tile.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
macro_rules! apply_kernel {
    ($name:ident, $refresh:ident, $feat:literal, $vec:ty, $lanes:expr, $tile:expr, $load:ident, $store:ident, $add:ident, $sub:ident) => {
        #[target_feature(enable = $feat)]
        pub unsafe fn $name(dst: &mut [i16], src: &[i16], table: &[i16], adds: &[usize], subs: &[usize]) {
            const L: usize = $lanes;
            const TILE: usize = $tile;
            // Process 128 bytes per step on NEON (8x8 i16 = 1 Apple cache line)
            // and 128-256 bytes on x86 (4 vectors), so one prefetch per row per step
            // lands on a distinct cache line.
            const U: usize = if L == 8 { 8 } else { 4 };
            const STEP: usize = U * L;
            let h = dst.len();
            let (d, s, t) = (dst.as_mut_ptr(), src.as_ptr(), table.as_ptr());
            match (adds, subs) {
                (&[fa0], &[fs0]) if h % STEP == 0 => {
                    let (a0, s0) = (t.add(fa0 * h), t.add(fs0 * h));
                    let mut i = 0;
                    while i < h {
                        if i + 256 < h {
                            super::prefetch_ahead(a0.add(i + 256));
                            super::prefetch_ahead(s0.add(i + 256));
                        }
                        for k in 0..U {
                            let o = i + k * L;
                            let v = $sub(
                                $add($load(s.add(o) as *const _), $load(a0.add(o) as *const _)),
                                $load(s0.add(o) as *const _),
                            );
                            $store(d.add(o) as *mut _, v);
                        }
                        i += STEP;
                    }
                    return;
                }
                (&[fa0], &[fs0, fs1]) if h % STEP == 0 => {
                    let (a0, s0, s1) = (t.add(fa0 * h), t.add(fs0 * h), t.add(fs1 * h));
                    let mut i = 0;
                    while i < h {
                        if i + 256 < h {
                            super::prefetch_ahead(a0.add(i + 256));
                            super::prefetch_ahead(s0.add(i + 256));
                            super::prefetch_ahead(s1.add(i + 256));
                        }
                        for k in 0..U {
                            let o = i + k * L;
                            let v = $sub(
                                $sub(
                                    $add($load(s.add(o) as *const _), $load(a0.add(o) as *const _)),
                                    $load(s0.add(o) as *const _),
                                ),
                                $load(s1.add(o) as *const _),
                            );
                            $store(d.add(o) as *mut _, v);
                        }
                        i += STEP;
                    }
                    return;
                }
                (&[fa0, fa1], &[fs0, fs1]) if h % STEP == 0 => {
                    let (a0, a1, s0, s1) = (t.add(fa0 * h), t.add(fa1 * h), t.add(fs0 * h), t.add(fs1 * h));
                    let mut i = 0;
                    while i < h {
                        if i + 256 < h {
                            super::prefetch_ahead(a0.add(i + 256));
                            super::prefetch_ahead(a1.add(i + 256));
                            super::prefetch_ahead(s0.add(i + 256));
                            super::prefetch_ahead(s1.add(i + 256));
                        }
                        for k in 0..U {
                            let o = i + k * L;
                            let v = $sub(
                                $sub(
                                    $add(
                                        $add($load(s.add(o) as *const _), $load(a0.add(o) as *const _)),
                                        $load(a1.add(o) as *const _),
                                    ),
                                    $load(s0.add(o) as *const _),
                                ),
                                $load(s1.add(o) as *const _),
                            );
                            $store(d.add(o) as *mut _, v);
                        }
                        i += STEP;
                    }
                    return;
                }
                _ => {}
            }
            let mut add_p = [std::ptr::null::<i16>(); 32];
            let mut sub_p = [std::ptr::null::<i16>(); 32];
            let (na, ns) = (adds.len().min(32), subs.len().min(32));
            for (p, &f) in add_p[..na].iter_mut().zip(adds) {
                *p = t.add(f * h);
            }
            for (p, &f) in sub_p[..ns].iter_mut().zip(subs) {
                *p = t.add(f * h);
            }
            let mut i = 0;
            while i + TILE * L <= h {
                let mut r: [$vec; TILE] = [std::mem::zeroed(); TILE];
                for k in 0..TILE {
                    r[k] = $load(s.add(i + k * L) as *const _);
                }
                for &base in &add_p[..na] {
                    let row = base.add(i);
                    for k in 0..TILE {
                        r[k] = $add(r[k], $load(row.add(k * L) as *const _));
                    }
                }
                for &base in &sub_p[..ns] {
                    let row = base.add(i);
                    for k in 0..TILE {
                        r[k] = $sub(r[k], $load(row.add(k * L) as *const _));
                    }
                }
                for k in 0..TILE {
                    $store(d.add(i + k * L) as *mut _, r[k]);
                }
                i += TILE * L;
            }
            while i + L <= h {
                let mut r = $load(s.add(i) as *const _);
                for &base in &add_p[..na] {
                    r = $add(r, $load(base.add(i) as *const _));
                }
                for &base in &sub_p[..ns] {
                    r = $sub(r, $load(base.add(i) as *const _));
                }
                $store(d.add(i) as *mut _, r);
                i += L;
            }
            // Widths that are not a multiple of the vector length.
            while i < h {
                let mut v = *s.add(i);
                for &base in &add_p[..na] {
                    v = v.wrapping_add(*base.add(i));
                }
                for &base in &sub_p[..ns] {
                    v = v.wrapping_sub(*base.add(i));
                }
                *d.add(i) = v;
                i += 1;
            }
        }

        #[target_feature(enable = $feat)]
        pub unsafe fn $refresh(dst: &mut [i16], cache: &mut [i16], table: &[i16], adds: &[usize], subs: &[usize]) {
            const L: usize = $lanes;
            const TILE: usize = $tile;
            let h = dst.len();
            let (d, c, t) = (dst.as_mut_ptr(), cache.as_mut_ptr(), table.as_ptr());
            let mut add_p = [std::ptr::null::<i16>(); 32];
            let mut sub_p = [std::ptr::null::<i16>(); 32];
            let (na, ns) = (adds.len().min(32), subs.len().min(32));
            for (p, &f) in add_p[..na].iter_mut().zip(adds) {
                let row = t.add(f * h);
                super::prefetch_row_head(row);
                *p = row;
            }
            for (p, &f) in sub_p[..ns].iter_mut().zip(subs) {
                let row = t.add(f * h);
                super::prefetch_row_head(row);
                *p = row;
            }
            let mut i = 0;
            while i + TILE * L <= h {
                let mut r: [$vec; TILE] = [std::mem::zeroed(); TILE];
                for k in 0..TILE {
                    r[k] = $load(c.add(i + k * L) as *const _);
                }
                let has_next = i + 2 * TILE * L <= h;
                for &base in &add_p[..na] {
                    let row = base.add(i);
                    if has_next {
                        super::prefetch_ahead(row.add(TILE * L));
                    }
                    for k in 0..TILE {
                        r[k] = $add(r[k], $load(row.add(k * L) as *const _));
                    }
                }
                for &base in &sub_p[..ns] {
                    let row = base.add(i);
                    if has_next {
                        super::prefetch_ahead(row.add(TILE * L));
                    }
                    for k in 0..TILE {
                        r[k] = $sub(r[k], $load(row.add(k * L) as *const _));
                    }
                }
                for k in 0..TILE {
                    $store(c.add(i + k * L) as *mut _, r[k]);
                    $store(d.add(i + k * L) as *mut _, r[k]);
                }
                i += TILE * L;
            }
            while i + L <= h {
                let mut r = $load(c.add(i) as *const _);
                for &base in &add_p[..na] {
                    r = $add(r, $load(base.add(i) as *const _));
                }
                for &base in &sub_p[..ns] {
                    r = $sub(r, $load(base.add(i) as *const _));
                }
                $store(c.add(i) as *mut _, r);
                $store(d.add(i) as *mut _, r);
                i += L;
            }
            while i < h {
                let mut v = *c.add(i);
                for &base in &add_p[..na] {
                    v = v.wrapping_add(*base.add(i));
                }
                for &base in &sub_p[..ns] {
                    v = v.wrapping_sub(*base.add(i));
                }
                *c.add(i) = v;
                *d.add(i) = v;
                i += 1;
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    apply_kernel!(
        apply_avx2,
        apply_refresh_avx2,
        "avx2",
        __m256i,
        16,
        8,
        _mm256_loadu_si256,
        _mm256_storeu_si256,
        _mm256_add_epi16,
        _mm256_sub_epi16
    );
    apply_kernel!(
        apply_avx512,
        apply_refresh_avx512,
        "avx512f,avx512bw",
        __m512i,
        32,
        8,
        _mm512_loadu_si512,
        _mm512_storeu_si512,
        _mm512_add_epi16,
        _mm512_sub_epi16
    );

    /// `v * v * y` for 0 <= v <= 255 is at most 255^2 * 32767 < 2^31, so each
    /// product is exact in i32: `v * y` from the low and high halves of the i16
    /// product, then times `v`. The products are summed in i64.
    #[target_feature(enable = "avx2")]
    pub unsafe fn screlu_dot_avx2(acc: &[i16], w: &[i16], qa: i32) -> i64 {
        let n = acc.len();
        let (a, b) = (acc.as_ptr(), w.as_ptr());
        let (zero, top) = (_mm256_setzero_si256(), _mm256_set1_epi16(qa as i16));
        let (mut s0, mut s1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        let mut i = 0;
        while i + 16 <= n {
            let v = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(a.add(i) as *const _), zero), top);
            let y = _mm256_loadu_si256(b.add(i) as *const _);
            let (lo, hi) = (_mm256_mullo_epi16(v, y), _mm256_mulhi_epi16(v, y));
            let p0 = _mm256_mullo_epi32(_mm256_unpacklo_epi16(lo, hi), _mm256_unpacklo_epi16(v, zero));
            let p1 = _mm256_mullo_epi32(_mm256_unpackhi_epi16(lo, hi), _mm256_unpackhi_epi16(v, zero));
            s0 = _mm256_add_epi64(s0, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p0)));
            s1 = _mm256_add_epi64(s1, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(p0, 1)));
            s0 = _mm256_add_epi64(s0, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(p1)));
            s1 = _mm256_add_epi64(s1, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(p1, 1)));
            i += 16;
        }
        let mut lanes = [0i64; 4];
        _mm256_storeu_si256(lanes.as_mut_ptr() as *mut _, _mm256_add_epi64(s0, s1));
        lanes.iter().sum::<i64>() + super::screlu_dot_scalar(&acc[i..], &w[i..], qa)
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn screlu_dot_avx512(acc: &[i16], w: &[i16], qa: i32) -> i64 {
        let n = acc.len();
        let (a, b) = (acc.as_ptr(), w.as_ptr());
        let (zero, top) = (_mm512_setzero_si512(), _mm512_set1_epi16(qa as i16));
        let (mut s0, mut s1) = (_mm512_setzero_si512(), _mm512_setzero_si512());
        let mut i = 0;
        while i + 32 <= n {
            let v = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(a.add(i) as *const _), zero), top);
            let y = _mm512_loadu_si512(b.add(i) as *const _);
            let (lo, hi) = (_mm512_mullo_epi16(v, y), _mm512_mulhi_epi16(v, y));
            let p0 = _mm512_mullo_epi32(_mm512_unpacklo_epi16(lo, hi), _mm512_unpacklo_epi16(v, zero));
            let p1 = _mm512_mullo_epi32(_mm512_unpackhi_epi16(lo, hi), _mm512_unpackhi_epi16(v, zero));
            s0 = _mm512_add_epi64(s0, _mm512_cvtepi32_epi64(_mm512_castsi512_si256(p0)));
            s1 = _mm512_add_epi64(s1, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(p0, 1)));
            s0 = _mm512_add_epi64(s0, _mm512_cvtepi32_epi64(_mm512_castsi512_si256(p1)));
            s1 = _mm512_add_epi64(s1, _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(p1, 1)));
            i += 32;
        }
        _mm512_reduce_add_epi64(_mm512_add_epi64(s0, s1)) + super::screlu_dot_scalar(&acc[i..], &w[i..], qa)
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use std::arch::aarch64::*;

    // 16 of the 32 registers hold sums: 256 bytes of accumulator per tile.
    apply_kernel!(
        apply_neon,
        apply_refresh_neon,
        "neon",
        int16x8_t,
        8,
        16,
        vld1q_s16,
        vst1q_s16,
        vaddq_s16,
        vsubq_s16
    );

    /// `v * y` is exact in i32, and so is that times `v` (see the x86 paths);
    /// the products are summed pairwise into i64.
    #[target_feature(enable = "neon")]
    pub unsafe fn screlu_dot_neon(acc: &[i16], w: &[i16], qa: i32) -> i64 {
        let n = acc.len();
        let (a, b) = (acc.as_ptr(), w.as_ptr());
        let (zero, top) = (vdupq_n_s16(0), vdupq_n_s16(qa as i16));
        let (mut s0, mut s1) = (vdupq_n_s64(0), vdupq_n_s64(0));
        let mut i = 0;
        while i + 8 <= n {
            let v = vminq_s16(vmaxq_s16(vld1q_s16(a.add(i)), zero), top);
            let y = vld1q_s16(b.add(i));
            let p0 = vmulq_s32(vmull_s16(vget_low_s16(v), vget_low_s16(y)), vmovl_s16(vget_low_s16(v)));
            let p1 = vmulq_s32(vmull_high_s16(v, y), vmovl_high_s16(v));
            s0 = vpadalq_s32(s0, p0);
            s1 = vpadalq_s32(s1, p1);
            i += 8;
        }
        vaddvq_s64(vaddq_s64(s0, s1)) + super::screlu_dot_scalar(&acc[i..], &w[i..], qa)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::legal_moves;

    /// A network with pseudo-random weights, in file form.
    fn random_net(hidden: usize) -> Vec<u8> {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = move |range: i32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 20) as i32).rem_euclid(2 * range + 1) - range
        };
        let mut d = MAGIC.to_vec();
        for v in [hidden as u32, 255, 64, 400] {
            d.extend(v.to_le_bytes());
        }
        for _ in 0..INPUTS * hidden + hidden {
            d.extend((rnd(60) as i16).to_le_bytes());
        }
        for _ in 0..2 * hidden {
            d.extend((rnd(90) as i16).to_le_bytes());
        }
        d.extend(rnd(5000).to_le_bytes());
        d
    }

    #[test]
    fn simd_kernels_match_scalar() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        #[cfg(target_arch = "x86_64")]
        let avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(target_arch = "x86_64")]
        let avx512 = std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw");
        for h in [1, 15, 16, 17, 31, 32, 33, 100, 127, 128, 129, 256, 300, 512, 1024] {
            for round in 0..20 {
                // Some rounds use only extreme values, to reach the overflow edges.
                let mut val = || -> i16 {
                    let r = next();
                    if round % 4 == 0 { [i16::MIN, i16::MAX, 0, -1, 255, 256][(r % 6) as usize] } else { r as i16 }
                };
                let table: Vec<i16> = (0..768 * h).map(|_| val()).collect();
                let src: Vec<i16> = (0..h).map(|_| val()).collect();
                let w: Vec<i16> = (0..h).map(|_| val()).collect();
                let (na, ns) = ((next() % 33) as usize, (next() % 33) as usize);
                let adds: Vec<usize> = (0..na).map(|_| (next() % 768) as usize).collect();
                let subs: Vec<usize> = (0..ns).map(|_| (next() % 768) as usize).collect();
                let qa = [1, 127, 255][round % 3];
                let mut want = vec![0i16; h];
                apply_scalar(&mut want, &src, &table, &adds, &subs);
                let dot = screlu_dot_scalar(&src, &w, qa);
                let mut got = vec![0i16; h];
                // Whatever path this CPU takes.
                apply(&mut got, &src, &table, &adds, &subs);
                assert_eq!(got, want, "apply, width {h}");
                assert_eq!(screlu_dot(&src, &w, qa), dot, "output, width {h}");
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    got.fill(0);
                    unsafe { x86::apply_avx2(&mut got, &src, &table, &adds, &subs) };
                    assert_eq!(got, want, "avx2 apply, width {h}");
                    assert_eq!(unsafe { x86::screlu_dot_avx2(&src, &w, qa) }, dot, "avx2 output, width {h}");
                }
                #[cfg(target_arch = "x86_64")]
                if avx512 {
                    got.fill(0);
                    unsafe { x86::apply_avx512(&mut got, &src, &table, &adds, &subs) };
                    assert_eq!(got, want, "avx512 apply, width {h}");
                    assert_eq!(unsafe { x86::screlu_dot_avx512(&src, &w, qa) }, dot, "avx512 output, width {h}");
                }
            }
        }
    }

    #[test]
    fn incremental_matches_refresh() {
        crate::bitboard::init();
        let net = SmallNet::from_bytes(&random_net(64)).unwrap();
        let mut inc = SmallState::new(&net, 300);
        let mut fresh = SmallState::new(&net, 2);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut values = std::collections::HashSet::new();
        for _ in 0..20 {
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
                    fresh.reset();
                    let b = fresh.evaluate(&net, &stack[ply + 1..], 0);
                    assert_eq!(a, b, "{}", stack[ply + 1].to_fen());
                    values.insert(a);
                }
            }
        }
        assert!(values.len() > 100, "evaluations should vary");
    }

    #[test]
    fn rejects_bad_files() {
        assert!(SmallNet::from_bytes(b"ESPRNET1").is_err());
        assert!(SmallNet::from_bytes(&random_net(16)[..2000]).is_err());
        assert!(!SmallNet::is_small_file(b"not a net"));
    }
}
