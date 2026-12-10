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
//! "ESPRBKT2" adds threat inputs (see MAGIC_THREATS). "ESPRBKT3" and
//! "ESPRBKT4" are "ESPRBKT1" and "ESPRBKT2" with layer 2 reading 2 * L2 inputs:
//! each layer 1 output squared clipped, then each clipped (no square), so its
//! rows are 2 * L2 long.
//!
//! "ESPRBKT5" is "ESPRBKT4" with any of three additions. After the king
//! buckets comes a u32 saying which, and the rest of the file is as before
//! but for what each changes:
//!
//!   bit 0  pawn-pair inputs (threats.rs): `threats::PAIRS` more rows of HL i8
//!          weights after the threat inputs'
//!   bit 1  a wide output layer: layer 3's rows are 2 * L2 + 2 * L3 long, for
//!          layer 2's inputs (layer 1 squared clipped, then clipped) and then
//!          layer 2's outputs squared clipped, then clipped; and layer 1's
//!          last two sums are added to the output, the second negated
//!   bit 2  heads by material: OUTPUT_BUCKETS in the header is the number of
//!          sets of later layers (up to 192), and 192 bytes after the u32 give
//!          the set each kind of position uses (`threats::raw_head`)
//!
//! The network's output times SCALE is the evaluation in centipawns.
//!
//! Accumulators are kept per search ply and brought up to date lazily, like
//! `small.rs`. When a king move changes its side's bucket or mirroring, that
//! perspective is rebuilt from a per-bucket cache of the last accumulator seen
//! there, which only needs the pieces that moved since.

use crate::bitboard::popcount;
use crate::nnue::{IdxList, MAX_THREATS, THREAT_DIMS, ThreatLuts, build_luts, gen_threats, threat_changes_inc, threat_changes_move};
use crate::position::*;
use crate::simd::{self, Level};
use crate::threats;

pub const MAGIC: &[u8; 8] = b"ESPRBKT1";
/// The same file with threat inputs: `threats::COUNT` rows of HL i8 weights
/// (scaled by Q0 like the feature weights) follow the feature biases.
pub const MAGIC_THREATS: &[u8; 8] = b"ESPRBKT2";
/// The two above with layer 2 reading both activations of layer 1.
pub const MAGIC_DUAL: &[u8; 8] = b"ESPRBKT3";
pub const MAGIC_DUAL_THREATS: &[u8; 8] = b"ESPRBKT4";
/// "ESPRBKT4" with pawn-pair inputs, a wide output layer or heads by material.
pub const MAGIC_NEXT: &[u8; 8] = b"ESPRBKT5";
const L2: usize = 16;
const L3: usize = 32;
/// Sets of later layers when they are chosen by piece count.
const OUTPUT_BUCKETS: usize = 8;
/// Layer 3's inputs in a wide network.
const L3_WIDE: usize = 2 * L2 + 2 * L3;
/// Most rows of the threat table one list can name: every threat and every
/// pawn pair (120, all sixteen pawns within a file of each other) at once.
const MAX_ROWS: usize = MAX_THREATS + 128;
const HEADER: usize = 8 + 4 * 7 + 32;
/// Internal score units per pawn (search::NORMALIZE_PAWN), over centipawns.
const INTERNAL_PER_100CP: f32 = 290.0;
/// Pairwise products of two clipped activations (each up to Q0 <= 255) are
/// shifted right by this into the first layer's byte inputs (at most 127), as
/// the embedded network does.
const PRODUCT_SHIFT: u32 = 9;

/// `i16` feature-weight table backed by 2 MB huge pages on Linux/Windows when
/// available, avoiding 4 KB TLB misses across the ~15 MB table.
struct FtWeights {
    ptr: *const i16,
    len: usize,
    _large: Option<crate::mem::LargeAlloc>,
    _vec: Option<Vec<i16>>,
}

unsafe impl Send for FtWeights {}
unsafe impl Sync for FtWeights {}

impl FtWeights {
    fn from_bytes(raw: &[u8]) -> FtWeights {
        let len = raw.len() / 2;
        if crate::mem::ENABLED && raw.len() >= 1024 * 1024 {
            if let Some(large) = crate::mem::LargeAlloc::new(raw.len()) {
                let ptr = large.as_ptr() as *mut i16;
                // SAFETY: `large` holds at least `raw.len()` bytes aligned to 2 MB.
                #[cfg(target_endian = "little")]
                unsafe {
                    core::ptr::copy_nonoverlapping(raw.as_ptr(), ptr as *mut u8, len * 2);
                }
                #[cfg(target_endian = "big")]
                unsafe {
                    for (i, c) in raw.chunks_exact(2).enumerate() {
                        *ptr.add(i) = i16::from_le_bytes([c[0], c[1]]);
                    }
                }
                return FtWeights { ptr, len, _large: Some(large), _vec: None };
            }
        }
        let v: Vec<i16> = raw.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        let ptr = v.as_ptr();
        FtWeights { ptr, len: v.len(), _large: None, _vec: Some(v) }
    }
}

impl std::ops::Deref for FtWeights {
    type Target = [i16];
    #[inline(always)]
    fn deref(&self) -> &[i16] {
        // SAFETY: `ptr` points to `len` initialized `i16` elements for the life of `self`.
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }
}

/// The threat weights, in large pages where the OS gives them: at about 60 MB
/// read a row here and a row there, they gain more from it than any other table.
struct ThreatWeights {
    ptr: *const i8,
    len: usize,
    _large: Option<crate::mem::LargeAlloc>,
    _vec: Vec<i8>,
}

unsafe impl Send for ThreatWeights {}
unsafe impl Sync for ThreatWeights {}

impl ThreatWeights {
    fn from_bytes(raw: &[u8]) -> ThreatWeights {
        if crate::mem::ENABLED && raw.len() >= 1024 * 1024 {
            if let Some(large) = crate::mem::LargeAlloc::new(raw.len()) {
                // SAFETY: `large` holds at least `raw.len()` bytes and is new.
                unsafe { core::ptr::copy_nonoverlapping(raw.as_ptr(), large.as_ptr(), raw.len()) };
                return ThreatWeights { ptr: large.as_ptr() as *const i8, len: raw.len(), _large: Some(large), _vec: Vec::new() };
            }
        }
        let v: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
        ThreatWeights { ptr: v.as_ptr(), len: v.len(), _large: None, _vec: v }
    }
}

impl std::ops::Deref for ThreatWeights {
    type Target = [i8];
    #[inline(always)]
    fn deref(&self) -> &[i8] {
        // SAFETY: `ptr` points to `len` initialized bytes for the life of `self`.
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }
}

pub struct BucketNet {
    hl: usize,
    q0: i32,
    input_buckets: usize,
    /// King bucket by square, the square seen from the perspective.
    bucket: [u8; 64],
    /// `768 * input_buckets` rows of `hl`.
    ft_w: FtWeights,
    ft_b: Vec<i16>,
    /// Threat input weights, `threats::COUNT` rows of `hl`; empty for a network
    /// without threat inputs.
    thr_w: ThreatWeights,
    luts: Box<ThreatLuts>,
    /// Layer 1 weights by group of four inputs: `[output bucket][group][L2][4]`,
    /// so each nonzero group adds one 64-byte block to the bucket's 16 sums.
    l1_g: Vec<i8>,
    l1_b: Vec<f32>,
    /// Per row: converts a layer 1 integer sum to the float the trainer computes.
    l1_mul: Vec<f32>,
    /// Layer 2 reads `2 * L2` inputs: layer 1's outputs squared clipped,
    /// then clipped.
    dual: bool,
    /// Pawn-pair inputs: their rows follow the threat inputs' in `thr_w`.
    pairs: bool,
    /// Layer 3 reads both hidden layers (`L3_WIDE` inputs), and layer 1's
    /// last two sums go straight to the output.
    wide: bool,
    /// Sets of later layers ("output buckets"), and whether a position's is
    /// chosen by its material through `head_of` or by its piece count.
    heads: usize,
    material: bool,
    head_of: [u8; threats::RAW_HEADS],
    /// Where the weights begin in the file.
    body_at: usize,
    /// Layer 2 weights by input: `[output bucket][L2 or 2 * L2][L3]`.
    l2_t: Vec<f32>,
    l2_b: Vec<f32>,
    l3_w: Vec<f32>,
    l3_b: Vec<f32>,
    /// Network output to internal score units.
    out_mul: f32,
}

impl BucketNet {
    pub fn is_bucketed_file(data: &[u8]) -> bool {
        data.len() >= 8 && [MAGIC, MAGIC_THREATS, MAGIC_DUAL, MAGIC_DUAL_THREATS, MAGIC_NEXT].iter().any(|m| &data[..8] == *m)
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
        let magic = &data[..8];
        let next = magic == MAGIC_NEXT;
        let mut body_at = HEADER;
        let (mut pairs, mut wide, mut material) = (false, false, false);
        let mut head_of = [0u8; threats::RAW_HEADS];
        if next {
            if data.len() < HEADER + 4 + threats::RAW_HEADS {
                return Err("bucketed network file too short".into());
            }
            let flags = u32_at(HEADER);
            if flags == 0 || flags > 7 {
                return Err(format!("bucketed network: additions {flags:#x} this build does not know"));
            }
            (pairs, wide, material) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
            body_at += 4;
            if material {
                head_of.copy_from_slice(&data[body_at..body_at + threats::RAW_HEADS]);
                body_at += threats::RAW_HEADS;
                if ob == 0 || ob > threats::RAW_HEADS || head_of.iter().any(|&h| h as usize >= ob) {
                    return Err("bucketed network: bad table of heads".into());
                }
            }
        }
        if l2 != L2 || l3 != L3 || (!material && ob != OUTPUT_BUCKETS) {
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
        let threat_rows = if next || magic == MAGIC_THREATS || magic == MAGIC_DUAL_THREATS {
            threats::COUNT + if pairs { threats::PAIRS } else { 0 }
        } else {
            0
        };
        let dual = next || magic == MAGIC_DUAL || magic == MAGIC_DUAL_THREATS;
        let n2 = if dual { 2 * L2 } else { L2 };
        let n3 = if wide { L3_WIDE } else { L3 };
        let need = body_at
            + 2 * (768 * ib * hl + hl)
            + threat_rows * hl
            + ob * L2 * hl
            + 4 * (ob * L2 + ob * L2 + ob * L3 * n2 + ob * L3 + ob * n3 + ob);
        if data.len() < need {
            return Err(format!("bucketed network file too short: {} bytes, need {need}", data.len()));
        }
        let mut at = body_at;
        let mut take = |n: usize| {
            let s = &data[at..at + n];
            at += n;
            s
        };
        let i16s = |s: &[u8]| s.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect::<Vec<_>>();
        let f32s = |s: &[u8]| s.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>();
        let ft_w = FtWeights::from_bytes(take(2 * 768 * ib * hl));
        let ft_b = i16s(take(2 * hl));
        let thr_w = ThreatWeights::from_bytes(take(threat_rows * hl));
        let l1_w: Vec<i8> = take(ob * L2 * hl).iter().map(|&b| b as i8).collect();
        let mut l1_g = vec![0i8; ob * hl * L2];
        for b in 0..ob {
            for j in 0..L2 {
                for i in 0..hl {
                    l1_g[b * hl * L2 + (i / 4) * 4 * L2 + j * 4 + i % 4] = l1_w[(b * L2 + j) * hl + i];
                }
            }
        }
        let l1_step = f32s(take(4 * ob * L2));
        let l1_b = f32s(take(4 * ob * L2));
        let l2_w = f32s(take(4 * ob * L3 * n2));
        let mut l2_t = vec![0f32; ob * L3 * n2];
        for b in 0..ob {
            for k in 0..L3 {
                for j in 0..n2 {
                    l2_t[(b * n2 + j) * L3 + k] = l2_w[(b * L3 + k) * n2 + j];
                }
            }
        }
        let l2_b = f32s(take(4 * ob * L3));
        let l3_w = f32s(take(4 * ob * n3));
        let l3_b = f32s(take(4 * ob));
        let product_scale = (q0 * q0) as f32 / (1u32 << PRODUCT_SHIFT) as f32;
        Ok(BucketNet {
            hl,
            q0: q0 as i32,
            input_buckets: ib,
            bucket,
            ft_w,
            ft_b,
            thr_w,
            luts: build_luts(),
            l1_g,
            l1_b,
            l1_mul: l1_step.iter().map(|s| s / product_scale).collect(),
            dual,
            pairs,
            wide,
            heads: ob,
            material,
            head_of,
            body_at,
            l2_t,
            l2_b,
            l3_w,
            l3_b,
            out_mul: scale as f32 * INTERNAL_PER_100CP / 100.0,
        })
    }

    pub fn description(&self) -> String {
        let mut threats = if self.thr_w.is_empty() { String::new() } else { format!(" + {} threats", threats::COUNT) };
        if self.pairs {
            threats += &format!(" + {} pawn pairs", threats::PAIRS);
        }
        let pages = if self.ft_w._large.is_some() || self.thr_w._large.is_some() { ", in large pages" } else { "" };
        let l1 = if self.dual { format!("{L2} (x2: squared and plain)") } else { format!("{L2}") };
        let out = if self.wide { "1 (reading both layers)" } else { "1" };
        let heads = if self.material { format!("{} heads by material", self.heads) } else { format!("{} output buckets", self.heads) };
        format!(
            "bucketed network, (768x{}{threats} -> {})x2 -> {l1} -> {L3} -> {out}, {heads}{pages}",
            self.input_buckets, self.hl
        )
    }

    /// The set of later layers that evaluates `pos`.
    #[inline(always)]
    fn head(&self, pos: &Position) -> usize {
        let pieces = popcount(pos.by_color[0] | pos.by_color[1]) as u32;
        if !self.material {
            return (pieces as usize - 2) / 4;
        }
        let queen = |c: usize| pos.by_color[c] & pos.by_type[QUEEN] != 0;
        let officers = |c: usize| popcount(pos.by_color[c] & !(pos.by_type[PAWN] | pos.by_type[KING])) as u32;
        let raw = threats::raw_head(pieces, [queen(pos.stm), queen(pos.stm ^ 1)], pos.by_type[PAWN], officers(0).max(officers(1)));
        self.head_of[raw] as usize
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

/// `dst = src + rows(adds) - rows(subs)` in one pass (SIMD where the CPU has it).
#[inline(always)]
fn apply(dst: &mut [i16], src: &[i16], net: &BucketNet, adds: &[usize], subs: &[usize]) {
    crate::small::apply(dst, src, &net.ft_w, adds, subs);
}

// ---------------------------------------------------------------------------
// Threat inputs (see threats.rs for what they are and how they are numbered).
//
// They are the embedded network's threat inputs, so its code (nnue.rs) is used
// to find them: every threat of a position, or the ones a move ends and starts,
// each as one number on the real board that both perspectives turn into their
// own input. threats.rs numbers them again on its own, for the trainer; the
// tests here hold the two to the same answer.
// ---------------------------------------------------------------------------

const _: () = assert!(threats::COUNT == THREAT_DIMS);
// Rows of the threat table are named by u16, pawn pairs included.
const _: () = assert!(threats::COUNT + threats::PAIRS <= 1 << 16);

/// The inputs for `persp` (king key `key`) of the threats `list`, less the ones
/// that do not count; returns how many.
#[inline(always)]
fn threat_rows(luts: &ThreatLuts, list: &[u32], persp: usize, key: usize, rows: &mut [u16; MAX_ROWS]) -> usize {
    let orient = (56 * persp) ^ if key & 1 != 0 { 7 } else { 0 };
    let mut n = 0;
    for &t in list.iter().take(MAX_THREATS) {
        let i = luts.threat_index(t, persp, orient) as usize;
        // SAFETY: `n < MAX_THREATS` because we take at most `MAX_THREATS` items.
        unsafe { *rows.get_unchecked_mut(n) = i as u16 };
        n += (i < THREAT_DIMS) as usize;
    }
    n
}

/// Appends to `rows` (`n` of them so far) the pawn-pair inputs for `persp`
/// (king key `key`) of every pair with at least one pawn in `updated`, among
/// the `white` and `black` pawns: rows of the threat table, after the threats'.
#[inline(always)]
fn pair_rows(persp: usize, key: usize, updated: u64, white: u64, black: u64, rows: &mut [u16; MAX_ROWS], n: &mut usize) {
    const FILE_A: u64 = 0x0101_0101_0101_0101;
    let orient = (56 * persp) ^ if key & 1 != 0 { 7 } else { 0 };
    // A pawn's number: its square from `persp` less 8, enemy pawns after own.
    let id = |sq: usize| 48 * (((black >> sq) & 1) as usize ^ persp) + (sq ^ orient) - 8;
    let unchanged = (white | black) & !updated;
    let mut u = updated;
    while u != 0 {
        let a = u.trailing_zeros() as usize;
        u &= u - 1;
        let file = FILE_A << (a & 7);
        let near = file | ((file & !(FILE_A << 7)) << 1) | ((file & !FILE_A) >> 1);
        // Each pair once: partners not updated, and updated ones not yet done.
        let mut partners = near & (unchanged | u);
        let ia = id(a);
        while partners != 0 {
            let b = partners.trailing_zeros() as usize;
            partners &= partners - 1;
            if *n < MAX_ROWS {
                rows[*n] = (THREAT_DIMS + threats::pair_index(ia, id(b))) as u16;
                *n += 1;
            }
        }
    }
}

/// Each colour's pawns.
#[inline(always)]
fn pawns(pos: &Position) -> [u64; 2] {
    [pos.by_color[0] & pos.by_type[PAWN], pos.by_color[1] & pos.by_type[PAWN]]
}

/// The threat rows one step adds and removes for one perspective.
/// Stored as `u16` (`THREAT_DIMS = 59,808 < 65,536`) to keep the working set 4x smaller.
struct ThreatStep {
    a: [u16; MAX_ROWS],
    s: [u16; MAX_ROWS],
    na: usize,
    ns: usize,
}

impl ThreatStep {
    fn new() -> ThreatStep {
        ThreatStep { a: [0; MAX_ROWS], s: [0; MAX_ROWS], na: 0, ns: 0 }
    }

    /// Adds the pawn-pair rows that pawns changing from `was` to `now` start
    /// and end.
    #[inline(always)]
    fn pair_step(&mut self, persp: usize, key: usize, was: [u64; 2], now: [u64; 2]) {
        if was == now {
            return;
        }
        pair_rows(persp, key, (now[0] & !was[0]) | (now[1] & !was[1]), now[0], now[1], &mut self.a, &mut self.na);
        pair_rows(persp, key, (was[0] & !now[0]) | (was[1] & !now[1]), was[0], was[1], &mut self.s, &mut self.ns);
    }
    #[inline(always)]
    fn adds(&self) -> &[u16] {
        &self.a[..self.na]
    }
    #[inline(always)]
    fn subs(&self) -> &[u16] {
        &self.s[..self.ns]
    }
}

/// Prefetch one 128-byte tile of a threat weight row into L1d (1 Apple Silicon
/// cache line, 2 cache lines on 64-byte CPUs). Remaining tiles are prefetched
/// one tile ahead inside the SIMD kernels so bulk threat lists don't overflow LFBs.
#[inline(always)]
fn prefetch_threat_tile_l1(p: *const i8) {
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, preserves_flags, readonly));
    }
    #[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
    unsafe {
        std::arch::asm!(
            "prfm pldl1keep, [{p}]",
            "prfm pldl1keep, [{p}, #64]",
            p = in(reg) p,
            options(nostack, preserves_flags, readonly),
        );
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        _mm_prefetch::<_MM_HINT_T0>(p);
        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(64));
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}

/// Prefetch one 128-byte tile of a threat weight row into L2 (for bulk refreshes).
#[inline(always)]
fn prefetch_threat_tile_l2(p: *const i8) {
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
    unsafe {
        std::arch::asm!("prfm pldl2keep, [{p}]", p = in(reg) p, options(nostack, preserves_flags, readonly));
    }
    #[cfg(all(target_arch = "aarch64", not(target_vendor = "apple")))]
    unsafe {
        std::arch::asm!(
            "prfm pldl2keep, [{p}]",
            "prfm pldl2keep, [{p}, #64]",
            p = in(reg) p,
            options(nostack, preserves_flags, readonly),
        );
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T1, _mm_prefetch};
        _mm_prefetch::<_MM_HINT_T1>(p);
        _mm_prefetch::<_MM_HINT_T1>(p.wrapping_add(64));
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}

/// As in `nnue.rs`: x86_64 prefetches tile-ahead inside the SIMD kernels to
/// avoid overflowing LFBs; Apple Silicon / aarch64 prefetches whole rows upfront
/// so all cache lines stream in parallel across perspectives.
const TILE_AHEAD_PREFETCH: bool = cfg!(target_arch = "x86_64");

/// Prefetch a threat weight row into L1d (tile 0 on x86_64, whole row on aarch64).
#[inline(always)]
fn prefetch_threat_row(p: *const i8, hl: usize) {
    let tiles = if TILE_AHEAD_PREFETCH { 1 } else { hl / 128 };
    for k in 0..tiles {
        prefetch_threat_tile_l1(p.wrapping_add(k * 128));
    }
}

/// Prefetch a threat weight row into L2 (used for bulk refreshes).
#[inline(always)]
#[cfg(target_arch = "aarch64")]
fn prefetch_threat_row_l2(p: *const i8, hl: usize) {
    let tiles = if TILE_AHEAD_PREFETCH { 1 } else { hl / 128 };
    for k in 0..tiles {
        prefetch_threat_tile_l2(p.wrapping_add(k * 128));
    }
}

/// Prefetch a piece weight row (`hl` `i16`s) into L1d (first 256B on x86_64,
/// whole row on aarch64).
#[inline(always)]
fn prefetch_ft_row(p: *const i16, hl: usize) {
    if TILE_AHEAD_PREFETCH {
        crate::small::prefetch_row_head(p);
    } else {
        for off in (0..hl).step_by(128) {
            crate::small::prefetch_row_head(p.wrapping_add(off));
        }
    }
}

/// One step of an accumulator with threat inputs, in one pass:
/// `dst = src + rows(adds) - rows(subs)` of the piece weights
/// `+ rows(t_adds) - rows(t_subs)` of the threat weights.
#[inline(always)]
fn apply_step(dst: &mut [i16], src: &[i16], net: &BucketNet, adds: &[usize], subs: &[usize], t_adds: &[u16], t_subs: &[u16]) {
    #[cfg(target_arch = "x86_64")]
    match simd::level() {
        Level::Avx512 | Level::Avx512Vnni if dst.len().is_multiple_of(512) => {
            return unsafe { x86::step_avx512(dst, src, &net.ft_w, adds, subs, &net.thr_w, t_adds, t_subs) };
        }
        Level::Avx2 | Level::Avx2Vnni | Level::Avx512 | Level::Avx512Vnni if dst.len().is_multiple_of(128) => {
            return unsafe { x86::step_avx2(dst, src, &net.ft_w, adds, subs, &net.thr_w, t_adds, t_subs) };
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(simd::level(), Level::Neon | Level::NeonDot) && dst.len().is_multiple_of(128) {
        return unsafe { arm::step_neon(dst, src, &net.ft_w, adds, subs, &net.thr_w, t_adds, t_subs) };
    }
    apply(dst, src, net, adds, subs);
    apply_threats(dst, &net.thr_w, t_adds, t_subs);
}

/// One-pass hybrid step for same-wing king bucket changes:
/// `dst = src - sub_acc + add_acc + rows(t_adds) - rows(t_subs)` of the threat weights,
/// avoiding a full threat refresh when only the piece-square bucket changed.
#[inline(always)]
fn apply_step_delta(
    dst: &mut [i16],
    src: &[i16],
    sub_acc: &[i16],
    add_acc: &[i16],
    w: &[i8],
    t_adds: &[u16],
    t_subs: &[u16],
) {
    #[cfg(target_arch = "x86_64")]
    match simd::level() {
        Level::Avx512 | Level::Avx512Vnni if dst.len().is_multiple_of(512) => {
            return unsafe { x86::step_delta_avx512(dst, src, sub_acc, add_acc, w, t_adds, t_subs) };
        }
        Level::Avx2 | Level::Avx2Vnni | Level::Avx512 | Level::Avx512Vnni if dst.len().is_multiple_of(128) => {
            return unsafe { x86::step_delta_avx2(dst, src, sub_acc, add_acc, w, t_adds, t_subs) };
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(simd::level(), Level::Neon | Level::NeonDot) && dst.len().is_multiple_of(128) {
        return unsafe { arm::step_delta_neon(dst, src, sub_acc, add_acc, w, t_adds, t_subs) };
    }
    for i in 0..dst.len() {
        dst[i] = src[i].wrapping_sub(sub_acc[i]).wrapping_add(add_acc[i]);
    }
    apply_threats(dst, w, t_adds, t_subs);
}

/// Fused refresh pass: updates `thr` (`(if zero { 0 } else { thr }) + adds - subs`)
/// and adds the updated `thr` into `dst` in one pass over memory.
#[inline(always)]
fn apply_threats_refresh(dst: &mut [i16], thr: &mut [i16], w: &[i8], adds: &[u16], subs: &[u16], zero: bool) {
    #[cfg(target_arch = "x86_64")]
    match simd::level() {
        Level::Avx512 | Level::Avx512Vnni if dst.len().is_multiple_of(512) => {
            return unsafe {
                if zero {
                    x86::threats_refresh_avx512::<true>(dst, thr, w, adds, subs)
                } else {
                    x86::threats_refresh_avx512::<false>(dst, thr, w, adds, subs)
                }
            };
        }
        Level::Avx2 | Level::Avx2Vnni | Level::Avx512 | Level::Avx512Vnni if dst.len().is_multiple_of(128) => {
            return unsafe {
                if zero {
                    x86::threats_refresh_avx2::<true>(dst, thr, w, adds, subs)
                } else {
                    x86::threats_refresh_avx2::<false>(dst, thr, w, adds, subs)
                }
            };
        }
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(simd::level(), Level::Neon | Level::NeonDot) && dst.len().is_multiple_of(128) {
        return unsafe {
            if zero {
                arm::threats_refresh_neon::<true>(dst, thr, w, adds, subs)
            } else {
                arm::threats_refresh_neon::<false>(dst, thr, w, adds, subs)
            }
        };
    }
    if zero {
        thr.fill(0);
    }
    apply_threats(thr, w, adds, subs);
    add_acc(dst, thr);
}

/// `acc += other`.
#[inline(always)]
fn add_acc(acc: &mut [i16], other: &[i16]) {
    #[cfg(target_arch = "x86_64")]
    match simd::level() {
        Level::Avx512 | Level::Avx512Vnni => return unsafe { x86::add_acc_avx512(acc, other) },
        Level::Avx2 | Level::Avx2Vnni => return unsafe { x86::add_acc_avx2(acc, other) },
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(simd::level(), Level::Neon | Level::NeonDot) && acc.len().is_multiple_of(8) {
        return unsafe { arm::add_acc_neon(acc, other) };
    }
    for (a, &x) in acc.iter_mut().zip(other) {
        *a += x;
    }
}

/// `acc += rows(adds) - rows(subs)` of the threat weights `w` (rows of
/// `acc.len()` i8), in one pass.
#[inline(always)]
fn apply_threats(acc: &mut [i16], w: &[i8], adds: &[u16], subs: &[u16]) {
    #[cfg(target_arch = "x86_64")]
    match simd::level() {
        Level::Avx512 | Level::Avx512Vnni => return unsafe { x86::threats_avx512(acc, w, adds, subs) },
        Level::Avx2 | Level::Avx2Vnni => return unsafe { x86::threats_avx2(acc, w, adds, subs) },
        _ => {}
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(simd::level(), Level::Neon | Level::NeonDot) && acc.len().is_multiple_of(128) {
        return unsafe { arm::threats_neon(acc, w, adds, subs) };
    }
    apply_threats_scalar(acc, w, adds, subs)
}

fn apply_threats_scalar(acc: &mut [i16], w: &[i8], adds: &[u16], subs: &[u16]) {
    let hl = acc.len();
    for &r in adds {
        let r = r as usize;
        for (a, &x) in acc.iter_mut().zip(&w[r * hl..(r + 1) * hl]) {
            *a += x as i16;
        }
    }
    for &r in subs {
        let r = r as usize;
        for (a, &x) in acc.iter_mut().zip(&w[r * hl..(r + 1) * hl]) {
            *a -= x as i16;
        }
    }
}

/// For each 8-bit mask, the positions of its set bits, in order.
#[repr(align(16))]
struct NnzTable([[u16; 8]; 256]);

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

/// Appends `base + b` for each set bit `b` of the 8-bit `m`. Writes 8 entries
/// whatever `m` is; the list has room past its end for that.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
#[inline(always)]
fn push_nnz(nnz: &mut [u16], n: &mut usize, m: usize, base: usize) {
    let t = &NNZ_TABLE.0[m];
    let dst = &mut nnz[*n..*n + 8];
    for k in 0..8 {
        dst[k] = t[k] + base as u16;
    }
    *n += m.count_ones() as usize;
}

// ---------------------------------------------------------------------------
// Kernels. Like the embedded network: the first layer's inputs are bytes
// (0..=127), visited in groups of four, and a group whose four bytes are all
// zero is skipped. Every path gives exactly the same result: integer sums are
// exact, and the float layers add in one fixed order.
// ---------------------------------------------------------------------------

/// Layer 1 inputs from the two accumulators (side to move first): the clipped
/// halves multiplied pairwise, `(a * b) >> 9`, as bytes; and the groups of four
/// inputs that are not all zero. Returns how many groups there are.
fn activate(us: &[i16], them: &[i16], q0: i32, x: &mut [u8], nnz: &mut [u16]) -> usize {
    debug_assert!(us.len() == them.len() && us.len() % 64 == 0 && x.len() >= us.len() && nnz.len() >= us.len() / 4 + 8);
    match simd::level() {
        // SAFETY: `level()` only reports a path this CPU can run; the lengths
        // are as asserted above (`hl` is a multiple of 64).
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 | Level::Avx512Vnni if us.len() % 128 == 0 => unsafe { x86::activate_avx512(us, them, q0, x, nnz) },
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 | Level::Avx2Vnni | Level::Avx512 | Level::Avx512Vnni => unsafe { x86::activate_avx2(us, them, q0, x, nnz) },
        #[cfg(target_arch = "aarch64")]
        Level::Neon | Level::NeonDot => unsafe { arm::activate_neon(us, them, q0, x, nnz) },
        _ => activate_scalar(us, them, q0, x, nnz),
    }
}

fn activate_scalar(us: &[i16], them: &[i16], q0: i32, x: &mut [u8], nnz: &mut [u16]) -> usize {
    let half = us.len() / 2;
    for (h, acc) in [us, them].into_iter().enumerate() {
        let (a, b) = acc.split_at(half);
        for (k, (&a, &b)) in a.iter().zip(b).enumerate() {
            x[h * half + k] = (((a as i32).clamp(0, q0) * (b as i32).clamp(0, q0)) >> PRODUCT_SHIFT) as u8;
        }
    }
    let mut n = 0;
    for (g, q) in x[..us.len()].chunks_exact(4).enumerate() {
        if q != [0; 4] {
            nnz[n] = g as u16;
            n += 1;
        }
    }
    n
}

/// Layer 1 sums of one output bucket over the nonzero groups; `w` is the
/// bucket's weights by group, `[group][L2][4]`.
fn layer1(x: &[u8], nnz: &[u16], w: &[i8], out: &mut [i32; L2]) {
    debug_assert!(nnz.iter().all(|&g| 4 * (g as usize) < x.len()) && w.len() >= x.len() * L2);
    match simd::level() {
        // SAFETY: as in `activate`; every group in `nnz` is below `x.len() / 4`,
        // and `w` holds `x.len() * L2` weights.
        #[cfg(target_arch = "x86_64")]
        Level::Avx512Vnni => unsafe { x86::layer1_avx512_vnni(x, nnz, w, out) },
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 => unsafe { x86::layer1_avx512(x, nnz, w, out) },
        #[cfg(target_arch = "x86_64")]
        Level::Avx2Vnni => unsafe { x86::layer1_avx2_vnni(x, nnz, w, out) },
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 => unsafe { x86::layer1_avx2(x, nnz, w, out) },
        #[cfg(target_arch = "aarch64")]
        Level::NeonDot => unsafe { arm::layer1_neon_dot(x, nnz, w, out) },
        #[cfg(target_arch = "aarch64")]
        Level::Neon => unsafe { arm::layer1_neon(x, nnz, w, out) },
        _ => layer1_scalar(x, nnz, w, out),
    }
}

fn layer1_scalar(x: &[u8], nnz: &[u16], w: &[i8], out: &mut [i32; L2]) {
    *out = [0; L2];
    for &g in nnz {
        let g = g as usize;
        let (xs, ws) = (&x[4 * g..4 * g + 4], &w[g * 4 * L2..(g + 1) * 4 * L2]);
        for (o, wj) in out.iter_mut().zip(ws.chunks_exact(4)) {
            *o += (0..4).map(|t| xs[t] as i32 * wj[t] as i32).sum::<i32>();
        }
    }
}

/// Layer 2's input count: `L2`, or `2 * L2` for a `DUAL` network.
const fn l2_inputs(dual: bool) -> usize {
    if dual { 2 * L2 } else { L2 }
}

/// Layers 2 and 3 of one output bucket from the layer 1 sums. `w2` is layer 2
/// by input, `[l2_inputs(DUAL)][L3]`; with `DUAL` its inputs are the `L2`
/// squared clipped outputs of layer 1 and then the same clipped. Each layer 2
/// output adds its inputs in order; layer 3 adds in eight lanes (lane `l`
/// takes inputs `l, l + 8, ...`) and then the lanes pairwise. The SIMD path
/// adds in exactly this order. Layer 3's inputs are layer 2's outputs squared
/// clipped; with `WIDE` (which needs `DUAL`) they are layer 2's inputs, then
/// those, then layer 2's outputs clipped, `L3_WIDE` in all, and layer 1's
/// last two sums are added at the end, the second negated.
#[inline]
fn tail<const DUAL: bool, const WIDE: bool>(
    sums: &[i32; L2],
    mul: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    w3: &[f32],
    b3: f32,
) -> f32 {
    debug_assert!(
        mul.len() >= L2
            && b1.len() >= L2
            && w2.len() >= l2_inputs(DUAL) * L3
            && b2.len() >= L3
            && w3.len() >= if WIDE { L3_WIDE } else { L3 }
            && (DUAL || !WIDE)
    );
    match simd::level() {
        // SAFETY: AVX2 is present on these paths; the slices are as asserted.
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 | Level::Avx2Vnni | Level::Avx512 | Level::Avx512Vnni => unsafe {
            x86::tail_avx2::<DUAL, WIDE>(sums, mul, b1, w2, b2, w3, b3)
        },
        // SAFETY: NEON is present on these paths; the slices are as asserted.
        #[cfg(target_arch = "aarch64")]
        Level::Neon | Level::NeonDot => unsafe { arm::tail_neon::<DUAL, WIDE>(sums, mul, b1, w2, b2, w3, b3) },
        _ => tail_scalar::<DUAL, WIDE>(sums, mul, b1, w2, b2, w3, b3),
    }
}

fn tail_scalar<const DUAL: bool, const WIDE: bool>(
    sums: &[i32; L2],
    mul: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    w3: &[f32],
    b3: f32,
) -> f32 {
    let mut h1 = [0f32; 2 * L2];
    let mut raw = [0f32; L2];
    for j in 0..L2 {
        raw[j] = sums[j] as f32 * mul[j] + b1[j];
        let v = raw[j].clamp(0.0, 1.0);
        h1[j] = v * v;
        if DUAL {
            h1[L2 + j] = v;
        }
    }
    // Layer 3's inputs.
    let mut z = [0f32; L3_WIDE];
    let (at, n3) = if WIDE { (2 * L2, L3_WIDE) } else { (0, L3) };
    if WIDE {
        z[..2 * L2].copy_from_slice(&h1);
    }
    for k in 0..L3 {
        let mut s = h1[0] * w2[k];
        for j in 1..l2_inputs(DUAL) {
            s = s + h1[j] * w2[j * L3 + k];
        }
        let v = (s + b2[k]).clamp(0.0, 1.0);
        z[at + k] = v * v;
        if WIDE {
            z[at + L3 + k] = v;
        }
    }
    let mut lane = [0f32; 8];
    for (l, p) in lane.iter_mut().enumerate() {
        *p = z[l] * w3[l];
        for r in 1..n3 / 8 {
            *p = *p + z[8 * r + l] * w3[8 * r + l];
        }
    }
    let q = [lane[0] + lane[4], lane[1] + lane[5], lane[2] + lane[6], lane[3] + lane[7]];
    let out = ((q[0] + q[2]) + (q[1] + q[3])) + b3;
    if WIDE { out + (raw[L2 - 2] - raw[L2 - 1]) } else { out }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{L2, L3, L3_WIDE, MAX_ROWS, prefetch_threat_tile_l1, prefetch_threat_tile_l2, push_nnz};
    use std::arch::x86_64::*;

    /// `dst = src + rows(adds) - rows(subs)` of `ft` `+ rows(t_adds) -
    /// rows(t_subs)` of `w`; the length is a multiple of 512 (16 ZMM regs).
    #[target_feature(enable = "avx512f,avx512bw")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn step_avx512(dst: &mut [i16], src: &[i16], ft: &[i16], adds: &[usize], subs: &[usize], w: &[i8], t_adds: &[u16], t_subs: &[u16]) {
        unsafe {
            const REGS: usize = 16;
            const TILE: usize = REGS * 32;
            let hl = dst.len();
            debug_assert!(src.len() == hl && hl.is_multiple_of(TILE));
            let mut ta = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
            let mut ts = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
            let wp = w.as_ptr();
            for (d, &r) in ta.iter_mut().zip(t_adds) {
                d.write(wp.add(r as usize * hl));
            }
            for (d, &r) in ts.iter_mut().zip(t_subs) {
                d.write(wp.add(r as usize * hl));
            }
            let ta = std::slice::from_raw_parts(ta.as_ptr() as *const *const i8, t_adds.len());
            let ts = std::slice::from_raw_parts(ts.as_ptr() as *const *const i8, t_subs.len());
            let ftp = ft.as_ptr();
            for done in (0..hl).step_by(TILE) {
                let mut v = [_mm512_setzero_si512(); REGS];
                let sp = src.as_ptr().add(done);
                for (k, v) in v.iter_mut().enumerate() {
                    *v = _mm512_loadu_si512(sp.add(32 * k) as *const _);
                }
                let has_next = done + TILE < hl;
                for &r in adds {
                    let row = ftp.add(r * hl + done);
                    if has_next {
                        for t in 0..TILE / 128 {
                            crate::small::prefetch_row_head(row.add(TILE + t * 128));
                        }
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm512_add_epi16(*v, _mm512_loadu_si512(row.add(32 * k) as *const _));
                    }
                }
                for &r in subs {
                    let row = ftp.add(r * hl + done);
                    if has_next {
                        for t in 0..TILE / 128 {
                            crate::small::prefetch_row_head(row.add(TILE + t * 128));
                        }
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm512_sub_epi16(*v, _mm512_loadu_si512(row.add(32 * k) as *const _));
                    }
                }
                for &base in ta {
                    let row = base.add(done);
                    if has_next {
                        for t in 0..TILE / 128 {
                            prefetch_threat_tile_l1(row.add(TILE + t * 128));
                        }
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm512_add_epi16(*v, _mm512_cvtepi8_epi16(_mm256_loadu_si256(row.add(32 * k) as *const _)));
                    }
                }
                for &base in ts {
                    let row = base.add(done);
                    if has_next {
                        for t in 0..TILE / 128 {
                            prefetch_threat_tile_l1(row.add(TILE + t * 128));
                        }
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm512_sub_epi16(*v, _mm512_cvtepi8_epi16(_mm256_loadu_si256(row.add(32 * k) as *const _)));
                    }
                }
                let dp = dst.as_mut_ptr().add(done);
                for (k, v) in v.iter().enumerate() {
                    _mm512_storeu_si512(dp.add(32 * k) as *mut _, *v);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn step_delta_avx512(
        dst: &mut [i16],
        src: &[i16],
        sub_acc: &[i16],
        add_acc: &[i16],
        w: &[i8],
        t_adds: &[u16],
        t_subs: &[u16],
    ) {
        unsafe {
            const REGS: usize = 16;
            const TILE: usize = REGS * 32;
            let hl = dst.len();
            let mut ta = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
            let mut ts = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
            let wp = w.as_ptr();
            for (d, &r) in ta.iter_mut().zip(t_adds) {
                d.write(wp.add(r as usize * hl));
            }
            for (d, &r) in ts.iter_mut().zip(t_subs) {
                d.write(wp.add(r as usize * hl));
            }
            let ta = std::slice::from_raw_parts(ta.as_ptr() as *const *const i8, t_adds.len());
            let ts = std::slice::from_raw_parts(ts.as_ptr() as *const *const i8, t_subs.len());
            for done in (0..hl).step_by(TILE) {
                let mut v = [_mm512_setzero_si512(); REGS];
                let (sp, sap, aap) = (src.as_ptr().add(done), sub_acc.as_ptr().add(done), add_acc.as_ptr().add(done));
                for (k, v) in v.iter_mut().enumerate() {
                    let base = _mm512_sub_epi16(_mm512_loadu_si512(sp.add(32 * k) as *const _), _mm512_loadu_si512(sap.add(32 * k) as *const _));
                    *v = _mm512_add_epi16(base, _mm512_loadu_si512(aap.add(32 * k) as *const _));
                }
                let has_next = done + TILE < hl;
                for &base in ta {
                    let row = base.add(done);
                    if has_next {
                        for t in 0..TILE / 128 {
                            prefetch_threat_tile_l1(row.add(TILE + t * 128));
                        }
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm512_add_epi16(*v, _mm512_cvtepi8_epi16(_mm256_loadu_si256(row.add(32 * k) as *const _)));
                    }
                }
                for &base in ts {
                    let row = base.add(done);
                    if has_next {
                        for t in 0..TILE / 128 {
                            prefetch_threat_tile_l1(row.add(TILE + t * 128));
                        }
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm512_sub_epi16(*v, _mm512_cvtepi8_epi16(_mm256_loadu_si256(row.add(32 * k) as *const _)));
                    }
                }
                let dp = dst.as_mut_ptr().add(done);
                for (k, v) in v.iter().enumerate() {
                    _mm512_storeu_si512(dp.add(32 * k) as *mut _, *v);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn threats_refresh_avx512<const ZERO: bool>(dst: &mut [i16], thr: &mut [i16], w: &[i8], adds: &[u16], subs: &[u16]) {
        unsafe {
            const REGS: usize = 16;
            const TILE: usize = REGS * 32;
            let hl = dst.len();
            let mut ta = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
            let mut ts = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
            let wp = w.as_ptr();
            for (d, &r) in ta.iter_mut().zip(adds) {
                let p = wp.add(r as usize * hl);
                prefetch_threat_tile_l2(p);
                d.write(p);
            }
            for (d, &r) in ts.iter_mut().zip(subs) {
                let p = wp.add(r as usize * hl);
                prefetch_threat_tile_l2(p);
                d.write(p);
            }
            let ta = std::slice::from_raw_parts(ta.as_ptr() as *const *const i8, adds.len());
            let ts = std::slice::from_raw_parts(ts.as_ptr() as *const *const i8, subs.len());
            for done in (0..hl).step_by(TILE) {
                let tp = thr.as_mut_ptr().add(done);
                let mut v = [_mm512_setzero_si512(); REGS];
                if !ZERO {
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm512_loadu_si512(tp.add(32 * k) as *const _);
                    }
                }
                let has_next = done + TILE < hl;
                for &base in ta {
                    let row = base.add(done);
                    if has_next {
                        for t in 0..TILE / 128 {
                            prefetch_threat_tile_l2(row.add(TILE + t * 128));
                        }
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm512_add_epi16(*v, _mm512_cvtepi8_epi16(_mm256_loadu_si256(row.add(32 * k) as *const _)));
                    }
                }
                for &base in ts {
                    let row = base.add(done);
                    if has_next {
                        for t in 0..TILE / 128 {
                            prefetch_threat_tile_l2(row.add(TILE + t * 128));
                        }
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm512_sub_epi16(*v, _mm512_cvtepi8_epi16(_mm256_loadu_si256(row.add(32 * k) as *const _)));
                    }
                }
                let dp = dst.as_mut_ptr().add(done);
                for (k, v) in v.iter().enumerate() {
                    _mm512_storeu_si512(tp.add(32 * k) as *mut _, *v);
                    let cur = _mm512_loadu_si512(dp.add(32 * k) as *const _);
                    _mm512_storeu_si512(dp.add(32 * k) as *mut _, _mm512_add_epi16(cur, *v));
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn add_acc_avx512(acc: &mut [i16], other: &[i16]) {
        unsafe {
            debug_assert!(acc.len() == other.len() && acc.len().is_multiple_of(32));
            for at in (0..acc.len()).step_by(32) {
                let p = acc.as_mut_ptr().add(at);
                let v = _mm512_add_epi16(_mm512_loadu_si512(p as *const _), _mm512_loadu_si512(other.as_ptr().add(at) as *const _));
                _mm512_storeu_si512(p as *mut _, v);
            }
        }
    }

    /// `dst = src + rows(adds) - rows(subs)` of `ft` `+ rows(t_adds) -
    /// rows(t_subs)` of `w`; the length is a multiple of 128.
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn step_avx2(dst: &mut [i16], src: &[i16], ft: &[i16], adds: &[usize], subs: &[usize], w: &[i8], t_adds: &[u16], t_subs: &[u16]) {
        unsafe {
            const REGS: usize = 8;
            const TILE: usize = REGS * 16;
            let hl = dst.len();
            debug_assert!(src.len() == hl && hl.is_multiple_of(TILE));
            let mut ta = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
            let mut ts = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
            let wp = w.as_ptr();
            for (d, &r) in ta.iter_mut().zip(t_adds) {
                d.write(wp.add(r as usize * hl));
            }
            for (d, &r) in ts.iter_mut().zip(t_subs) {
                d.write(wp.add(r as usize * hl));
            }
            let ta = std::slice::from_raw_parts(ta.as_ptr() as *const *const i8, t_adds.len());
            let ts = std::slice::from_raw_parts(ts.as_ptr() as *const *const i8, t_subs.len());
            let ftp = ft.as_ptr();
            for done in (0..hl).step_by(TILE) {
                let mut v = [_mm256_setzero_si256(); REGS];
                let sp = src.as_ptr().add(done);
                for (k, v) in v.iter_mut().enumerate() {
                    *v = _mm256_loadu_si256(sp.add(16 * k) as *const _);
                }
                let has_next = done + TILE < hl;
                for &r in adds {
                    let row = ftp.add(r * hl + done);
                    if has_next {
                        crate::small::prefetch_row_head(row.add(TILE));
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm256_add_epi16(*v, _mm256_loadu_si256(row.add(16 * k) as *const _));
                    }
                }
                for &r in subs {
                    let row = ftp.add(r * hl + done);
                    if has_next {
                        crate::small::prefetch_row_head(row.add(TILE));
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm256_sub_epi16(*v, _mm256_loadu_si256(row.add(16 * k) as *const _));
                    }
                }
                for &base in ta {
                    let row = base.add(done);
                    if has_next {
                        prefetch_threat_tile_l1(row.add(TILE));
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm256_add_epi16(*v, _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16 * k) as *const _)));
                    }
                }
                for &base in ts {
                    let row = base.add(done);
                    if has_next {
                        prefetch_threat_tile_l1(row.add(TILE));
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm256_sub_epi16(*v, _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16 * k) as *const _)));
                    }
                }
                let dp = dst.as_mut_ptr().add(done);
                for (k, v) in v.iter().enumerate() {
                    _mm256_storeu_si256(dp.add(16 * k) as *mut _, *v);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn step_delta_avx2(
        dst: &mut [i16],
        src: &[i16],
        sub_acc: &[i16],
        add_acc: &[i16],
        w: &[i8],
        t_adds: &[u16],
        t_subs: &[u16],
    ) {
        unsafe {
            const REGS: usize = 8;
            const TILE: usize = REGS * 16;
            let hl = dst.len();
            let mut ta = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
            let mut ts = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
            let wp = w.as_ptr();
            for (d, &r) in ta.iter_mut().zip(t_adds) {
                d.write(wp.add(r as usize * hl));
            }
            for (d, &r) in ts.iter_mut().zip(t_subs) {
                d.write(wp.add(r as usize * hl));
            }
            let ta = std::slice::from_raw_parts(ta.as_ptr() as *const *const i8, t_adds.len());
            let ts = std::slice::from_raw_parts(ts.as_ptr() as *const *const i8, t_subs.len());
            for done in (0..hl).step_by(TILE) {
                let mut v = [_mm256_setzero_si256(); REGS];
                let (sp, sap, aap) = (src.as_ptr().add(done), sub_acc.as_ptr().add(done), add_acc.as_ptr().add(done));
                for (k, v) in v.iter_mut().enumerate() {
                    let base = _mm256_sub_epi16(_mm256_loadu_si256(sp.add(16 * k) as *const _), _mm256_loadu_si256(sap.add(16 * k) as *const _));
                    *v = _mm256_add_epi16(base, _mm256_loadu_si256(aap.add(16 * k) as *const _));
                }
                let has_next = done + TILE < hl;
                for &base in ta {
                    let row = base.add(done);
                    if has_next {
                        prefetch_threat_tile_l1(row.add(TILE));
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm256_add_epi16(*v, _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16 * k) as *const _)));
                    }
                }
                for &base in ts {
                    let row = base.add(done);
                    if has_next {
                        prefetch_threat_tile_l1(row.add(TILE));
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm256_sub_epi16(*v, _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16 * k) as *const _)));
                    }
                }
                let dp = dst.as_mut_ptr().add(done);
                for (k, v) in v.iter().enumerate() {
                    _mm256_storeu_si256(dp.add(16 * k) as *mut _, *v);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn threats_refresh_avx2<const ZERO: bool>(dst: &mut [i16], thr: &mut [i16], w: &[i8], adds: &[u16], subs: &[u16]) {
        unsafe {
            const REGS: usize = 8;
            const TILE: usize = REGS * 16;
            let hl = dst.len();
            let mut ta = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
            let mut ts = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
            let wp = w.as_ptr();
            for (d, &r) in ta.iter_mut().zip(adds) {
                let p = wp.add(r as usize * hl);
                prefetch_threat_tile_l2(p);
                d.write(p);
            }
            for (d, &r) in ts.iter_mut().zip(subs) {
                let p = wp.add(r as usize * hl);
                prefetch_threat_tile_l2(p);
                d.write(p);
            }
            let ta = std::slice::from_raw_parts(ta.as_ptr() as *const *const i8, adds.len());
            let ts = std::slice::from_raw_parts(ts.as_ptr() as *const *const i8, subs.len());
            for done in (0..hl).step_by(TILE) {
                let tp = thr.as_mut_ptr().add(done);
                let mut v = [_mm256_setzero_si256(); REGS];
                if !ZERO {
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm256_loadu_si256(tp.add(16 * k) as *const _);
                    }
                }
                let has_next = done + TILE < hl;
                for &base in ta {
                    let row = base.add(done);
                    if has_next {
                        prefetch_threat_tile_l2(row.add(TILE));
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm256_add_epi16(*v, _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16 * k) as *const _)));
                    }
                }
                for &base in ts {
                    let row = base.add(done);
                    if has_next {
                        prefetch_threat_tile_l2(row.add(TILE));
                    }
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm256_sub_epi16(*v, _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16 * k) as *const _)));
                    }
                }
                let dp = dst.as_mut_ptr().add(done);
                for (k, v) in v.iter().enumerate() {
                    _mm256_storeu_si256(tp.add(16 * k) as *mut _, *v);
                    let cur = _mm256_loadu_si256(dp.add(16 * k) as *const _);
                    _mm256_storeu_si256(dp.add(16 * k) as *mut _, _mm256_add_epi16(cur, *v));
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn add_acc_avx2(acc: &mut [i16], other: &[i16]) {
        unsafe {
            debug_assert!(acc.len() == other.len() && acc.len().is_multiple_of(16));
            for at in (0..acc.len()).step_by(16) {
                let p = acc.as_mut_ptr().add(at);
                let v = _mm256_add_epi16(_mm256_loadu_si256(p as *const _), _mm256_loadu_si256(other.as_ptr().add(at) as *const _));
                _mm256_storeu_si256(p as *mut _, v);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    pub unsafe fn threats_avx512(acc: &mut [i16], w: &[i8], adds: &[u16], subs: &[u16]) {
        unsafe {
            let hl = acc.len();
            let row = |r: u16, at: usize| _mm512_cvtepi8_epi16(_mm256_loadu_si256(w.as_ptr().add(r as usize * hl + at) as *const _));
            let mut done = 0;
            while done + 512 <= hl {
                let p = acc.as_mut_ptr().add(done);
                let mut v = [_mm512_setzero_si512(); 16];
                for (k, v) in v.iter_mut().enumerate() {
                    *v = _mm512_loadu_si512(p.add(32 * k) as *const _);
                }
                for &r in adds {
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm512_add_epi16(*v, row(r, done + 32 * k));
                    }
                }
                for &r in subs {
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm512_sub_epi16(*v, row(r, done + 32 * k));
                    }
                }
                for (k, v) in v.iter().enumerate() {
                    _mm512_storeu_si512(p.add(32 * k) as *mut _, *v);
                }
                done += 512;
            }
            for at in (done..hl).step_by(32) {
                let p = acc.as_mut_ptr().add(at);
                let mut v = _mm512_loadu_si512(p as *const _);
                for &r in adds {
                    v = _mm512_add_epi16(v, row(r, at));
                }
                for &r in subs {
                    v = _mm512_sub_epi16(v, row(r, at));
                }
                _mm512_storeu_si512(p as *mut _, v);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn threats_avx2(acc: &mut [i16], w: &[i8], adds: &[u16], subs: &[u16]) {
        unsafe {
            let hl = acc.len();
            let row = |r: u16, at: usize| _mm256_cvtepi8_epi16(_mm_loadu_si128(w.as_ptr().add(r as usize * hl + at) as *const _));
            let mut done = 0;
            while done + 128 <= hl {
                let p = acc.as_mut_ptr().add(done);
                let mut v = [_mm256_setzero_si256(); 8];
                for (k, v) in v.iter_mut().enumerate() {
                    *v = _mm256_loadu_si256(p.add(16 * k) as *const _);
                }
                for &r in adds {
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm256_add_epi16(*v, row(r, done + 16 * k));
                    }
                }
                for &r in subs {
                    for (k, v) in v.iter_mut().enumerate() {
                        *v = _mm256_sub_epi16(*v, row(r, done + 16 * k));
                    }
                }
                for (k, v) in v.iter().enumerate() {
                    _mm256_storeu_si256(p.add(16 * k) as *mut _, *v);
                }
                done += 128;
            }
            for at in (done..hl).step_by(16) {
                let p = acc.as_mut_ptr().add(at);
                let mut v = _mm256_loadu_si256(p as *const _);
                for &r in adds {
                    v = _mm256_add_epi16(v, row(r, at));
                }
                for &r in subs {
                    v = _mm256_sub_epi16(v, row(r, at));
                }
                _mm256_storeu_si256(p as *mut _, v);
            }
        }
    }

    /// `(a * b) >> 9` for `a`, `b` in 0..=255: `a << 7` still fits an i16, and
    /// the high half of its product with `b` is the shifted product, exactly.
    /// `b` is only clipped from above: a negative `b` gives a product that is
    /// negative or zero, which the saturating pack to bytes turns into zero.
    #[target_feature(enable = "avx2")]
    pub unsafe fn activate_avx2(us: &[i16], them: &[i16], q0: i32, x: &mut [u8], nnz: &mut [u16]) -> usize {
        let half = us.len() / 2;
        let (zero, max) = (_mm256_setzero_si256(), _mm256_set1_epi16(q0 as i16));
        let clip = |p: *const i16| _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(p as *const _), zero), max);
        let xp = x.as_mut_ptr();
        let mut n = 0;
        for (h, acc) in [us, them].into_iter().enumerate() {
            let (p, base) = (acc.as_ptr(), h * half);
            for k in (0..half).step_by(32) {
                let top = |p: *const i16| _mm256_min_epi16(_mm256_loadu_si256(p as *const _), max);
                let r0 = _mm256_mulhi_epi16(_mm256_slli_epi16::<7>(clip(p.add(k))), top(p.add(half + k)));
                let r1 = _mm256_mulhi_epi16(_mm256_slli_epi16::<7>(clip(p.add(k + 16))), top(p.add(half + k + 16)));
                // Bytes, in order: the pack interleaves 128-bit halves.
                let v = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(r0, r1));
                _mm256_storeu_si256(xp.add(base + k) as *mut _, v);
                let zeros = _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, zero))) as usize;
                push_nnz(nnz, &mut n, !zeros & 0xff, (base + k) / 4);
            }
        }
        n
    }

    #[target_feature(enable = "avx2,avx512f,avx512bw")]
    pub unsafe fn activate_avx512(us: &[i16], them: &[i16], q0: i32, x: &mut [u8], nnz: &mut [u16]) -> usize {
        let half = us.len() / 2;
        let (zero, max) = (_mm512_setzero_si512(), _mm512_set1_epi16(q0 as i16));
        let clip = |p: *const i16| _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(p as *const _), zero), max);
        let order = _mm512_setr_epi64(0, 2, 4, 6, 1, 3, 5, 7);
        let xp = x.as_mut_ptr();
        let mut n = 0;
        for (h, acc) in [us, them].into_iter().enumerate() {
            let (p, base) = (acc.as_ptr(), h * half);
            for k in (0..half).step_by(64) {
                let top = |p: *const i16| _mm512_min_epi16(_mm512_loadu_si512(p as *const _), max);
                let r0 = _mm512_mulhi_epi16(_mm512_slli_epi16::<7>(clip(p.add(k))), top(p.add(half + k)));
                let r1 = _mm512_mulhi_epi16(_mm512_slli_epi16::<7>(clip(p.add(k + 32))), top(p.add(half + k + 32)));
                let v = _mm512_permutexvar_epi64(order, _mm512_packus_epi16(r0, r1));
                _mm512_storeu_si512(xp.add(base + k) as *mut _, v);
                let m = _mm512_test_epi32_mask(v, v) as usize;
                push_nnz(nnz, &mut n, m & 0xff, (base + k) / 4);
                push_nnz(nnz, &mut n, m >> 8, (base + k) / 4 + 8);
            }
        }
        n
    }

    /// The four input bytes of group `g`, in every 32-bit lane.
    #[inline(always)]
    unsafe fn group(x: *const u8, g: u16) -> i32 {
        std::ptr::read_unaligned(x.add(4 * g as usize) as *const i32)
    }

    macro_rules! layer1_avx2_fn {
        ($name:ident, $feat:literal, $vnni:literal) => {
            #[target_feature(enable = $feat)]
            pub unsafe fn $name(x: &[u8], nnz: &[u16], w: &[i8], out: &mut [i32; L2]) {
                let (xp, wp) = (x.as_ptr(), w.as_ptr());
                let ones = _mm256_set1_epi16(1);
                let dot = |acc: __m256i, i: __m256i, w: *const i8| {
                    let w = _mm256_loadu_si256(w as *const _);
                    if $vnni {
                        _mm256_dpbusd_avx_epi32(acc, i, w)
                    } else {
                        _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(i, w), ones))
                    }
                };
                let mut acc = [_mm256_setzero_si256(); 4];
                let mut pairs = nnz.chunks_exact(2);
                for p in &mut pairs {
                    let (i0, i1) = (_mm256_set1_epi32(group(xp, p[0])), _mm256_set1_epi32(group(xp, p[1])));
                    let (w0, w1) = (wp.add(p[0] as usize * 4 * L2), wp.add(p[1] as usize * 4 * L2));
                    acc[0] = dot(acc[0], i0, w0);
                    acc[1] = dot(acc[1], i0, w0.add(32));
                    acc[2] = dot(acc[2], i1, w1);
                    acc[3] = dot(acc[3], i1, w1.add(32));
                }
                if let [g] = pairs.remainder() {
                    let (i0, w0) = (_mm256_set1_epi32(group(xp, *g)), wp.add(*g as usize * 4 * L2));
                    acc[0] = dot(acc[0], i0, w0);
                    acc[1] = dot(acc[1], i0, w0.add(32));
                }
                _mm256_storeu_si256(out.as_mut_ptr() as *mut _, _mm256_add_epi32(acc[0], acc[2]));
                _mm256_storeu_si256(out.as_mut_ptr().add(8) as *mut _, _mm256_add_epi32(acc[1], acc[3]));
            }
        };
    }
    layer1_avx2_fn!(layer1_avx2, "avx2", false);
    layer1_avx2_fn!(layer1_avx2_vnni, "avx2,avxvnni", true);

    macro_rules! layer1_avx512_fn {
        ($name:ident, $feat:literal, $vnni:literal) => {
            #[target_feature(enable = $feat)]
            pub unsafe fn $name(x: &[u8], nnz: &[u16], w: &[i8], out: &mut [i32; L2]) {
                let (xp, wp) = (x.as_ptr(), w.as_ptr());
                let ones = _mm512_set1_epi16(1);
                // One group's 4 inputs times its 16 x 4 weights, added to 16 sums.
                let dot = |acc: __m512i, g: u16| {
                    let i = _mm512_set1_epi32(group(xp, g));
                    let w = _mm512_loadu_si512(wp.add(g as usize * 4 * L2) as *const _);
                    if $vnni {
                        _mm512_dpbusd_epi32(acc, i, w)
                    } else {
                        _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_maddubs_epi16(i, w), ones))
                    }
                };
                // Four chains, so one group's add does not wait on the last.
                let mut acc = [_mm512_setzero_si512(); 4];
                let mut quads = nnz.chunks_exact(4);
                for q in &mut quads {
                    for t in 0..4 {
                        acc[t] = dot(acc[t], q[t]);
                    }
                }
                for (t, &g) in quads.remainder().iter().enumerate() {
                    acc[t] = dot(acc[t], g);
                }
                let sum = _mm512_add_epi32(_mm512_add_epi32(acc[0], acc[1]), _mm512_add_epi32(acc[2], acc[3]));
                _mm512_storeu_si512(out.as_mut_ptr() as *mut _, sum);
            }
        };
    }
    layer1_avx512_fn!(layer1_avx512, "avx2,avx512f,avx512bw", false);
    layer1_avx512_fn!(layer1_avx512_vnni, "avx2,avx512f,avx512bw,avx512vnni", true);

    /// `tail_scalar`, eight outputs at a time, adding in the same order.
    #[target_feature(enable = "avx2")]
    pub unsafe fn tail_avx2<const DUAL: bool, const WIDE: bool>(
        sums: &[i32; L2],
        mul: &[f32],
        b1: &[f32],
        w2: &[f32],
        b2: &[f32],
        w3: &[f32],
        b3: f32,
    ) -> f32 {
        let (zero, one) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
        let clip = |v: __m256| _mm256_min_ps(_mm256_max_ps(v, zero), one);
        let mut h1 = [0f32; 2 * L2];
        // Layer 1's last eight sums as they are, for the last two of them.
        let mut raw = [0f32; 8];
        for q in 0..L2 / 8 {
            let s = _mm256_cvtepi32_ps(_mm256_loadu_si256(sums.as_ptr().add(8 * q) as *const _));
            let v = _mm256_add_ps(_mm256_mul_ps(s, _mm256_loadu_ps(mul.as_ptr().add(8 * q))), _mm256_loadu_ps(b1.as_ptr().add(8 * q)));
            if WIDE && q == L2 / 8 - 1 {
                _mm256_storeu_ps(raw.as_mut_ptr(), v);
            }
            let c = clip(v);
            _mm256_storeu_ps(h1.as_mut_ptr().add(8 * q), _mm256_mul_ps(c, c));
            if DUAL {
                _mm256_storeu_ps(h1.as_mut_ptr().add(L2 + 8 * q), c);
            }
        }
        let mut h2 = [_mm256_setzero_ps(); L3 / 8];
        let h0 = _mm256_set1_ps(h1[0]);
        for (q, o) in h2.iter_mut().enumerate() {
            *o = _mm256_mul_ps(h0, _mm256_loadu_ps(w2.as_ptr().add(8 * q)));
        }
        for j in 1..super::l2_inputs(DUAL) {
            let hj = _mm256_set1_ps(h1[j]);
            let row = w2.as_ptr().add(j * L3);
            for (q, o) in h2.iter_mut().enumerate() {
                *o = _mm256_add_ps(*o, _mm256_mul_ps(hj, _mm256_loadu_ps(row.add(8 * q))));
            }
        }
        // Layer 3's inputs, eight to a register.
        let mut z = [zero; L3_WIDE / 8];
        let (at, n) = if WIDE { (2 * L2 / 8, L3_WIDE / 8) } else { (0, L3 / 8) };
        if WIDE {
            for (q, o) in z[..at].iter_mut().enumerate() {
                *o = _mm256_loadu_ps(h1.as_ptr().add(8 * q));
            }
        }
        for (q, o) in h2.iter().enumerate() {
            let c = clip(_mm256_add_ps(*o, _mm256_loadu_ps(b2.as_ptr().add(8 * q))));
            z[at + q] = _mm256_mul_ps(c, c);
            if WIDE {
                z[at + L3 / 8 + q] = c;
            }
        }
        let mut lane = _mm256_mul_ps(z[0], _mm256_loadu_ps(w3.as_ptr()));
        for r in 1..n {
            lane = _mm256_add_ps(lane, _mm256_mul_ps(z[r], _mm256_loadu_ps(w3.as_ptr().add(8 * r))));
        }
        let q = _mm_add_ps(_mm256_castps256_ps128(lane), _mm256_extractf128_ps::<1>(lane));
        let r = _mm_add_ps(q, _mm_movehl_ps(q, q));
        let out = _mm_cvtss_f32(_mm_add_ss(r, _mm_shuffle_ps::<1>(r, r))) + b3;
        if WIDE { out + (raw[6] - raw[7]) } else { out }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::{L2, L3, MAX_ROWS, NNZ_TABLE, prefetch_threat_row, prefetch_threat_row_l2};
    use std::arch::aarch64::*;

    /// Fused one-pass NEON step: `dst = src + ft_adds - ft_subs + thr_adds - thr_subs`.
    /// 16 NEON accumulators (128 lanes = 1 exact Apple Silicon 128B cache line per threat row).
    #[target_feature(enable = "neon")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn step_neon(
        dst: &mut [i16],
        src: &[i16],
        ft: &[i16],
        adds: &[usize],
        subs: &[usize],
        w: &[i8],
        t_adds: &[u16],
        t_subs: &[u16],
    ) {
        const TILE: usize = 128; // 16 x int16x8_t
        let hl = dst.len();
        debug_assert!(src.len() == hl && hl.is_multiple_of(TILE));
        let mut pa = [std::mem::MaybeUninit::<*const i16>::uninit(); 4];
        let mut ps = [std::mem::MaybeUninit::<*const i16>::uninit(); 4];
        let ftp = ft.as_ptr();
        for (d, &r) in pa.iter_mut().zip(adds) {
            d.write(ftp.add(r * hl));
        }
        for (d, &r) in ps.iter_mut().zip(subs) {
            d.write(ftp.add(r * hl));
        }
        let pa = std::slice::from_raw_parts(pa.as_ptr() as *const *const i16, adds.len());
        let ps = std::slice::from_raw_parts(ps.as_ptr() as *const *const i16, subs.len());

        let mut ta = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
        let mut ts = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
        let wp = w.as_ptr();
        for (d, &r) in ta.iter_mut().zip(t_adds) {
            d.write(wp.add(r as usize * hl));
        }
        for (d, &r) in ts.iter_mut().zip(t_subs) {
            d.write(wp.add(r as usize * hl));
        }
        let ta = std::slice::from_raw_parts(ta.as_ptr() as *const *const i8, t_adds.len());
        let ts = std::slice::from_raw_parts(ts.as_ptr() as *const *const i8, t_subs.len());

        let mut off = 0;
        while off < hl {
            let mut regs = [vdupq_n_s16(0); TILE / 8];
            let sp = src.as_ptr().add(off);
            for (k, r) in regs.iter_mut().enumerate() {
                *r = vld1q_s16(sp.add(k * 8));
            }
            for &base in pa {
                let row = base.add(off);
                for (k, r) in regs.iter_mut().enumerate() {
                    *r = vaddq_s16(*r, vld1q_s16(row.add(k * 8)));
                }
            }
            for &base in ps {
                let row = base.add(off);
                for (k, r) in regs.iter_mut().enumerate() {
                    *r = vsubq_s16(*r, vld1q_s16(row.add(k * 8)));
                }
            }
            for &base in ta {
                let row = base.add(off);
                for k in 0..TILE / 16 {
                    let v = vld1q_s8(row.add(k * 16));
                    regs[2 * k] = vaddw_s8(regs[2 * k], vget_low_s8(v));
                    regs[2 * k + 1] = vaddw_high_s8(regs[2 * k + 1], v);
                }
            }
            for &base in ts {
                let row = base.add(off);
                for k in 0..TILE / 16 {
                    let v = vld1q_s8(row.add(k * 16));
                    regs[2 * k] = vsubw_s8(regs[2 * k], vget_low_s8(v));
                    regs[2 * k + 1] = vsubw_high_s8(regs[2 * k + 1], v);
                }
            }
            let dp = dst.as_mut_ptr().add(off);
            for (k, r) in regs.iter().enumerate() {
                vst1q_s16(dp.add(k * 8), *r);
            }
            off += TILE;
        }
    }

    /// Fused one-pass NEON delta step: `dst = src - sub_acc + add_acc + thr_adds - thr_subs`.
    #[target_feature(enable = "neon")]
    pub unsafe fn step_delta_neon(
        dst: &mut [i16],
        src: &[i16],
        sub_acc: &[i16],
        add_acc: &[i16],
        w: &[i8],
        t_adds: &[u16],
        t_subs: &[u16],
    ) {
        const TILE: usize = 128;
        let hl = dst.len();
        let mut ta = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
        let mut ts = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
        let wp = w.as_ptr();
        for (d, &r) in ta.iter_mut().zip(t_adds) {
            d.write(wp.add(r as usize * hl));
        }
        for (d, &r) in ts.iter_mut().zip(t_subs) {
            d.write(wp.add(r as usize * hl));
        }
        let ta = std::slice::from_raw_parts(ta.as_ptr() as *const *const i8, t_adds.len());
        let ts = std::slice::from_raw_parts(ts.as_ptr() as *const *const i8, t_subs.len());
        let mut off = 0;
        while off < hl {
            let mut regs = [vdupq_n_s16(0); TILE / 8];
            let (sp, sap, aap) = (src.as_ptr().add(off), sub_acc.as_ptr().add(off), add_acc.as_ptr().add(off));
            for (k, r) in regs.iter_mut().enumerate() {
                let base = vsubq_s16(vld1q_s16(sp.add(k * 8)), vld1q_s16(sap.add(k * 8)));
                *r = vaddq_s16(base, vld1q_s16(aap.add(k * 8)));
            }
            for &base in ta {
                let row = base.add(off);
                for k in 0..TILE / 16 {
                    let v = vld1q_s8(row.add(k * 16));
                    regs[2 * k] = vaddw_s8(regs[2 * k], vget_low_s8(v));
                    regs[2 * k + 1] = vaddw_high_s8(regs[2 * k + 1], v);
                }
            }
            for &base in ts {
                let row = base.add(off);
                for k in 0..TILE / 16 {
                    let v = vld1q_s8(row.add(k * 16));
                    regs[2 * k] = vsubw_s8(regs[2 * k], vget_low_s8(v));
                    regs[2 * k + 1] = vsubw_high_s8(regs[2 * k + 1], v);
                }
            }
            let dp = dst.as_mut_ptr().add(off);
            for (k, r) in regs.iter().enumerate() {
                vst1q_s16(dp.add(k * 8), *r);
            }
            off += TILE;
        }
    }

    /// One-pass NEON threat update: `acc += rows(adds) - rows(subs)`.
    #[target_feature(enable = "neon")]
    pub unsafe fn threats_neon(acc: &mut [i16], w: &[i8], adds: &[u16], subs: &[u16]) {
        const TILE: usize = 128;
        let hl = acc.len();
        let mut ta = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
        let mut ts = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
        let wp = w.as_ptr();
        for (d, &r) in ta.iter_mut().zip(adds) {
            let p = wp.add(r as usize * hl);
            prefetch_threat_row(p, hl);
            d.write(p);
        }
        for (d, &r) in ts.iter_mut().zip(subs) {
            let p = wp.add(r as usize * hl);
            prefetch_threat_row(p, hl);
            d.write(p);
        }
        let ta = std::slice::from_raw_parts(ta.as_ptr() as *const *const i8, adds.len());
        let ts = std::slice::from_raw_parts(ts.as_ptr() as *const *const i8, subs.len());
        let mut off = 0;
        while off < hl {
            let mut regs = [vdupq_n_s16(0); TILE / 8];
            let p = acc.as_mut_ptr().add(off);
            for (k, r) in regs.iter_mut().enumerate() {
                *r = vld1q_s16(p.add(k * 8));
            }
            for &base in ta {
                let row = base.add(off);
                for k in 0..TILE / 16 {
                    let v = vld1q_s8(row.add(k * 16));
                    regs[2 * k] = vaddw_s8(regs[2 * k], vget_low_s8(v));
                    regs[2 * k + 1] = vaddw_high_s8(regs[2 * k + 1], v);
                }
            }
            for &base in ts {
                let row = base.add(off);
                for k in 0..TILE / 16 {
                    let v = vld1q_s8(row.add(k * 16));
                    regs[2 * k] = vsubw_s8(regs[2 * k], vget_low_s8(v));
                    regs[2 * k + 1] = vsubw_high_s8(regs[2 * k + 1], v);
                }
            }
            for (k, r) in regs.iter().enumerate() {
                vst1q_s16(p.add(k * 8), *r);
            }
            off += TILE;
        }
    }

    /// Fused refresh pass on NEON: updates `thr` in place and adds it into `dst`
    /// in a single tiled pass with L2 prefetching.
    #[target_feature(enable = "neon")]
    pub unsafe fn threats_refresh_neon<const ZERO: bool>(dst: &mut [i16], thr: &mut [i16], w: &[i8], adds: &[u16], subs: &[u16]) {
        const TILE: usize = 128;
        let hl = dst.len();
        let mut ta = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
        let mut ts = [std::mem::MaybeUninit::<*const i8>::uninit(); MAX_ROWS];
        let wp = w.as_ptr();
        for (d, &r) in ta.iter_mut().zip(adds) {
            let p = wp.add(r as usize * hl);
            prefetch_threat_row_l2(p, hl);
            d.write(p);
        }
        for (d, &r) in ts.iter_mut().zip(subs) {
            let p = wp.add(r as usize * hl);
            prefetch_threat_row_l2(p, hl);
            d.write(p);
        }
        let ta = std::slice::from_raw_parts(ta.as_ptr() as *const *const i8, adds.len());
        let ts = std::slice::from_raw_parts(ts.as_ptr() as *const *const i8, subs.len());
        let mut off = 0;
        while off < hl {
            let mut regs = [vdupq_n_s16(0); TILE / 8];
            let tp = thr.as_mut_ptr().add(off);
            if !ZERO {
                for (k, r) in regs.iter_mut().enumerate() {
                    *r = vld1q_s16(tp.add(k * 8));
                }
            }
            for &base in ta {
                let row = base.add(off);
                for k in 0..TILE / 16 {
                    let v = vld1q_s8(row.add(k * 16));
                    regs[2 * k] = vaddw_s8(regs[2 * k], vget_low_s8(v));
                    regs[2 * k + 1] = vaddw_high_s8(regs[2 * k + 1], v);
                }
            }
            for &base in ts {
                let row = base.add(off);
                for k in 0..TILE / 16 {
                    let v = vld1q_s8(row.add(k * 16));
                    regs[2 * k] = vsubw_s8(regs[2 * k], vget_low_s8(v));
                    regs[2 * k + 1] = vsubw_high_s8(regs[2 * k + 1], v);
                }
            }
            let dp = dst.as_mut_ptr().add(off);
            for (k, r) in regs.iter().enumerate() {
                vst1q_s16(tp.add(k * 8), *r);
                let cur = vld1q_s16(dp.add(k * 8));
                vst1q_s16(dp.add(k * 8), vaddq_s16(cur, *r));
            }
            off += TILE;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn add_acc_neon(acc: &mut [i16], other: &[i16]) {
        for at in (0..acc.len()).step_by(8) {
            let p = acc.as_mut_ptr().add(at);
            vst1q_s16(p, vaddq_s16(vld1q_s16(p), vld1q_s16(other.as_ptr().add(at))));
        }
    }

    /// Compute 16 output bytes `(a * b) >> 9`: when `q0 == 255`, `vqmovun_s16`
    /// saturates directly to `0..=255` in one instruction and `vmull_u8` +
    /// `vuzp2q_u8` + `vshrq_n_u8::<1>` avoids `vqdmulhq_s16`.
    #[inline(always)]
    unsafe fn activate_step16<const Q255: bool>(p: *const i16, half: usize, o: usize, zero: int16x8_t, max: int16x8_t) -> uint8x16_t {
        if Q255 {
            let x0 = vqmovun_s16(vld1q_s16(p.add(o)));
            let x1 = vqmovun_s16(vld1q_s16(p.add(o + 8)));
            let y0 = vqmovun_s16(vld1q_s16(p.add(half + o)));
            let y1 = vqmovun_s16(vld1q_s16(p.add(half + o + 8)));
            let m0 = vreinterpretq_u8_u16(vmull_u8(x0, y0));
            let m1 = vreinterpretq_u8_u16(vmull_u8(x1, y1));
            vshrq_n_u8::<1>(vuzp2q_u8(m0, m1))
        } else {
            let prod = |off: usize| {
                let a = vshlq_n_s16::<6>(vminq_s16(vmaxq_s16(vld1q_s16(p.add(off)), zero), max));
                vqdmulhq_s16(a, vminq_s16(vld1q_s16(p.add(half + off)), max))
            };
            vqmovun_high_s16(vqmovun_s16(prod(o)), prod(o + 8))
        }
    }

    #[target_feature(enable = "neon")]
    unsafe fn activate_neon_impl<const Q255: bool>(us: &[i16], them: &[i16], q0: i32, x: &mut [u8], nnz: &mut [u16]) -> usize {
        let half = us.len() / 2;
        let (zero, max) = (vdupq_n_s16(0), vdupq_n_s16(q0 as i16));
        let bits = vld1q_u16([1u16, 2, 4, 8, 16, 32, 64, 128].as_ptr());
        let (xp, np) = (x.as_mut_ptr(), nnz.as_mut_ptr());
        let mut n = 0;
        for (h, acc) in [us, them].into_iter().enumerate() {
            let (p, base) = (acc.as_ptr(), h * half);
            for k in (0..half).step_by(32) {
                let v0 = activate_step16::<Q255>(p, half, k, zero, max);
                let v1 = activate_step16::<Q255>(p, half, k + 16, zero, max);
                vst1q_u8(xp.add(base + k), v0);
                vst1q_u8(xp.add(base + k + 16), v1);
                // One bit per group of four bytes that is not all zero.
                let (g0, g1) = (vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v1));
                let set = vuzp1q_u16(vreinterpretq_u16_u32(vtstq_u32(g0, g0)), vreinterpretq_u16_u32(vtstq_u32(g1, g1)));
                let m = vaddvq_u16(vandq_u16(set, bits)) as usize;
                // As `push_nnz`: eight entries written, the set bits kept.
                let groups = vaddq_u16(vld1q_u16(NNZ_TABLE.0[m].as_ptr()), vdupq_n_u16(((base + k) / 4) as u16));
                vst1q_u16(np.add(n), groups);
                n += m.count_ones() as usize;
            }
        }
        n
    }

    /// `(a * b) >> 9` for `a`, `b` in 0..=q0.
    #[target_feature(enable = "neon")]
    pub unsafe fn activate_neon(us: &[i16], them: &[i16], q0: i32, x: &mut [u8], nnz: &mut [u16]) -> usize {
        if q0 == 255 {
            activate_neon_impl::<true>(us, them, q0, x, nnz)
        } else {
            activate_neon_impl::<false>(us, them, q0, x, nnz)
        }
    }

    /// Bitset variant for `NeonDot`: records non-zero 4-byte groups directly
    /// into 64-bit words (no `NNZ_TABLE` lookup, no `count_ones`, no loop-carried
    /// index dependency).
    #[target_feature(enable = "neon")]
    unsafe fn activate_neon_bits_impl<const Q255: bool>(us: &[i16], them: &[i16], q0: i32, x: &mut [u8], bitset: &mut [u64]) {
        let half = us.len() / 2;
        let (zero, max) = (vdupq_n_s16(0), vdupq_n_s16(q0 as i16));
        const MASK8: [u16; 8] = [1, 16, 2, 32, 4, 64, 8, 128];
        let mask8 = vld1q_u16(MASK8.as_ptr());
        let xp = x.as_mut_ptr();
        let mut word = 0u64;
        let mut byte_idx = 0usize;
        for (h, acc) in [us, them].into_iter().enumerate() {
            let (p, base) = (acc.as_ptr(), h * half);
            for k in (0..half).step_by(32) {
                let v0 = activate_step16::<Q255>(p, half, k, zero, max);
                let v1 = activate_step16::<Q255>(p, half, k + 16, zero, max);
                vst1q_u8(xp.add(base + k), v0);
                vst1q_u8(xp.add(base + k + 16), v1);
                let (g0, g1) = (vreinterpretq_u32_u8(v0), vreinterpretq_u32_u8(v1));
                let t0 = vreinterpretq_u16_u32(vtstq_u32(g0, g0));
                let t1 = vreinterpretq_u16_u32(vtstq_u32(g1, g1));
                let byte = vaddvq_u16(vandq_u16(vtrn1q_u16(t0, t1), mask8)) as u64;
                word |= byte << (8 * (byte_idx & 7));
                byte_idx += 1;
                if byte_idx & 7 == 0 {
                    *bitset.get_unchecked_mut((byte_idx >> 3) - 1) = word;
                    word = 0;
                }
            }
        }
        if byte_idx & 7 != 0 {
            *bitset.get_unchecked_mut(byte_idx >> 3) = word;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn activate_neon_bits(us: &[i16], them: &[i16], q0: i32, x: &mut [u8], bitset: &mut [u64]) {
        if q0 == 255 {
            activate_neon_bits_impl::<true>(us, them, q0, x, bitset);
        } else {
            activate_neon_bits_impl::<false>(us, them, q0, x, bitset);
        }
    }

    /// Walk the 64-bit non-zero group bitset directly, unrolled 4x into 16
    /// NEON accumulators to saturate 4-wide Apple Silicon NEON pipes.
    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn layer1_neon_dot_bits(x: &[u8], bitset: &[u64], w: &[i8], out: &mut [i32; L2]) {
        let (xp, wp) = (x.as_ptr() as *const u32, w.as_ptr());
        let mut a = [vdupq_n_s32(0); 4];
        let mut b = [vdupq_n_s32(0); 4];
        let mut c = [vdupq_n_s32(0); 4];
        let mut d = [vdupq_n_s32(0); 4];
        for (wi, &word) in bitset.iter().enumerate() {
            let mut bits = word;
            let base = wi * 64;
            let xbase = xp.add(base);
            let wbase = wp.add(base * 4 * L2);
            while bits != 0 {
                let g0 = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if bits == 0 {
                    let i0 = vreinterpretq_s8_u32(vld1q_dup_u32(xbase.add(g0)));
                    let w0 = wbase.add(g0 * 4 * L2);
                    for q in 0..4 {
                        a[q] = vdotq_s32(a[q], vld1q_s8(w0.add(16 * q)), i0);
                    }
                    break;
                }
                let g1 = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if bits == 0 {
                    let i0 = vreinterpretq_s8_u32(vld1q_dup_u32(xbase.add(g0)));
                    let i1 = vreinterpretq_s8_u32(vld1q_dup_u32(xbase.add(g1)));
                    let w0 = wbase.add(g0 * 4 * L2);
                    let w1 = wbase.add(g1 * 4 * L2);
                    for q in 0..4 {
                        a[q] = vdotq_s32(a[q], vld1q_s8(w0.add(16 * q)), i0);
                        b[q] = vdotq_s32(b[q], vld1q_s8(w1.add(16 * q)), i1);
                    }
                    break;
                }
                let g2 = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                if bits == 0 {
                    let i0 = vreinterpretq_s8_u32(vld1q_dup_u32(xbase.add(g0)));
                    let i1 = vreinterpretq_s8_u32(vld1q_dup_u32(xbase.add(g1)));
                    let i2 = vreinterpretq_s8_u32(vld1q_dup_u32(xbase.add(g2)));
                    let w0 = wbase.add(g0 * 4 * L2);
                    let w1 = wbase.add(g1 * 4 * L2);
                    let w2 = wbase.add(g2 * 4 * L2);
                    for q in 0..4 {
                        a[q] = vdotq_s32(a[q], vld1q_s8(w0.add(16 * q)), i0);
                        b[q] = vdotq_s32(b[q], vld1q_s8(w1.add(16 * q)), i1);
                        c[q] = vdotq_s32(c[q], vld1q_s8(w2.add(16 * q)), i2);
                    }
                    break;
                }
                let g3 = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let i0 = vreinterpretq_s8_u32(vld1q_dup_u32(xbase.add(g0)));
                let i1 = vreinterpretq_s8_u32(vld1q_dup_u32(xbase.add(g1)));
                let i2 = vreinterpretq_s8_u32(vld1q_dup_u32(xbase.add(g2)));
                let i3 = vreinterpretq_s8_u32(vld1q_dup_u32(xbase.add(g3)));
                let w0 = wbase.add(g0 * 4 * L2);
                let w1 = wbase.add(g1 * 4 * L2);
                let w2 = wbase.add(g2 * 4 * L2);
                let w3 = wbase.add(g3 * 4 * L2);
                for q in 0..4 {
                    a[q] = vdotq_s32(a[q], vld1q_s8(w0.add(16 * q)), i0);
                    b[q] = vdotq_s32(b[q], vld1q_s8(w1.add(16 * q)), i1);
                    c[q] = vdotq_s32(c[q], vld1q_s8(w2.add(16 * q)), i2);
                    d[q] = vdotq_s32(d[q], vld1q_s8(w3.add(16 * q)), i3);
                }
            }
        }
        for q in 0..4 {
            vst1q_s32(out.as_mut_ptr().add(4 * q), vaddq_s32(vaddq_s32(a[q], b[q]), vaddq_s32(c[q], d[q])));
        }
    }

    /// One layer 1 kernel: `$dot(sums, weights, inputs)` adds the products of 16
    /// weights with the group's 4 inputs (repeated) to 4 sums. Groups are taken
    /// four at a time into separate sums to hide `sdot` latency and saturate
    /// 4-wide NEON pipes.
    macro_rules! layer1_neon_fn {
        ($name:ident, $feat:literal, $dot:expr) => {
            #[target_feature(enable = $feat)]
            pub unsafe fn $name(x: &[u8], nnz: &[u16], w: &[i8], out: &mut [i32; L2]) {
                let (xp, wp) = (x.as_ptr(), w.as_ptr());
                let dot = $dot;
                // Inputs are at most 127, so they read the same as signed bytes.
                let input = |g: u16| vreinterpretq_s8_u32(vld1q_dup_u32(xp.add(4 * g as usize) as *const u32));
                let mut a = [vdupq_n_s32(0); 4];
                let mut b = [vdupq_n_s32(0); 4];
                let mut c = [vdupq_n_s32(0); 4];
                let mut d = [vdupq_n_s32(0); 4];
                let mut quads = nnz.chunks_exact(4);
                for p in &mut quads {
                    let (i0, i1, i2, i3) = (input(p[0]), input(p[1]), input(p[2]), input(p[3]));
                    let w0 = wp.add(p[0] as usize * 4 * L2);
                    let w1 = wp.add(p[1] as usize * 4 * L2);
                    let w2 = wp.add(p[2] as usize * 4 * L2);
                    let w3 = wp.add(p[3] as usize * 4 * L2);
                    for q in 0..4 {
                        a[q] = dot(a[q], vld1q_s8(w0.add(16 * q)), i0);
                        b[q] = dot(b[q], vld1q_s8(w1.add(16 * q)), i1);
                        c[q] = dot(c[q], vld1q_s8(w2.add(16 * q)), i2);
                        d[q] = dot(d[q], vld1q_s8(w3.add(16 * q)), i3);
                    }
                }
                for &g in quads.remainder() {
                    let (i0, w0) = (input(g), wp.add(g as usize * 4 * L2));
                    for q in 0..4 {
                        a[q] = dot(a[q], vld1q_s8(w0.add(16 * q)), i0);
                    }
                }
                for q in 0..4 {
                    vst1q_s32(out.as_mut_ptr().add(4 * q), vaddq_s32(vaddq_s32(a[q], b[q]), vaddq_s32(c[q], d[q])));
                }
            }
        };
    }
    layer1_neon_fn!(layer1_neon_dot, "neon,dotprod", |acc, w, i| vdotq_s32(acc, w, i));
    // Without the dot product instructions: 16-bit products, added in pairs
    // (at most 2 * 127 * 128, which fits), then pairs of those added to the sums.
    layer1_neon_fn!(layer1_neon, "neon", |acc, w, i| {
        let pairs = vpaddq_s16(vmull_s8(vget_low_s8(w), vget_low_s8(i)), vmull_high_s8(w, i));
        vpadalq_s16(acc, pairs)
    });

    /// `tail_scalar`, four outputs at a time, adding in the same order. `h1`
    /// stays in 4 NEON registers (`vmulq_laneq_f32`) with no stack round-trip.
    #[target_feature(enable = "neon")]
    pub unsafe fn tail_neon<const DUAL: bool, const WIDE: bool>(
        sums: &[i32; L2],
        mul: &[f32],
        b1: &[f32],
        w2: &[f32],
        b2: &[f32],
        w3: &[f32],
        b3: f32,
    ) -> f32 {
        let (zero, one) = (vdupq_n_f32(0.0), vdupq_n_f32(1.0));
        let clip = |v: float32x4_t| vminq_f32(vmaxq_f32(v, zero), one);
        let clip_sq = |v: float32x4_t| {
            let v = clip(v);
            vmulq_f32(v, v)
        };
        let mut h1 = [zero; 2 * L2 / 4];
        // Layer 1's last two sums as they are, the second taken from the first.
        let mut skip = 0f32;
        for q in 0..L2 / 4 {
            let s = vcvtq_f32_s32(vld1q_s32(sums.as_ptr().add(4 * q)));
            let v = vaddq_f32(vmulq_f32(s, vld1q_f32(mul.as_ptr().add(4 * q))), vld1q_f32(b1.as_ptr().add(4 * q)));
            if WIDE && q == L2 / 4 - 1 {
                skip = vgetq_lane_f32::<2>(v) - vgetq_lane_f32::<3>(v);
            }
            h1[q] = clip_sq(v);
            if DUAL {
                h1[L2 / 4 + q] = clip(v);
            }
        }
        // Layer 2: each input's row of 32 weights, times the input lane, added
        // to the 32 running outputs in 8 registers.
        let mut h2 = [zero; L3 / 4];
        let wp = w2.as_ptr();
        for (q, o) in h2.iter_mut().enumerate() {
            *o = vmulq_laneq_f32::<0>(vld1q_f32(wp.add(4 * q)), h1[0]);
        }
        macro_rules! add_row {
            ($j:expr, $vec:expr, $lane:literal) => {
                let row = wp.add($j * L3);
                for (q, o) in h2.iter_mut().enumerate() {
                    *o = vaddq_f32(*o, vmulq_laneq_f32::<$lane>(vld1q_f32(row.add(4 * q)), $vec));
                }
            };
        }
        add_row!(1, h1[0], 1);
        add_row!(2, h1[0], 2);
        add_row!(3, h1[0], 3);
        for g in 1..super::l2_inputs(DUAL) / 4 {
            let hv = h1[g];
            add_row!(4 * g, hv, 0);
            add_row!(4 * g + 1, hv, 1);
            add_row!(4 * g + 2, hv, 2);
            add_row!(4 * g + 3, hv, 3);
        }
        // Layer 3: accumulate in the same order as `tail_scalar` without
        // materialising a 24-register `z` array (which spills on NEON).
        let w3p = w3.as_ptr();
        let (lo, hi) = if WIDE {
            let mut lo = vmulq_f32(h1[0], vld1q_f32(w3p));
            let mut hi = vmulq_f32(h1[1], vld1q_f32(w3p.add(4)));
            for r in 1..2 * L2 / 8 {
                lo = vaddq_f32(lo, vmulq_f32(h1[2 * r], vld1q_f32(w3p.add(8 * r))));
                hi = vaddq_f32(hi, vmulq_f32(h1[2 * r + 1], vld1q_f32(w3p.add(8 * r + 4))));
            }
            for (q, o) in h2.iter_mut().enumerate() {
                *o = clip(vaddq_f32(*o, vld1q_f32(b2.as_ptr().add(4 * q))));
            }
            let w3_sq = w3p.add(2 * L2);
            for r in 0..L3 / 8 {
                let c0 = h2[2 * r];
                let c1 = h2[2 * r + 1];
                lo = vaddq_f32(lo, vmulq_f32(vmulq_f32(c0, c0), vld1q_f32(w3_sq.add(8 * r))));
                hi = vaddq_f32(hi, vmulq_f32(vmulq_f32(c1, c1), vld1q_f32(w3_sq.add(8 * r + 4))));
            }
            let w3_cl = w3p.add(2 * L2 + L3);
            for r in 0..L3 / 8 {
                lo = vaddq_f32(lo, vmulq_f32(h2[2 * r], vld1q_f32(w3_cl.add(8 * r))));
                hi = vaddq_f32(hi, vmulq_f32(h2[2 * r + 1], vld1q_f32(w3_cl.add(8 * r + 4))));
            }
            (lo, hi)
        } else {
            for (q, o) in h2.iter_mut().enumerate() {
                *o = clip(vaddq_f32(*o, vld1q_f32(b2.as_ptr().add(4 * q))));
            }
            let mut lo = vmulq_f32(vmulq_f32(h2[0], h2[0]), vld1q_f32(w3p));
            let mut hi = vmulq_f32(vmulq_f32(h2[1], h2[1]), vld1q_f32(w3p.add(4)));
            for r in 1..L3 / 8 {
                let c0 = h2[2 * r];
                let c1 = h2[2 * r + 1];
                lo = vaddq_f32(lo, vmulq_f32(vmulq_f32(c0, c0), vld1q_f32(w3p.add(8 * r))));
                hi = vaddq_f32(hi, vmulq_f32(vmulq_f32(c1, c1), vld1q_f32(w3p.add(8 * r + 4))));
            }
            (lo, hi)
        };
        let q = vaddq_f32(lo, hi);
        let r = vadd_f32(vget_low_f32(q), vget_high_f32(q));
        let out = (vget_lane_f32::<0>(r) + vget_lane_f32::<1>(r)) + b3;
        if WIDE { out + skip } else { out }
    }
}

/// The last piece accumulator computed for one perspective and king key, and
/// the pieces it was computed for.
struct CacheEntry {
    acc: Vec<i16>,
    by_color: [u64; 2],
    by_type: [u64; 7],
}

/// The last threat+pawn-pair sum computed for one perspective and mirroring
/// (`key & 1`), shared across all king buckets on the same half of the board.
struct ThrCache {
    thr: Vec<i16>,
    thr_list: [u32; MAX_THREATS],
    thr_n: usize,
    pawns: [u64; 2],
}

/// Per-thread accumulators for a `BucketNet`, one pair per search ply.
pub struct BucketState {
    hl: usize,
    /// `[ply][perspective]`, each `hl` wide, in one allocation.
    acc: Vec<i16>,
    key: Vec<[usize; 2]>,
    ok: Vec<[bool; 2]>,
    mv: Vec<Option<Move>>,
    /// `[perspective][king key]` piece-square cache.
    cache: Vec<CacheEntry>,
    /// `[perspective * 2 + mirrored]` threat+pawn-pair cache.
    thr_cache: Box<[ThrCache; 4]>,
    keys: usize,
    /// Layer 1 inputs and the indices / bitset of the nonzero ones.
    x: Vec<u8>,
    nnz: Vec<u16>,
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    bits: Vec<u64>,
    /// The threats the last move stepped over ended and started, and the keys
    /// of the two positions they are for.
    thr_added: IdxList<MAX_THREATS>,
    thr_removed: IdxList<MAX_THREATS>,
    thr_keys: [u64; 2],
    /// The rows of those threats, for each perspective.
    thr_rows: Box<[ThreatStep; 2]>,
    /// Cached `gen_threats` result for `refresh`, reused when both perspectives
    /// refresh on the same position.
    thr_gen_key: u64,
    thr_gen_list: [u32; MAX_THREATS],
    thr_gen_n: usize,
}

impl BucketState {
    pub fn new(net: &BucketNet, max_ply: usize) -> BucketState {
        let keys = net.input_buckets * 2;
        let cache = (0..2 * keys)
            .map(|_| CacheEntry {
                acc: net.ft_b.clone(),
                by_color: [0; 2],
                by_type: [0; 7],
            })
            .collect();
        let thr_len = if net.thr_w.is_empty() { 0 } else { net.hl };
        let thr_cache = Box::new(std::array::from_fn(|_| ThrCache {
            thr: vec![0; thr_len],
            thr_list: [0; MAX_THREATS],
            thr_n: 0,
            pawns: [0; 2],
        }));
        BucketState {
            hl: net.hl,
            acc: vec![0; max_ply * 2 * net.hl],
            key: vec![[0; 2]; max_ply],
            ok: vec![[false; 2]; max_ply],
            mv: vec![None; max_ply],
            cache,
            thr_cache,
            keys,
            x: vec![0; net.hl],
            // Room for a full group of 8 written past the last nonzero input.
            nnz: vec![0; net.hl / 4 + 8],
            bits: vec![0; (net.hl / 4).div_ceil(64)],
            thr_added: IdxList::new(),
            thr_removed: IdxList::new(),
            thr_keys: [0; 2],
            thr_rows: Box::new([ThreatStep::new(), ThreatStep::new()]),
            thr_gen_key: 0,
            thr_gen_list: [0; MAX_THREATS],
            thr_gen_n: 0,
        }
    }

    /// Start a new stack: the position at ply 0 is unrelated to anything before.
    pub fn reset(&mut self) {
        self.ok[0] = [false; 2];
    }

    /// Register the position at ply `j`: its accumulators are not computed yet.
    #[cfg(test)]
    #[inline(always)]
    pub fn push(&mut self, j: usize) {
        self.ok[j] = [false; 2];
        self.mv[j] = None;
    }

    /// Register the position at ply `j` reached by `mv` (enables fast-path diffing).
    #[inline(always)]
    pub fn push_move(&mut self, j: usize, mv: Move) {
        self.ok[j] = [false; 2];
        self.mv[j] = Some(mv);
    }

    /// Update the piece-square cache entry for `(persp, key)` to match `pos`,
    /// writing the updated piece sum into `self.acc[ply][persp]` as well.
    /// Returns the cache index.
    fn sync_piece_cache(&mut self, net: &BucketNet, pos: &Position, ply: usize, persp: usize, key: usize) -> usize {
        let hl = self.hl;
        let ci = persp * self.keys + key;
        let e = &mut self.cache[ci];
        let (mut adds, mut subs) = ([0usize; 32], [0usize; 32]);
        let (mut na, mut ns) = (0, 0);
        for c in 0..2 {
            for pt in PAWN..=KING {
                let now = pos.by_color[c] & pos.by_type[pt];
                let was = e.by_color[c] & e.by_type[pt];
                let pc = make_piece(c, pt);
                let mut gone = was & !now;
                while gone != 0 {
                    subs[ns] = feature(persp, key, pc, gone.trailing_zeros() as usize);
                    ns += 1;
                    gone &= gone - 1;
                }
                let mut new = now & !was;
                while new != 0 {
                    adds[na] = feature(persp, key, pc, new.trailing_zeros() as usize);
                    na += 1;
                    new &= new - 1;
                }
            }
        }
        e.by_color = pos.by_color;
        e.by_type = pos.by_type;
        let at = (ply * 2 + persp) * hl;
        let dst = &mut self.acc[at..at + hl];
        crate::small::apply_refresh(dst, &mut e.acc, &net.ft_w, &adds[..na], &subs[..ns]);
        ci
    }

    /// Perspective `persp` of ply `ply` from the cache entry for its king key,
    /// updating the piece cache, the shared mirroring threat cache, and
    /// `self.acc[ply][persp]`.
    fn refresh(&mut self, net: &BucketNet, pos: &Position, ply: usize, persp: usize) {
        let key = net.king_key(pos, persp);
        let hl = self.hl;
        self.sync_piece_cache(net, pos, ply, persp, key);
        let at = (ply * 2 + persp) * hl;
        // The threats' sum is cached per (perspective, mirror) and shared across
        // all king buckets on that wing, so most refreshes only diff a few rows.
        if !net.thr_w.is_empty() {
            if self.thr_gen_key != pos.key {
                self.thr_gen_n = gen_threats(pos, &mut self.thr_gen_list);
                self.thr_gen_key = pos.key;
            }
            let list = &self.thr_gen_list[..self.thr_gen_n];
            let n = list.len();
            let tc = &mut self.thr_cache[persp * 2 + (key & 1)];
            let (mut added, mut removed) = ([0u32; MAX_THREATS], [0u32; MAX_THREATS]);
            let (mut na, mut ns) = (0, 0);
            let old = &tc.thr_list[..tc.thr_n];
            let (mut i, mut k) = (0, 0);
            // Both lists are in ascending order.
            while i < old.len() || k < n {
                if k == n || (i < old.len() && old[i] < list[k]) {
                    removed[ns] = old[i];
                    ns += 1;
                    i += 1;
                } else if i == old.len() || list[k] < old[i] {
                    added[na] = list[k];
                    na += 1;
                    k += 1;
                } else {
                    i += 1;
                    k += 1;
                }
            }
            let from_zero = na + ns > n;
            let (add_slice, rem_slice) = if from_zero { (list, &[][..]) } else { (&added[..na], &removed[..ns]) };
            let rows = &mut self.thr_rows[persp];
            rows.na = threat_rows(&net.luts, add_slice, persp, key, &mut rows.a);
            rows.ns = threat_rows(&net.luts, rem_slice, persp, key, &mut rows.s);
            let now_pawns = pawns(pos);
            if net.pairs {
                // The cached sum holds the cached position's pawn pairs too.
                rows.pair_step(persp, key, if from_zero { [0; 2] } else { tc.pawns }, now_pawns);
            }
            let dst = &mut self.acc[at..at + hl];
            apply_threats_refresh(dst, &mut tc.thr, &net.thr_w, rows.adds(), rows.subs(), from_zero);
            tc.thr_list[..n].copy_from_slice(list);
            tc.thr_n = n;
            tc.pawns = now_pawns;
        }
        self.key[ply][persp] = key;
        self.ok[ply][persp] = true;
    }

    /// Hybrid step when `persp`'s king changed bucket on the same wing
    /// (`(old_key ^ new_key) & 1 == 0`): swaps the piece-square sum via the
    /// piece cache while updating threats+pawn-pairs incrementally in one pass.
    fn hybrid_step(&mut self, net: &BucketNet, p0: &Position, p1: &Position, j: usize, persp: usize, old_key: usize, new_key: usize) {
        let old_ci = self.sync_piece_cache(net, p0, j, persp, old_key);
        let new_ci = self.sync_piece_cache(net, p1, j, persp, new_key);
        self.threat_step_rows(net, p0, p1, self.mv[j], persp, new_key);
        let hl = self.hl;
        let rows = &self.thr_rows[persp];
        let (lo, hi) = self.acc.split_at_mut(j * 2 * hl);
        let prev = &lo[((j - 1) * 2 + persp) * hl..((j - 1) * 2 + persp + 1) * hl];
        let dst = &mut hi[persp * hl..(persp + 1) * hl];
        apply_step_delta(
            dst,
            prev,
            &self.cache[old_ci].acc,
            &self.cache[new_ci].acc,
            &net.thr_w,
            rows.adds(),
            rows.subs(),
        );
        self.key[j][persp] = new_key;
        self.ok[j][persp] = true;
    }

    /// Incremental step for one perspective from ply `j - 1` to `j` (king key unchanged).
    #[inline(always)]
    fn step_persp(&mut self, net: &BucketNet, p0: &Position, p1: &Position, j: usize, persp: usize) {
        let hl = self.hl;
        let key = self.key[j - 1][persp];
        self.key[j][persp] = key;
        let mv = self.mv[j];
        if mv == Some(Move::NONE) {
            let (lo, hi) = self.acc.split_at_mut(j * 2 * hl);
            let prev = &lo[((j - 1) * 2 + persp) * hl..((j - 1) * 2 + persp + 1) * hl];
            let dst = &mut hi[persp * hl..(persp + 1) * hl];
            dst.copy_from_slice(prev);
            self.ok[j][persp] = true;
            return;
        }
        let (mut adds, mut subs) = ([0usize; 4], [0usize; 4]);
        let (mut na, mut ns) = (0, 0);
        let fast_mv = mv.filter(|m| {
            let f = m.flag();
            f != FLAG_EP && f != FLAG_KCASTLE && f != FLAG_QCASTLE
        });
        if let Some(m) = fast_mv {
            let (from, to) = (m.from(), m.to());
            let (mover, cap, placed) = (p0.board[from], p0.board[to], p1.board[to]);
            subs[0] = feature(persp, key, mover, from);
            ns = 1;
            if cap != 0 {
                subs[1] = feature(persp, key, cap, to);
                ns = 2;
            }
            adds[0] = feature(persp, key, placed, to);
            na = 1;
        } else {
            let mut changed = (p0.by_color[0] ^ p1.by_color[0]) | (p0.by_color[1] ^ p1.by_color[1]);
            for pt in PAWN..=KING {
                changed |= p0.by_type[pt] ^ p1.by_type[pt];
            }
            if changed == 0 {
                let (lo, hi) = self.acc.split_at_mut(j * 2 * hl);
                let prev = &lo[((j - 1) * 2 + persp) * hl..((j - 1) * 2 + persp + 1) * hl];
                let dst = &mut hi[persp * hl..(persp + 1) * hl];
                dst.copy_from_slice(prev);
                self.ok[j][persp] = true;
                return;
            }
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
        }
        let tp = net.ft_w.as_ptr();
        for &f in adds[..na].iter().chain(&subs[..ns]) {
            prefetch_ft_row(unsafe { tp.add(f * hl) }, hl);
        }
        if net.thr_w.is_empty() {
            let (lo, hi) = self.acc.split_at_mut(j * 2 * hl);
            let prev = &lo[((j - 1) * 2 + persp) * hl..((j - 1) * 2 + persp + 1) * hl];
            let dst = &mut hi[persp * hl..(persp + 1) * hl];
            apply(dst, prev, net, &adds[..na], &subs[..ns]);
        } else {
            self.threat_step_rows(net, p0, p1, mv, persp, key);
            let rows = &self.thr_rows[persp];
            let (lo, hi) = self.acc.split_at_mut(j * 2 * hl);
            let prev = &lo[((j - 1) * 2 + persp) * hl..((j - 1) * 2 + persp + 1) * hl];
            let dst = &mut hi[persp * hl..(persp + 1) * hl];
            apply_step(dst, prev, net, &adds[..na], &subs[..ns], rows.adds(), rows.subs());
        }
        self.ok[j][persp] = true;
    }

    /// Finds the threat rows a step from `p0` to `p1` adds and removes for
    /// `persp` (into `self.thr_rows[persp]`) and asks for them from memory, so
    /// that they are on their way while the rest of the step is prepared.
    #[inline(always)]
    fn threat_step_rows(&mut self, net: &BucketNet, p0: &Position, p1: &Position, mv: Option<Move>, persp: usize, key: usize) {
        // Both perspectives use the same lists: found once per move.
        if self.thr_keys != [p0.key, p1.key] {
            self.thr_added.clear();
            self.thr_removed.clear();
            if let Some(m) = mv {
                threat_changes_move(p0, p1, m, &mut self.thr_added, &mut self.thr_removed);
            } else {
                threat_changes_inc(p0, p1, &mut self.thr_added, &mut self.thr_removed);
            }
            self.thr_keys = [p0.key, p1.key];
        }
        let rows = &mut self.thr_rows[persp];
        rows.na = threat_rows(&net.luts, self.thr_added.as_slice(), persp, key, &mut rows.a);
        rows.ns = threat_rows(&net.luts, self.thr_removed.as_slice(), persp, key, &mut rows.s);
        if net.pairs {
            rows.pair_step(persp, key, pawns(p0), pawns(p1));
        }
        let w = net.thr_w.as_ptr();
        for &r in rows.adds().iter().chain(rows.subs()) {
            prefetch_threat_row(w.wrapping_add(r as usize * self.hl), self.hl);
        }
    }

    /// Ensure `self.acc[ply][persp]` is up to date.
    fn ensure(&mut self, net: &BucketNet, stack: &[Position], ply: usize, persp: usize) {
        if self.ok[ply][persp] {
            return;
        }
        let mut k = ply;
        while !self.ok[k][persp] && k > 0 {
            k -= 1;
        }
        if !self.ok[k][persp] {
            self.refresh(net, &stack[ply], ply, persp);
            return;
        }
        let mut cur_key = self.key[k][persp];
        let has_threats = !net.thr_w.is_empty();
        // If the king crossed the centre files (mirroring flipped), threats must
        // be refreshed; without threats, any bucket change is a cheap refresh.
        let need_refresh = (k + 1..=ply).any(|j| {
            let nk = net.king_key(&stack[j], persp);
            if has_threats { (nk ^ cur_key) & 1 != 0 } else { nk != cur_key }
        });
        if need_refresh {
            let target = net.king_key(&stack[ply], persp);
            k = ply;
            while net.king_key(&stack[k - 1], persp) == target {
                k -= 1;
            }
            self.refresh(net, &stack[k], k, persp);
            cur_key = target;
        }
        for j in k + 1..=ply {
            let nk = net.king_key(&stack[j], persp);
            if nk == cur_key {
                self.step_persp(net, &stack[j - 1], &stack[j], j, persp);
            } else {
                self.hybrid_step(net, &stack[j - 1], &stack[j], j, persp, cur_key, nk);
                cur_key = nk;
            }
        }
    }

    /// Incremental step for both perspectives together from ply `j - 1` to `j`
    /// (neither king key changed), overlapping persp 1's prefetches with persp 0's
    /// update and computing `changed` / `threat_changes_move` only once.
    #[inline(always)]
    fn step_both(&mut self, net: &BucketNet, p0: &Position, p1: &Position, j: usize, k0: usize, k1: usize) {
        let hl = self.hl;
        self.key[j] = [k0, k1];
        let mv = self.mv[j];
        if mv == Some(Move::NONE) {
            let (lo, hi) = self.acc.split_at_mut(j * 2 * hl);
            hi[..2 * hl].copy_from_slice(&lo[(j - 1) * 2 * hl..j * 2 * hl]);
            self.ok[j] = [true, true];
            return;
        }
        let (mut adds, mut subs) = ([[0usize; 4]; 2], [[0usize; 4]; 2]);
        let (mut na, mut ns) = ([0usize; 2], [0usize; 2]);
        let fast_mv = mv.filter(|m| {
            let f = m.flag();
            f != FLAG_EP && f != FLAG_KCASTLE && f != FLAG_QCASTLE
        });
        if let Some(m) = fast_mv {
            let (from, to) = (m.from(), m.to());
            let (mover, cap, placed) = (p0.board[from], p0.board[to], p1.board[to]);
            subs[0][0] = feature(0, k0, mover, from);
            subs[1][0] = feature(1, k1, mover, from);
            ns = [1, 1];
            if cap != 0 {
                subs[0][1] = feature(0, k0, cap, to);
                subs[1][1] = feature(1, k1, cap, to);
                ns = [2, 2];
            }
            adds[0][0] = feature(0, k0, placed, to);
            adds[1][0] = feature(1, k1, placed, to);
            na = [1, 1];
        } else {
            let mut changed = (p0.by_color[0] ^ p1.by_color[0]) | (p0.by_color[1] ^ p1.by_color[1]);
            for pt in PAWN..=KING {
                changed |= p0.by_type[pt] ^ p1.by_type[pt];
            }
            if changed == 0 {
                let (lo, hi) = self.acc.split_at_mut(j * 2 * hl);
                hi[..2 * hl].copy_from_slice(&lo[(j - 1) * 2 * hl..j * 2 * hl]);
                self.ok[j] = [true, true];
                return;
            }
            let mut c = changed;
            while c != 0 {
                let sq = c.trailing_zeros() as usize;
                c &= c - 1;
                let (old, new) = (p0.board[sq], p1.board[sq]);
                if old != 0 {
                    if ns[0] < 4 {
                        subs[0][ns[0]] = feature(0, k0, old, sq);
                        ns[0] += 1;
                    }
                    if ns[1] < 4 {
                        subs[1][ns[1]] = feature(1, k1, old, sq);
                        ns[1] += 1;
                    }
                }
                if new != 0 {
                    if na[0] < 4 {
                        adds[0][na[0]] = feature(0, k0, new, sq);
                        na[0] += 1;
                    }
                    if na[1] < 4 {
                        adds[1][na[1]] = feature(1, k1, new, sq);
                        na[1] += 1;
                    }
                }
            }
        }
        let tp = net.ft_w.as_ptr();
        for persp in 0..2 {
            for &f in adds[persp][..na[persp]].iter().chain(&subs[persp][..ns[persp]]) {
                prefetch_ft_row(unsafe { tp.add(f * hl) }, hl);
            }
        }
        let threats = !net.thr_w.is_empty();
        if threats {
            self.threat_step_rows(net, p0, p1, mv, 0, k0);
            self.threat_step_rows(net, p0, p1, mv, 1, k1);
        }
        let rows = &self.thr_rows;
        let (lo, hi) = self.acc.split_at_mut(j * 2 * hl);
        for persp in 0..2 {
            let prev = &lo[((j - 1) * 2 + persp) * hl..((j - 1) * 2 + persp + 1) * hl];
            let dst = &mut hi[persp * hl..(persp + 1) * hl];
            if threats {
                apply_step(dst, prev, net, &adds[persp][..na[persp]], &subs[persp][..ns[persp]], rows[persp].adds(), rows[persp].subs());
            } else {
                apply(dst, prev, net, &adds[persp][..na[persp]], &subs[persp][..ns[persp]]);
            }
        }
        self.ok[j] = [true, true];
    }

    /// Network output for `stack[ply]` from the side to move's point of view, in
    /// the search's internal score units.
    pub fn evaluate(&mut self, net: &BucketNet, stack: &[Position], ply: usize) -> i32 {
        if !(self.ok[ply][0] && self.ok[ply][1]) {
            // Fast path: when both perspectives share the same valid ancestor ply
            // and neither king changed bucket on the way, step both together ply
            // by ply so `threat_changes_inc` runs once per ply and persp 1's
            // prefetches overlap with persp 0's update.
            let mut k = ply;
            while k > 0 && !self.ok[k][0] && !self.ok[k][1] {
                k -= 1;
            }
            if k < ply && self.ok[k][0] && self.ok[k][1] {
                let (k0, k1) = (self.key[k][0], self.key[k][1]);
                if (k + 1..=ply).all(|j| net.king_key(&stack[j], 0) == k0 && net.king_key(&stack[j], 1) == k1) {
                    for j in k + 1..=ply {
                        self.step_both(net, &stack[j - 1], &stack[j], j, k0, k1);
                    }
                } else {
                    self.ensure(net, stack, ply, WHITE);
                    self.ensure(net, stack, ply, BLACK);
                }
            } else {
                self.ensure(net, stack, ply, WHITE);
                self.ensure(net, stack, ply, BLACK);
            }
        }
        let pos = &stack[ply];
        let out = self.forward(net, ply, pos.stm, net.head(pos));
        (out * net.out_mul).round().clamp(-30_000.0, 30_000.0) as i32
    }

    /// The network's float output for the accumulators of `ply`.
    fn forward(&mut self, net: &BucketNet, ply: usize, stm: usize, ob: usize) -> f32 {
        let hl = self.hl;
        let us = &self.acc[(ply * 2 + stm) * hl..(ply * 2 + stm + 1) * hl];
        let them = &self.acc[(ply * 2 + (stm ^ 1)) * hl..(ply * 2 + (stm ^ 1) + 1) * hl];
        let mut sums = [0i32; L2];
        #[cfg(target_arch = "aarch64")]
        if simd::level() == Level::NeonDot {
            // SAFETY: `level() == NeonDot` guarantees NEON + dotprod; `bits`
            // holds `(hl / 4).div_ceil(64)` words.
            unsafe {
                arm::activate_neon_bits(us, them, net.q0, &mut self.x, &mut self.bits);
                arm::layer1_neon_dot_bits(&self.x, &self.bits, &net.l1_g[ob * hl * L2..(ob + 1) * hl * L2], &mut sums);
            }
        } else {
            let n = activate(us, them, net.q0, &mut self.x, &mut self.nnz);
            layer1(&self.x, &self.nnz[..n], &net.l1_g[ob * hl * L2..(ob + 1) * hl * L2], &mut sums);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let n = activate(us, them, net.q0, &mut self.x, &mut self.nnz);
            layer1(&self.x, &self.nnz[..n], &net.l1_g[ob * hl * L2..(ob + 1) * hl * L2], &mut sums);
        }
        let (r1, r2) = (ob * L2..(ob + 1) * L2, ob * L3..(ob + 1) * L3);
        let n3 = if net.wide { L3_WIDE } else { L3 };
        let (mul, b1, b2, w3, b3) = (&net.l1_mul[r1.clone()], &net.l1_b[r1], &net.l2_b[r2], &net.l3_w[ob * n3..(ob + 1) * n3], net.l3_b[ob]);
        let n2 = l2_inputs(net.dual);
        let w2 = &net.l2_t[ob * n2 * L3..(ob + 1) * n2 * L3];
        match (net.dual, net.wide) {
            (true, true) => tail::<true, true>(&sums, mul, b1, w2, b2, w3, b3),
            (true, false) => tail::<true, false>(&sums, mul, b1, w2, b2, w3, b3),
            _ => tail::<false, false>(&sums, mul, b1, w2, b2, w3, b3),
        }
    }

    /// The network output in centipawns for the position alone.
    #[cfg(test)]
    fn eval_cp(&mut self, net: &BucketNet, pos: &Position) -> f32 {
        self.reset();
        let stack = [pos.clone()];
        self.evaluate(net, &stack, 0);
        self.forward(net, 0, pos.stm, net.head(pos)) * net.out_mul * 100.0 / INTERNAL_PER_100CP
    }
}

// ---------------------------------------------------------------------------
// Reordering the hidden units of a network file.
//
// Layer 1 skips its inputs four at a time, so it only gains from the many zero
// inputs when zeros share a group. Which units are nonzero together depends on
// the trained weights; this puts units that are, on sample positions, into the
// same groups. Unit `k` of the first half and `k` of the second are multiplied
// together, and the product is input `k` for the side to move and `half + k`
// for the other side, so a pair moves as one and the same order serves both.
// The network computes exactly what it did before.
// ---------------------------------------------------------------------------

/// Layer 1 groups (of four inputs) that are not all zero, per evaluation, on
/// the sample positions: before and after reordering.
pub struct Reordered {
    pub file: Vec<u8>,
    pub groups_before: f64,
    pub groups_after: f64,
    pub groups_total: usize,
}

/// `data` (a bucketed network file) with its hidden units reordered for
/// `positions`, checked to evaluate every one of them exactly as before.
pub fn reorder(data: &[u8], positions: &[Position]) -> Result<Reordered, String> {
    let net = BucketNet::from_bytes(data)?;
    if positions.is_empty() {
        return Err("no positions to measure on".into());
    }
    let (hl, half) = (net.hl, net.hl / 2);
    // One bit per (position, side) for each product: was it nonzero?
    let words = (2 * positions.len()).div_ceil(64);
    let mut on = vec![0u64; half * words];
    let mut state = BucketState::new(&net, 2);
    let mut before = Vec::with_capacity(positions.len());
    for (p, pos) in positions.iter().enumerate() {
        state.reset();
        before.push(state.evaluate(&net, std::slice::from_ref(pos), 0));
        for side in 0..2 {
            let bit = 2 * p + side;
            for k in 0..half {
                if state.x[side * half + k] != 0 {
                    on[k * words + bit / 64] |= 1 << (bit % 64);
                }
            }
        }
    }
    let row = |k: usize| &on[k * words..(k + 1) * words];
    let count3 = |a: &[u64], b: &[u64], c: &[u64]| -> Vec<u64> { (0..words).map(|w| a[w] | b[w] | c[w]).collect() };
    let with = |rest: &[u64], k: usize| -> u64 { rest.iter().zip(row(k)).map(|(r, x)| (r | x).count_ones() as u64).sum() };
    let total = |order: &[usize]| -> u64 {
        order.chunks_exact(4).map(|g| with(&count3(row(g[0]), row(g[1]), row(g[2])), g[3])).sum()
    };
    let identity: Vec<usize> = (0..half).collect();
    let cost_before = total(&identity);

    // Start with the rarely nonzero units together, then swap units between
    // groups for as long as a swap lowers the number of nonzero groups.
    let mut order = identity.clone();
    order.sort_by_key(|&k| row(k).iter().map(|w| w.count_ones() as u64).sum::<u64>());
    // `rest[i]`: the other three members of unit `order[i]`'s group, or-ed.
    let rest_of = |order: &[usize], i: usize| -> Vec<u64> {
        let g = i / 4 * 4;
        let o: Vec<usize> = (g..g + 4).filter(|&j| j != i).map(|j| order[j]).collect();
        count3(row(o[0]), row(o[1]), row(o[2]))
    };
    let mut rest: Vec<Vec<u64>> = (0..half).map(|i| rest_of(&order, i)).collect();
    let mut cost: Vec<u64> = (0..half / 4).map(|g| with(&rest[4 * g], order[4 * g])).collect();
    for _sweep in 0..40 {
        let mut improved = false;
        for i in 0..half {
            for j in (i / 4 * 4 + 4)..half {
                let (gi, gj) = (i / 4, j / 4);
                let (ci, cj) = (with(&rest[i], order[j]), with(&rest[j], order[i]));
                if ci + cj < cost[gi] + cost[gj] {
                    order.swap(i, j);
                    (cost[gi], cost[gj]) = (ci, cj);
                    for g in [gi, gj] {
                        for m in 4 * g..4 * g + 4 {
                            rest[m] = rest_of(&order, m);
                        }
                    }
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }
    let cost_after: u64 = cost.iter().sum();

    // New unit `n` is old unit `order[n]`, in both halves of every row.
    let old = |n: usize| if n < half { order[n] } else { half + order[n - half] };
    let mut file = data.to_vec();
    let mut at = net.body_at;
    let threat_rows = net.thr_w.len() / hl;
    for (rows, size) in [(768 * net.input_buckets + 1, 2), (threat_rows, 1), (net.heads * L2, 1)] {
        for _ in 0..rows {
            for n in 0..hl {
                let from = at + old(n) * size;
                file[at + n * size..at + (n + 1) * size].copy_from_slice(&data[from..from + size]);
            }
            at += hl * size;
        }
    }
    let new_net = BucketNet::from_bytes(&file)?;
    let mut state = BucketState::new(&new_net, 2);
    for (pos, &was) in positions.iter().zip(&before) {
        state.reset();
        if state.evaluate(&new_net, std::slice::from_ref(pos), 0) != was {
            return Err(format!("the reordered network evaluates {} differently", pos.to_fen()));
        }
    }
    let per_eval = |c: u64| c as f64 / positions.len() as f64;
    Ok(Reordered { file, groups_before: per_eval(cost_before), groups_after: per_eval(cost_after), groups_total: hl / 4 })
}

/// `reordernet IN OUT POSITIONS [samples=20000]`: writes `IN` reordered for
/// positions taken evenly from the first part of a datagen text file.
pub fn reorder_command(args: &[&str]) -> Result<String, String> {
    let [input, output, sample_file, rest @ ..] = args else {
        return Err("usage: reordernet IN.esprnet OUT.esprnet POSITIONS.txt [samples]".into());
    };
    let samples: usize = match rest.first() {
        Some(v) => v.parse().map_err(|_| format!("samples needs a number, got {v}"))?,
        None => 20_000,
    };
    let data = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
    if !BucketNet::is_bucketed_file(&data) {
        return Err(format!("{input}: not a bucketed network file"));
    }
    let positions = sample_positions(sample_file, samples)?;
    let r = reorder(&data, &positions)?;
    std::fs::write(output, &r.file).map_err(|e| format!("{output}: {e}"))?;
    Ok(format!(
        "{} positions; nonzero groups per evaluation {:.1} -> {:.1} of {}; evaluations unchanged; wrote {output}",
        positions.len(),
        r.groups_before,
        r.groups_after,
        r.groups_total
    ))
}

/// Up to `samples` positions from a datagen text file, every 25th line: nearby
/// lines are consecutive positions of one game.
fn sample_positions(sample_file: &str, samples: usize) -> Result<Vec<Position>, String> {
    use std::io::BufRead;
    let file = std::fs::File::open(sample_file).map_err(|e| format!("{sample_file}: {e}"))?;
    let mut positions = Vec::with_capacity(samples);
    for line in std::io::BufReader::new(file).lines().step_by(25) {
        let line = line.map_err(|e| format!("{sample_file}: {e}"))?;
        if let Ok(pos) = Position::from_fen(line.split('|').next().unwrap_or("").trim()) {
            positions.push(pos);
        }
        if positions.len() == samples {
            break;
        }
    }
    Ok(positions)
}

/// `netstats NET POSITIONS [samples=20000]`: how much of a network the sample
/// positions use. A hidden unit that is never above zero, a pairwise product
/// that is never nonzero and a later unit stuck at 0 or 1 add nothing to any
/// evaluation ("dead"); weights at the trainer's limits were cut off there.
pub fn stats_command(args: &[&str]) -> Result<String, String> {
    use std::fmt::Write;
    let [input, sample_file, rest @ ..] = args else {
        return Err("usage: netstats NET.esprnet POSITIONS.txt [samples]".into());
    };
    let samples: usize = match rest.first() {
        Some(v) => v.parse().map_err(|_| format!("samples needs a number, got {v}"))?,
        None => 20_000,
    };
    let data = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
    let net = BucketNet::from_bytes(&data)?;
    let positions = sample_positions(sample_file, samples)?;
    if positions.is_empty() {
        return Err("no positions to measure on".into());
    }
    let (hl, half, q0) = (net.hl, net.hl / 2, net.q0);
    // Per hidden unit, over both perspectives of every position.
    let (mut pos_n, mut sat_n) = (vec![0u64; hl], vec![0u64; hl]);
    let mut prod_n = vec![0u64; half];
    let mut prod_sum = vec![0u64; half];
    // Per output bucket: positions, and per later unit how often it is 0 / 1.
    let heads = net.heads;
    let mut ob_n = vec![0u64; heads];
    let mut h1 = vec![[0u64; 2]; heads * L2];
    let mut h2 = vec![[0u64; 2]; heads * L3];
    let mut state = BucketState::new(&net, 2);
    for pos in &positions {
        state.reset();
        state.evaluate(&net, std::slice::from_ref(pos), 0);
        let ob = net.head(pos);
        let us = state.acc[pos.stm * hl..(pos.stm + 1) * hl].to_vec();
        let them = state.acc[(pos.stm ^ 1) * hl..((pos.stm ^ 1) + 1) * hl].to_vec();
        for acc in [&us, &them] {
            for (u, &v) in acc.iter().enumerate() {
                pos_n[u] += u64::from(v > 0);
                sat_n[u] += u64::from(v as i32 >= q0);
            }
        }
        let n = activate_scalar(&us, &them, q0, &mut state.x, &mut state.nnz);
        for i in 0..hl {
            prod_n[i % half] += u64::from(state.x[i] != 0);
            prod_sum[i % half] += state.x[i] as u64;
        }
        let mut sums = [0i32; L2];
        layer1_scalar(&state.x, &state.nnz[..n], &net.l1_g[ob * hl * L2..(ob + 1) * hl * L2], &mut sums);
        ob_n[ob] += 1;
        let n2 = l2_inputs(net.dual);
        let mut a1 = [0f32; 2 * L2];
        for j in 0..L2 {
            let v = sums[j] as f32 * net.l1_mul[ob * L2 + j] + net.l1_b[ob * L2 + j];
            h1[ob * L2 + j][0] += u64::from(v <= 0.0);
            h1[ob * L2 + j][1] += u64::from(v >= 1.0);
            a1[j] = v.clamp(0.0, 1.0).powi(2);
            a1[L2 + j] = v.clamp(0.0, 1.0);
        }
        for k in 0..L3 {
            let v = net.l2_b[ob * L3 + k] + (0..n2).map(|j| a1[j] * net.l2_t[(ob * n2 + j) * L3 + k]).sum::<f32>();
            h2[ob * L3 + k][0] += u64::from(v <= 0.0);
            h2[ob * L3 + k][1] += u64::from(v >= 1.0);
        }
    }
    let total = 2 * positions.len() as u64;
    let rare = (total / 1000).max(1);
    let mut out = format!("{} positions, hidden size {hl}\n", positions.len());
    let never = (0..hl).filter(|&u| pos_n[u] == 0).count();
    let seldom = (0..hl).filter(|&u| pos_n[u] > 0 && pos_n[u] < rare).count();
    let always = (0..hl).filter(|&u| sat_n[u] + rare > total).count();
    let _ = writeln!(out, "hidden units: {never} never above zero, {seldom} above zero in under 0.1%, {always} at the top in over 99.9%");
    let dead = (0..half).filter(|&k| prod_n[k] == 0).count();
    let faint = (0..half).filter(|&k| prod_n[k] > 0 && prod_n[k] < rare).count();
    let _ = writeln!(out, "pairwise products ({half}): {dead} never nonzero, {faint} nonzero in under 0.1%");
    let mut act: Vec<f64> = (0..half).map(|k| prod_n[k] as f64 / total as f64).collect();
    act.sort_by(|a, b| a.total_cmp(b));
    let q = |f: f64| 100.0 * act[((half - 1) as f64 * f) as usize];
    let _ = writeln!(
        out,
        "  share of evaluations a product is nonzero in: least {:.2}%, 5th percentile {:.2}%, quarter {:.1}%, median {:.1}%, three quarters {:.1}%, most {:.1}%",
        q(0.0), q(0.05), q(0.25), q(0.5), q(0.75), q(1.0)
    );
    let mean: f64 = prod_sum.iter().sum::<u64>() as f64 / (total as f64 * half as f64);
    let _ = writeln!(out, "  mean product {mean:.2} of {}", (q0 * q0) >> PRODUCT_SHIFT);
    // Layer 1's weights for each input, over every bucket and row.
    let l1_max = |i: usize| -> i32 {
        (0..heads * L2)
            .map(|r| {
                let (b, j) = (r / L2, r % L2);
                (net.l1_g[b * hl * L2 + (i / 4) * 4 * L2 + j * 4 + i % 4] as i32).abs()
            })
            .max()
            .unwrap_or(0)
    };
    let zero_in = (0..hl).filter(|&i| l1_max(i) == 0).count();
    let weak_in = (0..hl).filter(|&i| (1..=2).contains(&l1_max(i))).count();
    let _ = writeln!(out, "layer 1 inputs ({hl}): {zero_in} with every weight zero, {weak_in} with none beyond 2 of 127");
    for (name, units, counts) in [("layer 1 outputs", L2, &h1), ("layer 2 outputs", L3, &h2)] {
        let (mut zero, mut one, mut seen) = (0, 0, 0);
        for b in 0..heads {
            if ob_n[b] < 200 {
                continue;
            }
            seen += units;
            let lim = ob_n[b] - ob_n[b] / 1000;
            zero += (0..units).filter(|&j| counts[b * units + j][0] >= lim).count();
            one += (0..units).filter(|&j| counts[b * units + j][1] >= lim).count();
        }
        let _ = writeln!(out, "{name} ({seen} in buckets with 200+ positions): {zero} at zero in over 99.9%, {one} at one in over 99.9%");
    }
    let _ = writeln!(out, "positions per output bucket: {ob_n:?}");
    for b in (0..heads).filter(|&b| heads <= OUTPUT_BUCKETS || ob_n[b] >= 200) {
        let n = ob_n[b].max(1) as f64;
        let live: Vec<String> = (0..L2).map(|j| format!("{:.0}", 100.0 * (ob_n[b] - h1[b * L2 + j][0]) as f64 / n)).collect();
        let bias: Vec<String> = (0..L2).map(|j| format!("{:.2}", net.l1_b[b * L2 + j])).collect();
        let _ = writeln!(out, "  bucket {b} layer 1: % above zero [{}]; biases [{}]", live.join(" "), bias.join(" "));
    }
    // Weights at the trainer's limits.
    let lim = (0.99 * q0 as f32) as i32;
    let ft_at = net.ft_w.iter().filter(|&&w| (w as i32).abs() >= lim).count();
    let ft_zero = net.ft_w.iter().filter(|&&w| w == 0).count();
    let n = net.ft_w.len() as f64;
    let _ = writeln!(out, "piece weights: {:.3}% at the limit (+-{lim}), {:.1}% zero", 100.0 * ft_at as f64 / n, 100.0 * ft_zero as f64 / n);
    let col = |u: usize| (0..net.ft_w.len() / hl).map(|r| (net.ft_w[r * hl + u] as i32).abs()).max().unwrap_or(0);
    let flat = (0..hl).filter(|&u| col(u) <= 2).count();
    let _ = writeln!(out, "  hidden units with no piece weight beyond 2: {flat}");
    if !net.thr_w.is_empty() {
        let n = net.thr_w.len() as f64;
        let at = net.thr_w.iter().filter(|&&w| w == 127 || w <= -127).count();
        let zero = net.thr_w.iter().filter(|&&w| w == 0).count();
        let small = net.thr_w.iter().filter(|&&w| (-1..=1).contains(&w)).count();
        let rows = net.thr_w.len() / hl;
        let empty = (0..rows).filter(|&r| net.thr_w[r * hl..(r + 1) * hl].iter().all(|&w| w == 0)).count();
        let _ = writeln!(
            out,
            "threat weights: {:.3}% at the limit (+-127), {:.1}% zero, {:.1}% within 1; {empty} of {rows} threats{} with every weight zero",
            100.0 * at as f64 / n, 100.0 * zero as f64 / n, 100.0 * small as f64 / n,
            if net.pairs { " and pawn pairs" } else { "" }
        );
        let col = |u: usize| (0..rows).map(|r| (net.thr_w[r * hl + u] as i32).abs()).max().unwrap_or(0);
        let flat = (0..hl).filter(|&u| col(u) <= 2).count();
        let _ = writeln!(out, "  hidden units with no threat weight beyond 2: {flat}");
    }
    let b_low = net.ft_b.iter().filter(|&&b| (b as i32) <= -q0).count();
    let _ = write!(out, "hidden unit biases: {b_low} at -{q0} or lower, lowest {}, highest {}", net.ft_b.iter().min().unwrap(), net.ft_b.iter().max().unwrap());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::legal_moves;

    /// A network with pseudo-random weights, in file form.
    fn random_net(hl: usize) -> Vec<u8> {
        random_net_of(hl, false)
    }

    fn random_net_of(hl: usize, with_threats: bool) -> Vec<u8> {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut rnd = move |range: i32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 20) as i32).rem_euclid(2 * range + 1) - range
        };
        let ib = 10;
        let mut d = if with_threats { MAGIC_THREATS.to_vec() } else { MAGIC.to_vec() };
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
        if with_threats {
            for _ in 0..threats::COUNT * hl {
                d.push(rnd(12) as i8 as u8);
            }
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

    /// `plain` (a network file without `dual`) with layer 2 reading the clipped
    /// copy of layer 1 too: `extra()` gives each of its weights.
    fn dual_of(plain: &[u8], mut extra: impl FnMut() -> f32) -> Vec<u8> {
        let net = BucketNet::from_bytes(plain).unwrap();
        let mut d = plain.to_vec();
        d[..8].copy_from_slice(if net.thr_w.is_empty() { MAGIC_DUAL } else { MAGIC_DUAL_THREATS });
        // Layer 2 weights start after layer 1's weights, steps and biases.
        let l2_at = plain.len() - 4 * (OUTPUT_BUCKETS * L3 * L2 + OUTPUT_BUCKETS * L3 + OUTPUT_BUCKETS * L3 + OUTPUT_BUCKETS);
        let rows = &plain[l2_at..l2_at + 4 * OUTPUT_BUCKETS * L3 * L2];
        d.truncate(l2_at);
        for row in rows.chunks_exact(4 * L2) {
            d.extend(row);
            for _ in 0..L2 {
                d.extend(extra().to_le_bytes());
            }
        }
        d.extend(&plain[l2_at + rows.len()..]);
        d
    }

    #[test]
    fn dual_network_reads_both_activations() {
        crate::bitboard::init();
        let plain_file = random_net(64);
        let plain = BucketNet::from_bytes(&plain_file).unwrap();
        // With the clipped copy's weights zero, the dual network is the plain one.
        let zero = BucketNet::from_bytes(&dual_of(&plain_file, || 0.0)).unwrap();
        let mut seed = 0x0DDB_A11u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        };
        let dual = BucketNet::from_bytes(&dual_of(&plain_file, &mut rnd)).unwrap();
        assert!(dual.description().contains("squared and plain") && !plain.description().contains("squared"));
        let (mut a, mut b, mut c) = (BucketState::new(&plain, 2), BucketState::new(&zero, 2), BucketState::new(&dual, 2));
        let mut pos = Position::startpos();
        let mut differ = 0;
        for i in 0..400u64 {
            let moves = legal_moves(&pos);
            if moves.is_empty() {
                pos = Position::startpos();
                continue;
            }
            pos = pos.make(moves[(i * 7919 % moves.len() as u64) as usize]);
            for s in [&mut a, &mut b, &mut c] {
                s.reset();
            }
            let p = std::slice::from_ref(&pos);
            let want = a.evaluate(&plain, p, 0);
            assert_eq!(b.evaluate(&zero, p, 0), want, "{}", pos.to_fen());
            differ += usize::from(c.evaluate(&dual, p, 0) != want);
        }
        assert!(differ > 100, "the clipped copy should change evaluations ({differ})");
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

    /// The accumulator of one perspective computed the plain way: every piece
    /// input and every threat input of the position, from threats.rs's own
    /// enumeration, which shares nothing with the engine's move-by-move lists.
    fn plain_accumulator(net: &BucketNet, pos: &Position, persp: usize) -> Vec<i16> {
        let key = net.king_key(pos, persp);
        let orient = (56 * persp) ^ if key & 1 != 0 { 7 } else { 0 };
        let mut acc = net.ft_b.clone();
        let mut board = [0u8; 64];
        for sq in 0..64 {
            let pc = pos.board[sq];
            if pc != 0 {
                let row = feature(persp, key, pc, sq);
                for (a, w) in acc.iter_mut().zip(&net.ft_w[row * net.hl..]) {
                    *a += w;
                }
                board[sq ^ orient] = (1 + (piece_color(pc) ^ persp) * 6 + piece_type(pc) - 1) as u8;
            }
        }
        let mut add = |row: usize| {
            for (a, &w) in acc.iter_mut().zip(&net.thr_w[row * net.hl..]) {
                *a += w as i16;
            }
        };
        threats::for_each(&board, &mut add);
        if net.pairs {
            threats::for_each_pair(&board, |i| add(threats::COUNT + i));
        }
        acc
    }

    #[test]
    fn threat_inputs_follow_the_moves() {
        crate::bitboard::init();
        let net = BucketNet::from_bytes(&random_net_of(64, true)).unwrap();
        assert!(net.description().contains("threats"));
        let mut inc = BucketState::new(&net, 300);
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let (mut checked, mut values) = (0, std::collections::HashSet::new());
        for _ in 0..40 {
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
                if seed & 0x300 != 0 {
                    values.insert(inc.evaluate(&net, &stack, ply + 1));
                    for persp in 0..2 {
                        let at = ((ply + 1) * 2 + persp) * net.hl;
                        assert_eq!(
                            inc.acc[at..at + net.hl],
                            plain_accumulator(&net, &stack[ply + 1], persp)[..],
                            "{} perspective {persp}",
                            stack[ply + 1].to_fen()
                        );
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 2000 && values.len() > 1000, "{checked} positions, {} values", values.len());
    }

    #[test]
    fn threat_kernels_match_scalar() {
        // A whole block of registers and a remainder, at either width.
        let hl = 320;
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 24) as i64
        };
        let w: Vec<i8> = (0..40 * hl).map(|_| (rnd() % 128) as i8).collect();
        let start: Vec<i16> = (0..hl).map(|_| (rnd() % 2000) as i16).collect();
        let adds: Vec<u16> = (0..17).map(|_| (rnd() % 40) as u16).collect();
        let subs: Vec<u16> = (0..9).map(|_| (rnd() % 40) as u16).collect();
        let mut want = start.clone();
        apply_threats_scalar(&mut want, &w, &adds, &subs);
        assert_ne!(want, start);
        let mut got = start.clone();
        apply_threats(&mut got, &w, &adds, &subs);
        assert_eq!(got, want);
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut got = start.clone();
            unsafe { x86::threats_avx2(&mut got, &w, &adds, &subs) };
            assert_eq!(got, want);
        }
    }

    #[test]
    fn one_pass_step_matches_two_passes() {
        let hl = 512;
        let mut seed = 0x0F1E_2D3C_4B5A_6978u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 24) as i64
        };
        let ft: Vec<i16> = (0..30 * hl).map(|_| (rnd() % 300) as i16).collect();
        let w: Vec<i8> = (0..40 * hl).map(|_| (rnd() % 128) as i8).collect();
        let src: Vec<i16> = (0..hl).map(|_| (rnd() % 2000) as i16).collect();
        let mut pick = |n: usize, rows: i64| (0..n).map(|_| (rnd() % rows) as usize).collect::<Vec<usize>>();
        let (adds, subs) = (pick(2, 30), pick(3, 30));
        let t_adds: Vec<u16> = pick(11, 40).into_iter().map(|r| r as u16).collect();
        let t_subs: Vec<u16> = pick(7, 40).into_iter().map(|r| r as u16).collect();
        let mut want = src.clone();
        for &r in &adds {
            want.iter_mut().zip(&ft[r * hl..]).for_each(|(a, &x)| *a += x);
        }
        for &r in &subs {
            want.iter_mut().zip(&ft[r * hl..]).for_each(|(a, &x)| *a -= x);
        }
        apply_threats_scalar(&mut want, &w, &t_adds, &t_subs);
        assert_ne!(want, src);
        let sum: Vec<i16> = src.iter().zip(&want).map(|(&a, &b)| a + b).collect();
        let mut got = src.clone();
        add_acc(&mut got, &want);
        assert_eq!(got, sum);
        // Verify fused threat refresh (both incremental and from-zero).
        for zero in [false, true] {
            let mut dst_w = src.clone();
            let mut thr_w = if zero { vec![0i16; hl] } else { want.clone() };
            apply_threats_scalar(&mut thr_w, &w, &t_adds, &t_subs);
            add_acc(&mut dst_w, &thr_w);
            let mut dst_g = src.clone();
            let mut thr_g = want.clone();
            apply_threats_refresh(&mut dst_g, &mut thr_g, &w, &t_adds, &t_subs, zero);
            assert_eq!(thr_g, thr_w);
            assert_eq!(dst_g, dst_w);
        }
        #[cfg(target_arch = "aarch64")]
        {
            let mut got = vec![0i16; hl];
            unsafe { arm::step_neon(&mut got, &src, &ft, &adds, &subs, &w, &t_adds, &t_subs) };
            assert_eq!(got, want);
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2") {
                let mut got = vec![0i16; hl];
                unsafe { x86::step_avx2(&mut got, &src, &ft, &adds, &subs, &w, &t_adds, &t_subs) };
                assert_eq!(got, want);
                let mut got = src.clone();
                unsafe { x86::add_acc_avx2(&mut got, &want) };
                assert_eq!(got, sum);
            }
            if std::arch::is_x86_feature_detected!("avx512bw") {
                let mut got = vec![0i16; hl];
                unsafe { x86::step_avx512(&mut got, &src, &ft, &adds, &subs, &w, &t_adds, &t_subs) };
                assert_eq!(got, want);
                let mut got = src.clone();
                unsafe { x86::add_acc_avx512(&mut got, &want) };
                assert_eq!(got, sum);
            }
        }
    }

    #[test]
    fn reordering_keeps_a_threat_network() {
        crate::bitboard::init();
        let data = random_net_of(64, true);
        let mut positions = Vec::new();
        let mut seed = 0xA5A5_5A5A_1234_4321u64;
        let mut pos = Position::startpos();
        for _ in 0..300 {
            let moves = legal_moves(&pos);
            if moves.is_empty() {
                pos = Position::startpos();
                continue;
            }
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            pos = pos.make(moves[(seed % moves.len() as u64) as usize]);
            positions.push(pos.clone());
        }
        let r = reorder(&data, &positions).unwrap();
        assert_eq!(r.file.len(), data.len());
        assert_ne!(r.file, data);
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
    fn simd_kernels_match_scalar() {
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for hl in [64, 128, 512, 1024, 2048] {
            let w: Vec<i8> = (0..hl * L2).map(|_| rnd() as i8).collect();
            for round in 0..40 {
                // Mostly in range, some far outside, some exactly at the limits;
                // some rounds mostly zero, so whole groups are skipped.
                let sparse = round % 3 == 0;
                let mut acc = |_| match rnd() % 8 {
                    _ if sparse && rnd() % 4 != 0 => -5,
                    0 => i16::MIN,
                    1 => i16::MAX,
                    2 => 255,
                    3 | 4 => (rnd() % 300) as i16 - 40,
                    _ => rnd() as i16,
                };
                let us: Vec<i16> = (0..hl).map(&mut acc).collect();
                let them: Vec<i16> = (0..hl).map(&mut acc).collect();
                let q0 = if round % 2 == 0 { 255 } else { 181 };
                let (mut x0, mut n0) = (vec![0u8; hl], vec![0u16; hl / 4 + 8]);
                let c0 = activate_scalar(&us, &them, q0, &mut x0, &mut n0);
                let (mut x1, mut n1) = (vec![0u8; hl], vec![0u16; hl / 4 + 8]);
                let c1 = activate(&us, &them, q0, &mut x1, &mut n1);
                assert_eq!((c0, &x0, &n0[..c0]), (c1, &x1, &n1[..c1]), "hl {hl}");
                assert!(x0.iter().all(|&v| v <= 127));
                // Every count of nonzero groups, odd and even.
                for take in [0, 1, 2, 3, 4, 5, 7, c0 / 2, c0] {
                    let take = take.min(c0);
                    let (mut a, mut b) = ([0; L2], [0; L2]);
                    layer1_scalar(&x0, &n0[..take], &w, &mut a);
                    layer1(&x0, &n0[..take], &w, &mut b);
                    assert_eq!(a, b, "hl {hl}, {take} groups");
                    // The path for CPUs without the dot product instructions,
                    // which `level()` never picks on a CPU that has them.
                    #[cfg(target_arch = "aarch64")]
                    {
                        let mut c = [0; L2];
                        unsafe { arm::layer1_neon(&x0, &n0[..take], &w, &mut c) };
                        assert_eq!(a, c, "hl {hl}, {take} groups, neon");
                    }
                }
                #[cfg(target_arch = "aarch64")]
                if simd::level() == Level::NeonDot {
                    let mut x2 = vec![0u8; hl];
                    let mut bitset = vec![0u64; (hl / 4).div_ceil(64)];
                    let (mut a, mut b) = ([0; L2], [0; L2]);
                    layer1_scalar(&x0, &n0[..c0], &w, &mut a);
                    unsafe {
                        arm::activate_neon_bits(&us, &them, q0, &mut x2, &mut bitset);
                        arm::layer1_neon_dot_bits(&x2, &bitset, &w, &mut b);
                    }
                    assert_eq!((&x0, a), (&x2, b), "hl {hl} q0 {q0} bits");
                }
            }
        }
        // The float layers: bit for bit.
        let mut f = |r: f32| ((rnd() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * r;
        for _ in 0..2000 {
            let sums: [i32; L2] = std::array::from_fn(|_| (f(1.0) * 200_000.0) as i32);
            let mul: Vec<f32> = (0..L2).map(|_| f(1.0).abs() / 50_000.0).collect();
            let b1: Vec<f32> = (0..L2).map(|_| f(0.5)).collect();
            let w2: Vec<f32> = (0..L2 * L3).map(|_| f(1.0)).collect();
            let b2: Vec<f32> = (0..L3).map(|_| f(0.5)).collect();
            let w3: Vec<f32> = (0..L3).map(|_| f(2.0)).collect();
            let b3 = f(0.5);
            let a = tail_scalar::<false, false>(&sums, &mul, &b1, &w2, &b2, &w3, b3);
            let b = tail::<false, false>(&sums, &mul, &b1, &w2, &b2, &w3, b3);
            assert_eq!(a.to_bits(), b.to_bits());
            // Both activations: the SIMD path bit for bit, and the plain f64
            // arithmetic to rounding.
            let w2d: Vec<f32> = (0..2 * L2 * L3).map(|_| f(1.0)).collect();
            let a = tail_scalar::<true, false>(&sums, &mul, &b1, &w2d, &b2, &w3, b3);
            let b = tail::<true, false>(&sums, &mul, &b1, &w2d, &b2, &w3, b3);
            assert_eq!(a.to_bits(), b.to_bits());
            let h1: Vec<f64> = (0..2 * L2)
                .map(|j| {
                    let v = (sums[j % L2] as f64 * mul[j % L2] as f64 + b1[j % L2] as f64).clamp(0.0, 1.0);
                    if j < L2 { v * v } else { v }
                })
                .collect();
            let want: f64 = (0..L3)
                .map(|k| {
                    let s: f64 = (0..2 * L2).map(|j| h1[j] * w2d[j * L3 + k] as f64).sum::<f64>() + b2[k] as f64;
                    s.clamp(0.0, 1.0).powi(2) * w3[k] as f64
                })
                .sum::<f64>()
                + b3 as f64;
            assert!((a as f64 - want).abs() < 1e-4, "{a} vs {want}");
            // The wide output layer, the same two ways.
            let w3w: Vec<f32> = (0..L3_WIDE).map(|_| f(2.0)).collect();
            let a = tail_scalar::<true, true>(&sums, &mul, &b1, &w2d, &b2, &w3w, b3);
            let b = tail::<true, true>(&sums, &mul, &b1, &w2d, &b2, &w3w, b3);
            assert_eq!(a.to_bits(), b.to_bits());
            let raw = |j: usize| sums[j] as f64 * mul[j] as f64 + b1[j] as f64;
            let mut want: f64 = b3 as f64 + raw(L2 - 2) - raw(L2 - 1);
            want += (0..2 * L2).map(|j| h1[j] * w3w[j] as f64).sum::<f64>();
            for k in 0..L3 {
                let s: f64 = (0..2 * L2).map(|j| h1[j] * w2d[j * L3 + k] as f64).sum::<f64>() + b2[k] as f64;
                let v = s.clamp(0.0, 1.0);
                want += v * v * w3w[2 * L2 + k] as f64 + v * w3w[2 * L2 + L3 + k] as f64;
            }
            assert!((a as f64 - want).abs() < 1e-3 * (1.0 + want.abs()), "{a} vs {want}");
        }
    }

    /// An "ESPRBKT5" network with pseudo-random weights: with or without
    /// pawn-pair inputs and the wide output layer, and with `heads` sets of
    /// later layers chosen by material, or eight by piece count.
    fn random_next(hl: usize, pairs: bool, wide: bool, heads: Option<usize>) -> Vec<u8> {
        let mut seed = 0x6A09_E667_F3BC_C908u64;
        let mut rnd = move |range: i32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 20) as i32).rem_euclid(2 * range + 1) - range
        };
        let (ib, ob) = (10, heads.unwrap_or(OUTPUT_BUCKETS));
        let mut d = MAGIC_NEXT.to_vec();
        for v in [hl, L2, L3, ob, ib, 255, 400] {
            d.extend((v as u32).to_le_bytes());
        }
        d.extend([0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9]);
        d.extend((pairs as u32 | (wide as u32) << 1 | (heads.is_some() as u32) << 2).to_le_bytes());
        if let Some(n) = heads {
            d.extend((0..threats::RAW_HEADS).map(|raw| (raw * 7 % n) as u8));
        }
        for _ in 0..768 * ib * hl {
            d.extend((rnd(40) as i16).to_le_bytes());
        }
        for _ in 0..hl {
            d.extend((rnd(40) as i16 + 120).to_le_bytes());
        }
        for _ in 0..(threats::COUNT + if pairs { threats::PAIRS } else { 0 }) * hl {
            d.push(rnd(12) as i8 as u8);
        }
        for _ in 0..ob * L2 * hl {
            d.push(rnd(60) as i8 as u8);
        }
        for _ in 0..ob * L2 {
            d.extend((1.0f32 / 64.0).to_le_bytes());
        }
        let n3 = if wide { L3_WIDE } else { L3 };
        for _ in 0..ob * L2 + ob * L3 * 2 * L2 + ob * L3 + ob * n3 + ob {
            d.extend((rnd(1000) as f32 / 1000.0).to_le_bytes());
        }
        d
    }

    #[test]
    fn next_format_follows_the_moves() {
        crate::bitboard::init();
        // All three additions, then each alone.
        for (pairs, wide, heads, games) in [(true, true, Some(5), 40), (true, false, None, 6), (false, true, None, 3), (false, false, Some(43), 3)] {
            let file = random_next(64, pairs, wide, heads);
            let net = BucketNet::from_bytes(&file).unwrap();
            assert_eq!((net.pairs, net.wide, net.material, net.heads), (pairs, wide, heads.is_some(), heads.unwrap_or(8)));
            assert_eq!(net.description().contains("pawn pairs"), pairs);
            if let Some(n) = heads {
                // The starting position is kind 187 of 192.
                assert_eq!(net.head(&Position::startpos()), 187 * 7 % n);
            }
            let mut inc = BucketState::new(&net, 300);
            let mut seed = 0xD1B5_4A32_D192_ED03u64;
            let (mut checked, mut values, mut used) = (0, std::collections::HashSet::new(), std::collections::HashSet::new());
            for _ in 0..games {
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
                    if seed & 0x300 != 0 {
                        let pos = &stack[ply + 1];
                        let got = inc.evaluate(&net, &stack, ply + 1);
                        for persp in 0..2 {
                            let at = ((ply + 1) * 2 + persp) * net.hl;
                            assert_eq!(inc.acc[at..at + net.hl], plain_accumulator(&net, pos, persp)[..], "{} perspective {persp}", pos.to_fen());
                        }
                        let mut fresh = BucketState::new(&net, 2);
                        assert_eq!(got, fresh.evaluate(&net, std::slice::from_ref(pos), 0), "{}", pos.to_fen());
                        values.insert(got);
                        used.insert(net.head(pos));
                        checked += 1;
                    }
                }
            }
            assert!(checked > 50 * games && values.len() > 25 * games, "{checked} positions, {} values", values.len());
            assert!(used.len() > 2, "heads used: {used:?}");
        }
    }

    #[test]
    fn reordering_keeps_a_next_network() {
        crate::bitboard::init();
        let data = random_next(64, true, true, Some(5));
        let mut positions = Vec::new();
        let mut seed = 0xA5A5_5A5A_1234_4321u64;
        let mut pos = Position::startpos();
        for _ in 0..300 {
            let moves = legal_moves(&pos);
            if moves.is_empty() {
                pos = Position::startpos();
                continue;
            }
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            pos = pos.make(moves[(seed % moves.len() as u64) as usize]);
            positions.push(pos.clone());
        }
        let r = reorder(&data, &positions).unwrap();
        assert_eq!(r.file.len(), data.len());
        assert_ne!(r.file, data);
        // A table of heads that names a set the file does not have.
        let mut bad = data.clone();
        bad[HEADER + 4 + 100] = 5;
        assert!(BucketNet::from_bytes(&bad).is_err());
    }

    /// Time spent in each part of an evaluation of the real network (set
    /// ESPER_BUCKET_NET to its file): `cargo test --release profile -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn profile() {
        use std::time::Instant;
        crate::bitboard::init();
        let path = std::env::var("ESPER_BUCKET_NET").expect("ESPER_BUCKET_NET");
        let net = BucketNet::from_bytes(&std::fs::read(path).unwrap()).unwrap();
        // Random games: stacks of positions, as search sees them.
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut games = Vec::new();
        for _ in 0..200 {
            let mut stack = vec![Position::startpos()];
            for ply in 0..120 {
                let moves = legal_moves(&stack[ply]);
                if moves.is_empty() { break; }
                seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                stack.push(stack[ply].make(moves[(seed % moves.len() as u64) as usize]));
            }
            games.push(stack);
        }
        let mut st = BucketState::new(&net, 200);
        let n: usize = games.iter().map(|g| g.len()).sum();
        let reps = 20;
        let t = Instant::now();
        let mut sink = 0i64;
        for _ in 0..reps {
            for g in &games {
                st.reset();
                for ply in 0..g.len() {
                    st.push(ply);
                    sink += st.evaluate(&net, g, ply) as i64;
                }
            }
        }
        let total = t.elapsed().as_secs_f64() / (reps * n) as f64 * 1e9;
        // Parts, on the accumulators of the last position of each game.
        let hl = net.hl;
        let (mut ta, mut tl, mut tf) = (0f64, 0f64, 0f64);
        let mut nnz_sum = 0usize;
        for g in &games {
            st.reset();
            let ply = g.len() - 1;
            for p in 0..=ply { st.push(p); }
            st.evaluate(&net, g, ply);
            let pos = &g[ply];
            let ob = net.head(pos);
            let us = st.acc[(ply * 2 + pos.stm) * hl..(ply * 2 + pos.stm + 1) * hl].to_vec();
            let them = st.acc[(ply * 2 + (pos.stm ^ 1)) * hl..(ply * 2 + (pos.stm ^ 1) + 1) * hl].to_vec();
            let k = 2000;
            let t = Instant::now();
            let mut c = 0;
            for _ in 0..k { c = activate(&us, &them, net.q0, &mut st.x, &mut st.nnz); }
            ta += t.elapsed().as_secs_f64() / k as f64;
            nnz_sum += c;
            let w = &net.l1_g[ob * hl * L2..(ob + 1) * hl * L2];
            let mut sums = [0i32; L2];
            let t = Instant::now();
            for _ in 0..k { layer1(&st.x, &st.nnz[..c], w, &mut sums); sink += sums[0] as i64; }
            tl += t.elapsed().as_secs_f64() / k as f64;
            let t = Instant::now();
            for _ in 0..k { sink += st.forward(&net, ply, pos.stm, ob) as i64; }
            tf += t.elapsed().as_secs_f64() / k as f64;
        }
        let m = games.len() as f64;
        let (ta, tl, tf) = (ta / m * 1e9, tl / m * 1e9, tf / m * 1e9);
        println!("evaluate (incremental, every ply): {total:.0} ns");
        println!("  activate {ta:.0} ns, layer1 {tl:.0} ns, layers 2-3 {:.0} ns, forward total {tf:.0} ns", tf - ta - tl);
        println!("  accumulator updates (rest) about {:.0} ns", total - tf);
        println!("  nonzero inputs: {:.0} of {hl}  (sink {sink})", nnz_sum as f64 / m);
    }

    /// Cost of one accumulator update (one perspective, 3 rows) with the rows
    /// in cache and with rows from all over the table.
    #[test]
    #[ignore]
    fn profile_apply() {
        use std::time::Instant;
        let path = std::env::var("ESPER_BUCKET_NET").expect("ESPER_BUCKET_NET");
        let net = BucketNet::from_bytes(&std::fs::read(path).unwrap()).unwrap();
        let hl = net.hl;
        let rows = net.ft_w.len() / hl;
        let src = net.ft_b.clone();
        let mut dst = vec![0i16; hl];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed as usize };
        for (name, span) in [("3 fixed rows", 3), ("64 rows", 64), ("400 rows (0.8 MB)", 400), ("2000 rows (4 MB)", 2000), ("whole table", rows)] {
            let list: Vec<[usize; 3]> = (0..4096).map(|_| [rnd() % span, rnd() % span, rnd() % span]).collect();
            let reps = 200;
            let mut sink = 0i64;
            let t = Instant::now();
            for _ in 0..reps {
                for l in &list {
                    apply(&mut dst, &src, &net, &l[..1], &l[1..]);
                    sink += dst[0] as i64;
                }
            }
            println!("{name:20} {:.1} ns per update  ({sink})", t.elapsed().as_secs_f64() * 1e9 / (reps * list.len()) as f64);
        }
    }

    #[test]
    fn reordering_keeps_every_evaluation() {
        crate::bitboard::init();
        let data = random_net(128);
        let mut positions = Vec::new();
        let mut seed = 0x51ED_2701_F3A9_B1C5u64;
        for _ in 0..12 {
            let mut pos = Position::startpos();
            for _ in 0..60 {
                let moves = legal_moves(&pos);
                if moves.is_empty() {
                    break;
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                pos = pos.make(moves[(seed % moves.len() as u64) as usize]);
                positions.push(pos.clone());
            }
        }
        let (fit, held_out) = positions.split_at(positions.len() / 2);
        let r = reorder(&data, fit).unwrap();
        assert!(r.file != data && r.file.len() == data.len());
        assert!(r.groups_after <= r.groups_before);
        // Positions it was not fitted on evaluate the same too, stepped or fresh.
        let (a, b) = (BucketNet::from_bytes(&data).unwrap(), BucketNet::from_bytes(&r.file).unwrap());
        let (mut sa, mut sb) = (BucketState::new(&a, 2), BucketState::new(&b, 2));
        for pos in held_out {
            assert_eq!(sa.eval_cp(&a, pos).to_bits(), sb.eval_cp(&b, pos).to_bits(), "{}", pos.to_fen());
        }
    }

    #[test]
    fn rejects_bad_files() {
        assert!(BucketNet::from_bytes(b"ESPRBKT1").is_err());
        assert!(BucketNet::from_bytes(&random_net(64)[..5000]).is_err());
        assert!(!BucketNet::is_bucketed_file(b"not a net"));
    }
}
