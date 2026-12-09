//! Trains Esper's king-bucketed evaluation network ("bucketed net", read by
//! src/bucketed.rs) with bullet, on the GPU: Apple Metal on macOS, CUDA elsewhere
//! (see Cargo.toml for AMD).
//!
//!   (768 x 10 king buckets, mirrored) -> 1024 per perspective, clipped ReLU,
//!   pairwise multiplied -> 2 x 512
//!   -> 16, squared clipped ReLU and clipped ReLU side by side -> 32 -> 1, one
//!   set of these layers for each of 8 material buckets.
//!
//! Workflow (see "A king-bucketed network" in the README):
//!
//!   esper-trainer convert out=data.bin  in1.txt in2.txt ...   # datagen text -> bulletformat
//!   bullet-utils shuffle --input data.bin --output shuf.bin --mem-used-mb 16000
//!   esper-trainer train data=shuf.bin out=checkpoints superbatches=400
//!   esper-trainer pack checkpoints/esper-400 my.esprnet
//!
//! then in the engine: `setoption name EvalFile value my.esprnet`.

use bullet::{
    game::{
        inputs::{Chess768, ChessBucketsMirrored, get_num_buckets},
        outputs::MaterialCount,
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{
        ValueTrainerBuilder,
        loader::{
            DirectSequentialDataLoader, SfBinpackLoader,
            sfbinpack::{MoveType, PieceType, TrainingDataEntry},
        },
    },
};
use bulletformat::ChessBoard;

mod threat_net;
#[path = "../../src/threats.rs"]
mod threats;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::time::Instant;

const MAGIC: &[u8; 8] = b"ESPRBKT1";
/// With threat inputs: their weights follow the feature biases.
const MAGIC_THREATS: &[u8; 8] = b"ESPRBKT2";
/// The same two with layer 2 reading `2 * L2` inputs (`dual`): each layer 1
/// output squared-clipped, then each clipped.
const MAGIC_DUAL: &[u8; 8] = b"ESPRBKT3";
const MAGIC_DUAL_THREATS: &[u8; 8] = b"ESPRBKT4";
/// "ESPRBKT4" with any of `pairs`, `wide` and `heads` (see `Extras`): after
/// the king bucket layout comes a u32 saying which (bit 0 pairs, 1 wide,
/// 2 heads) and, with heads, the 192 bytes of `head_map`.
const MAGIC_NEXT: &[u8; 8] = b"ESPRBKT5";
const L2: usize = 16;
const L3: usize = 32;
const OUTPUT_BUCKETS: usize = 8;
/// Feature-transformer scale: weights and biases are stored as round(w * Q0)
/// in i16, so a clipped activation of 1.0 is Q0.
const Q0: i16 = 255;
/// First hidden layer weights are saved as floats; `pack` rounds each output's
/// row to i8 with its own scale, so the row's largest weight becomes +-127.
/// Centipawns per unit of network output.
const SCALE: i32 = 400;

/// `dual` (the default): layer 2 reads each layer 1 output twice, squared
/// clipped and clipped (as Stockfish does). The clipped copy keeps a gradient
/// of 1 just above zero, where the squared one's vanishes, and with it fewer
/// layer 1 outputs die (stay below zero on every position): in the networks
/// trained without it, 44 of the 128 were alive. Also with `dual`: layer 1
/// biases start at L1_BIAS_INIT instead of 0, layers 1 to 3 get no weight
/// decay (it shrank the dead outputs' weights to nothing), and layer 1 weights
/// stay within +-L1_CLIP, so one large weight does not coarsen the i8 step of
/// its whole row (`pack`). `dual=0` is the earlier network and recipe, for its
/// checkpoints.
const L1_BIAS_INIT: f32 = 0.1;
const L1_CLIP: f32 = 1.0;
/// Effective learning-rate multipliers for dense head weights under `dual`:
/// `l1w` sees 1,024 non-negative pairwise inputs every batch (vs sparse 1-in-1000
/// feature updates in `l0`), so full `lr` shifts `l1w @ hl1` ~30-150x faster than
/// `l1b` and slams neurons permanently below zero. Multiplying `l1w` by `s` in
/// the graph cancels in Adam's `m / sqrt(v)` and scales `W_eff = s * l1w`'s step
/// by `s` without changing AdamW or the engine format.
const L1_LR_SCALE: f32 = 0.05;
const L2_LR_SCALE: f32 = 0.2;
const L2_BIAS_INIT: f32 = 0.1;
/// Linear LR warmup across the start of superbatch 1 so bullet's uncorrected
/// AdamW `velocity` (`beta2 = 0.999`) warms up before `lr` hits full speed.
const WARMUP_BATCHES: usize = 1000;

/// True linear warmup over the first `warmup_batches` of superbatch 1,
/// delegating to `inner` afterwards. (bullet's `lr::Warmup` is hyperbolic.)
#[derive(Clone, Debug)]
pub struct LinearWarmup<LR: lr::LrScheduler> {
    pub inner: LR,
    pub warmup_batches: usize,
}

impl<LR: lr::LrScheduler> lr::LrScheduler for LinearWarmup<LR> {
    fn lr(&self, batch: usize, superbatch: usize) -> f32 {
        let base = self.inner.lr(batch, superbatch);
        if superbatch == 1 && batch < self.warmup_batches {
            base * ((batch + 1) as f32 / self.warmup_batches as f32)
        } else {
            base
        }
    }

    fn colourful(&self) -> String {
        format!("{}, linear warmup {} batches", self.inner.colourful(), self.warmup_batches)
    }
}

/// Layer 2's input count.
const fn l2_inputs(dual: bool) -> usize {
    if dual { 2 * L2 } else { L2 }
}

const fn l1_scale(dual: bool) -> f32 {
    if dual { L1_LR_SCALE } else { 1.0 }
}

const fn l2_scale(dual: bool) -> f32 {
    if dual { L2_LR_SCALE } else { 1.0 }
}

fn dual(kv: &HashMap<String, String>) -> Result<bool, String> {
    match kv.get("dual").map(String::as_str) {
        None | Some("1") | Some("true") => Ok(true),
        Some("0") | Some("false") => Ok(false),
        Some(v) => Err(format!("bad value for dual: {v} (0 or 1)")),
    }
}

/// Three additions to `arch=threats` (with `dual`), each on its own switch and
/// each taken from Stockfish's network:
///
///   `pairs=1`  pawn-pair inputs (src/threats.rs), their weights after the
///              threat inputs' in the same table;
///   `wide=1`   the output layer reads both hidden layers, each squared
///              clipped and clipped (2 * L2 + 2 * L3 inputs), and the last two
///              sums of layer 1 go straight to the output, one added and one
///              subtracted;
///   `heads=1`  the later layers are chosen by material (`STORED_HEADS`)
///              instead of by piece count alone.
#[derive(Clone, Copy, Default)]
pub struct Extras {
    pub pairs: bool,
    pub wide: bool,
    pub heads: bool,
}

impl Extras {
    fn any(&self) -> bool {
        self.pairs || self.wide || self.heads
    }

    /// Threat inputs and, after them, pawn-pair inputs.
    pub fn threat_inputs(&self) -> usize {
        threats::COUNT + if self.pairs { threats::PAIRS } else { 0 }
    }

    /// Sets of later layers.
    pub fn head_count(&self) -> usize {
        if self.heads { STORED_HEADS.len() } else { OUTPUT_BUCKETS }
    }

    pub fn l3_inputs(&self) -> usize {
        if self.wide { 2 * L2 + 2 * L3 } else { L3 }
    }
}

fn switch(kv: &HashMap<String, String>, k: &str) -> Result<bool, String> {
    match kv.get(k).map(String::as_str) {
        None | Some("0") | Some("false") => Ok(false),
        Some("1") | Some("true") => Ok(true),
        Some(v) => Err(format!("bad value for {k}: {v} (0 or 1)")),
    }
}

fn extras(kv: &HashMap<String, String>) -> Result<Extras, String> {
    let x = Extras { pairs: switch(kv, "pairs")?, wide: switch(kv, "wide")?, heads: switch(kv, "heads")? };
    if x.any() && !(with_threats(kv) && dual(kv)?) {
        return Err("pairs=1, wide=1 and heads=1 are for arch=threats, without dual=0".into());
    }
    Ok(x)
}

/// The kinds of position (`threats::raw_head`) that get a set of later layers
/// of their own with `heads=1`: those that are at least 0.08% of the training
/// positions, as `esper-trainer heads min-share=0.08` counts them in the first
/// 33 million of test80-mix7 (98.9% of the positions together). A network
/// trained with one list cannot be packed or resumed with another.
#[rustfmt::skip]
const STORED_HEADS: &[u8] = &[
    2, 4, 22, 24, 25, 26, 27, 29, 33, 39, 42, 44, 45, 48, 49, 50,
    51, 55, 57, 61, 63, 66, 67, 68, 69, 72, 73, 75, 79, 85, 90, 91,
    93, 96, 97, 103, 109, 115, 121, 139, 145, 163, 187,
];

/// The set of later layers (an index into `STORED_HEADS`) each kind of
/// position uses: its own, or else the nearest kind's that has one. Nearest
/// is by piece-count band first, then by which sides have a queen, then by
/// where the pawns are, then by the number of pieces.
pub fn head_map() -> [u8; threats::RAW_HEADS] {
    let parts = |h: usize| [h / 24, h / 6 % 4, h / 2 % 3, h % 2];
    std::array::from_fn(|raw| {
        let p = parts(raw);
        let cost = |&s: &u8| {
            let q = parts(s as usize);
            16 * p[0].abs_diff(q[0]) + 4 * (p[1] ^ q[1]).count_ones() as usize + 2 * p[2].abs_diff(q[2]) + p[3].abs_diff(q[3])
        };
        (0..STORED_HEADS.len()).min_by_key(|&i| cost(&STORED_HEADS[i])).unwrap() as u8
    })
}

/// The kind of position `pos` is.
pub fn raw_head(pos: &ChessBoard) -> usize {
    let (mut queens, mut officers, mut pawns, mut pieces) = ([false; 2], [0u32; 2], 0u64, 0);
    for (pc, sq) in pos.into_iter() {
        let (theirs, kind) = (usize::from(pc & 8 > 0), pc & 7);
        pieces += 1;
        match kind {
            0 => pawns |= 1 << sq,
            1..=4 => {
                officers[theirs] += 1;
                queens[theirs] |= kind == 4;
            }
            _ => {}
        }
    }
    threats::raw_head(pieces, queens, pawns, officers[0].max(officers[1]))
}

/// Optimiser settings of layers 1 to 3 for `dual`; none for the earlier recipe.
fn head_params(dual: bool) -> Vec<(&'static str, AdamWParams)> {
    if !dual {
        return Vec::new();
    }
    let no_decay = AdamWParams { decay: 0.0, ..Default::default() };
    let l1w = AdamWParams { max_weight: L1_CLIP / L1_LR_SCALE, min_weight: -L1_CLIP / L1_LR_SCALE, ..no_decay };
    let l2w = AdamWParams { max_weight: 1.98 / L2_LR_SCALE, min_weight: -1.98 / L2_LR_SCALE, ..no_decay };
    vec![("l1w", l1w), ("l1b", no_decay), ("l2w", l2w), ("l2b", no_decay), ("l3w", no_decay), ("l3b", no_decay)]
}

/// King buckets for the king's square on files a-d, from the perspective's own
/// first rank up; a king on files e-h uses the mirror square, and the board is
/// mirrored for it.
#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    7, 7, 7, 7,
    8, 8, 8, 8,
    8, 8, 8, 8,
    9, 9, 9, 9,
    9, 9, 9, 9,
];

/// A finer layout, `buckets=16`: every square of the first two ranks, then
/// coarser toward the far side.
#[rustfmt::skip]
const BUCKET_LAYOUT_16: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  9, 10, 11,
     8,  9, 10, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];

/// `buckets=10` (the default) or `buckets=16`: the king bucket layout.
fn layout(kv: &HashMap<String, String>) -> Result<[usize; 32], String> {
    match kv.get("buckets").map(String::as_str) {
        None | Some("10") => Ok(BUCKET_LAYOUT),
        Some("16") => Ok(BUCKET_LAYOUT_16),
        Some(b) => Err(format!("unknown buckets={b}: 10 or 16")),
    }
}

/// Byte value of a pairwise product of 1.0: the engine computes `(a * b) >> 9`
/// from clipped activations `a`, `b` in 0..=Q0 (src/bucketed.rs, PRODUCT_SHIFT).
const PRODUCT_SCALE: f32 = (Q0 as f32 * Q0 as f32) / 512.0;

/// `qat` (quantisation-aware training): the forward pass rounds as the engine
/// does, with gradients passed straight through. Feature weights and biases
/// become multiples of 1/Q0 (the factoriser is added first, as `pack` stores
/// the sum), and each pairwise product is truncated to the engine's byte.
/// Layer 1's i8 rows are not simulated: `pack` gives each row its own step,
/// and bullet's fake quantisation takes one scale per tensor.
macro_rules! make_trainer {
    ($hl:expr, $layout:expr, $qat:expr, $dual:expr) => {{
        let hl: usize = $hl;
        let layout: [usize; 32] = $layout;
        let ib: usize = get_num_buckets(&layout);
        let qat: bool = $qat;
        let dual: bool = $dual;
        let s1: f32 = l1_scale(dual);
        let s2: f32 = l2_scale(dual);
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(ChessBucketsMirrored::new(layout))
            .output_buckets(MaterialCount::<OUTPUT_BUCKETS>)
            .save_format(&[
                // Factoriser folded into every bucket: one row of `hl` per feature.
                SavedFormat::id("l0w")
                    .transform(move |store, weights| {
                        let f = store.get("l0f").values.f32().repeat(ib);
                        weights.into_iter().zip(f).map(|(a, b)| a + b).collect()
                    })
                    .round()
                    .quantise::<i16>(Q0),
                SavedFormat::id("l0b").round().quantise::<i16>(Q0),
                // One row of `hl` inputs per output (bucket-major).
                SavedFormat::id("l1w").transform(move |_, w| w.into_iter().map(|v| v * s1).collect()).transpose(),
                SavedFormat::id("l1b"),
                SavedFormat::id("l2w").transform(move |_, w| w.into_iter().map(|v| v * s2).collect()).transpose(),
                SavedFormat::id("l2b"),
                SavedFormat::id("l3w").transpose(),
                SavedFormat::id("l3b"),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let l0f = builder.new_weights("l0f", Shape::new(hl, 768), InitSettings::Zeroed);
                let mut l0 = builder.new_affine("l0", 768 * ib, hl);
                l0.init_with_effective_input_size(32);
                l0.weights = l0.weights + l0f.repeat(ib);
                if qat {
                    l0.weights = l0.weights.faux_quantise(Q0 as f32, true);
                    l0.bias = l0.bias.faux_quantise(Q0 as f32, true);
                }

                let l1_std = if dual { (1.0 / hl as f32).sqrt() / s1 } else { (2.0 / hl as f32).sqrt() };
                let l1w = builder.new_weights(
                    "l1w",
                    Shape::new(OUTPUT_BUCKETS * L2, hl),
                    InitSettings::Normal { mean: 0.0, stdev: l1_std },
                );
                let l1_bias =
                    if dual { InitSettings::Normal { mean: L1_BIAS_INIT, stdev: 0.0 } } else { InitSettings::Zeroed };
                let l1b = builder.new_weights("l1b", Shape::new(OUTPUT_BUCKETS * L2, 1), l1_bias);
                let l2_in = l2_inputs(dual);
                let l2_std = if dual { (1.0 / l2_in as f32).sqrt() / s2 } else { (1.0 / l2_in as f32).sqrt() };
                let l2w = builder.new_weights(
                    "l2w",
                    Shape::new(OUTPUT_BUCKETS * L3, l2_in),
                    InitSettings::Normal { mean: 0.0, stdev: l2_std },
                );
                let l2_bias =
                    if dual { InitSettings::Normal { mean: L2_BIAS_INIT, stdev: 0.0 } } else { InitSettings::Zeroed };
                let l2b = builder.new_weights("l2b", Shape::new(OUTPUT_BUCKETS * L3, 1), l2_bias);
                let l3 = builder.new_affine("l3", L3, OUTPUT_BUCKETS);

                let ft = |input, start, end| l0.slice(start, end).forward(input).crelu();
                let stm_hidden = ft(stm_inputs, 0, hl / 2) * ft(stm_inputs, hl / 2, hl);
                let ntm_hidden = ft(ntm_inputs, 0, hl / 2) * ft(ntm_inputs, hl / 2, hl);

                let mut hl1 = stm_hidden.concat(ntm_hidden);
                if qat {
                    // Products are >= 0, so truncating is the engine's shift.
                    hl1 = hl1.faux_quantise(PRODUCT_SCALE, false);
                }
                let x = if dual {
                    l1w.matmul(hl1).select(output_buckets) * s1 + l1b.select(output_buckets)
                } else {
                    (l1w.matmul(hl1) + l1b).select(output_buckets)
                };
                let hl2 = if dual { x.screlu().concat(x.crelu()) } else { x.screlu() };
                let hl3 = if dual {
                    (l2w.matmul(hl2).select(output_buckets) * s2 + l2b.select(output_buckets)).screlu()
                } else {
                    (l2w.matmul(hl2) + l2b).select(output_buckets).screlu()
                };
                l3.forward(hl3).select(output_buckets)
            });
        // The factoriser is added to every bucket's weights: keep both small
        // enough that their sum still fits the i16 range after scaling by Q0.
        let clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
        trainer.optimiser.set_params_for_weight("l0w", clip);
        trainer.optimiser.set_params_for_weight("l0f", clip);
        for (id, params) in head_params(dual) {
            trainer.optimiser.set_params_for_weight(id, params);
        }
        trainer
    }};
}

/// The small network (src/small.rs, "ESPRNET1"), the same design `tools/train.py`
/// trains: 768 -> H per perspective, squared clipped ReLU -> 1. Trained here
/// with `arch=small` to compare bullet with train.py on equal terms.
const SMALL_MAGIC: &[u8; 8] = b"ESPRNET1";
const QA: i16 = 255;
const QB: i16 = 64;

macro_rules! make_small_trainer {
    ($hl:expr) => {{
        let hl: usize = $hl;
        ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(AdamW)
            .inputs(Chess768)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs| {
                let l0 = builder.new_affine("l0", 768, hl);
                let l1 = builder.new_affine("l1", 2 * hl, 1);
                let hidden = l0.forward(stm_inputs).screlu().concat(l0.forward(ntm_inputs).screlu());
                l1.forward(hidden)
            })
    }};
}

/// `arch=bucketed` (the default) or `arch=small`, and its default width.
fn arch(kv: &HashMap<String, String>) -> Result<(bool, usize), String> {
    let small = match kv.get("arch").map(String::as_str) {
        None | Some("bucketed") | Some("threats") => false,
        Some("small") => true,
        Some(a) => return Err(format!("unknown arch={a}: bucketed, threats or small")),
    };
    let hl = get(kv, "hidden", if small { 256 } else { 1024 })?;
    Ok((small, hl))
}

/// `qat=1` (or `true`): quantisation-aware training of the bucketed network,
/// with or without threat inputs.
fn qat(kv: &HashMap<String, String>, small: bool) -> Result<bool, String> {
    let on = match kv.get("qat").map(String::as_str) {
        None | Some("0") | Some("false") => false,
        Some("1") | Some("true") => true,
        Some(v) => return Err(format!("bad value for qat: {v} (0 or 1)")),
    };
    if on && small {
        return Err("qat is for the bucketed network, not arch=small".into());
    }
    Ok(on)
}

/// `arch=threats`: the bucketed network with threat inputs (threat_net.rs).
fn with_threats(kv: &HashMap<String, String>) -> bool {
    kv.get("arch").is_some_and(|a| a == "threats")
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("convert") => convert(&args[1..]),
        Some("train") => train(&args[1..]),
        Some("pack") => pack(&args[1..]),
        Some("eval") => eval(&args[1..]),
        Some("heads") => heads(&args[1..]),
        _ => Err(USAGE.to_string()),
    };
    if let Err(e) = result {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

const USAGE: &str = "usage:
  esper-trainer convert out=FILE IN...          datagen text or train.py .packed -> bulletformat
  esper-trainer train data=FILE[,FILE...] [out=DIR] [superbatches=400] [batches=6104] [hidden=1024]
                      [lr=0.001] [final-lr=LR*0.3^5] [wdl=0.75] [threads=4] [save=10] [resume=CHECKPOINT start=N] [stop=N]
                      [qat=1]  (train with the engine's rounding simulated; best for the
                      last superbatches, resumed from a checkpoint trained without it)
  esper-trainer train binpack=FILE_OR_DIR[,...] [buffer-mb=4096] [units-per-cp=2.7] ...
                      Stockfish .binpack data instead of data= (a directory means every .binpack
                      file in it; positions are filtered and shuffled buffer-mb megabytes at a
                      time as they are read; a score of units-per-cp counts as one centipawn)
  esper-trainer pack CHECKPOINT OUT.esprnet [hidden=1024]
  esper-trainer eval CHECKPOINT [hidden=1024] [qat=1] FEN...   (bullet's own float evaluation,
                      centipawns; qat=1 with the engine's rounding simulated)

  dual=0 with train, pack or eval: the earlier layer 1 (squared clipped ReLU only, layer 1
                      to 3 weight decay, no layer 1 clip), for checkpoints trained with it

  arch=threats with train, pack or eval: the bucketed network with threat inputs
  pairs=1, wide=1, heads=1 with arch=threats (train, pack or eval): pawn-pair inputs; the output
                      layer reading both hidden layers; later layers chosen by material
  esper-trainer heads binpack=FILE[,...] [positions=20000000] [min-share=0.1]
                      how the training positions divide over the kinds of position heads=1
                      tells apart, and the list of those at least min-share percent of them
  buckets=16 with train, pack or eval: 16 king buckets instead of 10
  arch=small with train, pack or eval: the small network instead (768 -> hidden, default 256, x2 -> 1)";

/// Splits `key=value` arguments from plain ones.
fn parse(args: &[String]) -> (HashMap<String, String>, Vec<String>) {
    let mut kv = HashMap::new();
    let mut rest = Vec::new();
    for a in args {
        match a.split_once('=') {
            Some((k, v)) if !k.contains(' ') && !k.contains('/') => {
                kv.insert(k.to_string(), v.to_string());
            }
            _ => rest.push(a.clone()),
        }
    }
    (kv, rest)
}

fn get<T: std::str::FromStr>(kv: &HashMap<String, String>, k: &str, default: T) -> Result<T, String> {
    match kv.get(k) {
        Some(v) => v.parse().map_err(|_| format!("bad value for {k}: {v}")),
        None => Ok(default),
    }
}

fn convert(args: &[String]) -> Result<(), String> {
    let (kv, inputs) = parse(args);
    let out = kv.get("out").ok_or("convert needs out=FILE")?;
    if inputs.is_empty() {
        return Err("convert needs at least one input file".into());
    }
    let start = Instant::now();
    let mut w = BufWriter::with_capacity(1 << 22, std::fs::File::create(out).map_err(|e| format!("{out}: {e}"))?);
    let (mut good, mut bad) = (0u64, 0u64);
    let mut results = [0u64; 3];
    let mut emit = |b: ChessBoard| -> Result<(), String> {
        results[b.result as usize] += 1;
        // SAFETY: ChessBoard is repr(C), 32 bytes of plain integers.
        let bytes: &[u8; 32] = unsafe { &*(&b as *const ChessBoard as *const [u8; 32]) };
        w.write_all(bytes).map_err(|e| format!("{out}: {e}"))?;
        good += 1;
        if good % 50_000_000 == 0 {
            eprintln!("{good} positions, {:.0}/s", good as f64 / start.elapsed().as_secs_f64());
        }
        Ok(())
    };
    for path in &inputs {
        let f = std::fs::File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mut r = BufReader::with_capacity(1 << 22, f);
        let packed = r.fill_buf().map_err(|e| format!("{path}: {e}"))?.starts_with(PACKED_MAGIC);
        if packed {
            bad += convert_packed(path, &mut r, &mut emit)?;
            continue;
        }
        let mut line = String::new();
        loop {
            line.clear();
            if r.read_line(&mut line).map_err(|e| format!("{path}: {e}"))? == 0 {
                break;
            }
            let l = line.trim_end();
            if l.is_empty() {
                continue;
            }
            match l.parse::<ChessBoard>() {
                Ok(b) => emit(b)?,
                Err(_) => bad += 1,
            }
        }
    }
    drop(emit);
    w.flush().map_err(|e| format!("{out}: {e}"))?;
    println!(
        "{good} positions written to {out} ({bad} unreadable skipped) in {:.0} s; \
         side to move won {}, drew {}, lost {}",
        start.elapsed().as_secs_f64(),
        results[2],
        results[1],
        results[0]
    );
    Ok(())
}

/// `tools/train.py`'s packed files (`<text>.packed`): a 32-byte header (magic,
/// position count, ...) then 32-byte records: occupancy (bit 0 = a1), pieces
/// in square order at 4 bits each, low nibble first, as indices into
/// "PNBRQKpnbrqk"; score (centipawns, White's view, i16); result for White
/// (0, 1, 2); side to move (0 White); 4 bytes padding.
const PACKED_MAGIC: &[u8] = b"ESPRPOS1";

fn convert_packed(
    path: &str,
    r: &mut impl std::io::Read,
    emit: &mut impl FnMut(ChessBoard) -> Result<(), String>,
) -> Result<u64, String> {
    let io = |e: std::io::Error| format!("{path}: {e}");
    let mut head = [0u8; 32];
    r.read_exact(&mut head).map_err(io)?;
    let count = u64::from_le_bytes(head[8..16].try_into().unwrap());
    let mut bad = 0;
    let mut rec = [0u8; 32];
    for _ in 0..count {
        r.read_exact(&mut rec).map_err(io)?;
        let occ = u64::from_le_bytes(rec[0..8].try_into().unwrap());
        let score = i16::from_le_bytes([rec[24], rec[25]]);
        let (result, stm) = (rec[26], rec[27]);
        let mut bbs = [0u64; 8];
        let mut ok = occ.count_ones() <= 32 && result <= 2 && stm <= 1;
        let mut o = occ;
        let mut idx = 0;
        while o != 0 && ok {
            let sq = o.trailing_zeros();
            o &= o - 1;
            let code = (rec[8 + idx / 2] >> (4 * (idx & 1))) & 15;
            idx += 1;
            if code >= 12 {
                ok = false;
                break;
            }
            bbs[(code / 6) as usize] |= 1 << sq;
            bbs[2 + (code % 6) as usize] |= 1 << sq;
        }
        match ok.then(|| ChessBoard::from_raw(bbs, stm as usize, score, result as f32 / 2.0)) {
            Some(Ok(b)) => emit(b)?,
            _ => bad += 1,
        }
    }
    Ok(bad)
}

fn train(args: &[String]) -> Result<(), String> {
    let (kv, rest) = parse(args);
    if !rest.is_empty() {
        return Err(format!("unexpected arguments: {rest:?}"));
    }
    let list = |k: &str| -> Vec<String> {
        kv.get(k).map(|v| v.split(',').filter(|p| !p.is_empty()).map(str::to_string).collect()).unwrap_or_default()
    };
    let (data, mut binpacks) = (list("data"), Vec::new());
    for d in &data {
        let len = std::fs::metadata(d).map_err(|e| format!("{d}: {e}"))?.len();
        if len == 0 || len % 32 != 0 {
            return Err(format!("{d}: not a bulletformat file ({len} bytes)"));
        }
    }
    for p in list("binpack") {
        let meta = std::fs::metadata(&p).map_err(|e| format!("{p}: {e}"))?;
        if meta.is_dir() {
            let mut found: Vec<String> = std::fs::read_dir(&p)
                .map_err(|e| format!("{p}: {e}"))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|f| f.extension().is_some_and(|x| x == "binpack"))
                .map(|f| f.to_string_lossy().into_owned())
                .collect();
            if found.is_empty() {
                return Err(format!("{p}: no .binpack files in this directory"));
            }
            found.sort();
            binpacks.extend(found);
        } else if meta.len() == 0 {
            return Err(format!("{p}: empty file"));
        } else {
            binpacks.push(p);
        }
    }
    match (data.is_empty(), binpacks.is_empty()) {
        (true, true) => return Err("train needs data=FILE or binpack=FILE".into()),
        (false, false) => return Err("train takes data= or binpack=, not both".into()),
        _ => {}
    }
    let buffer_mb: usize = get(&kv, "buffer-mb", 4096)?;
    // Stockfish's data is scored in its internal units, not centipawns: a
    // score of about 270 there wins as often as 100 centipawns in Esper's own
    // games and in CCRL's (measured on the 2023 test80 files). Dividing by this
    // keeps the network's output in the centipawns the search expects.
    let units_per_cp: f32 = get(&kv, "units-per-cp", if binpacks.is_empty() { 1.0 } else { BINPACK_UNITS_PER_CP })?;
    if !(0.1..=100.0).contains(&units_per_cp) {
        return Err(format!("units-per-cp out of range: {units_per_cp}"));
    }
    let out: String = get(&kv, "out", "checkpoints".to_string())?;
    let superbatches: usize = get(&kv, "superbatches", 400)?;
    let batches: usize = get(&kv, "batches", 6104)?;
    let (small, hl) = arch(&kv)?;
    let qat = qat(&kv, small)?;
    let dual = dual(&kv)?;
    let layout = layout(&kv)?;
    let initial_lr: f32 = get(&kv, "lr", 0.001)?;
    let final_lr: f32 = get(&kv, "final-lr", initial_lr * 0.3f32.powi(5))?;
    let wdl: f32 = get(&kv, "wdl", 0.75)?;
    let threads: usize = get(&kv, "threads", 4)?;
    let save_rate: usize = get(&kv, "save", 10)?;
    let start: usize = get(&kv, "start", 1)?;
    let stop: usize = get(&kv, "stop", superbatches)?;
    if stop < start || stop > superbatches {
        return Err(format!("stop={stop} must be from start ({start}) to superbatches ({superbatches})"));
    }
    if hl % 64 != 0 {
        return Err("hidden must be a multiple of 64".into());
    }

    let schedule = TrainingSchedule {
        net_id: "esper".to_string(),
        eval_scale: SCALE as f32 * units_per_cp,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: batches,
            start_superbatch: start,
            end_superbatch: stop,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl },
        lr_scheduler: LinearWarmup {
            inner: lr::CosineDecayLR { initial_lr, final_lr, final_superbatch: superbatches },
            warmup_batches: if dual && !small { WARMUP_BATCHES } else { 0 },
        },
        save_rate,
    };
    let settings = LocalSettings { threads, test_set: None, output_directory: &out, batch_queue_size: 32 };
    // The two networks and the two kinds of data are four different types.
    macro_rules! run {
        ($loader:expr) => {{
            let loader = $loader;
            if with_threats(&kv) {
                let cfg = threat_net::Config {
                    hl,
                    layout,
                    out: out.clone(),
                    resume: kv.get("resume").cloned(),
                    start,
                    stop,
                    qat,
                    dual,
                    extras: extras(&kv)?,
                    superbatches,
                    batches,
                    lr: initial_lr,
                    final_lr,
                    wdl,
                    eval_scale: SCALE as f32 * units_per_cp,
                    threads,
                    save_rate,
                };
                threat_net::run(&cfg, loader)?;
            } else if small {
                let mut trainer = make_small_trainer!(hl);
                if let Some(ckpt) = kv.get("resume") {
                    trainer.load_from_checkpoint(ckpt);
                }
                trainer.run(&schedule, &settings, &loader);
            } else {
                let mut trainer = make_trainer!(hl, layout, qat, dual);
                if let Some(ckpt) = kv.get("resume") {
                    trainer.load_from_checkpoint(ckpt);
                }
                trainer.run(&schedule, &settings, &loader);
            }
        }};
    }
    if binpacks.is_empty() {
        let paths: Vec<&str> = data.iter().map(String::as_str).collect();
        run!(DirectSequentialDataLoader::new(&paths));
    } else {
        println!("{} binpack file(s), the first {}", binpacks.len(), binpacks[0]);
        let paths: Vec<&str> = binpacks.iter().map(String::as_str).collect();
        run!(SfBinpackLoader::new_concat_multiple(&paths, buffer_mb, threads, keep_binpack_entry));
    }
    Ok(())
}

/// Stockfish internal score units per centipawn of Esper's, for `binpack=` data.
const BINPACK_UNITS_PER_CP: f32 = 2.7;

/// Which binpack positions are trained on: the usual choice for Stockfish data,
/// and what `esper datagen` keeps of its own games. Not the opening, not a
/// position in check or one where the move played is a capture or promotion
/// (their scores are not quiet), and no missing or mate scores. Some files
/// hold entries with no move at all, which are dropped before the board is asked
/// about the move's squares.
fn keep_binpack_entry(entry: &TrainingDataEntry) -> bool {
    entry.ply >= 16
        && entry.mv.from().index() < 64
        && entry.mv.to().index() < 64
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= 10_000
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
}

fn pack(args: &[String]) -> Result<(), String> {
    let (kv, rest) = parse(args);
    let [ckpt, out] = &rest[..] else { return Err(USAGE.to_string()) };
    let (small, hl) = arch(&kv)?;
    let q = format!("{ckpt}/quantised.bin");
    let body = std::fs::read(&q).map_err(|e| format!("{q}: {e}"))?;
    if small {
        return pack_small(&body, &q, hl, out);
    }
    let layout = layout(&kv)?;
    let ib = get_num_buckets(&layout);
    let x = extras(&kv)?;
    let threat_bytes = if with_threats(&kv) { x.threat_inputs() * hl } else { 0 };
    let ft = 2 * 768 * ib * hl + 2 * hl + threat_bytes;
    let dual = dual(&kv)?;
    let ob = x.head_count();
    let rows = ob * L2;
    let rest = 4 * (rows + ob * L3 * l2_inputs(dual) + ob * L3 + ob * x.l3_inputs() + ob);
    let need = ft + 4 * rows * hl + rest;
    // bullet pads the file to a multiple of 64 bytes.
    if body.len() < need || (x.any() && body.len() - need >= 64) {
        return Err(format!(
            "{q}: {} bytes, this hidden={hl} network needs {need}; wrong hidden=, buckets=, dual=, pairs=, wide= or heads=?",
            body.len()
        ));
    }
    let mut d = match (threat_bytes > 0, dual) {
        _ if x.any() => MAGIC_NEXT.to_vec(),
        (false, false) => MAGIC.to_vec(),
        (true, false) => MAGIC_THREATS.to_vec(),
        (false, true) => MAGIC_DUAL.to_vec(),
        (true, true) => MAGIC_DUAL_THREATS.to_vec(),
    };
    for v in [hl, L2, L3, ob, ib, Q0 as usize, SCALE as usize] {
        d.extend((v as u32).to_le_bytes());
    }
    d.extend(layout.iter().map(|&b| b as u8));
    if x.any() {
        d.extend((x.pairs as u32 | (x.wide as u32) << 1 | (x.heads as u32) << 2).to_le_bytes());
        if x.heads {
            d.extend(head_map());
        }
    }
    d.extend(&body[..ft]);
    // Layer 1: each row as i8 with its own step, then the steps.
    let l1: Vec<f32> =
        body[ft..ft + 4 * rows * hl].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let mut steps = Vec::with_capacity(rows);
    let mut worst = 0f32;
    for row in l1.chunks_exact(hl) {
        let max = row.iter().fold(0f32, |m, w| m.max(w.abs()));
        let step = if max > 0.0 { max / 127.0 } else { 1.0 };
        for &w in row {
            let q = (w / step).round().clamp(-127.0, 127.0);
            worst = worst.max((q * step - w).abs());
            d.push(q as i8 as u8);
        }
        steps.push(step);
    }
    for s in steps {
        d.extend(s.to_le_bytes());
    }
    d.extend(&body[ft + 4 * rows * hl..need]);
    println!("layer 1 rounding: largest error {worst:.5}");
    std::fs::write(out, &d).map_err(|e| format!("{out}: {e}"))?;
    println!("wrote {out}: {} bytes", d.len());
    Ok(())
}

/// The small network's file: header, then bullet's i16 layers as they are,
/// except the output bias, which the engine reads as an i32.
fn pack_small(body: &[u8], q: &str, hl: usize, out: &str) -> Result<(), String> {
    let need = 2 * (768 * hl + hl + 2 * hl + 1);
    if body.len() < need {
        return Err(format!("{q}: {} bytes, a small hidden={hl} network needs {need}; wrong hidden=?", body.len()));
    }
    let mut d = SMALL_MAGIC.to_vec();
    for v in [hl, QA as usize, QB as usize, SCALE as usize] {
        d.extend((v as u32).to_le_bytes());
    }
    d.extend(&body[..need - 2]);
    let bias = i16::from_le_bytes([body[need - 2], body[need - 1]]) as i32;
    d.extend(bias.to_le_bytes());
    std::fs::write(out, &d).map_err(|e| format!("{out}: {e}"))?;
    println!("wrote {out}: {} bytes", d.len());
    Ok(())
}

fn eval(args: &[String]) -> Result<(), String> {
    let (kv, rest) = parse(args);
    let Some((ckpt, fens)) = rest.split_first() else { return Err(USAGE.to_string()) };
    let (small, hl) = arch(&kv)?;
    let qat = qat(&kv, small)?;
    let dual = dual(&kv)?;
    let layout = layout(&kv)?;
    let weights = format!("{ckpt}/optimiser_state/weights.bin");
    let evals: Vec<f32> = if with_threats(&kv) {
        threat_net::eval(ckpt, hl, layout, qat, dual, extras(&kv)?, fens)?.iter().map(|v| v / SCALE as f32).collect()
    } else if small {
        let mut trainer = make_small_trainer!(hl);
        trainer.optimiser.load_weights_from_file(&weights).map_err(|e| format!("{e:?}"))?;
        fens.iter().map(|fen| trainer.eval(&format!("{fen} | 0 | 0.5"))).collect()
    } else {
        let mut trainer = make_trainer!(hl, layout, qat, dual);
        trainer.optimiser.load_weights_from_file(&weights).map_err(|e| format!("{e:?}"))?;
        fens.iter().map(|fen| trainer.eval(&format!("{fen} | 0 | 0.5"))).collect()
    };
    for (v, fen) in evals.iter().zip(fens) {
        println!("{:.3}\t{fen}", v * SCALE as f32);
    }
    Ok(())
}

/// `heads`: counts the kinds of position in the training data.
fn heads(args: &[String]) -> Result<(), String> {
    use bullet_trainer::reader::DataReader;
    let (kv, _) = parse(args);
    let files = kv.get("binpack").ok_or("heads needs binpack=FILE")?;
    let paths: Vec<&str> = files.split(',').filter(|p| !p.is_empty()).collect();
    let want: u64 = get(&kv, "positions", 20_000_000)?;
    let min_share: f64 = get(&kv, "min-share", 0.1)?;
    let loader = SfBinpackLoader::new_concat_multiple(&paths, 1024, 4, keep_binpack_entry);
    let mut counts = [0u64; threats::RAW_HEADS];
    let mut n = 0u64;
    // Threat inputs, pawn-pair inputs and both together, of every 16th position.
    let mut inputs = [[0u64; 400]; 3];
    loader.read_chunks(0, |chunk| {
        for pos in chunk {
            counts[raw_head(pos)] += 1;
        }
        for pos in chunk.iter().step_by(16) {
            let (t, p) = threat_net::input_counts(pos);
            for (h, v) in inputs.iter_mut().zip([t, p, t + p]) {
                h[v.min(399)] += 1;
            }
        }
        n += chunk.len() as u64;
        n >= want
    });
    println!("{n} positions");
    for (name, h) in ["threat inputs", "pawn-pair inputs", "both together"].iter().zip(&inputs) {
        let total: u64 = h.iter().sum();
        let mean = h.iter().enumerate().map(|(v, &c)| v as u64 * c).sum::<u64>() as f64 / total as f64;
        // The smallest count that at most `share` of the positions exceed.
        let cut = |share: f64| {
            let mut over = total;
            (0..400).find(|&v| { over -= h[v]; over as f64 <= share * total as f64 }).unwrap_or(399)
        };
        println!(
            "{name}: mean {mean:.1}; 1% of positions have more than {}, 0.1% more than {}, 0.01% more than {}; most {}",
            cut(0.01), cut(0.001), cut(0.0001), cut(0.0)
        );
    }
    let share = |h: usize| 100.0 * counts[h] as f64 / n as f64;
    for h in (0..threats::RAW_HEADS).filter(|&h| counts[h] > 0) {
        println!(
            "{h:3}  band {} queens {}{} pawns {} pieces {}  {:.3}%",
            h / 24,
            h / 12 % 2,
            h / 6 % 2,
            ["both wings", "one wing", "none"][h / 2 % 3],
            ["0-1", "2+"][h % 2],
            share(h)
        );
    }
    let stored: Vec<usize> = (0..threats::RAW_HEADS).filter(|&h| share(h) >= min_share).collect();
    println!(
        "{} kinds are at least {min_share}% each, {:.2}% of the positions together:",
        stored.len(),
        stored.iter().map(|&h| share(h)).sum::<f64>()
    );
    for row in stored.chunks(16) {
        println!("    {}", row.iter().map(|h| format!("{h},")).collect::<Vec<_>>().join(" "));
    }
    Ok(())
}
