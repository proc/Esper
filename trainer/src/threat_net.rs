//! `arch=threats`: the king-bucketed network with threat inputs added (see
//! src/threats.rs, which this crate compiles too, for what they are).
//!
//! Each perspective's first layer is the sum of two parts: the piece inputs
//! through their own weights, as in the plain network, and the threat inputs
//! through theirs. The threat weights are kept within what an i8 holds at the
//! feature scale, since that is how the engine stores them: there are ten times
//! as many of them as piece weights.
//!
//! bullet's ready-made value trainer gives a network one set of inputs per
//! perspective, so this is built from the parts underneath it.

use std::{collections::BTreeMap, sync::Arc};

use bullet::{
    game::{
        inputs::{ChessBucketsMirrored, SparseInputType, get_num_buckets},
        outputs::{MaterialCount, OutputBuckets},
    },
    trainer::schedule::lr::{self, LrScheduler},
    value::save::save_to_checkpoint,
};
use bullet_compiler::tensor::{DType, IRTrace, TType, TValue};
use bullet_gpu::{
    buffer::Buffer,
    kernel::{CompiledKernel, KernelSrc},
    pointwise::PointwiseBuilder,
    runtime::{Device, DeviceProps, Gpu, Stream},
};
use bullet_trainer::{
    model::{
        DenseInput, InitSettings, ModelDefinition, ModelEvaluator, ModelInputs, ModelInputsMapper, ModelWeights,
        SavedFormat, SparseInput,
    },
    optimiser::{Optimiser, OptimiserState, OptimiserUpdateSync, adam::AdamWParams, utils},
    reader::{DataReader, ReadMapLoader},
    run::{DefaultDevice, HostPool, TrainingSchedule, TrainingSteps, train},
};
use bulletformat::ChessBoard;

use crate::{
    Extras, L1_BIAS_INIT, L2, L2_BIAS_INIT, L3, LinearWarmup, OUTPUT_BUCKETS, PRODUCT_SCALE, Q0, SCALE, WARMUP_BATCHES,
    head_map, head_params, l1_scale, l2_inputs, l2_scale, raw_head, threats,
};

/// AdamW with a per-weight learning-rate multiplier (`lr_scale`) folded directly
/// into the GPU update kernel — zero extra forward/backward ops and identical
/// checkpoint layout (`momentum.bin` / `velocity.bin`) to bullet's `AdamW`.
#[derive(Clone, Copy, Debug)]
struct ScaledAdamWParams {
    decay: f32,
    beta1: f32,
    beta2: f32,
    min_weight: f32,
    max_weight: f32,
    lr_scale: f32,
}

impl Default for ScaledAdamWParams {
    fn default() -> Self {
        Self::from_adamw(AdamWParams::default(), 1.0)
    }
}

impl ScaledAdamWParams {
    fn from_adamw(p: AdamWParams, lr_scale: f32) -> Self {
        Self { decay: p.decay, beta1: p.beta1, beta2: p.beta2, min_weight: p.min_weight, max_weight: p.max_weight, lr_scale }
    }

    fn build(&self, size: usize, props: &DeviceProps) -> Result<KernelSrc, IRTrace> {
        let (builder, p2size) = PointwiseBuilder::vectorised(size);
        let scalar = TType::new(1, DType::F32);
        let ty = TType::new(size, DType::F32);

        let adj_buf = builder.new_buffer(scalar);
        let rate_buf = builder.new_buffer(scalar);
        let grad_buf = builder.new_buffer(ty);
        let weight_buf = builder.new_buffer(ty);
        let momentum_buf = builder.new_buffer(ty);
        let velocity_buf = builder.new_buffer(ty);

        let adj = adj_buf.read(0, 0).splat(p2size);
        let rate = rate_buf.read(0, 0).splat(p2size) * self.lr_scale;

        let tid = builder.tid();
        let grad = adj * grad_buf.read(tid, p2size);
        let weight = weight_buf.read(tid, p2size);
        let momentum = momentum_buf.read(tid, p2size);
        let velocity = velocity_buf.read(tid, p2size);

        let weight = weight * (1.0 - self.decay * rate);
        let momentum = self.beta1 * momentum + (1.0 - self.beta1) * grad;
        let velocity = self.beta2 * velocity + (1.0 - self.beta2) * grad * grad;

        let step = momentum * (velocity.sqrt() + 1e-8).recip();
        let weight = (weight - rate * step).max(self.min_weight).min(self.max_weight);

        weight_buf.write(tid, weight);
        momentum_buf.write(tid, momentum);
        velocity_buf.write(tid, velocity);

        builder.ir().eliminate_common_subexprs()?;
        unsafe { Ok(builder.inner().lower("scaled_adamw".to_string(), props)?) }
    }
}

struct ScaledAdamW<G: Gpu> {
    momentum: Arc<Buffer<G>>,
    velocity: Arc<Buffer<G>>,
    op: CompiledKernel<G>,
}

impl<G: Gpu> OptimiserState<G> for ScaledAdamW<G> {
    type Params = ScaledAdamWParams;

    fn new(device: &Arc<Device<G>>, size: usize, params: Self::Params) -> Result<Self, G::Error> {
        if params.max_weight < params.min_weight {
            return Err(format!("Invalid clipping: {} >= {}", params.min_weight, params.max_weight).into());
        }
        let op = params.build(size, device.props()).unwrap().compile(device.clone())?;
        Ok(Self {
            momentum: Buffer::from_host(device, &TValue::zeros(DType::F32, size))?,
            velocity: Buffer::from_host(device, &TValue::zeros(DType::F32, size))?,
            op,
        })
    }

    fn update<'a>(
        &'a mut self,
        stream: &Arc<Stream<G>>,
        weights: Arc<Buffer<G>>,
        grads: Arc<Buffer<G>>,
        gradient_factor: Arc<Buffer<G>>,
        learning_rate: Arc<Buffer<G>>,
    ) -> Result<OptimiserUpdateSync<'a, G>, G::Error> {
        let mut sync = OptimiserUpdateSync::default();
        sync.push_kernel(self.op.execute(
            stream.clone(),
            vec![gradient_factor, learning_rate, grads],
            vec![weights, self.momentum.clone(), self.velocity.clone()],
        )?);
        Ok(sync)
    }

    fn reset(&mut self) -> Result<(), G::Error> {
        let size = self.momentum.size();
        self.momentum.copy_from_host(&TValue::zeros(DType::F32, size))?;
        self.velocity.copy_from_host(&TValue::zeros(DType::F32, size))?;
        Ok(())
    }

    fn write_to_checkpoint(map: &BTreeMap<String, &Self>, path: &str) -> Result<(), G::Error> {
        let momentum: Vec<_> = map.iter().map(|(id, s)| (id, &s.momentum)).collect();
        let velocity: Vec<_> = map.iter().map(|(id, s)| (id, &s.velocity)).collect();
        utils::write_weights_to_file::<G>(&momentum, &format!("{path}/momentum.bin"))?;
        utils::write_weights_to_file::<G>(&velocity, &format!("{path}/velocity.bin"))
    }

    fn load_from_checkpoint(map: &mut BTreeMap<String, &mut Self>, path: &str) -> Result<(), G::Error> {
        let mut momentum = utils::load_weights_from_file(&format!("{path}/momentum.bin"));
        let mut velocity = utils::load_weights_from_file(&format!("{path}/velocity.bin"));
        momentum.sort_by_key(|(id, _)| id.clone());
        velocity.sort_by_key(|(id, _)| id.clone());
        for ((id1, mom), (id2, vel)) in momentum.into_iter().zip(velocity) {
            assert_eq!(id1, id2);
            let single = map.get_mut(&id1).unwrap();
            single.momentum.copy_from_host(&TValue::F32(mom))?;
            single.velocity.copy_from_host(&TValue::F32(vel))?;
        }
        Ok(())
    }

    fn set_params(&mut self, params: Self::Params) -> Result<(), G::Error> {
        let size = self.momentum.size();
        let device = self.momentum.device();
        self.op = params.build(size, device.props()).unwrap().compile(device)?;
        Ok(())
    }
}

/// Most threat inputs given for one position; the few positions with more
/// (several promoted queens) lose the extra ones.
const MAX_THREATS: usize = 128;
/// Most pawn-pair inputs given for one position, after its threat inputs in
/// the same list: 44 was the most in 2 million positions of test80-mix7
/// (16 pawns all within a file of each other would be 120).
const MAX_PAIRS: usize = 64;

type Inputs = (((((SparseInput, SparseInput), SparseInput), SparseInput), SparseInput), DenseInput<f32>);

pub struct Config {
    pub hl: usize,
    pub layout: [usize; 32],
    pub out: String,
    pub resume: Option<String>,
    pub start: usize,
    /// The last superbatch of this run; the learning rate still follows its
    /// curve to `superbatches`.
    pub stop: usize,
    pub superbatches: usize,
    pub batches: usize,
    pub lr: f32,
    pub final_lr: f32,
    pub wdl: f32,
    pub eval_scale: f32,
    pub threads: usize,
    pub save_rate: usize,
    /// Quantisation-aware training, as `qat=1` for the plain network: the
    /// forward pass rounds as the engine does, gradients passing straight
    /// through. Here that is the feature weights and biases and the threat
    /// weights to multiples of 1/Q0, and the pairwise products to bytes.
    pub qat: bool,
    /// Layer 2 reads layer 1 squared-clipped and clipped (see `L1_BIAS_INIT`).
    pub dual: bool,
    /// Pawn-pair inputs, the wide output layer, heads by material.
    pub extras: Extras,
}

fn inputs(psqt: &ChessBucketsMirrored, extras: Extras) -> ModelInputs<Inputs> {
    let slots = MAX_THREATS + if extras.pairs { MAX_PAIRS } else { 0 };
    ModelInputs::default()
        .add_sparse("stm/pieces", (psqt.num_inputs(), 1), psqt.max_active())
        .add_sparse("ntm/pieces", (psqt.num_inputs(), 1), psqt.max_active())
        .add_sparse("stm/threats", (extras.threat_inputs(), 1), slots)
        .add_sparse("ntm/threats", (extras.threat_inputs(), 1), slots)
        .add_sparse("buckets", (extras.head_count(), 1), 1)
        .add_dense("targets", (1, 1))
}

fn definition(
    inputs: &ModelInputs<Inputs>,
    hl: usize,
    ib: usize,
    qat: bool,
    dual: bool,
    extras: Extras,
) -> ModelDefinition {
    let (t_in, ob) = (extras.threat_inputs(), extras.head_count());
    ModelDefinition::build(inputs, |builder, (((((stm_p, ntm_p), stm_t), ntm_t), output_buckets), target)| {
        let l0f = builder.new_weights("l0f", (hl, 768), InitSettings::Zeroed);
        let mut l0 = builder.new_affine("l0", 768 * ib, hl);
        l0.init_with_effective_input_size(32);
        l0.weights = l0.weights + l0f.repeat(ib);
        let small = InitSettings::Normal { mean: 0.0, stdev: (2.0 / threats::COUNT as f32).sqrt() };
        let mut l0t = builder.new_weights("l0t", (hl, t_in), small);
        if qat {
            l0.weights = l0.weights.faux_quantise(Q0 as f32, true);
            l0.bias = l0.bias.faux_quantise(Q0 as f32, true);
            l0t = l0t.faux_quantise(Q0 as f32, true);
        }

        let l1_std = if dual { (1.0 / hl as f32).sqrt() } else { (2.0 / hl as f32).sqrt() };
        let l1w = builder.new_weights(
            "l1w",
            (ob * L2, hl),
            InitSettings::Normal { mean: 0.0, stdev: l1_std },
        );
        let l1_bias = if dual { InitSettings::Normal { mean: L1_BIAS_INIT, stdev: 0.0 } } else { InitSettings::Zeroed };
        let l1b = builder.new_weights("l1b", (ob * L2, 1), l1_bias);
        let l2_in = l2_inputs(dual);
        let l2w = builder.new_weights(
            "l2w",
            (ob * L3, l2_in),
            InitSettings::Normal { mean: 0.0, stdev: (1.0 / l2_in as f32).sqrt() },
        );
        let l2_bias = if dual { InitSettings::Normal { mean: L2_BIAS_INIT, stdev: 0.0 } } else { InitSettings::Zeroed };
        let l2b = builder.new_weights("l2b", (ob * L3, 1), l2_bias);
        let l3 = builder.new_affine("l3", extras.l3_inputs(), ob);

        let ft = |pieces, threats, start, end| {
            (l0.slice(start, end).forward(pieces) + l0t.slice_rows(start, end).matmul(threats)).crelu()
        };
        let stm_hidden = ft(stm_p, stm_t, 0, hl / 2) * ft(stm_p, stm_t, hl / 2, hl);
        let ntm_hidden = ft(ntm_p, ntm_t, 0, hl / 2) * ft(ntm_p, ntm_t, hl / 2, hl);

        let mut hl1 = stm_hidden.concat(ntm_hidden);
        if qat {
            // Products are >= 0, so truncating is the engine's shift.
            hl1 = hl1.faux_quantise(PRODUCT_SCALE, false);
        }
        let x = (l1w.matmul(hl1) + l1b).select(output_buckets);
        let hl2 = if dual { x.screlu().concat(x.crelu()) } else { x.screlu() };
        let y = (l2w.matmul(hl2) + l2b).select(output_buckets);
        let out = if extras.wide {
            // Both hidden layers, each squared clipped and clipped, and two
            // of layer 1's sums as they are: one added, one subtracted.
            let all = hl2.concat(y.screlu()).concat(y.crelu());
            l3.forward(all).select(output_buckets) + x.slice_rows(L2 - 2, L2 - 1) - x.slice_rows(L2 - 1, L2)
        } else {
            l3.forward(y.screlu()).select(output_buckets)
        };
        let loss = out.sigmoid().squared_error(target);
        (Some(loss.reduce_sum_batch()), vec![("output".to_string(), out)])
    })
}

/// quantised.bin: the plain network's layers in its order, with the threat
/// weights (i8, rows of `hl`) after the feature biases.
fn saved_format(ib: usize) -> Vec<SavedFormat> {
    vec![
        SavedFormat::id("l0w")
            .transform(move |store, weights| {
                let f = store.get("l0f").values.f32().repeat(ib);
                weights.into_iter().zip(f).map(|(a, b)| a + b).collect()
            })
            .round()
            .quantise::<i16>(Q0),
        SavedFormat::id("l0b").round().quantise::<i16>(Q0),
        SavedFormat::id("l0t").round().quantise::<i8>(Q0),
        SavedFormat::id("l1w").transpose(),
        SavedFormat::id("l1b"),
        SavedFormat::id("l2w").transpose(),
        SavedFormat::id("l2b"),
        SavedFormat::id("l3w").transpose(),
        SavedFormat::id("l3b"),
    ]
}

/// The threat inputs of both perspectives of `pos` and, with `pairs`, their
/// pawn-pair inputs after them, each list ended by -1 when it is not full.
fn map_threats(pos: &ChessBoard, stm: &mut [i32], ntm: &mut [i32], pairs: bool) {
    // bulletformat: the side to move's view, its pieces first; bit 3 of a
    // piece is "the opponent's", the low bits pawn..king as 0..5.
    let mut kings = [0usize; 2];
    for (pc, sq) in pos.into_iter() {
        if pc & 7 == 5 {
            kings[usize::from(pc & 8 > 0)] = usize::from(sq);
        }
    }
    let orient = [if kings[0] % 8 > 3 { 7 } else { 0 }, 56 ^ if kings[1] % 8 > 3 { 7 } else { 0 }];
    let mut boards = [[0u8; 64]; 2];
    for (pc, sq) in pos.into_iter() {
        let (theirs, kind, sq) = (usize::from(pc & 8 > 0), usize::from(pc & 7), usize::from(sq));
        boards[0][sq ^ orient[0]] = (1 + theirs * 6 + kind) as u8;
        boards[1][sq ^ orient[1]] = (1 + (theirs ^ 1) * 6 + kind) as u8;
    }
    for (board, out) in boards.iter().zip([stm, ntm]) {
        let mut n = 0;
        threats::for_each(board, |i| {
            if n < MAX_THREATS {
                out[n] = i as i32;
                n += 1;
            }
        });
        if pairs {
            threats::for_each_pair(board, |i| {
                if n < out.len() {
                    out[n] = (threats::COUNT + i) as i32;
                    n += 1;
                }
            });
        }
        if n < out.len() {
            out[n] = -1;
        }
    }
}

/// How many threat inputs and pawn-pair inputs one perspective of `pos` has
/// (the other has as many).
pub fn input_counts(pos: &ChessBoard) -> (usize, usize) {
    let mut king = 0;
    for (pc, sq) in pos.into_iter() {
        if pc == 5 {
            king = usize::from(sq);
        }
    }
    let orient = if king % 8 > 3 { 7 } else { 0 };
    let mut board = [0u8; 64];
    for (pc, sq) in pos.into_iter() {
        board[usize::from(sq) ^ orient] = (1 + usize::from(pc & 8 > 0) * 6 + usize::from(pc & 7)) as u8;
    }
    let (mut t, mut p) = (0, 0);
    threats::for_each(&board, |_| t += 1);
    threats::for_each_pair(&board, |_| p += 1);
    (t, p)
}

fn mapper(
    inputs: &ModelInputs<Inputs>,
    psqt: ChessBucketsMirrored,
    eval_scale: f32,
    wdl: f32,
    extras: Extras,
) -> ModelInputsMapper<ChessBoard> {
    let heads = head_map();
    ModelInputsMapper::build(inputs, move |pos, _, (((((stm_p, ntm_p), stm_t), ntm_t), bucket), target)| {
        let mut n = 0;
        psqt.map_features(pos, |stm, ntm| {
            stm_p[n] = stm as i32;
            ntm_p[n] = ntm as i32;
            n += 1;
        });
        if n < psqt.max_active() {
            stm_p[n] = -1;
            ntm_p[n] = -1;
        }
        map_threats(pos, stm_t, ntm_t, extras.pairs);
        bucket[0] = if extras.heads {
            i32::from(heads[raw_head(pos)])
        } else {
            i32::from(MaterialCount::<OUTPUT_BUCKETS>.bucket(pos))
        };
        let score = 1.0 / (1.0 + (-f32::from(pos.score) / eval_scale).exp());
        let result = f32::from(pos.result) / 2.0;
        target[0] = wdl * result + (1.0 - wdl) * score;
    })
}

/// The optimiser for the network, with its weight limits. A macro because its
/// type names the GPU backend, which differs by platform.
macro_rules! optimiser {
    ($inputs:expr, $hl:expr, $ib:expr, $qat:expr, $dual:expr, $extras:expr) => {{
        let defn = definition($inputs, $hl, $ib, $qat, $dual, $extras);
        let weights = ModelWeights::new(&defn, 0x5EED);
        let device = DefaultDevice::new(0).unwrap();
        let mut optimiser = Optimiser::<_, ScaledAdamW<_>>::new(defn, weights, device, ScaledAdamWParams::default()).unwrap();
        // The factoriser is added to every bucket's weights: keep both small
        // enough that their sum still fits the i16 range after scaling by Q0.
        let clip = ScaledAdamWParams::from_adamw(AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() }, 1.0);
        optimiser.set_params_for_weight("l0w", clip);
        optimiser.set_params_for_weight("l0f", clip);
        let i8_range = 127.0 / Q0 as f32;
        let clip = ScaledAdamWParams::from_adamw(AdamWParams { max_weight: i8_range, min_weight: -i8_range, ..Default::default() }, 1.0);
        optimiser.set_params_for_weight("l0t", clip);
        for (id, mut params) in head_params($dual) {
            let scale = match id {
                "l1w" => {
                    let s = l1_scale($dual);
                    params.min_weight *= s;
                    params.max_weight *= s;
                    s
                }
                "l2w" => {
                    let s = l2_scale($dual);
                    params.min_weight *= s;
                    params.max_weight *= s;
                    s
                }
                _ => 1.0,
            };
            optimiser.set_params_for_weight(id, ScaledAdamWParams::from_adamw(params, scale));
        }
        optimiser
    }};
}

pub fn run(cfg: &Config, reader: impl DataReader<ChessBoard>) -> Result<(), String> {
    let psqt = ChessBucketsMirrored::new(cfg.layout);
    let ib = get_num_buckets(&cfg.layout);
    let inputs = inputs(&psqt, cfg.extras);
    let mut optimiser = optimiser!(&inputs, cfg.hl, ib, cfg.qat, cfg.dual, cfg.extras);
    if let Some(ckpt) = &cfg.resume {
        optimiser.load_from_checkpoint(&format!("{ckpt}/optimiser_state")).map_err(|e| format!("{ckpt}: {e:?}"))?;
    }
    let format = saved_format(ib);
    let _ = std::fs::create_dir_all(&cfg.out);
    let schedule = TrainingSchedule {
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: cfg.batches,
            start_superbatch: cfg.start,
            end_superbatch: cfg.stop,
        },
        lr_schedule: LinearWarmup {
            inner: lr::CosineDecayLR { initial_lr: cfg.lr, final_lr: cfg.final_lr, final_superbatch: cfg.superbatches },
            warmup_batches: if cfg.dual { WARMUP_BATCHES } else { 0 },
        }
        .boxed(),
        log_rate: 128,
        track_grad_norms: false,
    };
    println!("threat network: {} piece inputs + {} threat inputs -> {}", 768 * ib, threats::COUNT, cfg.hl);
    if cfg.extras.pairs {
        println!("pawn-pair inputs       : {}", threats::PAIRS);
    }
    if cfg.extras.wide {
        println!("output layer           : reads both hidden layers ({} inputs) and two of layer 1's sums", cfg.extras.l3_inputs());
    }
    if cfg.extras.heads {
        println!("later layers           : {} sets, chosen by material", cfg.extras.head_count());
    }
    println!("Eval Scale             : {}", cfg.eval_scale);
    if cfg.qat {
        println!("quantisation-aware: weights and products rounded as the engine rounds them");
    }
    train(
        &mut optimiser,
        schedule,
        ReadMapLoader::new(reader, mapper(&inputs, psqt, cfg.eval_scale, cfg.wdl, cfg.extras), cfg.threads as u8),
        |_, _, _| {},
        |optimiser, step| {
            let superbatch = step.superbatch();
            if superbatch.is_multiple_of(cfg.save_rate) || superbatch == cfg.stop {
                let path = format!("{}/esper-{superbatch}", cfg.out);
                save_to_checkpoint(optimiser, &format, &path);
                println!("Saved [esper-{superbatch}]");
            }
        },
    )
    .map_err(|e| format!("training failed: {e:?}"))
}

/// The float network's evaluation of each FEN, in centipawns.
pub fn eval(
    ckpt: &str,
    hl: usize,
    layout: [usize; 32],
    qat: bool,
    dual: bool,
    extras: Extras,
    fens: &[String],
) -> Result<Vec<f32>, String> {
    let psqt = ChessBucketsMirrored::new(layout);
    let inputs = inputs(&psqt, extras);
    let mut optimiser = optimiser!(&inputs, hl, get_num_buckets(&layout), qat, dual, extras);
    optimiser
        .load_weights_from_file(&format!("{ckpt}/optimiser_state/weights.bin"))
        .map_err(|e| format!("{ckpt}: {e:?}"))?;
    let device = optimiser.device();
    let mut evaluator = ModelEvaluator::new(optimiser.definition(), device.clone()).map_err(|e| format!("{e:?}"))?;
    evaluator.load_device_weights(optimiser.weights()).map_err(|e| format!("{e:?}"))?;
    let mapper = mapper(&inputs, psqt, SCALE as f32, 0.0, extras);
    let pool = HostPool::new(device.clone());
    let mut out = Vec::new();
    for fen in fens {
        let pos: ChessBoard = format!("{fen} | 0 | 0.5").parse().map_err(|e| format!("{fen}: {e:?}"))?;
        let batch = mapper.map(&pool, &[pos], Default::default(), 1).map_err(|e| format!("{e:?}"))?;
        let batch = batch.to_device(&device).map_err(|e| format!("{e:?}"))?;
        let values = evaluator.evaluate(&batch).map_err(|e| format!("{e:?}"))?;
        let value = values.get("output").ok_or("no output")?.to_host().map_err(|e| format!("{e:?}"))?;
        out.push(value.f32()[0] * SCALE as f32);
    }
    Ok(out)
}
