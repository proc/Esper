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

use bullet::{
    game::{
        inputs::{ChessBucketsMirrored, SparseInputType, get_num_buckets},
        outputs::{MaterialCount, OutputBuckets},
    },
    trainer::schedule::lr::{self, LrScheduler},
    value::save::save_to_checkpoint,
};
use bullet_trainer::{
    model::{
        DenseInput, InitSettings, ModelDefinition, ModelEvaluator, ModelInputs, ModelInputsMapper, ModelWeights,
        SavedFormat, SparseInput,
    },
    optimiser::{
        Optimiser,
        adam::{AdamW, AdamWParams},
    },
    reader::{DataReader, ReadMapLoader},
    run::{DefaultDevice, HostPool, TrainingSchedule, TrainingSteps, train},
};
use bulletformat::ChessBoard;

use crate::{
    L1_BIAS_INIT, L2, L2_BIAS_INIT, L3, LinearWarmup, OUTPUT_BUCKETS, PRODUCT_SCALE, Q0, SCALE, WARMUP_BATCHES,
    head_params, l1_scale, l2_inputs, l2_scale, threats,
};

/// Most threat inputs given for one position; the few positions with more
/// (several promoted queens) lose the extra ones.
const MAX_THREATS: usize = 128;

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
}

fn inputs(psqt: &ChessBucketsMirrored) -> ModelInputs<Inputs> {
    ModelInputs::default()
        .add_sparse("stm/pieces", (psqt.num_inputs(), 1), psqt.max_active())
        .add_sparse("ntm/pieces", (psqt.num_inputs(), 1), psqt.max_active())
        .add_sparse("stm/threats", (threats::COUNT, 1), MAX_THREATS)
        .add_sparse("ntm/threats", (threats::COUNT, 1), MAX_THREATS)
        .add_sparse("buckets", (OUTPUT_BUCKETS, 1), 1)
        .add_dense("targets", (1, 1))
}

fn definition(inputs: &ModelInputs<Inputs>, hl: usize, ib: usize, qat: bool, dual: bool) -> ModelDefinition {
    ModelDefinition::build(inputs, |builder, (((((stm_p, ntm_p), stm_t), ntm_t), output_buckets), target)| {
        let l0f = builder.new_weights("l0f", (hl, 768), InitSettings::Zeroed);
        let mut l0 = builder.new_affine("l0", 768 * ib, hl);
        l0.init_with_effective_input_size(32);
        l0.weights = l0.weights + l0f.repeat(ib);
        let small = InitSettings::Normal { mean: 0.0, stdev: (2.0 / threats::COUNT as f32).sqrt() };
        let mut l0t = builder.new_weights("l0t", (hl, threats::COUNT), small);
        if qat {
            l0.weights = l0.weights.faux_quantise(Q0 as f32, true);
            l0.bias = l0.bias.faux_quantise(Q0 as f32, true);
            l0t = l0t.faux_quantise(Q0 as f32, true);
        }

        let s1 = l1_scale(dual);
        let s2 = l2_scale(dual);
        let l1_std = if dual { (1.0 / hl as f32).sqrt() / s1 } else { (2.0 / hl as f32).sqrt() };
        let l1w = builder.new_weights(
            "l1w",
            (OUTPUT_BUCKETS * L2, hl),
            InitSettings::Normal { mean: 0.0, stdev: l1_std },
        );
        let l1_bias = if dual { InitSettings::Normal { mean: L1_BIAS_INIT, stdev: 0.0 } } else { InitSettings::Zeroed };
        let l1b = builder.new_weights("l1b", (OUTPUT_BUCKETS * L2, 1), l1_bias);
        let l2_in = l2_inputs(dual);
        let l2_std = (1.0 / l2_in as f32).sqrt() / s2;
        let l2w = builder.new_weights(
            "l2w",
            (OUTPUT_BUCKETS * L3, l2_in),
            InitSettings::Normal { mean: 0.0, stdev: l2_std },
        );
        let l2_bias = if dual { InitSettings::Normal { mean: L2_BIAS_INIT, stdev: 0.0 } } else { InitSettings::Zeroed };
        let l2b = builder.new_weights("l2b", (OUTPUT_BUCKETS * L3, 1), l2_bias);
        let l3 = builder.new_affine("l3", L3, OUTPUT_BUCKETS);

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
        let l1w_eff = if dual { l1w * s1 } else { l1w };
        let x = (l1w_eff.matmul(hl1) + l1b).select(output_buckets);
        let hl2 = if dual { x.screlu().concat(x.crelu()) } else { x.screlu() };
        let l2w_eff = if dual { l2w * s2 } else { l2w };
        let hl3 = (l2w_eff.matmul(hl2) + l2b).select(output_buckets).screlu();
        let out = l3.forward(hl3).select(output_buckets);
        let loss = out.sigmoid().squared_error(target);
        (Some(loss.reduce_sum_batch()), vec![("output".to_string(), out)])
    })
}

/// quantised.bin: the plain network's layers in its order, with the threat
/// weights (i8, rows of `hl`) after the feature biases.
fn saved_format(ib: usize, dual: bool) -> Vec<SavedFormat> {
    let s1 = l1_scale(dual);
    let s2 = l2_scale(dual);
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
        SavedFormat::id("l1w").transform(move |_, w| w.into_iter().map(|v| v * s1).collect()).transpose(),
        SavedFormat::id("l1b"),
        SavedFormat::id("l2w").transform(move |_, w| w.into_iter().map(|v| v * s2).collect()).transpose(),
        SavedFormat::id("l2b"),
        SavedFormat::id("l3w").transpose(),
        SavedFormat::id("l3b"),
    ]
}

/// The threat inputs of both perspectives of `pos`, each list ended by -1 when
/// it is not full.
fn map_threats(pos: &ChessBoard, stm: &mut [i32], ntm: &mut [i32]) {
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
        if n < MAX_THREATS {
            out[n] = -1;
        }
    }
}

fn mapper(
    inputs: &ModelInputs<Inputs>,
    psqt: ChessBucketsMirrored,
    eval_scale: f32,
    wdl: f32,
) -> ModelInputsMapper<ChessBoard> {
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
        map_threats(pos, stm_t, ntm_t);
        bucket[0] = i32::from(MaterialCount::<OUTPUT_BUCKETS>.bucket(pos));
        let score = 1.0 / (1.0 + (-f32::from(pos.score) / eval_scale).exp());
        let result = f32::from(pos.result) / 2.0;
        target[0] = wdl * result + (1.0 - wdl) * score;
    })
}

/// The optimiser for the network, with its weight limits. A macro because its
/// type names the GPU backend, which differs by platform.
macro_rules! optimiser {
    ($inputs:expr, $hl:expr, $ib:expr, $qat:expr, $dual:expr) => {{
        let defn = definition($inputs, $hl, $ib, $qat, $dual);
        let weights = ModelWeights::new(&defn, 0x5EED);
        let device = DefaultDevice::new(0).unwrap();
        let mut optimiser = Optimiser::<_, AdamW<_>>::new(defn, weights, device, AdamWParams::default()).unwrap();
        // The factoriser is added to every bucket's weights: keep both small
        // enough that their sum still fits the i16 range after scaling by Q0.
        let clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
        optimiser.set_params_for_weight("l0w", clip);
        optimiser.set_params_for_weight("l0f", clip);
        let i8_range = 127.0 / Q0 as f32;
        let clip = AdamWParams { max_weight: i8_range, min_weight: -i8_range, ..Default::default() };
        optimiser.set_params_for_weight("l0t", clip);
        for (id, params) in head_params($dual) {
            optimiser.set_params_for_weight(id, params);
        }
        optimiser
    }};
}

pub fn run(cfg: &Config, reader: impl DataReader<ChessBoard>) -> Result<(), String> {
    let psqt = ChessBucketsMirrored::new(cfg.layout);
    let ib = get_num_buckets(&cfg.layout);
    let inputs = inputs(&psqt);
    let mut optimiser = optimiser!(&inputs, cfg.hl, ib, cfg.qat, cfg.dual);
    if let Some(ckpt) = &cfg.resume {
        optimiser.load_from_checkpoint(&format!("{ckpt}/optimiser_state")).map_err(|e| format!("{ckpt}: {e:?}"))?;
    }
    let format = saved_format(ib, cfg.dual);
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
    println!("Eval Scale             : {}", cfg.eval_scale);
    if cfg.qat {
        println!("quantisation-aware: weights and products rounded as the engine rounds them");
    }
    train(
        &mut optimiser,
        schedule,
        ReadMapLoader::new(reader, mapper(&inputs, psqt, cfg.eval_scale, cfg.wdl), cfg.threads as u8),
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
    fens: &[String],
) -> Result<Vec<f32>, String> {
    let psqt = ChessBucketsMirrored::new(layout);
    let inputs = inputs(&psqt);
    let mut optimiser = optimiser!(&inputs, hl, get_num_buckets(&layout), qat, dual);
    optimiser
        .load_weights_from_file(&format!("{ckpt}/optimiser_state/weights.bin"))
        .map_err(|e| format!("{ckpt}: {e:?}"))?;
    let device = optimiser.device();
    let mut evaluator = ModelEvaluator::new(optimiser.definition(), device.clone()).map_err(|e| format!("{e:?}"))?;
    evaluator.load_device_weights(optimiser.weights()).map_err(|e| format!("{e:?}"))?;
    let mapper = mapper(&inputs, psqt, SCALE as f32, 0.0);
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
