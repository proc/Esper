//! Alpha-beta search: iterative deepening, aspiration windows, PVS with a shared
//! transposition table (lazy SMP), and the usual selectivity (null move, LMR,
//! singular extensions, futility / SEE / history pruning, ...).

use crate::bitboard::*;
use crate::cuckoo;
use crate::movegen::*;
use crate::nnue::{Network, NnueState};
use crate::position::*;
use crate::tb::{self, TbConfig};
use crate::tune;
use crate::tt::*;
use std::sync::atomic::{AtomicBool, AtomicI16, AtomicU16, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use crate::clock::Instant;

/// How often the search reports its node count and speed between iterations (ms).
const STATS_EVERY_MS: u64 = 1000;

pub const MAX_PLY: usize = 246;
pub const MATE: i32 = 32000;
/// Scores at or beyond this are real mates.
pub const MATE_IN_MAX: i32 = MATE - 2 * MAX_PLY as i32;
/// Tablebase wins sit just below the mate range.
pub const TB_WIN: i32 = 30000;
/// Scores at or beyond this are decided (tablebase win or mate) rather than estimates.
pub const MATE_BOUND: i32 = TB_WIN - 2 * MAX_PLY as i32;
pub const INF: i32 = 32001;
pub const NONE: i32 = 32002;

// History table ranges and starting values.
const MAIN_HIST_LIMIT: i32 = 7183;
const CAPTURE_HIST_LIMIT: i32 = 10692;
const CONT_HIST_LIMIT: i32 = 30000;
const PAWN_HIST_LIMIT: i32 = 8192;
/// Pawn-history entries per thread (Stockfish's PAWN_HISTORY_BASE_SIZE).
/// Number of pawn-structure buckets per thread-scale unit in `pawn_hist`.
const PAWN_HIST_SIZE: usize = 2048;
const LOW_PLY_SIZE: usize = 5;
/// Quiet moves scoring at or below this are tried after everything else.
const GOOD_QUIET_THRESHOLD: i32 = -14000;
const KILLER_ORDERING: bool = true;
/// Esper's killer and countermove stages (Stockfish has neither).
const KILLERS: bool = false;
// Stockfish-style forms of the main pruning rules (see `search()` / `qsearch()`).
/// Prefetch the child's hash entry when a move is picked (see `prefetch_after`).
const EARLY_TT_PREFETCH: bool = true;
/// Also prefetch the child entry of the move the picker will offer next.
const PEEK_PREFETCH: bool = true;
const SF_NMP: bool = true;
// Further Stockfish-derived techniques.
const SF_EVAL_SCALE: bool = true;
const SF_CORRECTION: bool = true;
const SF_TT_CUTOFF: bool = true;
const SF_SMALL_PROBCUT: bool = true;
const SF_SEEK_MATE: bool = true;
const SF_SHUFFLING: bool = true;
/// Range of the Stockfish-style correction history entries.
const SF_CORR_LIMIT: i32 = 1024;
/// Share the continuation, pawn and correction histories between threads.
const SHARED_HISTORY: bool = true;
// Second round of Stockfish ports (each can be switched off on its own).
/// Raise alpha to a draw when the side to move can repeat a position next move.
const SF_UPCOMING_REP: bool = true;
/// Adjust depth by the parent's reduction and how the evaluation moved.
const SF_HINDSIGHT: bool = true;
/// Accept a hash entry one ply shallower when it is an upper bound at or below beta.
const SF_TT_DEPTH: bool = true;
/// Store the static evaluation in the hash table on a miss; inherit it in check.
const SF_EVAL_STORE: bool = true;
/// Third round: line-by-line parity with Stockfish's search (see the audit).
const SF_PARITY: bool = true;
/// Esper's old check extension at node entry (Stockfish has none).
const SF_CHECK_EXT: bool = false;
/// Esper's guard against the deeper LMR re-search chaining down long lines.
const DEEPER_PLY_GUARD: bool = false;
/// Re-search a failed-high root move first, as Stockfish's root-move sort does.
const TM_RESEARCH_FIRST: bool = true;
/// Cut a stable iteration short once twice the planned time has passed.
const TM_SOFT_STOP: bool = true;
/// The most one move may take, as a multiple of its planned time and as a share
/// of the clock (sudden death and increment games).
const MAX_OVER_PLAN: f64 = 5.0;
const MAX_CLOCK_SHARE: f64 = 0.15;
/// The clock share with 5 s or less left.
const MIN_CLOCK_SHARE: f64 = 0.05;
/// A deeper pass is started only while less than this share of the move's
/// budget is used. 1.0 is Stockfish's rule; 0.62 left a third of the thinking
/// time unused at bullet and cost about 25 Elo against Stockfish there.
const NEXT_PASS_ROOM: f64 = 1.0;
/// Those limits apply below this much clock (bullet pace); from here up
/// Stockfish's own limits are used.
const TM_TIGHT_MS: f64 = 60_000.0;
/// Without increment, the move overhead is set aside for every move up to this
/// move number, and always for at least the next `LAG_RESERVE_MOVES` moves.
/// Nothing pays the overhead back, so a game that outlasts the reserve is lost
/// on time however fast the engine moves; a reserve for a fixed 80 moves ahead
/// at every point of the game instead left much of the clock unused. So did a
/// reserve up to move 100: with 200 ms of lag it took 20 s of a 30 s game, and
/// a game was lost by move 38 on searches of a few milliseconds with 18 s
/// unused. The floor of `LAG_RESERVE_MOVES` is what guards a long game: the
/// clock cannot fall below it by thinking, and it pays for that many more
/// moves played instantly.
const LAG_RESERVE_UNTIL_MOVE: f64 = 80.0;
const LAG_RESERVE_MOVES: f64 = 50.0;
/// Without increment and below this much clock, a move may cost no more than
/// the opponent's moves do, plus a share of the time lead: one move in
/// `RACE_LEAD_MOVES` of it. A faster opponent (one with less lag, say) otherwise
/// drags the game on while each long think hands back part of the lead: 2-4 s
/// up from move 35, at 300-680 ms a move against 150-250, a 30 s game was lost
/// on time at move 77 with the opponent still on 1.9 s.
const RACE_MS: f64 = 20_000.0;
const RACE_LEAD_MOVES: f64 = 20.0;
/// One long think (falling score, unstable best move) may take the cap plus
/// this share of the time lead: 1/4.
const RACE_SPIKE_LEAD: f64 = 4.0;
/// Behind such an opponent a move still gets this share of the clock (1/150).
const RACE_MIN_SHARE: f64 = 150.0;
/// Apply those limits at all. Off: Stockfish's own limits at every clock. The
/// long thinks they allow come when the score is falling or the best move keeps
/// changing, and capping them cost about 9 Elo at 5s+0.05s (676 games, together
/// with a 25 ms instead of 10 ms move overhead). On lichess, though, Stockfish's
/// limits let a 60+1 game spend 14 s of a 32 s clock on a recapture (two ways
/// to take, best move flipping between them) and lose on time.
const TM_GUARD: bool = true;
/// Stockfish's time allocation and stopping rule (with a fixed clock reserve)
/// instead of the snappy scheme.
const SF_TIME_MANAGEMENT: bool = true;
/// Searched moves remembered for history maluses (Stockfish's SEARCHEDLIST_CAPACITY).
const SEARCHED_CAP: usize = 32;
/// Extra null-move reduction (plies) granted when the evaluation is far above beta.
const NMP_EVAL_PLIES: i32 = 3;
/// Piece values in internal evaluation units, used to weigh moves for ordering.
const PIECE_VALUE: [i32; 8] = [0, 208, 781, 825, 1276, 2538, 0, 0];
/// Correction-history entries per side-to-move per thread-power-of-2
/// (`2 * 65536 = 131,072` total bundles, matching Stockfish's `CORRHIST_BASE_SIZE`).
const CORR_SIZE: usize = 65536;
#[allow(dead_code)]
const CORR_LIMIT: i32 = 96 * 256;
const NO_CONT: usize = usize::MAX;
/// Multi-cut (off by default: it cost about 80 Elo in testing): prune a cut node when `MC_CUTOFFS` of its first `MC_CANDIDATES`
/// moves fail high at reduced depth.
const MULTI_CUT: bool = false;
const MC_CANDIDATES: usize = 8;
const MC_CUTOFFS: usize = 3;
/// Internal evaluation units per pawn, for UCI centipawn output.
pub const NORMALIZE_PAWN: i32 = 290;

#[derive(Clone, Default)]
pub struct Limits {
    pub time: [Option<u64>; 2],
    pub inc: [u64; 2],
    pub movestogo: Option<u64>,
    pub depth: Option<i32>,
    pub nodes: Option<u64>,
    pub movetime: Option<u64>,
    pub infinite: bool,
    pub ponder: bool,
    pub searchmoves: Vec<Move>,
    /// When the `go` command arrived; the clock runs from here.
    pub received: Option<Instant>,
    /// The `Ponder` option is on (Stockfish then plans a quarter more time).
    pub ponder_option: bool,
    /// What a move has recently cost the opponent's clock, in milliseconds,
    /// lag included: their pace, learned from the clocks of earlier `go`s.
    pub opp_pace: Option<u64>,
}

#[repr(align(128))]
pub struct PaddedAtomicU64(pub AtomicU64);

#[repr(align(128))]
pub struct PaddedAtomicBool(pub AtomicBool);

/// Plies of a thread's current line kept for telemetry.
pub const ACT_PATH: usize = 8;

/// What a thread is doing, for telemetry: written by the thread every 1024
/// nodes while the `Telemetry` option is on, read by the main thread. The
/// fields are read one by one, so a line may mix two moments: readers check
/// its moves.
#[repr(align(128))]
pub struct ThreadActivity {
    /// The moves from the root to the node it is at (`Move.0`, 0 for a null
    /// move), the first `ACT_PATH` of them.
    pub path: [AtomicU16; ACT_PATH],
    /// Packed: its ply (bits 0-7), how many moves of `path` count (8-15),
    /// the depth of its iteration (16-23), its selective depth (24-31), the
    /// root move's number (32-39), in quiescence (bit 40).
    pub state: AtomicU64,
}

impl ThreadActivity {
    fn new() -> ThreadActivity {
        ThreadActivity { path: std::array::from_fn(|_| AtomicU16::new(0)), state: AtomicU64::new(0) }
    }
}

pub struct Shared {
    pub stop: PaddedAtomicBool,
    pub pondering: PaddedAtomicBool,
    pub nodes: Vec<PaddedAtomicU64>,
    pub tb_hits: Vec<PaddedAtomicU64>,
    /// Root best-move changes summed over all threads (time management).
    pub best_move_changes: PaddedAtomicU64,
    /// Stockfish's threads.increaseDepth: false once half the planned time is used.
    pub increase_depth: PaddedAtomicBool,
    /// Time is up but the engine is pondering: stop as soon as the ponder hits.
    pub stop_on_ponderhit: PaddedAtomicBool,
    /// The `Telemetry` option: the main thread reports search internals.
    pub telemetry: PaddedAtomicBool,
    /// Each thread's completed depth (for telemetry).
    pub depths: Vec<PaddedAtomicU64>,
    /// What each thread is doing (for telemetry).
    pub activity: Vec<ThreadActivity>,
}

impl Shared {
    pub fn new() -> Shared {
        Shared {
            stop: PaddedAtomicBool(AtomicBool::new(false)),
            pondering: PaddedAtomicBool(AtomicBool::new(false)),
            nodes: (0..1024).map(|_| PaddedAtomicU64(AtomicU64::new(0))).collect(),
            tb_hits: (0..1024).map(|_| PaddedAtomicU64(AtomicU64::new(0))).collect(),
            best_move_changes: PaddedAtomicU64(AtomicU64::new(0)),
            increase_depth: PaddedAtomicBool(AtomicBool::new(true)),
            stop_on_ponderhit: PaddedAtomicBool(AtomicBool::new(false)),
            telemetry: PaddedAtomicBool(AtomicBool::new(false)),
            depths: (0..1024).map(|_| PaddedAtomicU64(AtomicU64::new(0))).collect(),
            activity: (0..1024).map(|_| ThreadActivity::new()).collect(),
        }
    }
    pub fn total_tb_hits(&self, threads: usize) -> u64 {
        self.tb_hits[..threads].iter().map(|n| n.0.load(Relaxed)).sum()
    }
    pub fn total_nodes(&self, threads: usize) -> u64 {
        self.nodes[..threads].iter().map(|n| n.0.load(Relaxed)).sum()
    }
}

#[derive(PartialEq, Clone, Copy)]
enum DrawState {
    None,
    NearRep,
    Draw,
}

#[derive(Clone, Copy)]
struct Stack {
    mv: Move,
    cont: usize,
    static_eval: i32,
    killers: [Move; 2],
    excluded: Move,
    move_count: i32,
    tt_hit: bool,
    cutoff_cnt: i32,
    /// Depth taken off this ply's current move by LMR (read by the child).
    reduction: i32,
    /// History score of this ply's current move (Stockfish's statScore).
    stat_score: i32,
    /// This node lies on the previous iteration's principal variation.
    follow_pv: bool,
    /// Stockfish's ss->ttPv: this position is or was on a principal variation.
    tt_pv: bool,
    /// Stockfish's priorNMPFailHigh.
    prior_nmp_fail_high: i32,
    /// Which continuation table this ply's move feeds: in check * 2 + capture.
    cont_block: usize,
    /// This ply's move is a capture onto a square the opponent attacks.
    cap_att: bool,
}

/// Stockfish's reduction table: `SF_REDUCTIONS[i] = (2872.0 / 128.0 * (i as f64).ln()) as i32`.
static SF_REDUCTIONS: [i32; 256] = [
      0,   0,  15,  24,  31,  36,  40,  43,  46,  49,  51,  53,  55,  57,  59,  60,
     62,  63,  64,  66,  67,  68,  69,  70,  71,  72,  73,  73,  74,  75,  76,  77,
     77,  78,  79,  79,  80,  81,  81,  82,  82,  83,  83,  84,  84,  85,  85,  86,
     86,  87,  87,  88,  88,  89,  89,  89,  90,  90,  91,  91,  91,  92,  92,  92,
     93,  93,  94,  94,  94,  95,  95,  95,  95,  96,  96,  96,  97,  97,  97,  98,
     98,  98,  98,  99,  99,  99,  99, 100, 100, 100, 100, 101, 101, 101, 101, 102,
    102, 102, 102, 103, 103, 103, 103, 103, 104, 104, 104, 104, 105, 105, 105, 105,
    105, 106, 106, 106, 106, 106, 107, 107, 107, 107, 107, 107, 108, 108, 108, 108,
    108, 109, 109, 109, 109, 109, 109, 110, 110, 110, 110, 110, 110, 111, 111, 111,
    111, 111, 111, 111, 112, 112, 112, 112, 112, 112, 113, 113, 113, 113, 113, 113,
    113, 114, 114, 114, 114, 114, 114, 114, 114, 115, 115, 115, 115, 115, 115, 115,
    116, 116, 116, 116, 116, 116, 116, 116, 117, 117, 117, 117, 117, 117, 117, 117,
    117, 118, 118, 118, 118, 118, 118, 118, 118, 118, 119, 119, 119, 119, 119, 119,
    119, 119, 119, 120, 120, 120, 120, 120, 120, 120, 120, 120, 121, 121, 121, 121,
    121, 121, 121, 121, 121, 121, 122, 122, 122, 122, 122, 122, 122, 122, 122, 122,
    122, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 123, 124, 124, 124, 124,
];

/// Base reduction in 1024ths of a ply.
#[inline(always)]
fn sf_reduction(improving: bool, depth: i32, move_count: i32) -> i32 {
    let scale = SF_REDUCTIONS[depth.clamp(0, 255) as usize] * SF_REDUCTIONS[move_count.clamp(0, 255) as usize];
    scale + !improving as i32 * scale * tune::T_LmrImproving.get() / 512 + 961
}

/// Divisor turning history into plies of pruning depth.
#[inline(always)]
fn lmr_divisor(depth: i32) -> i32 {
    let d = depth.min(16);
    2989 + 6 * (d - 9) * (d - 8)
}

/// `ESPER_DEBUG_TIME` set in the environment: print each move's time decisions to stderr.
fn debug_time() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ESPER_DEBUG_TIME").is_some())
}

/// Running statistics of one root move (Stockfish's RootMove fields).
#[derive(Clone, Copy)]
struct RootStat {
    mv: Move,
    /// Score from the current iteration (-INF if it failed low or was not searched yet).
    score: i32,
    /// Score from the previous completed iteration.
    prev_score: i32,
    /// Nodes spent below this move during the whole search.
    effort: u64,
    /// Exponential moving average of its scores; -INF before the first one.
    avg: i32,
    /// Moving average of score * |score|.
    mss: i64,
}

const MSS_NONE: i64 = -(INF as i64) * (INF as i64);

pub struct Searcher {
    pub id: usize,
    pub threads: usize,
    pub tt: Arc<TT>,
    pub shared: Arc<Shared>,
    nnue: NnueState,
    pos: PlyVec<Position>,
    ss: PlyVec<Stack>,
    keys: Vec<u64>,
    pv: Vec<[Move; MAX_PLY + 2]>,
    pv_len: [usize; MAX_PLY + 2],
    // history heuristics
    butterfly: Box<[[i16; 4096]; 2]>,
    capture_hist: Box<[[[i16; 16]; 64]; 16]>,
    /// Continuation, pawn and correction histories (shared between threads).
    hist: Arc<SharedHist>,
    /// Butterfly-style history for the first few plies of the current search.
    low_ply_hist: Box<[[i16; 4096]; LOW_PLY_SIZE]>,
    /// Quiet move that last refuted a given (piece, to-square) move.
    counter: Vec<Move>,
    /// The opponent's attack maps of the position at each ply, worked out once
    /// per position and shared by move ordering and pruning.
    threat_info: Vec<std::cell::Cell<ThreatInfo>>,
    /// Direct-check squares and discovered-check blockers at each ply, shared by
    /// quiet move scoring and the search loop's `gives_check_ci`.
    check_info: Vec<std::cell::Cell<CheckInfo>>,
    /// Correction by move pairs: (move k plies back, previous move), k = 2, 4, 6.
    cont_corr: Box<[[i16; 1024]; 1024]>,
    /// How often the hash move turned out best at non-PV nodes.
    tt_move_hist: i16,
    /// Depth of the current iteration.
    root_depth: i32,
    /// Look harder for a mate: the root score already suggests one.
    seek_mate: bool,
    // Kept across moves by the main thread for time management.
    prev_time_reduction: f64,
    prev_avg_score: i32,
    prev_best_score: i32,
    // search state
    pub nodes: u64,
    tb_hits: u64,
    tb: TbConfig,
    tb_cardinality: u32,
    seldepth: usize,
    stopped: bool,
    pub completed_depth: i32,
    root_excluded: Vec<Move>,
    /// Move to try first at the root (the current line's previous best).
    root_move: Move,
    /// Index of the MultiPV line being searched.
    pv_idx: usize,
    root_stats: Vec<RootStat>,
    /// Iterations that did not get the go-ahead to deepen (Stockfish's searchAgainCounter).
    search_again: i32,
    /// Depth held back after fail highs on the first line (failHighRecovery).
    fail_high_recovery: i32,
    /// Per-game time scale from the first move's clock (originalTimeAdjust); -1 unset.
    orig_time_adjust: f64,
    /// The clock (wtime/btime) drives this search.
    time_managed: bool,
    /// A `go movetime` limit, checked as is.
    movetime: Option<u64>,
    /// Average score of the best root move, for the next move's time management.
    pub avg_score: i32,
    /// Twice the latest planned time; past it a stable iteration is cut short.
    soft_deadline: u64,
    /// The current iteration failed low or changed the best move.
    iter_unstable: bool,
    root_nodes: Box<[u64; 4096]>,
    nmp_min_ply: usize,
    // limits / time management (used by the main thread)
    pub limits: Limits,
    pub multipv: usize,
    start: Instant,
    soft_ms: u64,
    hard_ms: u64,
    /// 0 when the tight per-move limits apply in full, 1 when Stockfish's own do.
    tm_relax: f64,
    /// Telemetry: when the last line went out (ms into the search), and the
    /// time manager's latest target and factors (target, falling, reduction,
    /// instability, effort, best-move changes).
    telem_last: u64,
    telem_tm: Option<[f64; 6]>,
    /// When the last periodic stats line went out (ms into the search).
    stats_last: u64,
    /// The `Telemetry` option as the search began: this thread publishes
    /// what it is doing. `root_move_no`: the root move it is under, by number.
    telem: bool,
    root_move_no: usize,
    pub silent: bool,
    pub show_wdl: bool,
    pub contempt: i32,
    // results
    pub best_move: Move,
    pub ponder_move: Move,
    pub best_score: i32,
    best_pv: Vec<Move>,
    best_seldepth: usize,
    /// Every MultiPV line of the last completed iteration, best first: move,
    /// score and reply (main thread; read when playing at limited strength).
    pub root_lines: Vec<(Move, i32, Move)>,
}

/// Dynamic contempt (in internal eval units) for practical bullet/blitz play.
/// Scales a base contempt (default 20 cp when `base_cp == 0`) by:
/// - remaining non-pawn material (tapers to 0 in stripped endgames),
/// - previous search score (fades to 0 when worse than -150 cp so we take draws),
/// - clock advantage (boosts when ahead vs a low opponent clock; drops to 0 in
///   zero-increment sub-5s scrambles to avoid flagging).
pub fn dynamic_contempt(pos: &Position, limits: &Limits, prev_score: i32, base_cp: i32) -> i32 {
    let base = if base_cp == 0 { 20.0 } else { base_cp as f64 };
    let nonpawn = 3 * popcount(pos.by_type[KNIGHT] | pos.by_type[BISHOP])
        + 5 * popcount(pos.by_type[ROOK])
        + 9 * popcount(pos.by_type[QUEEN]);
    let phase = (nonpawn as f64 / 62.0).clamp(0.0, 1.0);
    let score_scale = if prev_score == NONE || prev_score.abs() >= MATE_BOUND {
        1.0
    } else {
        let score_cp = prev_score * 100 / NORMALIZE_PAWN;
        ((score_cp + 150) as f64 / 100.0).clamp(0.0, 1.0)
    };
    let us = pos.stm;
    let (mut clock_bonus_cp, mut clock_mult) = (0.0, 1.0);
    if let (Some(my_t), Some(op_t)) = (limits.time[us], limits.time[us ^ 1]) {
        let my_inc = limits.inc[us];
        if my_inc == 0 && my_t < 5_000 {
            clock_mult = 0.0;
        } else if my_t * 10 < op_t * 6 {
            clock_mult = 0.35;
        } else if my_t * 10 > op_t * 13 && op_t < 30_000 {
            let ratio = ((my_t as f64 / op_t.max(1) as f64) - 1.3).clamp(0.0, 1.5);
            clock_bonus_cp = 10.0 * ratio;
        }
    }
    let cp = ((base + clock_bonus_cp) * phase * score_scale * clock_mult).round() as i32;
    cp.clamp(-100, 100) * NORMALIZE_PAWN / 100
}

/// Linear interpolation of `x` from [x0, x1] to [y0, y1] (not clamped).
#[inline]
fn interpolate(x: f64, x0: f64, x1: f64, y0: f64, y1: f64) -> f64 {
    y0 + (x - x0) * (y1 - y0) / (x1 - x0)
}

/// Bonus for a move that caused a cutoff at the given depth.
#[inline(always)]
fn stat_bonus(depth: i32) -> i32 {
    (133 * depth - 85).min(1379)
}

/// Penalty for the moves tried before the one that caused the cutoff.
#[inline(always)]
fn stat_malus(depth: i32) -> i32 {
    (968 * depth - 235).min(2244)
}

/// Move a history entry towards `bonus`, saturating at +/- `limit`.
#[inline(always)]
fn hist_update(h: &mut i16, bonus: i32, limit: i32) {
    let b = bonus.clamp(-limit, limit);
    let v = *h as i32;
    *h = (v + b - v * b.abs() / limit) as i16;
}

/// `hist_update` on a table shared between threads. Racing updates may be lost,
/// which costs nothing measurable; relaxed atomics compile to plain loads and stores.
/// Skipping the store when the value is unchanged avoids unnecessary cache-line
/// invalidations (RFO traffic) across cores on saturated entries.
#[inline(always)]
fn hist_update_at(h: &AtomicI16, bonus: i32, limit: i32) {
    let old = h.load(Relaxed);
    let mut v = old;
    hist_update(&mut v, bonus, limit);
    if v != old {
        h.store(v, Relaxed);
    }
}

#[inline(always)]
fn ld(h: &AtomicI16) -> i32 {
    h.load(Relaxed) as i32
}

/// Fixed-length `AtomicI16` table backed by 2 MB transparent huge pages on Linux
/// when large enough (>= 1 MB), avoiding 4 KB TLB misses on random history probes.
struct AtomicTable {
    ptr: *mut AtomicI16,
    len: usize,
    large: Option<crate::mem::LargeAlloc>,
}

unsafe impl Send for AtomicTable {}
unsafe impl Sync for AtomicTable {}

impl AtomicTable {
    fn new(len: usize, fill: i16) -> AtomicTable {
        let bytes = len * std::mem::size_of::<AtomicI16>();
        if crate::mem::ENABLED && bytes >= 1024 * 1024 {
            if let Some(large) = crate::mem::LargeAlloc::new(bytes) {
                let ptr = large.as_ptr() as *mut AtomicI16;
                // SAFETY: `large` holds at least `bytes` zeroed bytes aligned to 2 MB.
                let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
                for e in slice {
                    e.store(fill, Relaxed);
                }
                return AtomicTable { ptr, len, large: Some(large) };
            }
        }
        let boxed: Box<[AtomicI16]> = (0..len).map(|_| AtomicI16::new(fill)).collect();
        let ptr = Box::into_raw(boxed) as *mut AtomicI16;
        AtomicTable { ptr, len, large: None }
    }
}

impl std::ops::Deref for AtomicTable {
    type Target = [AtomicI16];
    #[inline(always)]
    fn deref(&self) -> &[AtomicI16] {
        // SAFETY: `ptr` points to `len` live `AtomicI16` values until `Drop`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for AtomicTable {
    fn drop(&mut self) {
        if self.large.is_none() {
            // SAFETY: allocated from `Box<[AtomicI16]>` of length `self.len`.
            unsafe {
                drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.ptr, self.len)));
            }
        }
    }
}

/// The tables Stockfish shares between all search threads: the continuation and
/// pawn histories and the pawn, minor-piece and non-pawn correction histories.
/// The per-ply stacks: a fixed-length vector indexed by ply without bounds
/// checks in release builds. The search never goes past `MAX_PLY + 2` (it stops
/// at `MAX_PLY`) and the vector holds `MAX_PLY + 8`; debug builds still check.
/// The search indexes these on almost every line, and the checks added up.
struct PlyVec<T>(Vec<T>);

impl<T> std::ops::Index<usize> for PlyVec<T> {
    type Output = T;
    #[inline(always)]
    fn index(&self, i: usize) -> &T {
        debug_assert!(i < self.0.len());
        // SAFETY: see above.
        unsafe { self.0.get_unchecked(i) }
    }
}

impl<T> std::ops::IndexMut<usize> for PlyVec<T> {
    #[inline(always)]
    fn index_mut(&mut self, i: usize) -> &mut T {
        debug_assert!(i < self.0.len());
        // SAFETY: see above.
        unsafe { self.0.get_unchecked_mut(i) }
    }
}

impl<T> std::ops::Deref for PlyVec<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T> std::ops::DerefMut for PlyVec<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

#[inline(always)]
fn kp_key(pos: &Position) -> u64 {
    pos.pawn_key
        ^ ZOBRIST.psq[make_piece(WHITE, KING) as usize][pos.king_sq(WHITE)]
        ^ ZOBRIST.psq[make_piece(BLACK, KING) as usize][pos.king_sq(BLACK)]
}

/// Unified AoS correction-history bundle (Stockfish's `CorrectionBundle` + `major` + `kp`):
/// 16 bytes aligned so every bundle sits inside one cache line with a single shift.
#[repr(C, align(16))]
struct CorrBundle {
    pawn: [AtomicI16; 2],
    minor: AtomicI16,
    major: AtomicI16,
    nonpawn: [AtomicI16; 2],
    kp: AtomicI16,
    _pad: u16,
}

const _: () = assert!(std::mem::size_of::<CorrBundle>() == 16);

struct CorrTable {
    ptr: *mut CorrBundle,
    len: usize,
    large: Option<crate::mem::LargeAlloc>,
}

unsafe impl Send for CorrTable {}
unsafe impl Sync for CorrTable {}

impl CorrTable {
    fn new(len: usize, fill: i16) -> CorrTable {
        let bytes = len * std::mem::size_of::<CorrBundle>();
        if crate::mem::ENABLED && bytes >= 1024 * 1024 {
            if let Some(large) = crate::mem::LargeAlloc::new(bytes) {
                let ptr = large.as_ptr() as *mut CorrBundle;
                let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
                for b in slice {
                    b.pawn[0].store(fill, Relaxed);
                    b.pawn[1].store(fill, Relaxed);
                    b.minor.store(fill, Relaxed);
                    b.major.store(fill, Relaxed);
                    b.nonpawn[0].store(fill, Relaxed);
                    b.nonpawn[1].store(fill, Relaxed);
                    b.kp.store(fill, Relaxed);
                }
                return CorrTable { ptr, len, large: Some(large) };
            }
        }
        let boxed: Box<[CorrBundle]> = (0..len)
            .map(|_| CorrBundle {
                pawn: [AtomicI16::new(fill), AtomicI16::new(fill)],
                minor: AtomicI16::new(fill),
                major: AtomicI16::new(fill),
                nonpawn: [AtomicI16::new(fill), AtomicI16::new(fill)],
                kp: AtomicI16::new(fill),
                _pad: 0,
            })
            .collect();
        let ptr = Box::into_raw(boxed) as *mut CorrBundle;
        CorrTable { ptr, len, large: None }
    }
}

impl std::ops::Deref for CorrTable {
    type Target = [CorrBundle];
    #[inline(always)]
    fn deref(&self) -> &[CorrBundle] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for CorrTable {
    fn drop(&mut self) {
        if self.large.is_none() {
            unsafe {
                drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.ptr, self.len)));
            }
        }
    }
}

/// With `SHARED_HISTORY` off each thread gets its own copy.
pub struct SharedHist {
    /// Continuation history, `[in check][capture][piece-to of the earlier move][piece-to]`.
    cont_hist: AtomicTable,
    /// Stand-in row for a missing earlier move (Stockfish's sentinel): reads -553
    /// and is never written.
    cont_sentinel: AtomicTable,
    /// Indexed by pawn structure, piece and destination.
    pawn_hist: AtomicTable,
    pawn_mask: usize,
    /// Unified correction history, `[stm * corr_size + (key & (corr_size - 1))]`.
    corr: CorrTable,
    corr_size: usize,
}

/// Stockfish's starting values.
const CONT_HIST_FILL: i16 = -553;
const PAWN_HIST_FILL: i16 = -1292;
const CORR_FILL: i16 = -5;

impl SharedHist {
    /// Tables sized for `threads` threads (capped so the working set stays
    /// L3/SLC-friendly on high thread counts instead of blowing out to hundreds
    /// of megabytes).
    pub fn new(threads: usize) -> SharedHist {
        let scale = threads.max(1).next_power_of_two().min(4);
        let pawn_entries = PAWN_HIST_SIZE * scale;
        let corr_size = CORR_SIZE * scale;
        SharedHist {
            cont_hist: AtomicTable::new(4 * 1024 * 1024, CONT_HIST_FILL),
            cont_sentinel: AtomicTable::new(1024, CONT_HIST_FILL),
            pawn_hist: AtomicTable::new(pawn_entries * 1024, PAWN_HIST_FILL),
            pawn_mask: pawn_entries - 1,
            corr: CorrTable::new(2 * corr_size, CORR_FILL),
            corr_size,
        }
    }

    fn clear_range(&self, id: usize, threads: usize) {
        let threads = threads.max(1);
        let fill = |t: &[AtomicI16], v: i16| {
            let len = t.len();
            let start = id * len / threads;
            let end = (id + 1) * len / threads;
            t[start..end].iter().for_each(|e| e.store(v, Relaxed));
        };
        fill(&self.cont_hist, CONT_HIST_FILL);
        fill(&self.pawn_hist, PAWN_HIST_FILL);
        let len = self.corr.len();
        let start = id * len / threads;
        let end = (id + 1) * len / threads;
        for b in &self.corr[start..end] {
            b.pawn[0].store(CORR_FILL, Relaxed);
            b.pawn[1].store(CORR_FILL, Relaxed);
            b.minor.store(CORR_FILL, Relaxed);
            b.major.store(CORR_FILL, Relaxed);
            b.nonpawn[0].store(CORR_FILL, Relaxed);
            b.nonpawn[1].store(CORR_FILL, Relaxed);
            b.kp.store(CORR_FILL, Relaxed);
        }
    }

    #[inline(always)]
    fn prefetch_line(p: *const AtomicI16) {
        Self::prefetch_i16(p as *const i16);
    }

    #[inline(always)]
    fn prefetch_i16(p: *const i16) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            _mm_prefetch(p as *const i8, _MM_HINT_T0);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, preserves_flags));
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let _ = p;
    }

    #[inline(always)]
    fn prefetch_corr(&self, pos: &Position) {
        let stm = pos.stm;
        Self::prefetch_line(self.pawn_corr(pos.by_type[QUEEN] != 0, stm, pos.pawn_key));
        Self::prefetch_line(self.minor_corr(stm, pos.minor_key));
        Self::prefetch_line(self.nonpawn_corr(WHITE, stm, pos.nonpawn_key[WHITE]));
        Self::prefetch_line(self.nonpawn_corr(BLACK, stm, pos.nonpawn_key[BLACK]));
    }

    #[inline(always)]
    fn bundle(&self, stm: usize, key: u64) -> &CorrBundle {
        let idx = stm * self.corr_size + (key as usize & (self.corr_size - 1));
        debug_assert!(idx < self.corr.len());
        // SAFETY: `stm < 2` and `self.corr.len() == 2 * self.corr_size`.
        unsafe { self.corr.get_unchecked(idx) }
    }

    #[inline(always)]
    fn pawn_corr(&self, queens: bool, stm: usize, key: u64) -> &AtomicI16 {
        &self.bundle(stm, key).pawn[queens as usize]
    }
    #[inline(always)]
    fn minor_corr(&self, stm: usize, key: u64) -> &AtomicI16 {
        &self.bundle(stm, key).minor
    }
    #[inline(always)]
    fn major_corr(&self, stm: usize, key: u64) -> &AtomicI16 {
        &self.bundle(stm, key).major
    }
    #[inline(always)]
    fn kp_corr(&self, stm: usize, key: u64) -> &AtomicI16 {
        &self.bundle(stm, key).kp
    }
    #[inline(always)]
    fn nonpawn_corr(&self, color: usize, stm: usize, key: u64) -> &AtomicI16 {
        &self.bundle(stm, key).nonpawn[color]
    }
}

#[inline(always)]
fn score_to_tt(s: i32, ply: usize) -> i32 {
    if s >= MATE_BOUND {
        s + ply as i32
    } else if s <= -MATE_BOUND {
        s - ply as i32
    } else {
        s
    }
}

/// Stockfish's value_from_tt: mate and tablebase scores that the 50-move rule
/// could overtake are downgraded to the largest non-decisive bound.
#[inline(always)]
/// How much of an evaluation to take away as the fifty-move counter runs up.
///
/// The fraction is r(300 - r) / 37800 for r = min(rule50, 100): it reaches the
/// same 53% at r = 100 as the old linear r / 189, but rises half again as fast
/// early on, so a winning side that shuffles loses score sooner and prefers a
/// pawn move or capture that resets the counter.
#[inline]
fn fade50(v: i32, rule50: u8) -> i32 {
    let r = rule50.min(100) as i64;
    (v as i64 * r * (300 - r) / 37800) as i32
}

fn score_from_tt(s: i32, ply: usize, rule50: u8) -> i32 {
    if s == NONE {
        return NONE;
    }
    let r50 = rule50 as i32;
    if s >= MATE_BOUND {
        if (s >= MATE_IN_MAX && MATE - s > 100 - r50) || TB_WIN - s > 100 - r50 {
            return MATE_BOUND - 1;
        }
        s - ply as i32
    } else if s <= -MATE_BOUND {
        if (s <= -MATE_IN_MAX && MATE + s > 100 - r50) || TB_WIN + s > 100 - r50 {
            return -MATE_BOUND + 1;
        }
        s + ply as i32
    } else {
        s
    }
}

/// Centipawn score reported for a tablebase win.
pub const TB_CP: i32 = 20000;

pub fn score_to_uci(s: i32) -> String {
    if s >= MATE_IN_MAX {
        format!("mate {}", (MATE - s + 1) / 2)
    } else if s <= -MATE_IN_MAX {
        format!("mate {}", -(MATE + s) / 2)
    } else if s >= MATE_BOUND {
        format!("cp {}", TB_CP - (TB_WIN - s))
    } else if s <= -MATE_BOUND {
        format!("cp {}", -TB_CP + (TB_WIN + s))
    } else {
        format!("cp {}", s * 100 / NORMALIZE_PAWN)
    }
}

/// Convert an internal search score to `(win, draw, loss)` permille values.
pub fn score_to_wdl(s: i32, pos: &Position) -> (i32, i32, i32) {
    if s >= MATE_BOUND {
        return (1000, 0, 0);
    }
    if s <= -MATE_BOUND {
        return (0, 0, 1000);
    }
    let material = (popcount(pos.by_type[PAWN])
        + 3 * popcount(pos.by_type[KNIGHT] | pos.by_type[BISHOP])
        + 5 * popcount(pos.by_type[ROOK])
        + 9 * popcount(pos.by_type[QUEEN]))
    .clamp(17, 78) as f64;
    let m = material / 58.0;
    let a = NORMALIZE_PAWN as f64 * (0.75 + 0.25 * m);
    let b = NORMALIZE_PAWN as f64 * (0.28 + 0.10 * m);
    let x = (s as f64).clamp(-4000.0, 4000.0);
    let w = (1000.0 / (1.0 + ((a - x) / b).exp())).round() as i32;
    let l = (1000.0 / (1.0 + ((a + x) / b).exp())).round() as i32;
    let d = (1000 - w - l).max(0);
    (w, d, l)
}

// ---------------------------------------------------------------------------
// Staged move picker
// ---------------------------------------------------------------------------

// Moves come out in the order: hash move, captures that do not lose material
// (most valuable victim first, adjusted by capture history), quiet moves with a
// reasonable history score, then losing captures and poorly rated quiets. In
// check, all evasions form one list with captures first; in quiescence only
// captures and promotions are produced.

#[derive(PartialEq, Clone, Copy)]
enum Stage {
    TtMove,
    Root,
    Init,
    GoodCapture,
    Killer0,
    Killer1,
    Counter,
    GenQuiet,
    GoodQuiet,
    Bad,
    /// One fully sorted list: evasions, or captures in quiescence / ProbCut.
    All,
    Done,
}

/// A scored move. The explicit padding makes it a plain 8 bytes, so moving one
/// while sorting is a single 64-bit copy rather than separate field copies.
#[derive(Clone, Copy)]
#[repr(C, align(8))]
struct Ext {
    v: i32,
    m: Move,
    _pad: u16,
}

struct ExtCursor {
    p: *mut Ext,
}

impl MoveSink for ExtCursor {
    #[inline(always)]
    fn push(&mut self, m: Move) {
        // SAFETY: a position has at most 218 pseudo-legal moves, and `at + count <= MAX_MOVES`.
        unsafe {
            self.p.write(Ext { v: 0, m, _pad: 0 });
            self.p = self.p.add(1);
        }
    }
}

struct Picker {
    stage: Stage,
    tt_move: Move,
    depth: i32,
    root: bool,
    /// Captures / promotions only (quiescence, ProbCut); ignored when in check.
    noisy_only: bool,
    buf: [std::mem::MaybeUninit<Ext>; MAX_MOVES],
    cur: usize,
    end_cur: usize,
    /// Deferred moves live at the front of the buffer: bad captures, then bad quiets.
    end_bad: usize,
    end_bad_caps: usize,
    /// The killers and countermove actually returned by their own stages, so
    /// the later stages skip exactly those. (Reading the tables again there
    /// could see a countermove updated meanwhile by a deeper node: the move
    /// tried earlier would come back a second time and the new one be lost.)
    tried: [Move; 3],
}

/// Sort descending all entries with a value of at least `limit` to the front;
/// the order of the remaining ones is unspecified.
#[inline(always)]
fn partial_insertion_sort(list: &mut [Ext], limit: i32) {
    let len = list.len();
    let mut sorted_end = 0;
    // SAFETY: `p < len` and `0 <= q <= sorted_end <= p < len`.
    unsafe {
        for p in 1..len {
            let tmp = *list.get_unchecked(p);
            if tmp.v >= limit {
                sorted_end += 1;
                *list.get_unchecked_mut(p) = *list.get_unchecked(sorted_end);
                let mut q = sorted_end;
                while q > 0 && list.get_unchecked(q - 1).v < tmp.v {
                    *list.get_unchecked_mut(q) = *list.get_unchecked(q - 1);
                    q -= 1;
                }
                *list.get_unchecked_mut(q) = tmp;
            }
        }
    }
}

impl Picker {
    fn new(tt_move: Move, noisy_only: bool, depth: i32) -> Picker {
        Picker {
            stage: if tt_move.is_none() { Stage::Init } else { Stage::TtMove },
            tt_move,
            depth,
            root: false,
            noisy_only,
            buf: [std::mem::MaybeUninit::uninit(); MAX_MOVES],
            cur: 0,
            end_cur: 0,
            end_bad: 0,
            end_bad_caps: 0,
            tried: [Move::NONE; 3],
        }
    }

    fn new_root(tt_move: Move) -> Picker {
        Picker {
            stage: if tt_move.is_none() { Stage::Root } else { Stage::TtMove },
            tt_move,
            depth: 0,
            root: true,
            noisy_only: false,
            buf: [std::mem::MaybeUninit::uninit(); MAX_MOVES],
            cur: 0,
            end_cur: 0,
            end_bad: 0,
            end_bad_caps: 0,
            tried: [Move::NONE; 3],
        }
    }

    /// Is the move just returned one of the captures that passed the exchange test?
    #[allow(dead_code)]
    #[inline(always)]
    fn in_good_captures(&self) -> bool {
        self.stage == Stage::GoodCapture
    }

    /// The move `next` will most likely return after the current one (from the
    /// sorted list being walked), or NONE when it is not known yet.
    #[inline(always)]
    fn peek(&self) -> Move {
        match self.stage {
            Stage::GoodCapture | Stage::GoodQuiet | Stage::Bad | Stage::All if self.cur < self.end_cur => {
                self.get(self.cur).m
            }
            _ => Move::NONE,
        }
    }

    #[inline(always)]
    fn get(&self, i: usize) -> Ext {
        // SAFETY: callers only read slots below `end_cur` / `end_bad`, all written.
        debug_assert!(i < MAX_MOVES);
        unsafe { self.buf.get_unchecked(i).assume_init() }
    }

    /// Write slot `i`. A position has at most 218 moves and the buffer holds
    /// each generated move once (deferred ones move to the front), so `i` stays
    /// below MAX_MOVES; unchecked, as these stores run for every move scored.
    #[inline(always)]
    fn put(&mut self, i: usize, e: Ext) {
        debug_assert!(i < MAX_MOVES);
        // SAFETY: see above.
        unsafe { self.buf.get_unchecked_mut(i).write(e) };
    }

    #[inline(always)]
    fn slice_mut(&mut self, from: usize, to: usize) -> &mut [Ext] {
        // SAFETY: the range was filled by one of the `score_*` functions.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().add(from) as *mut Ext, to - from) }
    }

    #[inline(always)]
    fn gen_into(&mut self, pos: &Position, at: usize, noisy: bool, quiet: bool) -> usize {
        // SAFETY: `at <= MAX_MOVES` and total generated moves fit within `MAX_MOVES`.
        unsafe {
            let start = (self.buf.as_mut_ptr() as *mut Ext).add(at);
            let mut cur = ExtCursor { p: start };
            generate_into(pos, &mut cur, noisy, quiet);
            let end = at + cur.p.offset_from(start) as usize;
            debug_assert!(end <= MAX_MOVES);
            end
        }
    }

    /// Captures and promotions: victim value plus capture history.
    fn score_captures(&mut self, s: &Searcher, ply: usize, pos: &Position, at: usize) -> usize {
        let gen_end = self.gen_into(pos, at, true, false);
        if gen_end == at {
            return at;
        }
        let threats = s.threat_info(ply).all;
        let mut out = at;
        for i in at..gen_end {
            let m = self.get(i).m;
            if m == self.tt_move {
                continue;
            }
            let pc = unsafe { *pos.board.get_unchecked(m.from()) } as usize;
            // En passant lands on an empty square: no victim, as in Stockfish.
            let victim = if m.flag() == FLAG_EP { 0 } else { piece_type(unsafe { *pos.board.get_unchecked(m.to()) }) };
            let v = s.capture_hist[pc][m.to()][victim | ((threats >> m.to()) as usize & 1) << 3] as i32 + 7 * PIECE_VALUE[victim];
            self.put(out, Ext { v, m, _pad: 0 });
            out += 1;
        }
        out
    }

    /// Quiet moves: history tables, threats by lesser pieces and checks.
    fn score_quiets(&mut self, s: &Searcher, ply: usize, pos: &Position, at: usize) -> usize {
        let gen_end = self.gen_into(pos, at, false, true);
        if gen_end == at {
            return at;
        }
        let us = pos.stm;
        let detailed = true;

        // Squares attacked by enemy pieces of lesser value than the mover.
        let mut lesser = [0u64; 8];
        let mut checks = [0u64; 7];
        if detailed {
            let ti = s.threat_info(ply);
            let (pawn_att, minor_att, rook_att) = (ti.pawn, ti.minor, ti.rook);
            lesser[KNIGHT] = pawn_att;
            lesser[BISHOP] = pawn_att;
            lesser[ROOK] = pawn_att | minor_att;
            lesser[QUEEN] = lesser[ROOK] | rook_att;
            checks = s.check_info(ply).squares;
        }

        let c1 = s.cont_row(ply, 1);
        let c2 = s.cont_row(ply, 2);
        let c3 = s.cont_row(ply, 3);
        let c4 = s.cont_row(ply, 4);
        let c6 = s.cont_row(ply, 6);

        let pawn_base = s.pawn_hist_base(pos);
        let killers = s.ss[ply].killers;
        let counter = if KILLERS { s.counter_move(ply) } else { Move::NONE };
        let [t0, t1, t2] = self.tried;
        let mut out = at;
        for i in at..gen_end {
            let m = self.get(i).m;
            // Without killer stages `tried` stays empty: skip those compares.
            if m == self.tt_move || (KILLERS && (m == t0 || m == t1 || m == t2)) {
                continue;
            }
            // Killers and the countermove get lighter reductions in this search, so
            // they are also tried first among the quiet moves.
            if KILLERS && KILLER_ORDERING && (m == killers[0] || m == killers[1] || m == counter) {
                let v = if m == killers[0] {
                    3 << 24
                } else if m == killers[1] {
                    2 << 24
                } else {
                    1 << 24
                };
                self.put(out, Ext { v, m, _pad: 0 });
                out += 1;
                continue;
            }
            let (from, to) = (m.from(), m.to());
            let pc = unsafe { *pos.board.get_unchecked(from) } as usize;
            let pt = pc & 7;
            let idx = pc * 64 + to;
            let (h1, h2, h3, h4, h6, bf, ph) = unsafe {
                (
                    ld(c1.get_unchecked(idx)),
                    ld(c2.get_unchecked(idx)),
                    ld(c3.get_unchecked(idx)),
                    ld(c4.get_unchecked(idx)),
                    ld(c6.get_unchecked(idx)),
                    *s.butterfly.get_unchecked(us).get_unchecked(m.from_to()) as i32,
                    ld(s.hist.pawn_hist.get_unchecked(pawn_base + idx)),
                )
            };
            let hist = 2 * bf + h1 + h2;
            let mut v = hist + 2 * ph + h3 + h4 + h6;
            if detailed {
                // Bonus for escaping an attack by a lesser piece, penalty for walking into one.
                let lt = unsafe { *lesser.get_unchecked(pt) };
                if lt != 0 {
                    let threat = (lt & bit(from) != 0) as i32 - (lt & bit(to) != 0) as i32;
                    v += PIECE_VALUE[pt] * 20 * threat;
                }
                debug_assert!(pt < 7);
                if unsafe { *checks.get_unchecked(pt) } & bit(to) != 0 && pos.see_ge(m, -75) {
                    v += 16384;
                }
            }
            if ply < LOW_PLY_SIZE {
                v += 8 * s.low_ply_hist[ply][m.from_to()] as i32 / (1 + ply as i32);
            }
            self.put(out, Ext { v, m, _pad: 0 });
            out += 1;
        }
        out
    }

    /// Check evasions: captures by MVV-LVA, then quiets by main, pawn, and 1-ply continuation history.
    fn score_evasions(&mut self, s: &Searcher, ply: usize, pos: &Position, at: usize) -> usize {
        let gen_end = self.gen_into(pos, at, true, true);
        if gen_end == at {
            return at;
        }
        let c1 = s.cont_row(ply, 1);
        let pawn_base = s.pawn_hist_base(pos);
        let us = pos.stm;
        let mut out = at;
        for i in at..gen_end {
            let m = self.get(i).m;
            if m == self.tt_move {
                continue;
            }
            let pc = unsafe { *pos.board.get_unchecked(m.from()) } as usize;
            let v = if m.is_capture_stage() {
                let victim = if m.flag() == FLAG_EP { PAWN } else { piece_type(unsafe { *pos.board.get_unchecked(m.to()) }) };
                PIECE_VALUE[victim] - (pc & 7) as i32 + (1 << 28)
            } else {
                let idx = pc * 64 + m.to();
                let (bf, ph, h1) = unsafe {
                    (
                        *s.butterfly.get_unchecked(us).get_unchecked(m.from_to()) as i32,
                        ld(s.hist.pawn_hist.get_unchecked(pawn_base + idx)),
                        ld(c1.get_unchecked(idx)),
                    )
                };
                2 * bf + 2 * ph + h1
            };
            self.put(out, Ext { v, m, _pad: 0 });
            out += 1;
        }
        out
    }

    /// Pick the highest-scored entry in `self.cur..self.end_cur`, swapping it into `self.cur`.
    #[inline(always)]
    fn pop_best(&mut self) -> Ext {
        let cur = self.cur;
        let end = self.end_cur;
        let mut best_i = cur;
        let mut best = self.get(cur);
        for i in cur + 1..end {
            let e = self.get(i);
            if e.v > best.v {
                best = e;
                best_i = i;
            }
        }
        if best_i != cur {
            self.put(best_i, self.get(cur));
            self.put(cur, best);
        }
        self.cur = cur + 1;
        best
    }

    fn next(&mut self, s: &Searcher, ply: usize, skip_quiets: bool) -> Move {
        let pos = &s.pos[ply];
        loop {
            match self.stage {
                Stage::TtMove => {
                    self.stage = if self.root { Stage::Root } else { Stage::Init };
                    return self.tt_move;
                }
                Stage::Root => {
                    while self.cur < s.root_stats.len() {
                        let m = s.root_stats[self.cur].mv;
                        self.cur += 1;
                        if m != self.tt_move && !s.root_excluded.contains(&m) {
                            return m;
                        }
                    }
                    self.stage = Stage::Done;
                }
                Stage::Init => {
                    self.cur = 0;
                    self.end_bad = 0;
                    if pos.checkers != 0 {
                        self.end_cur = self.score_evasions(s, ply, pos, 0);
                        self.stage = Stage::All;
                    } else {
                        self.end_cur = self.score_captures(s, ply, pos, 0);
                        self.stage = if self.noisy_only { Stage::All } else { Stage::GoodCapture };
                    }
                }
                Stage::GoodCapture => {
                    while self.cur < self.end_cur {
                        let e = self.pop_best();
                        if e.m == self.tt_move {
                            continue;
                        }
                        if pos.see_ge(e.m, -e.v / 18) {
                            return e.m;
                        }
                        self.put(self.end_bad, e);
                        self.end_bad += 1;
                    }
                    self.end_bad_caps = self.end_bad;
                    if skip_quiets {
                        self.cur = 0;
                        self.end_cur = self.end_bad;
                        self.stage = Stage::Bad;
                    } else {
                        self.stage = if KILLERS { Stage::Killer0 } else { Stage::GenQuiet };
                    }
                }
                Stage::Killer0 => {
                    self.stage = Stage::Killer1;
                    if !skip_quiets {
                        let k = s.ss[ply].killers[0];
                        if !k.is_none() && k != self.tt_move && !k.is_noisy() && pos.is_pseudo_legal(k) {
                            self.tried[0] = k;
                            return k;
                        }
                    }
                }
                Stage::Killer1 => {
                    self.stage = Stage::Counter;
                    if !skip_quiets {
                        let k = s.ss[ply].killers[1];
                        if !k.is_none() && k != self.tt_move && k != self.tried[0] && !k.is_noisy() && pos.is_pseudo_legal(k) {
                            self.tried[1] = k;
                            return k;
                        }
                    }
                }
                Stage::Counter => {
                    self.stage = Stage::GenQuiet;
                    if !skip_quiets {
                        let c = s.counter_move(ply);
                        if !c.is_none()
                            && c != self.tt_move
                            && c != self.tried[0]
                            && c != self.tried[1]
                            && !c.is_noisy()
                            && pos.is_pseudo_legal(c)
                        {
                            self.tried[2] = c;
                            return c;
                        }
                    }
                }
                Stage::GenQuiet => {
                    if skip_quiets {
                        self.cur = 0;
                        self.end_cur = self.end_bad;
                        self.stage = Stage::Bad;
                    } else {
                        self.cur = self.end_bad;
                        self.end_cur = self.score_quiets(s, ply, pos, self.cur);
                        let (from, to, limit) = (self.cur, self.end_cur, -3560 * self.depth);
                        partial_insertion_sort(self.slice_mut(from, to), limit);
                        self.stage = Stage::GoodQuiet;
                    }
                }
                Stage::GoodQuiet => {
                    if skip_quiets {
                        // Drop the remaining quiets, including those already deferred.
                        self.end_bad = self.end_bad_caps;
                    } else {
                        let [k0, k1, counter] = self.tried;
                        while self.cur < self.end_cur {
                            let e = self.get(self.cur);
                            self.cur += 1;
                            if e.m == self.tt_move || (KILLERS && (e.m == k0 || e.m == k1 || e.m == counter)) {
                                continue;
                            }
                            if e.v > GOOD_QUIET_THRESHOLD {
                                return e.m;
                            }
                            self.put(self.end_bad, e);
                            self.end_bad += 1;
                        }
                    }
                    self.cur = 0;
                    self.end_cur = self.end_bad;
                    self.stage = Stage::Bad;
                }
                Stage::Bad => {
                    if skip_quiets && self.end_cur > self.end_bad_caps {
                        self.end_cur = self.end_bad_caps;
                    }
                    let [k0, k1, counter] = self.tried;
                    while self.cur < self.end_cur {
                        let e = self.get(self.cur);
                        self.cur += 1;
                        if e.m == self.tt_move
                            || (KILLERS && self.cur > self.end_bad_caps && (e.m == k0 || e.m == k1 || e.m == counter))
                        {
                            continue;
                        }
                        return e.m;
                    }
                    self.stage = Stage::Done;
                }
                Stage::All => {
                    while self.cur < self.end_cur {
                        let e = self.pop_best();
                        if e.m != self.tt_move {
                            return e.m;
                        }
                    }
                    self.stage = Stage::Done;
                }
                Stage::Done => return Move::NONE,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Searcher
// ---------------------------------------------------------------------------

struct Line {
    score: i32,
    seldepth: usize,
    pv: Vec<Move>,
}

impl Searcher {
    pub fn new(
        id: usize,
        threads: usize,
        net: Arc<Network>,
        tt: Arc<TT>,
        shared: Arc<Shared>,
        hist: Arc<SharedHist>,
    ) -> Box<Searcher> {
        Box::new(Searcher {
            id,
            threads,
            tt,
            shared,
            nnue: NnueState::new(net, MAX_PLY + 8),
            pos: PlyVec(vec![Position::empty(); MAX_PLY + 8]),
            ss: PlyVec(vec![
                Stack {
                    mv: Move::NONE,
                    cont: NO_CONT,
                    static_eval: NONE,
                    killers: [Move::NONE; 2],
                    excluded: Move::NONE,
                    move_count: 0,
                    tt_hit: false,
                    cutoff_cnt: 0,
                    reduction: 0,
                    stat_score: 0,
                    follow_pv: false,
                    tt_pv: false,
                    prior_nmp_fail_high: 0,
                    cont_block: 0,
                    cap_att: false,
                };
                MAX_PLY + 8
            ]),
            keys: Vec::with_capacity(1024),
            pv: vec![[Move::NONE; MAX_PLY + 2]; MAX_PLY + 2],
            pv_len: [0; MAX_PLY + 2],
            butterfly: vec![[-5i16; 4096]; 2].into_boxed_slice().try_into().unwrap(),
            capture_hist: vec![[[-731i16; 16]; 64]; 16].into_boxed_slice().try_into().unwrap(),
            hist,
            low_ply_hist: vec![[105i16; 4096]; LOW_PLY_SIZE].into_boxed_slice().try_into().unwrap(),
            counter: vec![Move::NONE; 1024],
            threat_info: vec![std::cell::Cell::new(ThreatInfo { key: 0, all: 0, pawn: 0, minor: 0, rook: 0 }); MAX_PLY + 8],
            check_info: vec![std::cell::Cell::new(CheckInfo { key: 0, squares: [0; 7], blockers: 0, ksq: 0 }); MAX_PLY + 8],
            cont_corr: vec![[5i16; 1024]; 1024].into_boxed_slice().try_into().unwrap(),
            tt_move_hist: -40,
            root_depth: 1,
            seek_mate: false,
            prev_time_reduction: 0.85,
            prev_avg_score: NONE,
            prev_best_score: NONE,
            nodes: 0,
            tb_hits: 0,
            tb: TbConfig::DEFAULT,
            tb_cardinality: 0,
            seldepth: 0,
            stopped: false,
            completed_depth: 0,
            root_excluded: Vec::new(),
            root_move: Move::NONE,
            pv_idx: 0,
            root_stats: Vec::new(),
            search_again: 0,
            fail_high_recovery: 0,
            orig_time_adjust: -1.0,
            time_managed: false,
            movetime: None,
            avg_score: -INF,
            soft_deadline: u64::MAX,
            iter_unstable: false,
            root_nodes: vec![0u64; 4096].into_boxed_slice().try_into().unwrap(),
            nmp_min_ply: 0,
            limits: Limits::default(),
            multipv: 1,
            start: Instant::now(),
            soft_ms: u64::MAX,
            hard_ms: u64::MAX,
            tm_relax: 0.0,
            telem_last: 0,
            telem_tm: None,
            stats_last: 0,
            telem: false,
            root_move_no: 0,
            silent: false,
            show_wdl: false,
            contempt: 0,
            best_move: Move::NONE,
            ponder_move: Move::NONE,
            best_score: 0,
            best_pv: Vec::new(),
            best_seldepth: 0,
            root_lines: Vec::new(),
        })
    }

    pub fn in_check_root(&self) -> bool {
        self.pos[0].in_check()
    }

    fn clear_slice(&mut self, id: usize, threads: usize) {
        self.butterfly.iter_mut().for_each(|a| a.fill(-5));
        self.capture_hist.iter_mut().flatten().for_each(|a| a.fill(-731));
        self.hist.clear_range(id, threads);
        self.counter.fill(Move::NONE);
        self.cont_corr.iter_mut().for_each(|a| a.fill(5));
        self.tt_move_hist = -40;
        self.prev_time_reduction = 0.85;
        self.prev_avg_score = NONE;
        self.prev_best_score = NONE;
        self.orig_time_adjust = -1.0;
    }

    /// Static evaluation of `pos` (not in check), for the `eval` command.
    pub fn eval_position(&mut self, pos: &Position) -> (i32, i32) {
        self.pos[0] = *pos;
        self.nnue.reset();
        let raw = self.nnue.evaluate(&self.pos.0[..1], 0);
        (raw, self.scale_eval(raw, pos))
    }

    pub fn prepare(
        &mut self,
        root: &Position,
        game_keys: &[u64],
        limits: &Limits,
        multipv: usize,
        overhead: u64,
        tb: TbConfig,
    ) {
        self.tb = tb;
        self.tb_cardinality = tb.cardinality();
        self.tb_hits = 0;
        self.pos[0] = *root;
        self.nnue.reset();
        self.keys.clear();
        self.keys.extend_from_slice(game_keys);
        self.limits = limits.clone();
        self.multipv = multipv;
        self.nodes = 0;
        self.stopped = false;
        self.completed_depth = 0;
        self.nmp_min_ply = 0;
        self.best_move = Move::NONE;
        self.ponder_move = Move::NONE;
        self.best_score = 0;
        self.best_pv.clear();
        self.root_lines.clear();
        self.root_nodes.fill(0);
        self.low_ply_hist.iter_mut().for_each(|a| a.fill(105));
        // Stockfish decays the move history at the start of every search.
        self.butterfly.iter_mut().flatten().for_each(|h| *h = (*h as i32 * 720 / 1024) as i16);
        for s in self.ss.iter_mut() {
            s.mv = Move::NONE;
            s.cont = NO_CONT;
            s.static_eval = NONE;
            if KILLERS {
                s.killers = [Move::NONE; 2];
            }
            s.excluded = Move::NONE;
            s.move_count = 0;
            s.tt_hit = false;
            s.cutoff_cnt = 0;
        }
        self.start = limits.received.unwrap_or_else(Instant::now);
        self.soft_ms = u64::MAX;
        self.hard_ms = u64::MAX;
        self.tm_relax = 0.0;
        self.telem_last = 0;
        self.telem_tm = None;
        self.stats_last = 0;
        self.telem = self.shared.telemetry.0.load(Relaxed);
        self.root_move_no = 0;
        self.shared.depths[self.id].0.store(0, Relaxed);
        self.shared.activity[self.id].state.store(0, Relaxed);
        self.time_managed = false;
        self.soft_deadline = u64::MAX;
        self.movetime = limits.movetime.map(|mt| mt.saturating_sub(overhead).max(1));
        let us = root.stm;
        // Stockfish's TimeManagement::init, keeping a fixed reserve on the clock.
        if SF_TIME_MANAGEMENT {
            if let Some(time) = limits.time[us] {
                self.time_managed = true;
                let reserve = (2 * overhead).max(50);
                if time <= reserve {
                    self.hard_ms = 1;
                    self.soft_ms = 1;
                    return;
                }
                let t = time as f64;
                let inc = limits.inc[us] as f64;
                let overhead = overhead as f64;
                let ply = (2 * (root.fullmove as i64 - 1) + (us == BLACK) as i64).max(0) as f64;
                let mut mtg = limits.movestogo.map_or(50, |m| m.min(50)) as f64;
                if t < 1000.0 && limits.movestogo.is_none() {
                    mtg = (t * 0.05).floor().max(1.0);
                }
                // With no increment nothing pays the overhead back, and a long game
                // must not run the clock out on it: set aside the overhead of the
                // moves still expected, fewer as the game goes on. The reserve is
                // not capped at a share of the clock: with real lag of 190 ms a
                // cap of half the clock lost a 99-move 30 s game on time, the
                // thinking of the first 40 moves having spent what the lag of the
                // last 59 needed.
                let zero_inc = inc == 0.0 && limits.movestogo.is_none();
                let lag_moves = if zero_inc {
                    (LAG_RESERVE_UNTIL_MOVE - root.fullmove as f64).max(LAG_RESERVE_MOVES)
                } else {
                    mtg
                };
                let lag_reserve = overhead * (2.0 + lag_moves);
                let time_left = (t + inc * (mtg - 1.0) - lag_reserve).max(1.0);
                let (mut opt_scale, max_scale);
                if limits.movestogo.is_none() {
                    if self.orig_time_adjust < 0.0 {
                        self.orig_time_adjust = 0.3272 * time_left.log10() - 0.4141;
                    }
                    let log_t = (t / 1000.0).log10();
                    let opt_c = (0.0029869 + 0.00033554 * log_t).min(0.004905);
                    let max_c = (3.3744 + 3.0608 * log_t).max(3.1441);
                    opt_scale = (0.012112 + (ply + 3.22713).powf(0.46866) * opt_c).min(0.19404 * t / time_left)
                        * self.orig_time_adjust;
                    max_scale = (max_c + ply / 12.352).min(6.873);
                } else {
                    opt_scale = ((0.88 + ply / 116.4) / mtg).min(0.88 * t / time_left);
                    max_scale = 1.3 + 0.11 * mtg;
                }
                // Behind on the clock, plan less time.
                if limits.movestogo != Some(1) {
                    let theirs = limits.time[us ^ 1].unwrap_or(0) as f64;
                    let advantage = (t - theirs) / (1.0 + t + theirs);
                    opt_scale *= 1.0 + 0.9 * advantage.min(0.0);
                }
                opt_scale *= tune::T_TimeOptScale.get() as f64 / 1000.0;
                // Zero-increment bullet/blitz guard: Stockfish's curve assumes
                // increment, so trim planned time slightly and cap single-move
                // spikes when inc == 0 to avoid sub-5s scrambles and flag losses.
                if zero_inc && t < 180_000.0 {
                    let z_scale = interpolate(t, 5_000.0, 180_000.0, 0.78, 0.94).clamp(0.75, 0.94);
                    opt_scale *= z_scale;
                }
                let mut soft = (opt_scale * time_left).max(1.0);
                // Keep pace with a faster opponent (see `RACE_MS`): the thinking
                // a move can afford is what their moves cost less what ours cost
                // beyond thinking, plus a share of the lead.
                let race_cap = match limits.opp_pace {
                    Some(pace) if zero_inc && t < RACE_MS => {
                        let theirs = limits.time[us ^ 1].unwrap_or(0) as f64;
                        Some((pace as f64 - overhead + (t - theirs) / RACE_LEAD_MOVES).max(t / RACE_MIN_SHARE))
                    }
                    _ => None,
                };
                if let Some(cap) = race_cap {
                    soft = soft.min(cap);
                }
                let max_scale = max_scale * (tune::T_TimeMaxScale.get() as f64 / 1000.0);
                let mut hard = soft.max((0.8097 * t - overhead).min(max_scale * soft));
                if zero_inc && t < 60_000.0 {
                    let cap_share = if t < 5_000.0 { 0.08 } else { 0.15 };
                    hard = hard.min((cap_share * t).max(soft));
                }
                // Stockfish lets one move run to almost seven times its planned
                // time, which can be a quarter of the clock. Short of time and
                // without a move count to reach, no single move is worth that:
                // at most five times the plan, and never more than a share of
                // the clock (5% at 5 s, rising to 15% from 30 s) plus what the
                // increment gives back once the overhead is paid. With a minute
                // or more on the clock the long think is affordable, and
                // Stockfish's limit stands.
                self.tm_relax = if TM_GUARD && limits.movestogo.is_none() && t < TM_TIGHT_MS { 0.0 } else { 1.0 };
                if limits.movestogo.is_none() {
                    // The plan counts on 50 more increments, so with a few
                    // seconds left it can itself be a third of the clock (3.6 s
                    // of 11 s at 60+1): the clock share caps the plan as well.
                    // Counting the whole increment let every move of a long
                    // shuffle cost more than it gives back: at 30+1 a drawn
                    // rook ending ran each unstable search to 1.6 s with 4 s
                    // left, paid 0.15 s of lag on top, and flagged at move 97.
                    // With the overhead taken off the increment and a smaller
                    // share of a smaller clock, the clock can only shrink by
                    // that share, never run out.
                    let clock_share = interpolate(t, 5_000.0, 30_000.0, MIN_CLOCK_SHARE, MAX_CLOCK_SHARE)
                        .clamp(MIN_CLOCK_SHARE, MAX_CLOCK_SHARE);
                    let share = (clock_share * t + (inc - overhead).max(0.0)).max(1.0);
                    let tight = hard.min(MAX_OVER_PLAN * soft).min(share);
                    hard = tight + self.tm_relax * (hard - tight);
                    soft = soft.min(tight + self.tm_relax * (soft - tight));
                }
                // Stockfish lets one move use up to 81% of the clock. Low on time
                // that leaves a few hundred milliseconds, which network lag can
                // take: keep half the clock, up to a second plus the overhead.
                let keep = (0.5 * t).min(1000.0 + 2.0 * overhead).max(reserve as f64);
                let mut hard = hard.min(t - keep).max(1.0);
                if let Some(cap) = race_cap {
                    // A long think on a falling score may run past the cap: to
                    // twice it, or by a share of the time lead (one think in
                    // `RACE_SPIKE_LEAD` of it) when that is more. Twice the cap
                    // alone starved the moves that needed thought most: 2.5-3 s
                    // ahead with 12-14 s left, every search of a collapsing
                    // middlegame asked for 1-1.8 s and was cut at 0.4-0.6 s, and
                    // the game was lost with 7 s unused. A think paid out of the
                    // lead cannot lose the race: each takes a share of what is
                    // left of it, so the lead shrinks but never turns negative.
                    let theirs = limits.time[us ^ 1].unwrap_or(0) as f64;
                    let spike = cap + (t - theirs).max(0.0) / RACE_SPIKE_LEAD;
                    hard = hard.min((2.0 * cap).max(spike)).max(1.0);
                }
                if limits.ponder_option {
                    soft += soft / 4.0;
                }
                self.hard_ms = hard as u64;
                self.soft_ms = (soft as u64).min(self.hard_ms).max(1);
            }
            return;
        }
        // Snappy, flag-proof time allocation.
        if let Some(time) = limits.time[us] {
            self.time_managed = true;
            let reserve = (2 * overhead).max(50);
            if time <= reserve {
                self.hard_ms = 1;
                self.soft_ms = 1;
                return;
            }
            let usable = (time - reserve) as f64;
            let inc = limits.inc[us] as f64;
            let ply = (2 * (root.fullmove as i64 - 1) + (us == BLACK) as i64).max(0) as f64;
            let (mut soft, mut hard) = match limits.movestogo {
                Some(mtg) => {
                    let m = mtg.max(1) as f64;
                    let s = (usable / (m + 1.5) + inc * 0.70).min(usable * 0.50);
                    let h = (s * 2.5).min(usable * 0.70);
                    (s, h)
                }
                None => {
                    // Assume 40 moves remaining early, tapering to 25 later in the game.
                    let mtg = (40.0 - (ply * 0.25).min(15.0)).max(25.0);
                    let s = (usable / mtg + inc * 0.70).min(usable * 0.10);
                    let h = (s * 2.5).min(usable * 0.25);
                    (s, h)
                }
            };
            // Behind on the clock, play faster.
            if limits.movestogo != Some(1) {
                let theirs = limits.time[us ^ 1].unwrap_or(0) as f64;
                if theirs > 0.0 && (time as f64) < theirs {
                    let ratio = ((time as f64) / theirs).clamp(0.5, 1.0);
                    soft *= ratio;
                    hard *= ratio;
                }
            }
            // Extra safety in sudden-death time scrambles.
            if inc == 0.0 && time < 2000 {
                soft = soft.min(usable * 0.04);
                hard = hard.min(usable * 0.12);
            }
            if limits.ponder_option {
                soft *= 1.15;
            }
            self.hard_ms = (hard.min(usable).max(1.0)) as u64;
            self.soft_ms = (soft.max(1.0) as u64).min(self.hard_ms);
        }
    }

    // -- helpers ------------------------------------------------------------

    #[inline]
    fn scale_eval(&self, raw: i32, pos: &Position) -> i32 {
        if self.nnue.is_small() {
            // A small network is trained to give the score directly; only the
            // fade towards a 50-move draw is applied.
            let v = raw - fade50(raw, pos.rule50);
            return v.clamp(-MATE_BOUND + 1, MATE_BOUND - 1);
        }
        if SF_EVAL_SCALE {
            return self.scale_eval_sf(raw, pos);
        }
        let phase = popcount(pos.by_type[PAWN]) as i32
            + 3 * popcount(pos.by_type[KNIGHT] | pos.by_type[BISHOP]) as i32
            + 5 * popcount(pos.by_type[ROOK]) as i32
            + 9 * popcount(pos.by_type[QUEEN]) as i32;
        let mut v = raw * (800 + 3 * phase.min(78)) / 800;
        v -= fade50(v, pos.rule50);
        v.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    /// Stockfish's post-processing of the network output: scaling by the
    /// material on the board, then damping as the 50-move counter runs up.
    #[inline]
    fn scale_eval_sf(&self, nnue: i32, pos: &Position) -> i32 {
        const VAL: [i32; 7] = [0, 208, 781, 825, 1276, 2538, 0];
        let mut npm = 0;
        for pt in KNIGHT..=QUEEN {
            npm += VAL[pt] * popcount(pos.by_type[pt]) as i32;
        }
        let mut v = nnue;
        let material = 521 * popcount(pos.by_type[PAWN]) as i32 + npm;
        v += (material as i64 * v as i64 / 90649) as i32;
        v -= fade50(v, pos.rule50);
        v.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    #[inline]
    fn evaluate(&mut self, ply: usize) -> i32 {
        let raw = self.nnue.evaluate(&self.pos.0[..=ply], ply);
        self.scale_eval(raw, &self.pos[ply])
    }

    /// Row of the continuation correction history for the move `back` plies
    /// before `ply`: 0 (the sentinel) for a null move or a ply before the root.
    #[inline(always)]
    fn cont_corr_row(&self, ply: usize, back: usize) -> usize {
        if ply >= back && self.ss[ply - back].cont != NO_CONT {
            self.ss[ply - back].cont
        } else {
            0
        }
    }

    /// Stockfish-style correction value of the position at `ply`, in its raw
    /// weighted form (divide by 131072 for evaluation units).
    #[inline]
    fn correction_raw(&self, ply: usize) -> i32 {
        let pos = &self.pos[ply];
        let stm = pos.stm;
        let h = &*self.hist;
        let pcv = ld(h.pawn_corr(pos.by_type[QUEEN] != 0, stm, pos.pawn_key));
        let micv = ld(h.minor_corr(stm, pos.minor_key));
        let macv = ld(h.major_corr(stm, pos.major_key));
        let kpcv = ld(h.kp_corr(stm, kp_key(pos)));
        let wnp = ld(h.nonpawn_corr(WHITE, stm, pos.nonpawn_key[WHITE]));
        let bnp = ld(h.nonpawn_corr(BLACK, stm, pos.nonpawn_key[BLACK]));
        // A null move or a ply before the root reads Stockfish's sentinel row
        // ([NO_PIECE][0]): row 0 here, which no real move uses. It is learned
        // like any other row.
        let cntcv = if ply >= 1 && self.ss[ply - 1].cont != NO_CONT {
            let to = self.ss[ply - 1].cont & 1023;
            let cont = |back: usize| -> i32 { self.cont_corr[self.cont_corr_row(ply, back) & 1023][to] as i32 };
            tune::T_CorrCont2.get() * cont(2) + 8337 * cont(4) + 6237 * cont(6)
        } else {
            76511
        };
        tune::T_CorrPawn.get() * pcv
            + tune::T_CorrMinor.get() * micv
            + tune::T_CorrMajor.get() * macv
            + tune::T_CorrKp.get() * kpcv
            + tune::T_CorrNonPawn.get() * (wnp + bnp)
            + cntcv
    }

    /// Stockfish-style correction update with `bonus` in [-256, 256].
    fn update_correction_sf(&mut self, ply: usize, bonus: i32) {
        let pos = self.pos_at(ply);
        let stm = pos.stm;
        let h = &*self.hist;
        hist_update_at(h.pawn_corr(pos.by_type[QUEEN] != 0, stm, pos.pawn_key), bonus, SF_CORR_LIMIT);
        hist_update_at(h.minor_corr(stm, pos.minor_key), bonus * 144 / 128, SF_CORR_LIMIT);
        hist_update_at(h.major_corr(stm, pos.major_key), bonus * 144 / 128, SF_CORR_LIMIT);
        hist_update_at(h.kp_corr(stm, kp_key(pos)), bonus, SF_CORR_LIMIT);
        hist_update_at(h.nonpawn_corr(WHITE, stm, pos.nonpawn_key[WHITE]), bonus * 179 / 128, SF_CORR_LIMIT);
        hist_update_at(h.nonpawn_corr(BLACK, stm, pos.nonpawn_key[BLACK]), bonus * 179 / 128, SF_CORR_LIMIT);
        if ply >= 1 && self.ss[ply - 1].cont != NO_CONT {
            let to = self.ss[ply - 1].cont & 1023;
            for (back, w) in [(2usize, 124), (4, 70), (6, 32)] {
                let r = self.cont_corr_row(ply, back) & 1023;
                hist_update(&mut self.cont_corr[r][to], bonus * w / 128, SF_CORR_LIMIT);
            }
        }
    }

    /// Correction to add to the static evaluation of the position at `ply`.
    #[inline]
    fn correction_at(&self, ply: usize) -> i32 {
        if SF_CORRECTION {
            self.correction_raw(ply) / 131072
        } else {
            self.correction(&self.pos[ply])
        }
    }

    #[inline]
    fn correction(&self, pos: &Position) -> i32 {
        let stm = pos.stm;
        let h = &*self.hist;
        let p = ld(h.pawn_corr(pos.by_type[QUEEN] != 0, stm, pos.pawn_key));
        let w = ld(h.nonpawn_corr(WHITE, stm, pos.nonpawn_key[WHITE]));
        let b = ld(h.nonpawn_corr(BLACK, stm, pos.nonpawn_key[BLACK]));
        (2 * p + w + b) / 512
    }

    #[allow(dead_code)]
    fn update_correction(&mut self, pos: &Position, diff: i32, depth: i32) {
        let stm = pos.stm;
        let w = (depth + 1).min(16);
        let target = diff.clamp(-CORR_LIMIT / 256, CORR_LIMIT / 256) * 256;
        let upd = |e: &AtomicI16| {
            let v = ((ld(e) * (256 - w) + target * w) / 256).clamp(-CORR_LIMIT, CORR_LIMIT) as i16;
            e.store(v, Relaxed);
        };
        let h = &*self.hist;
        upd(h.pawn_corr(pos.by_type[QUEEN] != 0, stm, pos.pawn_key));
        upd(h.nonpawn_corr(WHITE, stm, pos.nonpawn_key[WHITE]));
        upd(h.nonpawn_corr(BLACK, stm, pos.nonpawn_key[BLACK]));
    }

    /// The continuation-history row of the move made `back` plies before `ply`,
    /// or the never-updated sentinel row when there is no such move.
    #[inline(always)]
    fn cont_row(&self, ply: usize, back: usize) -> &[AtomicI16; 1024] {
        // Rows are handed out as fixed-size arrays without a range check: the
        // table holds 4 blocks of 1024 rows of 1024 (cont_block < 4, cont < 1024)
        // and the sentinel row is 1024 long. With a known row length, the
        // lookups into it need no check either.
        if ply >= back {
            let e = &self.ss[ply - back];
            if e.cont != NO_CONT {
                let base = (e.cont_block * 1024 + e.cont) * 1024;
                debug_assert!(base + 1024 <= self.hist.cont_hist.len());
                // SAFETY: see above.
                return unsafe { &*(self.hist.cont_hist.as_ptr().add(base) as *const [AtomicI16; 1024]) };
            }
        }
        debug_assert_eq!(self.hist.cont_sentinel.len(), 1024);
        // SAFETY: the sentinel row is 1024 long.
        unsafe { &*(self.hist.cont_sentinel.as_ptr() as *const [AtomicI16; 1024]) }
    }

    #[inline(always)]
    fn cont_score(&self, ply: usize, back: usize, idx: usize) -> i32 {
        // Piece-to indices are below 1024 (16 pieces x 64 squares).
        ld(&self.cont_row(ply, back)[idx & 1023])
    }

    /// Start of the pawn-history row for `pos`'s pawn structure.
    #[inline(always)]
    fn pawn_hist_base(&self, pos: &Position) -> usize {
        (pos.pawn_key as usize & self.hist.pawn_mask) * 1024
    }

    /// History score of a quiet move as used by pruning and reductions.
    #[allow(dead_code)]
    #[inline]
    fn quiet_score(&self, ply: usize, pos: &Position, m: Move) -> i32 {
        let idx = pos.board[m.from()] as usize * 64 + m.to();
        2 * self.butterfly[pos.stm][m.from_to()] as i32 + self.cont_score(ply, 1, idx) + self.cont_score(ply, 2, idx)
    }

    /// Update the continuation histories of the move `idx` (piece * 64 + to) played
    /// at `ply`, pairing it with the moves made 1, 2, 3, 4 and 6 plies earlier.
    fn update_cont(&mut self, ply: usize, in_check: bool, idx: usize, bonus: i32) {
        const WEIGHTS: [(usize, i32); 5] = [(1, 511), (2, 345), (3, 151), (4, 257), (6, 203)];
        // Entries that already agree with each other reinforce the update.
        const CONSISTENCY: [i32; 6] = [95, 98, 113, 108, 123, 119];
        let mut positive = 0;
        for (back, weight) in WEIGHTS {
            if in_check && back > 2 {
                break;
            }
            if ply >= back {
                let c = self.ss[ply - back].cont;
                if c != NO_CONT {
                    let base = (self.ss[ply - back].cont_block * 1024 + c) * 1024;
                    let e = &self.hist.cont_hist[base + idx];
                    if ld(e) > 0 {
                        positive += 1;
                    }
                    let b = bonus * weight * CONSISTENCY[positive] / 65536 + 73 * (back < 2) as i32;
                    hist_update_at(e, b, CONT_HIST_LIMIT);
                }
            }
        }
    }

    fn update_quiet(&mut self, ply: usize, pos: &Position, m: Move, bonus: i32) {
        hist_update(&mut self.butterfly[pos.stm][m.from_to()], bonus, MAIN_HIST_LIMIT);
        if ply < LOW_PLY_SIZE {
            hist_update(&mut self.low_ply_hist[ply][m.from_to()], bonus * 734 / 1024, MAIN_HIST_LIMIT);
        }
        let idx = pos.board[m.from()] as usize * 64 + m.to();
        self.update_cont(ply, pos.in_check(), idx, bonus * 795 / 1024);
        let pawn_idx = self.pawn_hist_base(&pos) + idx;
        let scale = if bonus > -5 { 1056 } else { 423 };
        hist_update_at(&self.hist.pawn_hist[pawn_idx], bonus * scale / 1024, PAWN_HIST_LIMIT);
    }

    #[inline(always)]
    fn threat_info(&self, ply: usize) -> ThreatInfo {
        let pos = &self.pos[ply];
        // SAFETY: `threat_info` has an entry for every ply `pos` has.
        let slot = unsafe { self.threat_info.get_unchecked(ply) };
        let t = slot.get();
        if t.key == pos.key {
            return t;
        }
        let t = pos.threat_info();
        slot.set(t);
        t
    }

    #[inline(always)]
    fn check_info(&self, ply: usize) -> CheckInfo {
        let pos = &self.pos[ply];
        // SAFETY: `check_info` has an entry for every ply `pos` has.
        let slot = unsafe { self.check_info.get_unchecked(ply) };
        let c = slot.get();
        if c.key == pos.key {
            return c;
        }
        let c = pos.check_info();
        slot.set(c);
        c
    }

    #[inline(always)]
    fn counter_move(&self, ply: usize) -> Move {
        if ply >= 1 && self.ss[ply - 1].cont != NO_CONT {
            self.counter[self.ss[ply - 1].cont]
        } else {
            Move::NONE
        }
    }

    fn update_capture(&mut self, pos: &Position, m: Move, bonus: i32, threats: u64) {
        let pc = pos.board[m.from()] as usize;
        // En passant lands on an empty square: slot 0, as Stockfish's piece_on(to).
        let victim = if m.flag() == FLAG_EP { 0 } else { piece_type(pos.board[m.to()]) };
        hist_update(&mut self.capture_hist[pc][m.to()][victim | ((threats >> m.to()) as usize & 1) << 3], bonus, CAPTURE_HIST_LIMIT);
    }

    /// Start loading the hash entry of the position after `m` as soon as the move
    /// is picked, so the load overlaps the pruning decisions and the move itself
    /// rather than stalling the child's probe. Castling, en passant and
    /// promotions are skipped: their key needs a full move.
    #[inline(always)]
    fn prefetch_after(&self, pos: &Position, m: Move) {
        let f = m.flag();
        if EARLY_TT_PREFETCH && !(f == FLAG_EP || f == FLAG_KCASTLE || f == FLAG_QCASTLE || m.is_promo()) {
            self.tt.prefetch(pos.tt_key_after(m));
        }
    }

    #[inline(always)]
    fn make(&mut self, ply: usize, m: Move, may_check: bool) {
        let pc = self.pos[ply].board[m.from()] as usize;
        self.ss[ply].mv = m;
        self.ss[ply].cont = pc * 64 + m.to();
        self.ss[ply].cont_block = 2 * self.pos[ply].in_check() as usize + m.is_capture_stage() as usize;
        let (lo, hi) = self.pos.split_at_mut(ply + 1);
        lo[ply].make_into_checked(m, may_check, &mut hi[0]);
        let key = self.pos[ply + 1].key;
        let f = m.flag();
        if !EARLY_TT_PREFETCH || f == FLAG_EP || f == FLAG_KCASTLE || f == FLAG_QCASTLE || m.is_promo() {
            self.tt.prefetch(self.pos[ply + 1].tt_key());
        }
        if SF_CORRECTION {
            self.hist.prefetch_corr(&self.pos[ply + 1]);
        }
        self.keys.push(key);
        self.nnue.push(&self.pos, ply + 1, m);
        self.nodes += 1;
    }

    #[inline(always)]
    fn make_null(&mut self, ply: usize) {
        self.ss[ply].mv = Move::NONE;
        self.ss[ply].cont = NO_CONT;
        self.ss[ply].cap_att = false;
        let (lo, hi) = self.pos.split_at_mut(ply + 1);
        lo[ply].make_null_into(&mut hi[0]);
        let key = self.pos[ply + 1].key;
        self.tt.prefetch(self.pos[ply + 1].tt_key());
        if SF_CORRECTION {
            self.hist.prefetch_corr(&self.pos[ply + 1]);
        }
        self.keys.push(key);
        self.nnue.push(&self.pos, ply + 1, Move::NONE);
        // Not counted as a node, as in Stockfish (only real moves are).
    }

    /// Before a deep hash cutoff, check that the position after the hash move
    /// agrees: its own entry must not contradict the cutoff. This guards against
    /// scores carried over from transpositions with a different history.
    fn tt_cutoff_confirmed(&self, pos: &Position, tt_move: Move, tt_score: i32, beta: i32, depth: i32) -> bool {
        if depth < 7 || tt_move.is_none() || tt_score.abs() >= MATE_BOUND || !pos.is_legal(tt_move) {
            return true;
        }
        match self.tt.probe(pos.tt_key_after(tt_move)) {
            Some(t) if t.bound != 0 && t.score != NONE => (tt_score >= beta) == (-t.score >= beta),
            _ => true,
        }
    }

    /// Futility and exchange pruning for a capture in the move loop.
    #[allow(dead_code, clippy::too_many_arguments)]
    #[inline]
    fn prune_capture(
        &self,
        pos: &Position,
        m: Move,
        depth: i32,
        static_eval: i32,
        alpha: i32,
        in_check: bool,
        gives_check: bool,
        capt_hist: i32,
        lmr_depth: i32,
    ) -> bool {
        let victim = if m.flag() == FLAG_EP { PAWN } else { piece_type(pos.board[m.to()]) };
        if !gives_check && !in_check {
            if lmr_depth < 8 {
                let fut = static_eval
                    + tune::T_CapFutBase.get()
                    + tune::T_CapFutMult.get() * lmr_depth
                    + PIECE_VALUE[victim]
                    + 117 * capt_hist / 1024;
                if fut <= alpha {
                    return true;
                }
            }
        }
        // Exchange test, in Stockfish's internal units of 208 per pawn.
        let margin = tune::T_CapSeeMult.get() * depth + capt_hist * 33 / 1024;
        !self.stalemate_sac(pos, m, alpha) && !pos.see_ge(m, -margin)
    }

    /// Giving away the last piece can be a stalemate trick when we are worse.
    #[inline]
    fn stalemate_sac(&self, pos: &Position, m: Move, alpha: i32) -> bool {
        let us = pos.stm;
        let officers = pos.by_color[us] & !(pos.by_type[PAWN] | pos.by_type[KING]);
        alpha < 0 && officers == bit(m.from())
    }

    /// Moves that only shuffle a piece back and forth late in a quiet stretch.
    #[inline]
    fn is_shuffling(&self, ply: usize, m: Move) -> bool {
        let pos = &self.pos[ply];
        if m.is_noisy() || pos.rule50 < 10 || pos.plies_from_null < 6 || ply < 20 {
            return false;
        }
        let (m2, m4) = (self.ss[ply - 2].mv, self.ss[ply - 4].mv);
        !m2.is_none() && !m4.is_none() && m.from() == m2.to() && m2.from() == m4.to()
    }

    /// The position at `ply`, borrowed independently of `self` so a node can keep
    /// it while it searches. Sound because `pos` is allocated once (MAX_PLY + 8
    /// entries, never resized) and a node never writes its own entry: moves are
    /// made into `ply + 1` and deeper, and re-searches at the same ply (singular,
    /// razoring, null-move verification) only read it.
    #[inline(always)]
    fn pos_at(&self, ply: usize) -> &'static Position {
        debug_assert!(ply < self.pos.len());
        // SAFETY: see above; the buffer outlives every search call.
        unsafe { &*self.pos.as_ptr().add(ply) }
    }

    #[inline(always)]
    fn unmake(&mut self) {
        self.keys.pop();
    }

    fn is_draw(&self, ply: usize) -> DrawState {
        let pos = &self.pos[ply];
        if pos.rule50 >= 100 && (pos.checkers == 0 || has_legal_move(pos)) {
            return DrawState::Draw;
        }
        if pos.insufficient_material() {
            return DrawState::Draw;
        }
        let end = (pos.rule50 as usize).min(pos.plies_from_null as usize);
        let cur = self.keys.len() - 1;
        let mut reps = 0;
        let mut i = 4;
        while i <= end && i <= cur {
            if self.keys[cur - i] == pos.key {
                // A single repetition inside the search tree is enough.
                if i < ply {
                    return DrawState::Draw;
                }
                reps += 1;
                if reps == 2 {
                    return DrawState::Draw;
                }
            }
            i += 2;
        }
        if reps == 1 { DrawState::NearRep } else { DrawState::None }
    }

    #[inline(always)]
    fn draw_score(&self, ply: usize) -> i32 {
        let jitter = -1 + (self.nodes & 2) as i32;
        if self.contempt == 0 {
            jitter
        } else if ply & 1 == 0 {
            -self.contempt + jitter
        } else {
            self.contempt + jitter
        }
    }

    fn check_time(&mut self) {
        self.shared.nodes[self.id].0.store(self.nodes, Relaxed);
        if self.tb_cardinality > 0 {
            self.shared.tb_hits[self.id].0.store(self.tb_hits, Relaxed);
        }
        if self.shared.stop.0.load(Relaxed) {
            self.stopped = true;
            return;
        }
        if self.id != 0 {
            return;
        }
        let elapsed = self.start.elapsed().as_millis() as u64;
        if self.shared.telemetry.0.load(Relaxed) && !self.silent && elapsed >= self.telem_last + 100 {
            self.print_telemetry("tick", elapsed);
        }
        // Once a second, past the first: how far and how fast it is going, so
        // a GUI has news while a long iteration says nothing else.
        if !self.silent && elapsed >= STATS_EVERY_MS && elapsed >= self.stats_last + STATS_EVERY_MS {
            self.print_stats(elapsed);
        }
        if self.shared.pondering.0.load(Relaxed) {
            return;
        }
        let mut stop = (self.time_managed && elapsed >= self.hard_ms)
            || self.movetime.is_some_and(|mt| elapsed >= mt)
            || (self.completed_depth > 0
                && (self.shared.stop_on_ponderhit.0.load(Relaxed)
                    || (TM_SOFT_STOP && self.time_managed && elapsed >= self.soft_deadline && !self.iter_unstable)));
        if let Some(n) = self.limits.nodes {
            stop |= self.shared.total_nodes(self.threads) >= n;
        }
        if stop {
            self.shared.stop.0.store(true, Relaxed);
            self.stopped = true;
        }
    }

    // -- quiescence search ----------------------------------------------------

    /// `pv_node` is the node type the caller chose, as Stockfish's template
    /// argument (not inferred from the window, which a PV node can narrow).
    fn qsearch<const PV: bool>(&mut self, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        let pv_node = PV;
        self.pv_len[ply] = 0;
        if self.nodes & 2047 == 0 {
            if self.telem {
                self.publish_activity(ply, true);
            }
            self.check_time();
        }
        if self.stopped {
            return 0;
        }
        if pv_node && self.seldepth < ply + 1 {
            self.seldepth = ply + 1;
        }
        let pos = self.pos_at(ply);
        let in_check = pos.checkers != 0;
        if self.is_draw(ply) == DrawState::Draw {
            return self.draw_score(ply);
        }
        if ply >= MAX_PLY {
            return if in_check { 0 } else { self.evaluate(ply) };
        }
        if SF_UPCOMING_REP && alpha < 0 && cuckoo::upcoming_repetition(&pos, &self.keys, ply) {
            alpha = self.draw_score(ply);
            if alpha >= beta {
                return alpha;
            }
        }

        let tte = self.tt.probe(pos.tt_key());
        let mut tt_move = Move::NONE;
        let mut tt_score = NONE;
        let tt_pv = tte.is_some_and(|t| t.pv);
        if let Some(t) = tte {
            tt_score = if t.bound == 0 { NONE } else { score_from_tt(t.score, ply, pos.rule50) };
            if !pv_node
                && t.depth >= 0
                && tt_score != NONE
                && t.bound & (if tt_score >= beta { BOUND_LOWER } else { BOUND_UPPER }) != 0
            {
                return tt_score;
            }
            tt_move = t.mv;
        }

        let raw_eval;
        let mut best;
        let futility_base;
        if in_check {
            raw_eval = NONE;
            best = -INF;
            futility_base = -INF;
        } else {
            raw_eval = match tte {
                Some(t) if t.eval != NONE => t.eval,
                _ => self.evaluate(ply),
            };
            let static_eval = (raw_eval + self.correction_at(ply)).clamp(-MATE_BOUND + 1, MATE_BOUND - 1);
            self.ss[ply].static_eval = static_eval;
            best = static_eval;
            if tt_score != NONE
                && tt_score.abs() < MATE_BOUND
                && tte.is_some_and(|t| t.bound & (if tt_score > best { BOUND_LOWER } else { BOUND_UPPER }) != 0)
            {
                best = tt_score;
            }
            if best >= beta {
                // Lean the stand-pat score toward beta.
                best = (478 * best + 546 * beta) / 1024;
                if tte.is_none() {
                    self.tt.store(pos.tt_key(), Move::NONE, NONE, raw_eval, DEPTH_UNSEARCHED, BOUND_LOWER, false);
                }
                return best;
            }
            if best > alpha {
                alpha = best;
            }
            futility_base = static_eval + tune::T_QsFutBase.get();
        }

        // As Stockfish, a quiet hash move is kept: it counts toward the move-count
        // pruning below before being skipped as a non-capture.
        if !pos.is_pseudo_legal(tt_move) {
            tt_move = Move::NONE;
        }
        let prev_to = if ply > 0 && !self.ss[ply - 1].mv.is_none() { Some(self.ss[ply - 1].mv.to()) } else { None };
        let mut picker = Picker::new(tt_move, !in_check, 0);
        let mut best_move = Move::NONE;
        let mut move_count = 0;
        let mut peeked = Move::NONE;
        loop {
            let m = picker.next(self, ply, false);
            if m.is_none() {
                break;
            }
            if !pos.is_legal(m) {
                continue;
            }
            move_count += 1;
            let mut may_check = true;
            if best > -MATE_BOUND {
                let gives_check = pos.gives_check(m);
                may_check = gives_check;
                if !gives_check && Some(m.to()) != prev_to && futility_base > -MATE_BOUND {
                    if move_count > 2 {
                        continue;
                    }
                    let victim = if m.flag() == FLAG_EP { 0 } else { piece_type(pos.board[m.to()]) };
                    let fut = futility_base + PIECE_VALUE[victim];
                    if fut <= alpha {
                        best = best.max(fut);
                        continue;
                    }
                    // Stockfish's exchange threshold, in its units of 208 per pawn.
                    if !pos.see_ge(m, alpha - futility_base) {
                        best = best.max(alpha.min(futility_base));
                        continue;
                    }
                }
                if !m.is_capture_stage() {
                    continue;
                }
                if !pos.see_ge(m, -74) {
                    continue;
                }
            }
            if m != peeked {
                self.prefetch_after(&pos, m);
            }
            if PEEK_PREFETCH {
                peeked = picker.peek();
                if !peeked.is_none() {
                    self.prefetch_after(&pos, peeked);
                }
            }
            self.make(ply, m, may_check);
            let score = -self.qsearch::<PV>(ply + 1, -beta, -alpha);
            self.unmake();
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                if score > alpha {
                    best_move = m;
                    if pv_node && score < beta {
                        let n = self.pv_len[ply + 1];
                        let (a, b) = self.pv.split_at_mut(ply + 1);
                        a[ply][0] = m;
                        a[ply][1..=n].copy_from_slice(&b[0][..n]);
                        self.pv_len[ply] = n + 1;
                    }
                    if score >= beta {
                        break;
                    }
                    alpha = score;
                }
            }
        }
        if move_count == 0 {
            if in_check {
                return -MATE + ply as i32;
            }
            // Stalemate after a capture of a piece, with nothing left that can move.
            let us = pos.stm;
            let pushes = if us == WHITE { pos.pieces(us, PAWN) << 8 } else { pos.pieces(us, PAWN) >> 8 } & !pos.occ();
            let captured_piece = ply >= 1
                && self.ss[ply - 1].mv.is_capture()
                && piece_type(self.pos[ply - 1].board[self.ss[ply - 1].mv.to()]) >= KNIGHT;
            if pushes == 0 && !pos.has_non_pawn_material(us) && captured_piece && !has_legal_move(&pos) {
                best = 0;
            }
        }
        if best.abs() < MATE_BOUND && best > beta {
            best = (482 * best + 542 * beta) / 1024;
        }
        let bound = if best >= beta { BOUND_LOWER } else { BOUND_UPPER };
        self.tt.store(pos.tt_key(), best_move, score_to_tt(best, ply), raw_eval, 0, bound, tt_pv);
        best
    }

    // -- main search ------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn search<const PV: bool>(&mut self, ply: usize, mut alpha: i32, mut beta: i32, mut depth: i32, cut_node: bool) -> i32 {
        let pv_node = PV;
        if depth <= 0 {
            return self.qsearch::<PV>(ply, alpha, beta);
        }
        // Only a PV search starts at the root.
        let root = PV && ply == 0;
        self.pv_len[ply] = 0;
        if self.nodes & 2047 == 0 {
            if self.telem {
                self.publish_activity(ply, false);
            }
            self.check_time();
        }
        if self.stopped {
            return 0;
        }
        if pv_node && self.seldepth < ply + 1 {
            self.seldepth = ply + 1;
        }
        let pos = self.pos_at(ply);
        // This ply's stack entry, addressed once: the buffer is never resized and
        // going through `self.ss` makes every access reload the base and rescale.
        let ssp: *mut Stack = unsafe { self.ss.0.as_mut_ptr().add(ply) };
        let in_check = pos.checkers != 0;
        let mut near_rep = false;
        if !root {
            let draw = self.is_draw(ply);
            if draw == DrawState::Draw {
                return self.draw_score(ply);
            }
            near_rep = draw == DrawState::NearRep;
            if ply >= MAX_PLY {
                return if in_check { self.draw_score(ply) } else { self.evaluate(ply) };
            }
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return alpha;
            }
            // The side to move can repeat a position: a draw is the least it gets.
            if SF_UPCOMING_REP && alpha < 0 && cuckoo::upcoming_repetition(&pos, &self.keys, ply) {
                alpha = self.draw_score(ply);
                if alpha >= beta {
                    return alpha;
                }
            }
        }
        let all_node = !pv_node && !cut_node;
        let prior_reduction = if ply > 0 { std::mem::take(&mut unsafe { &mut *ssp.wrapping_sub(1) }.reduction) } else { 0 };
        unsafe { &mut *ssp }.stat_score = 0;
        unsafe { &mut *ssp }.move_count = 0;
        unsafe { &mut *ssp.wrapping_add(1) }.prior_nmp_fail_high = 0;
        unsafe { &mut *ssp }.follow_pv = if PV {
            root || (unsafe { &mut *ssp.wrapping_sub(1) }.follow_pv
                && ply - 1 < self.best_pv.len()
                && unsafe { &mut *ssp.wrapping_sub(1) }.mv == self.best_pv[ply - 1])
        } else {
            false
        };

        let excluded = unsafe { &mut *ssp }.excluded;
        // Esper's old check extension; Stockfish has none.
        if SF_CHECK_EXT
            && in_check
            && !root
            && excluded.is_none()
            && (!cut_node || depth <= 10)
            && ply < 2 * self.completed_depth.max(1) as usize + 4
        {
            depth += 1;
        }
        depth = depth.min(MAX_PLY as i32 - 1);
        unsafe { &mut *ssp.wrapping_add(2) }.cutoff_cnt = 0;
        // NearRep (Esper's own) blocks hash cutoffs one repetition early; Stockfish
        // relies on its draw detection alone.
        if SF_PARITY {
            near_rep = false;
        }

        // The hash table is probed in singular (excluded-move) searches too; only the
        // cutoff is skipped there, and the PV flag carries over from the outer visit.
        let tte = self.tt.probe(pos.tt_key());
        unsafe { &mut *ssp }.tt_hit = tte.is_some();
        let mut tt_move = Move::NONE;
        let mut tt_score = NONE;
        let mut tt_depth = -1;
        let mut tt_bound = 0;
        let mut tt_pv = if excluded.is_none() { pv_node || tte.is_some_and(|t| t.pv) } else { unsafe { &mut *ssp }.tt_pv };
        if let Some(t) = tte {
            tt_score = if t.bound == 0 { NONE } else { score_from_tt(t.score, ply, pos.rule50) };
            tt_depth = t.depth;
            tt_bound = t.bound;
            if pos.is_pseudo_legal(t.mv) {
                tt_move = t.mv;
            }
        }
        // At the root the move to try first is the previous iteration's best.
        if root && !self.root_move.is_none() && pos.is_pseudo_legal(self.root_move) {
            tt_move = self.root_move;
        }
        unsafe { &mut *ssp }.tt_pv = tt_pv;
        let tt_capture = tt_move.is_capture_stage();

        // Hash cutoff (run before the static evaluation and the hindsight depth adjustment; Stockfish runs it after them. Measured here: 1.1% cheaper per node and +3.8 +/- 8.3 Elo at fixed nodes): with enough depth, update the
        // histories as for a cutoff, then return unless the 50-move rule is near or
        // the position after the hash move disagrees.
        if !pv_node
            && excluded.is_none()
            && !near_rep
            && tt_score != NONE
            && if SF_TT_DEPTH { tt_depth > depth - (tt_score <= beta) as i32 } else { tt_depth >= depth }
        {
            if tt_bound & (if tt_score >= beta { BOUND_LOWER } else { BOUND_UPPER }) != 0
                && (!SF_TT_CUTOFF || cut_node == (tt_score >= beta) || depth > 4)
            {
                if tt_score >= beta && !tt_move.is_none() {
                    if !tt_capture {
                        self.update_quiet(ply, &pos, tt_move, 142 * depth);
                    }
                    // The opponent's early quiet move ran into a known refutation.
                    if ply >= 1 {
                        let prev = unsafe { &mut *ssp.wrapping_sub(1) };
                        if prev.cont != NO_CONT && !prev.mv.is_capture() && prev.move_count < 5 {
                            let prev_in_check = self.pos[ply - 1].in_check();
                            self.update_cont(ply - 1, prev_in_check, prev.cont, -2240);
                        }
                    }
                }
                if pos.rule50 < 96 && self.tt_cutoff_confirmed(&pos, tt_move, tt_score, beta, depth) {
                    return tt_score;
                }
            } else if depth > 5 {
                // Deep enough but bounded the wrong way: let the entry be replaced sooner.
                self.tt.penalize(pos.tt_key(), 1);
            }
        }

        // Correction value, computed once per node as Stockfish does.
        let corr_raw = if SF_CORRECTION { self.correction_raw(ply) } else { 0 };

        // Static evaluation
        let raw_eval;
        let static_eval;
        let mut eval;
        if in_check {
            raw_eval = NONE;
            // Stockfish carries the evaluation from two plies back through a check.
            static_eval = if SF_EVAL_STORE && ply >= 2 { unsafe { &mut *ssp.wrapping_sub(2) }.static_eval } else { NONE };
            eval = static_eval;
        } else if !excluded.is_none() {
            static_eval = unsafe { &mut *ssp }.static_eval;
            raw_eval = static_eval;
            eval = static_eval;
        } else {
            raw_eval = match tte {
                Some(t) if t.eval != NONE => t.eval,
                _ => self.evaluate(ply),
            };
            // Save the evaluation for the next visit even if nothing else gets stored.
            if SF_EVAL_STORE && tte.is_none() {
                self.tt.store(pos.tt_key(), Move::NONE, NONE, raw_eval, DEPTH_UNSEARCHED, 0, tt_pv);
            }
            let corr = if SF_CORRECTION { corr_raw / 131072 } else { self.correction(&self.pos[ply]) };
            static_eval = (raw_eval + corr).clamp(-MATE_BOUND + 1, MATE_BOUND - 1);
            eval = static_eval;
            if tt_score != NONE && tt_bound & (if tt_score > eval { BOUND_LOWER } else { BOUND_UPPER }) != 0
            {
                eval = tt_score;
            }
        }
        unsafe { &mut *ssp }.static_eval = static_eval;

        let mut improving = if SF_PARITY {
            static_eval != NONE && ply >= 2 && unsafe { &mut *ssp.wrapping_sub(2) }.static_eval != NONE && static_eval > unsafe { &mut *ssp.wrapping_sub(2) }.static_eval
        } else {
            !in_check && {
                if ply >= 2 && unsafe { &mut *ssp.wrapping_sub(2) }.static_eval != NONE {
                    static_eval > unsafe { &mut *ssp.wrapping_sub(2) }.static_eval
                } else if ply >= 4 && unsafe { &mut *ssp.wrapping_sub(4) }.static_eval != NONE {
                    static_eval > unsafe { &mut *ssp.wrapping_sub(4) }.static_eval
                } else {
                    true
                }
            }
        };
        // Hindsight: a big reduction of the previous move that the evaluation
        // does not support is partly given back; a quiet position loses a ply.
        // Guard against `NONE` (32002) when in check or before the first evaluated ply.
        let prev_eval = if ply >= 1 { unsafe { &mut *ssp.wrapping_sub(1) }.static_eval } else { NONE };
        let opponent_worsening = !in_check && static_eval != NONE && prev_eval != NONE && static_eval > -prev_eval;
        if SF_HINDSIGHT && !in_check && excluded.is_none() && static_eval != NONE && prev_eval != NONE {
            if prior_reduction >= 3 && !opponent_worsening {
                depth += 1;
            }
            if prior_reduction >= 2
                && depth >= 2
                && static_eval + prev_eval > 166
            {
                depth -= 1;
            }
        }

        // Tablebase probe: an exact win/draw/loss verdict replaces searching.
        let mut tb_floor = -INF;
        let mut tb_ceiling = INF;
        let pieces = popcount(pos.occ());
        if !root
            && self.tb_cardinality > 0
            && excluded.is_none()
            && pieces <= self.tb_cardinality
            && (pieces < self.tb_cardinality || depth >= self.tb.probe_depth)
            && pos.rule50 == 0
            && pos.castling == 0
        {
            if let Some(wdl) = tb::probe_wdl(&pos) {
                self.tb_hits += 1;
                let draw_score = self.tb.rule50 as i32;
                let (v, bound) = if wdl < -draw_score {
                    (-TB_WIN + ply as i32, BOUND_UPPER)
                } else if wdl > draw_score {
                    (TB_WIN - ply as i32, BOUND_LOWER)
                } else {
                    // Cursed wins and blessed losses score just off zero.
                    (2 * wdl * draw_score, BOUND_EXACT)
                };
                if bound == BOUND_EXACT
                    || (bound == BOUND_LOWER && v >= beta)
                    || (bound == BOUND_UPPER && v <= alpha)
                {
                    let d = (depth + 6).min(MAX_PLY as i32 - 1);
                    self.tt.store(pos.tt_key(), Move::NONE, score_to_tt(v, ply), NONE, d, bound, tt_pv);
                    return v;
                }
                // In PV nodes keep searching for the line, bounded by the verdict.
                if pv_node {
                    if bound == BOUND_LOWER {
                        tb_floor = v;
                        alpha = alpha.max(v);
                    } else {
                        tb_ceiling = v;
                    }
                }
            }
        }

        if KILLERS {
            unsafe { &mut *ssp.wrapping_add(1) }.killers = [Move::NONE; 2];
        }

        // Stockfish skips everything up to the move loop when in check.
        if !in_check {
            // The change in static evaluation caused by the opponent's last quiet move
            // says something about that move's quality.
            if ply >= 1 {
                let prev = unsafe { &mut *ssp.wrapping_sub(1) };
                if prev.cont != NO_CONT && !prev.mv.is_capture() && prev.static_eval != NONE && !self.pos[ply - 1].in_check() {
                    let diff = (-(prev.static_eval + static_eval)).clamp(-191, 177) + 60;
                    hist_update(&mut self.butterfly[pos.stm ^ 1][prev.mv.from_to()], diff * 10, MAIN_HIST_LIMIT);
                    if tte.is_none() && prev.cont / 64 & 7 != PAWN && !prev.mv.is_promo() {
                        let i = self.pawn_hist_base(&pos) + prev.cont;
                        hist_update_at(&self.hist.pawn_hist[i], diff * 14, PAWN_HIST_LIMIT);
                    }
                }
            }

            // Razoring
            if all_node && eval < alpha - tune::T_RazorMargin.get() * depth && !self.seek_mate {
                return self.qsearch::<false>(ply, alpha, beta);
            }

            // Reverse futility pruning (static null move)
            let their_runners = pos.pieces(pos.stm ^ 1, PAWN)
                & if pos.stm == WHITE { RANK_2 | RANK_3 } else { RANK_6 | RANK_7 };
            if (SF_PARITY || their_runners == 0)
                && !tt_pv
                && depth < if self.seek_mate { 6 } else { 19 }
                && eval >= beta
                && (tt_move.is_none() || tt_capture)
                && eval < MATE_BOUND
                && beta > -MATE_BOUND
            {
                let mult = (45 + 4 * depth).min(87) - 20 * tte.is_none() as i32;
                let margin = mult * depth
                    - (tune::T_RfpImproving.get() * improving as i32 + 316 * opponent_worsening as i32) * mult / 1024
                    + corr_raw.abs() / 187260;
                if eval - margin >= beta {
                    return (702 * beta + 322 * eval) / 1024;
                }
            }

            // Null move pruning
            let nmp_ok = if SF_NMP {
                cut_node
                    && static_eval + 50 * unsafe { &mut *ssp }.prior_nmp_fail_high
                        >= beta - 14 * depth - 46 * improving as i32 + tune::T_NmpBase.get()
                    && beta >= -2028
            } else {
                !pv_node && depth >= 3 && eval >= beta && beta > -MATE_BOUND
            };
            if nmp_ok
                && excluded.is_none()
                && ply > 0
                && !unsafe { &mut *ssp.wrapping_sub(1) }.mv.is_none()
                && pos.has_non_pawn_material(pos.stm)
                && ply >= self.nmp_min_ply
            {
                // Total depth taken off the null-move search.
                let r = if SF_NMP {
                    7 + depth / 3 + ((static_eval - beta) / 261).clamp(0, ply as i32 / 2) - (self.id & 1) as i32
                } else {
                    1 + 3 + depth / 4 + !improving as i32 + ((eval - beta) / 200).clamp(0, NMP_EVAL_PLIES)
                };
                // Searching for a mate, null-move cutoffs are less trustworthy.
                let r = if self.seek_mate { r - r / 2 } else { r };
                self.make_null(ply);
                let v = -self.search::<false>(ply + 1, -beta, -beta + 1, depth - r, if SF_NMP { false } else { !cut_node });
                self.unmake();
                if self.stopped {
                    return 0;
                }
                // Unproven mates and tablebase wins are not returned.
                if v >= beta && v < MATE_BOUND {
                    if self.nmp_min_ply != 0 || depth < 16 {
                        unsafe { &mut *ssp }.prior_nmp_fail_high += 1;
                        return v;
                    }
                    // Verification search at high depth guards against zugzwang.
                    self.nmp_min_ply = ply + 3 * (depth - r).max(0) as usize / 4;
                    let verify = self.search::<false>(ply, beta - 1, beta, depth - r, false);
                    self.nmp_min_ply = 0;
                    if self.stopped {
                        return 0;
                    }
                    if verify >= beta {
                        unsafe { &mut *ssp }.prior_nmp_fail_high += 1;
                        return v;
                    }
                } else if v < beta && v >= beta - 57 && depth >= 2 {
                    // Near-miss null move: a real move is likely to hold beta (Stockfish 96b1f64).
                    depth -= 1;
                }
            }

            improving |= static_eval >= beta;

            // Internal iterative reduction
            if !unsafe { &mut *ssp }.follow_pv && !all_node && depth >= 6 && tt_move.is_none() {
                depth -= 1;
            }

            // ProbCut: a capture that beats beta by a margin at reduced depth
            let pc_beta = beta + tune::T_ProbCutMargin.get() - 66 * improving as i32;
            if depth >= 3 && beta.abs() < MATE_BOUND && !(tt_score != NONE && tt_score < pc_beta) {
                // Stockfish's threshold is in its units of 208 per pawn.
                let see_margin = pc_beta - static_eval;
                let tm = if tt_capture { tt_move } else { Move::NONE };
                let pc_depth = depth - if improving { 5 } else { 3 };
                let mut picker = Picker::new(tm, true, 0);
                loop {
                    let m = picker.next(self, ply, true);
                    if m.is_none() {
                        break;
                    }
                    if m == excluded || !m.is_capture_stage() || !pos.is_legal(m) {
                        continue;
                    }
                    // The hash move skips the exchange test, as in Stockfish's picker.
                    if m != tm && !pos.see_ge(m, see_margin) {
                        continue;
                    }
                    self.prefetch_after(&pos, m);
                    unsafe { &mut *ssp }.cap_att = (self.threat_info(ply).all >> m.to()) & 1 != 0;
                    self.make(ply, m, true);
                    let mut v = -self.qsearch::<false>(ply + 1, -pc_beta, -pc_beta + 1);
                    if v >= pc_beta && pc_depth > 0 {
                        v = -self.search::<false>(ply + 1, -pc_beta, -pc_beta + 1, pc_depth, !cut_node);
                    }
                    self.unmake();
                    if self.stopped {
                        return 0;
                    }
                    if v >= pc_beta {
                        self.tt.store(pos.tt_key(), m, score_to_tt(v, ply), raw_eval, pc_depth + 1, BOUND_LOWER, tt_pv);
                        if v.abs() < MATE_BOUND {
                            return v - (pc_beta - beta);
                        }
                    }
                }
            }

            // Multi-cut: if several of the first moves each refute the node at
            // reduced depth, trust that one of them would at full depth too.
            if MULTI_CUT && !pv_node && excluded.is_none() && cut_node && depth >= 6 && beta.abs() < MATE_BOUND {
                let mut picker = Picker::new(tt_move, false, 0);
                let (mut tried, mut cuts) = (0, 0);
                while tried < MC_CANDIDATES {
                    let m = picker.next(self, ply, false);
                    if m.is_none() {
                        break;
                    }
                    if !pos.is_legal(m) {
                        continue;
                    }
                    tried += 1;
                    self.prefetch_after(&pos, m);
                    unsafe { &mut *ssp }.cap_att = m.is_capture_stage() && (self.threat_info(ply).all >> m.to()) & 1 != 0;
                    self.make(ply, m, true);
                    let v = -self.search::<false>(ply + 1, -beta, -beta + 1, depth - 4, false);
                    self.unmake();
                    if self.stopped {
                        return 0;
                    }
                    if v >= beta {
                        cuts += 1;
                        if cuts >= MC_CUTOFFS {
                            return beta;
                        }
                    }
                }
            }
        }

        // Hash-entry ProbCut: the stored lower bound already beats beta by a wide
        // margin at nearly this depth.
        if SF_SMALL_PROBCUT && !self.seek_mate {
            let pc_beta = beta + tune::T_SmallProbCut.get();
            if tt_bound & BOUND_LOWER != 0
                && tt_depth >= depth - 4
                && tt_score != NONE
                && tt_score >= pc_beta
                && beta.abs() < MATE_BOUND
                && tt_score.abs() < MATE_BOUND
            {
                return pc_beta;
            }
        }

        let mut picker = if root && !self.root_stats.is_empty() {
            Picker::new_root(tt_move)
        } else {
            Picker::new(tt_move, false, depth)
        };
        // The continuation-history rows of the two previous moves, fixed for this node.
        let c1 = self.cont_row(ply, 1) as *const [AtomicI16; 1024];
        let c2 = self.cont_row(ply, 2) as *const [AtomicI16; 1024];
        let has_pieces = pos.has_non_pawn_material(pos.stm);
        // Built when a second move is searched: most nodes cut off on the first.
        let mut ci: Option<CheckInfo> = None;
        let mut best = if pv_node { tb_floor } else { -INF };
        let mut best_move = Move::NONE;
        let mut move_count = 0;
        let mut skip_quiets = false;
        let mut quiets = [Move::NONE; SEARCHED_CAP];
        let mut n_quiets = 0;
        let mut noisies = [Move::NONE; SEARCHED_CAP];
        let mut n_noisies = 0;
        // Squares the opponent attacks, worked out when first needed.
        let mut threats: Option<u64> = None;
        let mut peeked = Move::NONE;

        loop {
            let m = picker.next(self, ply, skip_quiets);
            if m.is_none() {
                break;
            }
            if m == excluded {
                continue;
            }
            if root
                && (self.root_excluded.contains(&m)
                    || (!self.limits.searchmoves.is_empty() && !self.limits.searchmoves.contains(&m)))
            {
                continue;
            }
            if (!root || m == tt_move) && !pos.is_legal(m) {
                continue;
            }
            move_count += 1;
            if root {
                self.root_move_no = move_count as usize + self.pv_idx;
            }
            // As Stockfish: after 3 s, report the root move being searched.
            if root && self.id == 0 && !self.silent && self.start.elapsed().as_millis() > 3000 {
                println!(
                    "info depth {} currmove {} currmovenumber {}",
                    self.root_depth,
                    pos.move_to_uci(m),
                    move_count as usize + self.pv_idx
                );
            }
            // Set before the singular search, which overwrites it (as in Stockfish).
            unsafe { &mut *ssp }.move_count = move_count;
            let capture = m.is_capture_stage();
            let gives_check = if move_count == 1 {
                pos.gives_check(m)
            } else {
                pos.gives_check_ci(m, ci.get_or_insert_with(|| self.check_info(ply)))
            };
            let pc = pos.board[m.from()] as usize;
            let idx = pc * 64 + m.to();
            // En passant targets an empty square: no victim, as in Stockfish.
            let victim = if m.flag() == FLAG_EP { 0 } else { piece_type(pos.board[m.to()]) };
            // The capture history is split by whether the target square is attacked.
            let to_att = if capture || gives_check {
                ((*threats.get_or_insert_with(|| self.threat_info(ply).all) >> m.to()) & 1) as usize
            } else {
                0
            };
            let capt_hist = self.capture_hist[pc][m.to()][victim | to_att << 3] as i32;
            let new_depth_base = depth - 1;

            // Stockfish's reduction, in 1024ths of a ply.
            let mut r = sf_reduction(improving, depth, move_count);
            if pv_node {
                r -= 532;
            }
            if tt_pv {
                r += 958;
            }

            // Shallow-depth pruning
            if !root && best > -MATE_BOUND && has_pieces {
                // Move-count pruning: later quiet moves are skipped, this one still counts.
                let lmp_limit = (3 + depth * depth) * tune::T_LmpScale.get() / (1024 * (2 - improving as i32));
                if move_count >= lmp_limit.max(1) {
                    skip_quiets = true;
                }
                let mut lmr_depth = new_depth_base - r / 1024;
                if capture || gives_check {
                    // Futility for captures
                    if !gives_check && lmr_depth < 8 {
                        let fut = static_eval
                            + tune::T_CapFutBase.get()
                            + tune::T_CapFutMult.get() * lmr_depth
                            + PIECE_VALUE[victim]
                            + 117 * capt_hist / 1024;
                        if static_eval != NONE && fut <= alpha {
                            continue;
                        }
                    }
                    // Exchange test for captures and checks (Stockfish's units of 208 per pawn).
                    let margin = tune::T_CapSeeMult.get() * depth + capt_hist * 33 / 1024;
                    if !self.stalemate_sac(&pos, m, alpha) && !pos.see_ge(m, -margin) {
                        continue;
                    }
                } else if !unsafe { &mut *ssp }.follow_pv || !pv_node {
                    let pawn_idx = self.pawn_hist_base(&pos) + idx;
                    let mut history = (961 * ld(unsafe { &(&*c1)[idx & 1023] })
                        + 923 * ld(unsafe { &(&*c2)[idx & 1023] })
                        + 1012 * ld(&self.hist.pawn_hist[pawn_idx]))
                        / 1024;
                    // Continuation-history pruning
                    if history < -tune::T_HistPruneMult.get() * depth {
                        continue;
                    }
                    history += 69 * self.butterfly[pos.stm][m.from_to()] as i32 / 32;
                    lmr_depth += history / lmr_divisor(depth);
                    // Futility pruning: parent node
                    let fut = static_eval
                        + tune::T_FutMult.get() * lmr_depth
                        + tune::T_FutAboveAlpha.get() * (static_eval > alpha) as i32
                        + tune::T_FutBase.get();
                    if !in_check && lmr_depth < 12 && fut <= alpha {
                        if best <= fut && best.abs() < MATE_BOUND && fut < MATE_BOUND {
                            best = fut;
                        }
                        continue;
                    }
                    lmr_depth = lmr_depth.max(0);
                    if !pos.see_ge(m, -tune::T_QuietSeeMult.get() * lmr_depth * lmr_depth) {
                        continue;
                    }
                }
            }

            if m != peeked {
                self.prefetch_after(&pos, m);
            }
            if PEEK_PREFETCH {
                // Also the next move's child, which then has this whole subtree to arrive.
                peeked = picker.peek();
                if !peeked.is_none() {
                    self.prefetch_after(&pos, peeked);
                }
            }

            // Singular extension: is the hash move much better than everything else?
            let mut ext = 0;
            if !root
                && m == tt_move
                && excluded.is_none()
                && depth >= 6 + tt_pv as i32
                && tt_score != NONE
                && tt_score.abs() < MATE_BOUND
                && tt_bound & BOUND_LOWER != 0
                && tt_depth >= depth - 3
                && !(SF_SHUFFLING && self.is_shuffling(ply, m))
                && !self.seek_mate
            {
                let margin = (tune::T_SingularMargin.get() * depth + 970 * (tt_pv && !pv_node) as i32 * depth) / 1024;
                let s_beta = tt_score - margin;
                unsafe { &mut *ssp }.excluded = m;
                let v = self.search::<false>(ply, s_beta - 1, s_beta, (depth - 1) / 2, cut_node);
                unsafe { &mut *ssp }.excluded = Move::NONE;
                if self.stopped {
                    return 0;
                }
                // The excluded search may have marked this node as on the PV (Stockfish
                // keeps the flag in the stack, so it sees the change).
                tt_pv = unsafe { &mut *ssp }.tt_pv;
                if v < s_beta {
                    let corr_adj = corr_raw.abs() / 201447;
                    let deep = (ply as i32 > self.root_depth) as i32;
                    let double = tune::T_DoubleExtMargin.get() + 191 * pv_node as i32
                        - 161 * !tt_capture as i32
                        - corr_adj
                        - 383 * self.tt_move_hist as i32 / 32768
                        - 37 * deep;
                    let triple = tune::T_TripleExtMargin.get() + 267 * pv_node as i32 - 198 * !tt_capture as i32
                        + 79 * tt_pv as i32
                        - corr_adj
                        - 42 * deep;
                    ext = 1 + (v < s_beta - double) as i32 + (v < s_beta - triple) as i32;
                    depth += 1;
                } else if v >= beta && v.abs() < MATE_BOUND {
                    // Multi-cut: other moves beat beta too.
                    hist_update(&mut self.tt_move_hist, -396 - 102 * depth, 8192);
                    if !in_check && static_eval != NONE && v > static_eval {
                        let bonus = ((v - static_eval) * 704 / 1024).clamp(-SF_CORR_LIMIT / 4, SF_CORR_LIMIT / 4);
                        self.update_correction_sf(ply, 1098 * bonus / 1024);
                    }
                    return v;
                } else if tt_score >= beta || cut_node {
                    ext = -3;
                }
            }

            // Stockfish's statScore: how well this move has done before.
            // Depth 1 outside the PV skips it along with the reduction adjustments.
            let lmr_adjust = pv_node || depth > 1;
            let stat_score = if !lmr_adjust {
                unsafe { &mut *ssp }.stat_score
            } else if capture {
                // Stockfish reads the captured piece here, a pawn for en passant.
                if m.flag() == FLAG_EP {
                    (973 * PIECE_VALUE[PAWN] + 124 * self.capture_hist[pc][m.to()][PAWN | to_att << 3] as i32) / 128
                } else {
                    (973 * PIECE_VALUE[victim] + 124 * capt_hist) / 128
                }
            } else {
                (2236 * self.butterfly[pos.stm][m.from_to()] as i32
                    + 1160 * ld(unsafe { &(&*c1)[idx & 1023] })
                    + 1082 * ld(unsafe { &(&*c2)[idx & 1023] }))
                    / 1024
            };
            unsafe { &mut *ssp }.stat_score = stat_score;
            unsafe { &mut *ssp }.cap_att = capture && to_att != 0;
            self.make(ply, m, gives_check);
            debug_assert_eq!(gives_check, self.pos[ply + 1].checkers != 0);
            let mut new_depth = new_depth_base + ext;
            let nodes_before = self.nodes;
            let mut score;

            // Late move reductions
            if lmr_adjust {
                if tt_pv {
                    r -= tune::T_LmrTtPv.get()
                        + pv_node as i32 * 986
                        + (tt_score != NONE && tt_score > alpha) as i32 * 889
                        + (tt_depth >= depth) as i32 * (834 + cut_node as i32 * 933);
                }
                r += tune::T_LmrBase.get();
                r -= move_count * 70;
                r -= corr_raw.abs() / 25622;
                if cut_node {
                    r += tune::T_LmrCutNode.get() + 1031 * tt_move.is_none() as i32;
                }
                if tt_capture {
                    r += 1057;
                }
                let cutoffs = unsafe { &mut *ssp.wrapping_add(1) }.cutoff_cnt;
                if cutoffs > 1 {
                    r += 257 + 1061 * (cutoffs > 2) as i32 + 1154 * all_node as i32;
                } else if m == tt_move {
                    r -= 1909;
                }
                r -= stat_score * tune::T_LmrStatMult.get() / 4096;
                if !capture && alpha.abs() < MATE_BOUND {
                    r += 3 * (alpha - eval).clamp(-64, 96);
                }
                if all_node {
                    r += r * 268 / (256 * depth + 286);
                }
                if self.seek_mate && r > 0 {
                    r += (if gives_check { -r } else { r }) / 4;
                }
            }
            if depth >= 2 && move_count > 1 {
                // A negative reduction may extend, but not deep in the tree.
                let cap = if (ply as i32) < 2 * self.root_depth { 2 } else { 0 };
                let d = (new_depth + (-r / 1024).min(cap)).max(1) + pv_node as i32;
                unsafe { &mut *ssp }.reduction = new_depth - d;
                score = -self.search::<false>(ply + 1, -alpha - 1, -alpha, d, true);
                unsafe { &mut *ssp }.reduction = 0;
                if score > alpha {
                    let deeper = d < new_depth && score > best + 58 && (!DEEPER_PLY_GUARD || (ply as i32) < 2 * self.root_depth);
                    let shallower = score < best + 8;
                    new_depth += deeper as i32 - shallower as i32;
                    if new_depth > d {
                        score = -self.search::<false>(ply + 1, -alpha - 1, -alpha, new_depth, !cut_node);
                    }
                    // The move did better than its late position suggested.
                    self.update_cont(ply, in_check, idx, 1305);
                }
            } else if !pv_node || move_count > 1 {
                // No LMR here, but a very large reduction still costs a ply or two.
                if tt_move.is_none() {
                    r += 1244;
                }
                let d = new_depth - (r > 5114) as i32 - (r > 5309 && new_depth > 2) as i32;
                score = -self.search::<false>(ply + 1, -alpha - 1, -alpha, d, !cut_node);
            } else {
                score = alpha + 1;
            }
            if pv_node && (move_count == 1 || score > alpha) {
                // Extend root moves and the hash move rather than drop into qsearch.
                if (root && self.root_depth >= 2)
                    || (m == tt_move && ((tt_score != NONE && tt_score.abs() >= MATE_BOUND && tt_depth > 0) || tt_depth > 1))
                {
                    new_depth = new_depth.max(1);
                }
                score = -self.search::<true>(ply + 1, -beta, -alpha, new_depth, false);
            }
            self.unmake();
            if self.stopped {
                return 0;
            }
            // Equal scores late in the tree occasionally count as better (Stockfish).
            let inc = (score == best
                && ply as i32 + 2 >= self.root_depth
                && (self.nodes as i32 & 14) == 0
                && (score.abs() + 1) < MATE_BOUND) as i32;
            if root {
                let n = self.nodes - nodes_before;
                self.root_nodes[m.from_to()] += n;
                // Stockfish's effort-weighted moving averages and root-sort score.
                if let Some(rs) = self.root_stats.iter_mut().find(|r| r.mv == m) {
                    rs.score = if move_count == 1 || score + inc > alpha { score } else { -INF };
                    rs.effort += n;
                    let e_prev = (rs.effort - n).max(1);
                    let w = ((32 * n * 2) / (n * 2 + 3 * e_prev)).clamp(12, 24) as i64;
                    let w_mss = w.min(16);
                    let v = score as i64;
                    let v2 = v * v.abs();
                    rs.avg = if rs.avg == -INF { score } else { ((v * w + rs.avg as i64 * (32 - w)) / 32) as i32 };
                    rs.mss = if rs.mss == MSS_NONE { v2 } else { (v2 * w_mss + rs.mss * (32 - w_mss)) / 32 };
                }
            }

            if score + inc > best {
                best = score;
                if score + inc > alpha {
                    if root && move_count > 1 && self.pv_idx == 0 {
                        self.shared.best_move_changes.0.fetch_add(1, Relaxed);
                        self.iter_unstable = true;
                    }
                    best_move = m;
                    if pv_node {
                        let n = self.pv_len[ply + 1];
                        let (a, b) = self.pv.split_at_mut(ply + 1);
                        a[ply][0] = m;
                        a[ply][1..=n].copy_from_slice(&b[0][..n]);
                        self.pv_len[ply] = n + 1;
                    }
                    if score >= beta {
                        unsafe { &mut *ssp }.cutoff_cnt += (ext < 2 || pv_node) as i32;
                        break;
                    }
                    // Having raised alpha, search the remaining moves shallower.
                    if depth > 3 && depth < 12 && score.abs() < MATE_BOUND {
                        depth -= 3;
                    }
                    alpha = score;
                }
            }
            if m != best_move && move_count as usize <= SEARCHED_CAP {
                if capture {
                    noisies[n_noisies] = m;
                    n_noisies += 1;
                } else {
                    quiets[n_quiets] = m;
                    n_quiets += 1;
                }
            }
        }

        // A fail high is averaged toward beta.
        if best >= beta && best.abs() < MATE_BOUND && alpha.abs() < MATE_BOUND {
            best = (best * depth + beta) / (depth + 1);
        }

        if move_count == 0 {
            best = if !excluded.is_none() {
                alpha
            } else if in_check {
                -MATE + ply as i32
            } else {
                0
            };
        } else if !best_move.is_none() {
            // The more moves had to be tried first, the more the best one is worth.
            let prev_stat = if ply >= 1 { unsafe { &mut *ssp.wrapping_sub(1) }.stat_score } else { 0 };
            // One ply more when the static evaluation did not foresee this score.
            let hist_depth = depth + (!in_check && static_eval != NONE && static_eval <= best) as i32;
            let mut bonus = stat_bonus(hist_depth) + 378 * (best_move == tt_move) as i32 + 38 * prev_stat / 1024;
            bonus += (bonus * (n_quiets + n_noisies) as i32).div_euclid(256);
            let malus = stat_malus(hist_depth);
            let all_threats = if best_move.is_capture_stage() || n_noisies > 0 {
                *threats.get_or_insert_with(|| self.threat_info(ply).all)
            } else {
                0
            };
            if !best_move.is_capture_stage() {
                // Killers and the countermove are Esper's own, kept on quiet cutoffs.
                if KILLERS && best >= beta {
                    let k = &mut unsafe { &mut *ssp }.killers;
                    if k[0] != best_move {
                        k[1] = k[0];
                        k[0] = best_move;
                    }
                    if ply >= 1 && unsafe { &mut *ssp.wrapping_sub(1) }.cont != NO_CONT {
                        let c = unsafe { &mut *ssp.wrapping_sub(1) }.cont;
                        self.counter[c] = best_move;
                    }
                }
                self.update_quiet(ply, &pos, best_move, bonus * 903 / 1024);
                // Earlier quiets are penalised most, later ones progressively less.
                let mut m = malus * 1168 / 1024;
                for &q in &quiets[..n_quiets] {
                    m = m * 922 / 1024;
                    self.update_quiet(ply, &pos, q, -m);
                }
            } else {
                self.update_capture(&pos, best_move, bonus * 1423 / 1024, all_threats);
            }
            // The opponent's previous quiet move was an early try and got refuted.
            if ply >= 1 {
                let prev = unsafe { &mut *ssp.wrapping_sub(1) };
                if prev.cont != NO_CONT && !prev.mv.is_capture() && prev.move_count == 1 + prev.tt_hit as i32 {
                    let prev_in_check = self.pos[ply - 1].in_check();
                    self.update_cont(ply - 1, prev_in_check, prev.cont, -malus * 704 / 1024);
                }
            }
            for &n in &noisies[..n_noisies] {
                self.update_capture(&pos, n, -malus * 1380 / 1024, all_threats);
            }
            if !pv_node {
                hist_update(&mut self.tt_move_hist, if best_move == tt_move { 948 } else { -786 }, 8192);
            }
        } else if ply >= 1 {
            // Nothing here beat alpha, so the opponent's previous move did well.
            let prev = unsafe { &mut *ssp.wrapping_sub(1) };
            if prev.cont != NO_CONT && !prev.mv.is_capture() {
                let prev_in_check = self.pos[ply - 1].in_check();
                let mut scale = -235 + (59 * depth).min(431) + 200 * (prev.move_count > 8) as i32;
                scale -= prev.stat_score / 109;
                scale += 152 * (!in_check && static_eval != NONE && best <= static_eval - 111) as i32;
                scale += 153 * (!prev_in_check && prev.static_eval != NONE && best <= -prev.static_eval - 64) as i32;
                let scaled = (148 * depth - 83).min(1217) * scale.max(0);
                self.update_cont(ply - 1, prev_in_check, prev.cont, scaled * 286 / 16384);
                hist_update(&mut self.butterfly[pos.stm ^ 1][prev.mv.from_to()], scaled * 212 / 32768, MAIN_HIST_LIMIT);
                if prev.cont / 64 & 7 != PAWN && !prev.mv.is_promo() {
                    let i = self.pawn_hist_base(&pos) + prev.cont;
                    hist_update_at(&self.hist.pawn_hist[i], scaled * 329 / 8192, PAWN_HIST_LIMIT);
                }
            } else if prev.cont != NO_CONT {
                // A capture: credit it in the capture history.
                let before = &self.pos[ply - 1];
                let to = prev.mv.to();
                let captured = if prev.mv.flag() == FLAG_EP { PAWN } else { piece_type(before.board[to]) };
                hist_update(&mut self.capture_hist[pos.board[to] as usize][to][captured | (prev.cap_att as usize) << 3], 847, CAPTURE_HIST_LIMIT);
            }
        }
        if pv_node {
            best = best.min(tb_ceiling);
        }
        // A position that fails low under a PV parent is marked as PV too.
        if best <= alpha && ply >= 1 {
            tt_pv |= unsafe { &mut *ssp.wrapping_sub(1) }.tt_pv;
            unsafe { &mut *ssp }.tt_pv = tt_pv;
        }
        if excluded.is_none() && !(root && self.pv_idx > 0) {
            let bound = if best >= beta {
                BOUND_LOWER
            } else if pv_node && !best_move.is_none() {
                BOUND_EXACT
            } else {
                BOUND_UPPER
            };
            let d = if move_count != 0 { depth } else { (depth + 6).min(MAX_PLY as i32 - 1) };
            self.tt.store(pos.tt_key(), best_move, score_to_tt(best, ply), raw_eval, d, bound, tt_pv);
        }
        // Correction history: update when the result lies on the side of the static
        // eval that the outcome (a best move or none) says it should.
        if !in_check
            && static_eval != NONE
            && !(!best_move.is_none() && best_move.is_capture())
            && (best > static_eval) == !best_move.is_none()
        {
            let k = if best_move.is_none() { 19 } else { 12 };
            let bonus = ((best - static_eval) * depth * k / 128).clamp(-SF_CORR_LIMIT / 4, SF_CORR_LIMIT / 4);
            self.update_correction_sf(ply, 1057 * bonus / 1024);
        }
        best
    }

    // -- iterative deepening ------------------------------------------------------

    fn print_info(&self, depth: i32, idx: usize, line: &Line, bound: &str) {
        if self.silent {
            return;
        }
        let ms = self.start.elapsed().as_millis().max(1) as u64;
        let nodes = self.shared.total_nodes(self.threads).max(self.nodes);
        let pv: Vec<String> = line.pv.iter().map(|&m| self.pos[0].move_to_uci(m)).collect();
        let wdl = if self.show_wdl {
            let (w, d, l) = score_to_wdl(line.score, &self.pos[0]);
            format!(" wdl {w} {d} {l}")
        } else {
            String::new()
        };
        println!(
            "info depth {} seldepth {} multipv {} score {}{}{} nodes {} nps {} hashfull {} tbhits {} time {} pv {}",
            depth,
            line.seldepth.max(1),
            idx + 1,
            score_to_uci(line.score),
            bound,
            wdl,
            nodes,
            nodes * 1000 / ms,
            self.tt.hashfull(),
            self.shared.total_tb_hits(self.threads).max(self.tb_hits),
            ms,
            pv.join(" ")
        );
    }

    /// The periodic `info depth … nodes … nps … hashfull … time …` line, with
    /// no score or PV: the iteration in progress, its node count and speed.
    #[cold]
    #[inline(never)]
    fn print_stats(&mut self, ms: u64) {
        self.stats_last = ms;
        let nodes = self.shared.total_nodes(self.threads).max(self.nodes);
        println!(
            "info depth {} seldepth {} nodes {} nps {} hashfull {} tbhits {} time {}",
            self.root_depth.max(1),
            self.seldepth.max(1),
            nodes,
            nodes * 1000 / ms.max(1),
            self.tt.hashfull(),
            self.shared.total_tb_hits(self.threads).max(self.tb_hits),
            ms
        );
    }

    /// Telemetry: what this thread is doing, where the main thread reads it.
    #[cold]
    #[inline(never)]
    fn publish_activity(&self, ply: usize, qsearch: bool) {
        let a = &self.shared.activity[self.id];
        let len = ply.min(ACT_PATH);
        for i in 0..len {
            a.path[i].store(self.ss[i].mv.0, Relaxed);
        }
        let state = ply.min(255) as u64
            | (len as u64) << 8
            | (self.root_depth.clamp(0, 255) as u64) << 16
            | (self.seldepth.min(255) as u64) << 24
            | (self.root_move_no.min(255) as u64) << 32
            | (qsearch as u64) << 40;
        a.state.store(state, Relaxed);
    }

    /// One `info string esper telemetry {json}` line (the `Telemetry` option).
    /// `kind` is "tick" for the periodic report, "iter" after an iteration.
    fn print_telemetry(&mut self, kind: &str, ms: u64) {
        use std::fmt::Write;
        self.telem_last = ms;
        let nodes = self.shared.total_nodes(self.threads).max(self.nodes);
        let mut s = String::with_capacity(1024);
        let _ = write!(
            s,
            "info string esper telemetry {{\"v\":2,\"kind\":\"{kind}\",\"t\":{ms},\"nodes\":{nodes},\"nps\":{},\"depth\":{},\"seldepth\":{},\"hashfull\":{},\"pondering\":{}",
            nodes * 1000 / ms.max(1),
            self.completed_depth,
            self.seldepth,
            self.tt.hashfull(),
            self.shared.pondering.0.load(Relaxed),
        );
        s.push_str(",\"threads\":[");
        for i in 0..self.threads {
            if i > 0 {
                s.push(',');
            }
            let d = if i == self.id { self.completed_depth as u64 } else { self.shared.depths[i].0.load(Relaxed) };
            let _ = write!(s, "{d}");
        }
        s.push(']');
        // What each thread is doing: the line it is down (its first plies),
        // its ply, iteration depth, selective depth, root move number,
        // whether it is in quiescence, and its nodes.
        s.push_str(",\"act\":[");
        for i in 0..self.threads {
            if i > 0 {
                s.push(',');
            }
            let a = &self.shared.activity[i];
            let st = a.state.load(Relaxed);
            let len = ((st >> 8) & 0xff) as usize;
            s.push_str("{\"p\":[");
            for k in 0..len.min(ACT_PATH) {
                if k > 0 {
                    s.push(',');
                }
                let m = Move(a.path[k].load(Relaxed));
                if m.is_none() {
                    s.push_str("\"0000\"");
                } else {
                    let _ = write!(s, "\"{}\"", self.pos[0].move_to_uci(m));
                }
            }
            let nodes = if i == self.id { self.nodes } else { self.shared.nodes[i].0.load(Relaxed) };
            let _ = write!(
                s,
                "],\"ply\":{},\"d\":{},\"sd\":{},\"mn\":{},\"qs\":{},\"n\":{nodes}}}",
                st & 0xff,
                (st >> 16) & 0xff,
                (st >> 24) & 0xff,
                (st >> 32) & 0xff,
                (st >> 40) & 1 == 1,
            );
        }
        s.push(']');
        if self.best_move.is_none() {
            s.push_str(",\"best\":null");
        } else {
            let _ = write!(s, ",\"best\":\"{}\"", self.pos[0].move_to_uci(self.best_move));
        }
        let mut order: Vec<usize> = (0..self.root_stats.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.root_stats[i].effort));
        let total = self.nodes.max(1) as f64;
        s.push_str(",\"root\":[");
        for (k, &i) in order.iter().take(12).enumerate() {
            let r = &self.root_stats[i];
            if k > 0 {
                s.push(',');
            }
            let score = if r.score > -INF { r.score } else { r.prev_score };
            let _ = write!(s, "{{\"m\":\"{}\",\"e\":{:.4},\"s\":", self.pos[0].move_to_uci(r.mv), r.effort as f64 / total);
            if score > -INF {
                let _ = write!(s, "\"{}\"}}", score_to_uci(score));
            } else {
                s.push_str("null}");
            }
        }
        s.push(']');
        if self.time_managed {
            let _ = write!(s, ",\"tm\":{{\"soft\":{},\"hard\":{}", self.soft_ms, self.hard_ms);
            match self.telem_tm {
                Some([target, falling, reduction, instability, effort, bmc]) => {
                    let _ = write!(
                        s,
                        ",\"target\":{target:.0},\"falling\":{falling:.3},\"reduction\":{reduction:.3},\"instability\":{instability:.3},\"effort\":{effort:.3},\"bmc\":{bmc:.2}}}"
                    );
                }
                None => s.push_str(",\"target\":null,\"falling\":null,\"reduction\":null,\"instability\":null,\"effort\":null,\"bmc\":null}"),
            }
        } else if let Some(mt) = self.movetime {
            // A fixed time a move ("go movetime"): the whole budget, known
            // from the start, with no factors scaling it.
            let _ = write!(
                s,
                ",\"tm\":{{\"soft\":{mt},\"hard\":{mt},\"target\":{mt},\"fixed\":true,\"falling\":null,\"reduction\":null,\"instability\":null,\"effort\":null,\"bmc\":null}}"
            );
        } else {
            s.push_str(",\"tm\":null");
        }
        s.push('}');
        println!("{s}");
    }

    fn root_stat(&self, m: Move) -> (i32, i64, u64) {
        self.root_stats.iter().find(|r| r.mv == m).map_or((-INF, MSS_NONE, 0), |r| (r.avg, r.mss, r.effort))
    }

    pub fn iterate(&mut self) {
        let root = self.pos[0];
        let seed_tt = self
            .tt
            .probe(root.tt_key())
            .map(|t| t.mv)
            .filter(|&m| !m.is_none() && root.is_pseudo_legal(m))
            .unwrap_or(Move::NONE);
        let mut seed_picker = Picker::new(seed_tt, false, 1);
        let mut root_moves = Vec::with_capacity(64);
        loop {
            let m = seed_picker.next(self, 0, false);
            if m.is_none() {
                break;
            }
            if root.is_legal(m) && (self.limits.searchmoves.is_empty() || self.limits.searchmoves.contains(&m)) {
                root_moves.push(m);
            }
        }
        if root_moves.is_empty() {
            return;
        }
        self.best_move = root_moves[0];
        self.root_stats = root_moves
            .iter()
            .map(|&mv| RootStat { mv, score: -INF, prev_score: -INF, effort: 0, avg: -INF, mss: MSS_NONE })
            .collect();
        self.avg_score = -INF;
        let main = self.id == 0;
        let multipv = if main { self.multipv.min(root_moves.len()).max(1) } else { 1 };
        // Only the main thread stops at a depth limit; helpers run until told to stop.
        let max_depth = if main {
            self.limits.depth.unwrap_or(MAX_PLY as i32 - 1).clamp(1, MAX_PLY as i32 - 1)
        } else {
            MAX_PLY as i32 - 1
        };
        let mut prev_lines: Vec<Move> = Vec::new();
        let mut prev_scores = vec![-INF; multipv];
        let mut last_best = Move::NONE;
        let mut last_best_depth = 0;
        let start_score = if self.prev_best_score == NONE { 0 } else { self.prev_best_score };
        let mut iter_values = [start_score; 4];
        let mut iter_idx = 0;
        let mut time_reduction = 1.0f64;
        let mut tot_changes = 0.0f64;
        let mut tm_trace = String::new();
        self.search_again = 0;
        self.fail_high_recovery = 0;

        for depth in 1..=max_depth {
            // Lazy SMP depth skipping: spread helper threads across depths instead
            // of having every helper search the exact same depth in lockstep.
            if !main && depth > 1 {
                let mut at_or_past = 0usize;
                for i in 0..self.threads {
                    if i != self.id && self.shared.depths[i].0.load(Relaxed) as i32 >= depth {
                        at_or_past += 1;
                    }
                }
                if (at_or_past >= 1 && (self.id + depth as usize) % 2 == 0)
                    || at_or_past >= (self.threads / 2).max(2)
                {
                    continue;
                }
            }
            for rs in &mut self.root_stats {
                rs.prev_score = rs.score;
            }
            if !self.shared.increase_depth.0.load(Relaxed) {
                self.search_again += 1;
            }
            self.iter_unstable = false;
            let mut lines: Vec<Line> = Vec::with_capacity(multipv);
            self.root_excluded.clear();
            for pv_idx in 0..multipv {
                self.pv_idx = pv_idx;
                self.seldepth = 0;
                self.root_depth = depth;
                // This line's move from the previous iteration leads, and its score
                // averages centre the aspiration window.
                let line_move = prev_lines.get(pv_idx).copied().unwrap_or(Move::NONE);
                self.root_move = line_move;
                let (avg, mss, _) = self.root_stat(line_move);
                let prev = prev_scores[pv_idx];
                let mate_threshold = 750 + 220000 / (depth * depth);
                self.seek_mate = SF_SEEK_MATE && prev != -INF && prev.abs() >= mate_threshold;
                let mut delta = (5 + (self.id % 8) as i64 + mss.abs() / 11172).min(2 * INF as i64) as i32;
                let mut alpha = (avg as i64 - delta as i64).max(-INF as i64) as i32;
                let mut beta = (avg as i64 + delta as i64).min(INF as i64) as i32;
                let mut fail_highs = 0;
                let mut failed_high: Option<(Move, Move)> = None;
                if pv_idx == 0 {
                    self.fail_high_recovery = (self.fail_high_recovery - 2).max(0);
                }
                let score = loop {
                    for rs in &mut self.root_stats {
                        if !self.root_excluded.contains(&rs.mv) {
                            rs.score = -INF;
                        }
                    }
                    let adjusted =
                        (depth - fail_highs - self.fail_high_recovery - 3 * (self.search_again + 1) / 4).max(1);
                    let s = self.search::<true>(0, alpha, beta, adjusted, false);
                    if self.stopped {
                        break s;
                    }
                    // Stockfish's stable sort of root moves by (score, previousScore).
                    self.root_stats
                        .sort_by(|a, b| b.score.cmp(&a.score).then_with(|| b.prev_score.cmp(&a.prev_score)));
                    let label = if s <= alpha { " upperbound" } else { " lowerbound" };
                    if s <= alpha && alpha > -INF {
                        beta = alpha;
                        alpha = (s - delta).max(-INF);
                        fail_highs = 0;
                        self.iter_unstable = true;
                        if main {
                            self.shared.stop_on_ponderhit.0.store(false, Relaxed);
                        }
                    } else if s >= beta && beta < INF {
                        alpha = (beta - delta).max(alpha);
                        beta = (s + delta).min(INF);
                        fail_highs += 1;
                        // The move that failed high leads the re-search, as Stockfish's
                        // stable sort of the root moves arranges; otherwise it has to beat
                        // the old best again, counting another best-move change each time.
                        if TM_RESEARCH_FIRST && self.pv_len[0] > 0 {
                            self.root_move = self.pv[0][0];
                        }
                        // It also becomes the move to play if the re-search is cut short
                        // (Stockfish sorts it to the front before checking for a stop).
                        if pv_idx == 0 && self.pv_len[0] > 0 {
                            failed_high = Some((self.pv[0][0], if self.pv_len[0] > 1 { self.pv[0][1] } else { Move::NONE }));
                        }
                    } else {
                        break s;
                    }
                    if main && self.start.elapsed().as_millis() > 2500 && self.pv_len[0] > 0 {
                        let line = Line { score: s, seldepth: self.seldepth, pv: self.pv[0][..self.pv_len[0]].to_vec() };
                        self.print_info(depth, pv_idx, &line, label);
                    }
                    delta += 49 * delta / 128;
                };
                if fail_highs > 0 && pv_idx == 0 {
                    self.fail_high_recovery = (fail_highs + 1) / 2 + 2;
                }
                if self.stopped {
                    // A move that was fully searched at this depth and beat the previous
                    // best is still worth playing, even though the iteration was cut short.
                    if pv_idx == 0 && self.completed_depth > 0 && self.pv_len[0] > 0 {
                        self.best_move = self.pv[0][0];
                        self.ponder_move = if self.pv_len[0] > 1 { self.pv[0][1] } else { Move::NONE };
                    } else if let Some((m, reply)) = failed_high {
                        self.best_move = m;
                        self.ponder_move = reply;
                    }
                    break;
                }
                if self.pv_len[0] == 0 {
                    break;
                }
                let pv = self.pv[0][..self.pv_len[0]].to_vec();
                self.root_excluded.push(pv[0]);
                lines.push(Line { score, seldepth: self.seldepth, pv });
            }
            self.root_excluded.clear();
            self.pv_idx = 0;
            if self.stopped || lines.len() < multipv {
                break;
            }
            lines.sort_by_key(|l| -l.score);
            // Do not forget a previously found shorter mate (Stockfish search.cpp:520-562).
            let forgotten_mate = self.completed_depth > 0
                && self.best_score.abs() >= MATE_IN_MAX
                && lines[0].score.abs() < self.best_score.abs();
            if forgotten_mate && !self.best_pv.is_empty() {
                lines[0].score = self.best_score;
                lines[0].pv = self.best_pv.clone();
            }
            prev_lines = lines.iter().map(|l| l.pv[0]).collect();
            for (i, l) in lines.iter().enumerate() {
                prev_scores[i] = l.score;
            }
            self.completed_depth = depth;
            self.shared.depths[self.id].0.store(depth as u64, Relaxed);
            self.best_move = lines[0].pv[0];
            self.ponder_move = lines[0].pv.get(1).copied().unwrap_or(Move::NONE);
            self.best_score = lines[0].score;
            self.best_pv.clear();
            self.best_pv.extend_from_slice(&lines[0].pv);
            self.best_seldepth = lines[0].seldepth;
            self.avg_score = self.root_stat(self.best_move).0;
            if self.best_move != last_best {
                last_best = self.best_move;
                last_best_depth = depth;
            }
            if !main {
                continue;
            }
            self.root_lines.clear();
            self.root_lines.extend(lines.iter().map(|l| (l.pv[0], l.score, l.pv.get(1).copied().unwrap_or(Move::NONE))));
            for (i, l) in lines.iter().enumerate() {
                self.print_info(depth, i, l, "");
            }

            // Stockfish's time management: scale the optimum time by how much the
            // score is falling, how long the best move has been stable, how often it
            // changed across all threads, and how much of the effort it took.
            let best = lines[lines.len() - 1].score;
            let pondering = self.shared.pondering.0.load(Relaxed);
            if self.time_managed
                && !self.shared.stop.0.load(Relaxed)
                && !self.shared.stop_on_ponderhit.0.load(Relaxed)
            {
                let falling_w = tune::T_TimeFalling.get() as f64 / 100.0;
                // With no earlier search to compare against (the first move of a
                // game), Stockfish's previous score is infinite, which gives the
                // largest factor: the first move gets the longest think.
                let falling = if self.prev_avg_score == NONE {
                    1.728
                } else {
                    ((11.48 + falling_w * (self.prev_avg_score - best) as f64 + 1.1 * (iter_values[iter_idx] - best) as f64)
                        / 100.0)
                        .clamp(0.576, 1.728)
                };
                time_reduction =
                    interpolate((depth - last_best_depth) as f64, 4.96, 18.79, 0.639, 1.712).clamp(0.629, 1.544);
                let reduction = (1.468 + self.prev_time_reduction) / (2.284 * time_reduction);
                tot_changes = tot_changes / 2.0 + self.shared.best_move_changes.0.swap(0, Relaxed) as f64;
                let instab_w = tune::T_TimeInstability.get() as f64 / 1000.0;
                let instability = (1.077 + instab_w * tot_changes / self.threads as f64).min(2.5);
                let effort = (self.root_stat(self.best_move).2 * 100000 / self.nodes.max(1)) as f64;
                let mut high_effort = interpolate(effort, 75800.0, 104510.0, 0.969, 0.714).clamp(0.693, 0.838);
                // Obvious-move fast exit for bullet/blitz: when one move takes >=92%
                // of root nodes and has been completely stable with non-falling eval,
                // bank the extra clock for critical middlegame positions.
                if effort >= 92000.0 && depth - last_best_depth >= 6 && tot_changes < 0.05 && falling <= 1.05 {
                    high_effort = high_effort.min(0.55);
                }
                let mut total = self.soft_ms as f64 * falling * reduction * instability * high_effort;
                if root_moves.len() == 1 {
                    // A forced move needs no thought, only a reply to ponder on.
                    total = total.min((self.soft_ms as f64 * 0.1).clamp(1.0, 100.0));
                }
                if !SF_TIME_MANAGEMENT {
                    self.soft_deadline = (1.15 * total).min(self.hard_ms as f64) as u64;
                }
                tm_trace = format!(
                    "depth {depth} falling {falling:.2} reduction {reduction:.2} instability {instability:.2} effort {:.0}k/{high_effort:.2} total {total:.0}",
                    effort / 1000.0
                );
                self.telem_tm = Some([total, falling, reduction, instability, high_effort, tot_changes]);
                let elapsed = self.start.elapsed().as_millis() as f64;
                // The next pass costs about as much as everything so far, so one
                // begun late overruns the budget: start it only with room to finish.
                let stop_limit = if SF_TIME_MANAGEMENT { total * (NEXT_PASS_ROOM + (1.0 - NEXT_PASS_ROOM) * self.tm_relax) } else if self.iter_unstable { total } else { total * 0.65 };
                let forced_done = root_moves.len() == 1 && !pondering && (!self.limits.ponder_option || depth >= 6);
                let proven_mate = lines[multipv - 1].score >= MATE_IN_MAX
                    && depth >= (MATE - lines[multipv - 1].score) + 4;
                if forced_done
                    || proven_mate
                    || elapsed > stop_limit.min(self.hard_ms as f64)
                    || lines[multipv - 1].score >= MATE - 3
                    || lines[0].score == -(MATE - 2)
                {
                    if pondering {
                        self.shared.stop_on_ponderhit.0.store(true, Relaxed);
                    } else {
                        break;
                    }
                } else {
                    self.shared.increase_depth.0.store(pondering || elapsed <= total * 0.5, Relaxed);
                }
            }
            if self.shared.telemetry.0.load(Relaxed) && !self.silent {
                let ms = self.start.elapsed().as_millis() as u64;
                self.print_telemetry("iter", ms);
            }
            iter_values[iter_idx] = best;
            iter_idx = (iter_idx + 1) & 3;
            if let Some(n) = self.limits.nodes {
                if self.shared.total_nodes(self.threads) >= n {
                    break;
                }
            }
        }
        if main && self.time_managed && debug_time() {
            eprintln!(
                "time: optimum {} maximum {} used {} | {}",
                self.soft_ms,
                self.hard_ms,
                self.start.elapsed().as_millis(),
                tm_trace
            );
        }
        if main {
            self.prev_time_reduction = time_reduction;
        }
        self.shared.nodes[self.id].0.store(self.nodes, Relaxed);
        self.shared.tb_hits[self.id].0.store(self.tb_hits, Relaxed);
    }
}

#[derive(Clone)]
struct ThreadResult {
    completed_depth: i32,
    best_score: i32,
    avg_score: i32,
    best_seldepth: usize,
    best_pv: Vec<Move>,
}

impl ThreadResult {
    fn from_searcher(s: &Searcher) -> Self {
        ThreadResult {
            completed_depth: s.completed_depth,
            best_score: s.best_score,
            avg_score: s.avg_score,
            best_seldepth: s.best_seldepth,
            best_pv: s.best_pv.clone(),
        }
    }
}

/// Pick the thread whose result to play (Stockfish's get_best_thread). Every
/// thread votes for its best move weighted by `(score - min_score + 14) * depth`;
/// the move with the most votes wins (ties to the longer PV). A thread with a
/// proven result is preferred, the more decisive the better.
fn best_thread(results: &[ThreadResult]) -> usize {
    let valid = |r: &ThreadResult| r.completed_depth > 0 && !r.best_pv.is_empty();
    if !valid(&results[0]) {
        return 0;
    }
    let min_score = results.iter().filter(|r| valid(r)).map(|r| r.best_score).min().unwrap_or(0);
    let vote_for = |mv: Move| -> i64 {
        let mut total = 0i64;
        for r in results.iter().filter(|r| valid(r)) {
            if r.best_pv[0] == mv {
                total += (r.best_score - min_score + 14) as i64 * r.completed_depth as i64;
            }
        }
        total
    };
    let decisive = |s: i32| s.abs() >= MATE_BOUND;
    let mut best = 0;
    let mut best_votes = vote_for(results[0].best_pv[0]);
    for (i, r) in results.iter().enumerate().skip(1) {
        if !valid(r) {
            continue;
        }
        let b = &results[best];
        let vr = vote_for(r.best_pv[0]);
        let better = if decisive(b.best_score) {
            decisive(r.best_score) && r.best_score.abs() > b.best_score.abs()
        } else {
            decisive(r.best_score)
                || (r.best_score > -MATE_BOUND && (vr > best_votes || (vr == best_votes && r.best_pv.len() > b.best_pv.len())))
        };
        if better {
            best = i;
            best_votes = vr;
        }
    }
    best
}

enum WorkerJob {
    Idle,
    Search {
        pos: Position,
        keys: Arc<[u64]>,
        limits: Limits,
        overhead: u64,
        tb: TbConfig,
        show_wdl: bool,
        contempt: i32,
    },
    Clear,
    ClearTT(Arc<TT>),
    Quit,
}

struct WorkerState {
    gen: u64,
    job: WorkerJob,
    done: bool,
    result: Option<ThreadResult>,
}

struct WorkerHandle {
    state: Arc<(Mutex<WorkerState>, Condvar)>,
    done_flag: Arc<PaddedAtomicBool>,
    join: Option<JoinHandle<()>>,
}

/// Persistent worker pool: helper threads stay parked between searches and
/// allocate their own `Searcher` inside their own thread (first-touch locality).
pub struct ThreadPool {
    pub main: Box<Searcher>,
    helpers: Vec<WorkerHandle>,
    threads: usize,
    main_local_threads: usize,
}

impl ThreadPool {
    pub fn new(threads: usize, net: Arc<Network>, tt: Arc<TT>, shared: Arc<Shared>) -> ThreadPool {
        let numa = crate::mem::numa_nodes();
        let num_nodes = numa.len().max(1);
        // Count how many search threads belong to each NUMA node.
        let mut node_counts = vec![0usize; num_nodes];
        for id in 0..threads {
            node_counts[id % num_nodes] += 1;
        }
        // Allocate one SharedHist per NUMA node when SHARED_HISTORY is on.
        let node_hists: Vec<Arc<SharedHist>> = if SHARED_HISTORY {
            node_counts.iter().map(|&c| Arc::new(SharedHist::new(c.max(1)))).collect()
        } else {
            Vec::new()
        };
        let thread_hist = |id: usize| {
            if SHARED_HISTORY {
                node_hists[id % num_nodes].clone()
            } else {
                Arc::new(SharedHist::new(1))
            }
        };
        if num_nodes > 1 {
            crate::mem::pin_to_cpus(&numa[0]);
        }
        let main = Searcher::new(0, threads, net.clone(), tt.clone(), shared.clone(), thread_hist(0));
        let main_local_threads = node_counts[0].max(1);
        let mut helpers = Vec::with_capacity(threads.saturating_sub(1));
        for id in 1..threads {
            let state = Arc::new((
                Mutex::new(WorkerState { gen: 0, job: WorkerJob::Idle, done: true, result: None }),
                Condvar::new(),
            ));
            let done_flag = Arc::new(PaddedAtomicBool(AtomicBool::new(true)));
            let st = state.clone();
            let df = done_flag.clone();
            let net = net.clone();
            let tt = tt.clone();
            let shared = shared.clone();
            let hist = thread_hist(id);
            let node_idx = id % num_nodes;
            let local_id = id / num_nodes;
            let local_threads = node_counts[node_idx].max(1);
            let pin_cpus = if num_nodes > 1 { numa[node_idx].clone() } else { Vec::new() };
            let join = std::thread::Builder::new()
                .stack_size(16 * 1024 * 1024)
                .spawn(move || {
                    if !pin_cpus.is_empty() {
                        crate::mem::pin_to_cpus(&pin_cpus);
                    }
                    let mut searcher = Searcher::new(id, threads, net, tt, shared, hist);
                    let mut last_gen = 0;
                    loop {
                        let job = {
                            let (lock, cv) = &*st;
                            let mut guard = lock.lock().unwrap();
                            while guard.gen == last_gen {
                                guard = cv.wait(guard).unwrap();
                            }
                            last_gen = guard.gen;
                            std::mem::replace(&mut guard.job, WorkerJob::Idle)
                        };
                        let result = match job {
                            WorkerJob::Idle => None,
                            WorkerJob::Search { pos, keys, limits, overhead, tb, show_wdl, contempt } => {
                                searcher.prepare(&pos, &keys, &limits, 1, overhead, tb);
                                searcher.silent = true;
                                searcher.show_wdl = show_wdl;
                                searcher.contempt = contempt;
                                searcher.iterate();
                                Some(ThreadResult::from_searcher(&searcher))
                            }
                            WorkerJob::Clear => {
                                if SHARED_HISTORY {
                                    searcher.clear_slice(local_id, local_threads);
                                } else {
                                    searcher.clear_slice(0, 1);
                                }
                                None
                            }
                            WorkerJob::ClearTT(tt) => {
                                let len = tt.len();
                                let start = id * len / threads;
                                let end = (id + 1) * len / threads;
                                tt.clear_range(start, end);
                                None
                            }
                            WorkerJob::Quit => break,
                        };
                        let (lock, cv) = &*st;
                        let mut guard = lock.lock().unwrap();
                        guard.result = result;
                        guard.done = true;
                        df.0.store(true, std::sync::atomic::Ordering::Release);
                        cv.notify_all();
                    }
                })
                .expect("failed to spawn search worker thread");
            helpers.push(WorkerHandle { state, done_flag, join: Some(join) });
        }
        ThreadPool { main, helpers, threads, main_local_threads }
    }

    fn dispatch(&self, mut make_job: impl FnMut(usize) -> WorkerJob) {
        for (idx, h) in self.helpers.iter().enumerate() {
            h.done_flag.0.store(false, Relaxed);
            let (lock, cv) = &*h.state;
            let mut guard = lock.lock().unwrap();
            guard.gen += 1;
            guard.done = false;
            guard.result = None;
            guard.job = make_job(idx + 1);
            cv.notify_all();
        }
    }

    fn wait_helpers(&self) -> Vec<ThreadResult> {
        let mut results = Vec::with_capacity(self.helpers.len());
        for h in &self.helpers {
            for _ in 0..64 {
                if h.done_flag.0.load(std::sync::atomic::Ordering::Acquire) {
                    break;
                }
                std::hint::spin_loop();
            }
            let (lock, cv) = &*h.state;
            let mut guard = lock.lock().unwrap();
            while !guard.done {
                guard = cv.wait(guard).unwrap();
            }
            if let Some(r) = guard.result.take() {
                results.push(r);
            }
        }
        results
    }

    pub fn clear(&mut self) {
        self.dispatch(|_| WorkerJob::Clear);
        self.main.clear_slice(0, if SHARED_HISTORY { self.main_local_threads } else { 1 });
        let _ = self.wait_helpers();
    }

    pub fn clear_tt(&self, tt: &Arc<TT>) {
        self.dispatch(|_| WorkerJob::ClearTT(tt.clone()));
        let len = tt.len();
        tt.clear_range(0, len / self.threads);
        let _ = self.wait_helpers();
        tt.reset_gen();
    }

    /// Run a search on all threads; returns (best move, ponder move, total nodes).
    pub fn run(
        &mut self,
        pos: &Position,
        keys: &[u64],
        limits: &Limits,
        multipv: usize,
        overhead: u64,
        tb: TbConfig,
        silent: bool,
        show_wdl: bool,
        contempt: i32,
        shared: &Arc<Shared>,
    ) -> (Move, Move, u64) {
        for n in shared.nodes[..self.threads]
            .iter()
            .chain(&shared.tb_hits[..self.threads])
            .chain(&shared.depths[..self.threads])
        {
            n.0.store(0, Relaxed);
        }
        shared.best_move_changes.0.store(0, Relaxed);
        self.main.tt.new_search();
        self.main.prepare(pos, keys, limits, multipv, overhead, tb);
        self.main.silent = silent;
        self.main.show_wdl = show_wdl;
        self.main.contempt = contempt;

        shared.increase_depth.0.store(true, Relaxed);
        shared.stop_on_ponderhit.0.store(false, Relaxed);
        let shared_keys: Arc<[u64]> = Arc::from(keys);
        self.dispatch(|_| WorkerJob::Search {
            pos: *pos,
            keys: shared_keys.clone(),
            limits: limits.clone(),
            overhead,
            tb,
            show_wdl,
            contempt,
        });

        self.main.iterate();
        while (shared.pondering.0.load(Relaxed) || self.main.limits.infinite) && !shared.stop.0.load(Relaxed) {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        shared.stop.0.store(true, Relaxed);

        let helper_results = self.wait_helpers();
        let nodes = shared.total_nodes(self.threads);

        let mut results = Vec::with_capacity(1 + helper_results.len());
        results.push(ThreadResult::from_searcher(&self.main));
        results.extend(helper_results);

        // Stockfish only votes when no depth limit was given.
        let best = if self.main.limits.depth.is_some() || multipv > 1 { 0 } else { best_thread(&results) };
        let r = results[best].clone();
        // The next move's time management starts from the chosen thread's result.
        if r.completed_depth > 0 {
            self.main.prev_best_score = r.best_score;
            self.main.prev_avg_score = if r.avg_score == -INF { NONE } else { r.avg_score };
        }
        if best != 0 {
            self.main.best_move = r.best_pv[0];
            self.main.ponder_move = r.best_pv.get(1).copied().unwrap_or(Move::NONE);
            self.main.best_score = r.best_score;
            self.main.completed_depth = r.completed_depth;
            if !silent {
                let line = Line { score: r.best_score, seldepth: r.best_seldepth, pv: r.best_pv.clone() };
                self.main.print_info(r.completed_depth, 0, &line, "");
            }
        }
        // Without a reply in the PV, take one from the hash table (Stockfish).
        if self.main.ponder_move.is_none() && !self.main.best_move.is_none() {
            let next = self.main.pos[0].make(self.main.best_move);
            if let Some(t) = self.main.tt.probe(next.tt_key()) {
                if !t.mv.is_none() && next.is_pseudo_legal(t.mv) && next.is_legal(t.mv) {
                    self.main.ponder_move = t.mv;
                }
            }
        }
        (self.main.best_move, self.main.ponder_move, nodes)
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.dispatch(|_| WorkerJob::Quit);
        for h in &mut self.helpers {
            if let Some(j) = h.join.take() {
                let _ = j.join();
            }
        }
    }
}
