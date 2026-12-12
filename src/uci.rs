//! UCI protocol front end.

use crate::book::{self, Book};
use crate::exp::Experience;
use crate::movegen::{legal_moves, parse_move, parse_san, perft, to_san};
use crate::nnue::{Network, NnueState, DEFAULT_NET_NAME, STOCKFISH_NET_NAME};
use crate::position::*;
use crate::prep::{self, Prep};
use crate::search::{self, Limits, Shared, ThreadPool};
use crate::strength::{self, Strength};
use crate::tb::{self, TbConfig};
use crate::tt::{BOUND_EXACT, TT};
use std::io::BufRead;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use crate::clock::Instant;

const NAME: &str = concat!("Esper ", env!("CARGO_PKG_VERSION"));
/// The "Win at Chess" tactical test suite (300 positions).
const WAC_EPD: &str = include_str!("../suites/wac.epd");
const SEARCH_STACK: usize = 16 * 1024 * 1024;
const BENCH_FENS: [&str; 12] = [
    START_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r1bq1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
    "2rq1rk1/pb1n1ppp/1p2pn2/2pp4/2PP4/1PN1PN2/PB2BPPP/2RQ1RK1 w - - 0 12",
    "8/8/1p1k4/1P1p2p1/3P2P1/3K4/8/8 w - - 0 1",
    "3r2k1/pp3ppp/2n1b3/2p1P3/2P2B2/1P3N1P/P4PP1/3R2K1 b - - 0 22",
    "r2q1rk1/1b2bppp/p2p1n2/1pn1p3/4P3/1BP2N1P/PP1N1PP1/R1BQR1K1 w - - 2 14",
    "6k1/5p2/6p1/8/7p/8/6PP/6K1 b - - 0 1",
    "4rrk1/pp1n1pp1/q5p1/P1pP4/2n3P1/7P/1P3PB1/R1BQ1RK1 w - - 3 22",
];

/// How many recent moves the lag estimate looks at, how many it needs before
/// it says anything, how many moves at the start of a game it ignores, and how
/// many times the median a single move may count for.
const LAG_SAMPLES: usize = 15;
const LAG_SPIKE_CAP: f64 = 3.0;
const LAG_MIN_SAMPLES: usize = 3;
const LAG_SKIP_MOVES: u32 = 3;

/// Learns how much clock time each move costs beyond the engine's own thinking:
/// GUI and pipe delays, and above all network lag when playing on a server.
///
/// Every `go` reports our clock. Comparing it with the previous report, less the
/// time the last search took, plus the increment, gives what the move really
/// cost. The estimate is a mean of the last `LAG_SAMPLES` moves with outliers
/// cut down to a multiple of their median, so that sustained lag is learned
/// within a few moves while a single slow move is not: a server's opening moves can each cost over a second, and an average
/// that took those at face value planned with 300-800 ms a move for a whole
/// 30 s game, leaving the search 1 ms. The estimate replaces `Move Overhead`
/// whenever it is the larger of the two.
#[derive(Default)]
struct LagMeter {
    /// What the most recent moves cost, in milliseconds, oldest first.
    samples: std::collections::VecDeque<f64>,
    /// The search in progress: our clock when it was started, our increment,
    /// our colour, when our clock began to run (`None` while pondering), and
    /// whether that clock is one the GUI showed (not one we worked out).
    pending: Option<(u64, u64, usize, Option<Instant>, bool)>,
    /// After our last move: the clock we should be shown next if moving cost
    /// nothing, our colour, what the search spent, and whether that clock can
    /// be compared with the next one shown to measure lag.
    expected: Option<(i64, usize, i64, bool)>,
    /// A stale ponder clock has been reported in an `info string`.
    stale_noted: bool,
    /// The last value reported in an `info string`.
    reported: u64,
    /// What the opponent's recent moves cost their clock, oldest first.
    opp_samples: std::collections::VecDeque<f64>,
    /// The opponent's clock as last shown, and how many moves they had made.
    opp_last: Option<(u64, u32)>,
}

impl LagMeter {
    /// A `go` shows the opponent's clock after their `moves` moves. With no
    /// increment, the clock they lost since the last `go` per move made is
    /// their pace.
    fn on_opp_clock(&mut self, moves: u32, time: u64, inc: u64) {
        if let Some((last, last_moves)) = self.opp_last {
            let n = moves.wrapping_sub(last_moves);
            if inc == 0 && (1..=4).contains(&n) && time <= last {
                if self.opp_samples.len() == LAG_SAMPLES {
                    self.opp_samples.pop_front();
                }
                self.opp_samples.push_back((last - time) as f64 / n as f64);
            }
            if n == 0 && time == last {
                return;
            }
        }
        self.opp_last = Some((time, moves));
    }

    /// The opponent's pace: the mean of their recent moves, each counted as at
    /// most `LAG_SPIKE_CAP` times the median.
    fn opp_pace(&self) -> Option<u64> {
        (self.opp_samples.len() >= LAG_MIN_SAMPLES).then(|| capped_mean(&self.opp_samples) as u64)
    }

    /// A search for `side` starts with `time` on its clock.
    /// `fullmove` is the game's move number. Returns the clock to plan with.
    ///
    /// Some GUIs (lichess-bot among them) send `go ponder` with our clock as it
    /// was before our last move, since the server has not confirmed the move
    /// yet: the clock is higher than the one we must have, by about what the
    /// last search spent. After `ponderhit` the search would plan with time it
    /// does not have, and the next comparison would count the previous
    /// search's time as lag. Such a clock is taken less what the last search
    /// spent, and no lag is measured from it.
    fn on_go(&mut self, side: usize, fullmove: u32, time: u64, inc: u64, started: Option<Instant>) -> u64 {
        let mut clock = time;
        let mut shown = true;
        if let Some((expected, s, spent, comparable)) = self.expected.take() {
            let lag = expected - time as i64;
            if s == side && started.is_none() && lag < -20 && -lag <= spent + 50 {
                clock = (time as i64 - spent).max(1) as u64;
                shown = false;
                if !self.stale_noted {
                    self.stale_noted = true;
                    println!(
                        "info string go ponder shows our clock before our last move ({} ms over): planning with {clock} ms",
                        -lag
                    );
                }
            }
            // A clock well above the expected one is a new game or a clock
            // that was not running (a server's first moves): no information.
            // Nor do the first moves of a game tell what the later ones cost:
            // the game is still being set up on both ends.
            else if comparable && s == side && fullmove > LAG_SKIP_MOVES + 1 && (-20..=10_000).contains(&lag) {
                if self.samples.len() == LAG_SAMPLES {
                    self.samples.pop_front();
                }
                self.samples.push_back(lag.max(0) as f64);
            }
        }
        self.pending = Some((clock, inc, side, started, shown));
        clock
    }

    fn on_ponderhit(&mut self) {
        if let Some(p) = self.pending.as_mut() {
            p.3.get_or_insert_with(Instant::now);
        }
    }

    /// The search's move went out.
    fn on_bestmove(&mut self) {
        // A ponder search that was stopped never had our clock running.
        if let Some((time, inc, side, Some(started), shown)) = self.pending.take() {
            let spent = started.elapsed().as_millis() as i64;
            self.expected = Some((time as i64 - spent + inc as i64, side, spent, shown));
        }
    }

    fn reset(&mut self) {
        self.pending = None;
        self.expected = None;
        self.opp_samples.clear();
        self.opp_last = None;
    }

    /// Learned cost per move in milliseconds: the mean of the recent moves,
    /// each counted as at most `LAG_SPIKE_CAP` times their median, and nothing
    /// until there are enough of them. A spike thus counts for something (the
    /// reserve has to pay for those too) without setting the pace.
    fn estimate(&self) -> f64 {
        if self.samples.len() < LAG_MIN_SAMPLES {
            return 0.0;
        }
        capped_mean(&self.samples)
    }

    /// The overhead to plan with, given the `Move Overhead` option.
    fn overhead(&self, option: u64) -> u64 {
        // A quarter on top: lag varies from move to move.
        option.max((self.estimate() * 1.25) as u64).min(5000)
    }
}

/// The mean of `samples`, each counted as at most `LAG_SPIKE_CAP` times their median.
fn capped_mean(samples: &std::collections::VecDeque<f64>) -> f64 {
    let mut v: Vec<f64> = samples.iter().copied().collect();
    v.sort_by(f64::total_cmp);
    let mid = v.len() / 2;
    let median = if v.len() % 2 == 1 { v[mid] } else { (v[mid - 1] + v[mid]) / 2.0 };
    let cap = LAG_SPIKE_CAP * median;
    v.iter().map(|&x| x.min(cap)).sum::<f64>() / v.len() as f64
}

struct SearchTask {
    lag: Arc<Mutex<LagMeter>>,
    pool: ThreadPool,
    pos: Position,
    keys: Vec<u64>,
    limits: Limits,
    multipv: usize,
    overhead: u64,
    tb_cfg: TbConfig,
    show_wdl: bool,
    contempt: i32,
    exp: Arc<Mutex<Experience>>,
    exp_file: String,
    exp_write: bool,
    silent: bool,
    shared: Arc<Shared>,
    /// A book move (and its book reply) to play if a short search does not refute it,
    /// and its telemetry line ("" with `Telemetry` off).
    book: Option<(Move, Option<Move>, String)>,
    /// Set by `stop`: skip what is left of the book check.
    cancel: Arc<AtomicBool>,
    /// Play below full strength (`UCI_LimitStrength`).
    strength: Option<Strength>,
}

/// Where a book move came from, for telemetry: "prep" (the engine's own
/// preparation), "sharp" (the decisive-openings overlay of the embedded book)
/// or "book", and the book's name as a player would know it.
struct BookFrom {
    source: &'static str,
    name: String,
}

impl BookFrom {
    fn new(source: &'static str, name: &str) -> BookFrom {
        let name = if name == book::EMBEDDED_NAME {
            "Esper book".to_string()
        } else {
            // A file: its name, without the folders or the extension.
            let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
            file.strip_suffix(".bin").unwrap_or(file).to_string()
        };
        BookFrom { source, name }
    }
}

/// A book move is dropped when a short search scores it this much (centipawns)
/// below the move the search prefers.
const BOOK_CHECK_MARGIN: i32 = 50;

/// How long each of the two book-check searches may take.
fn book_check_ms(limits: &Limits, stm: usize) -> u64 {
    match (limits.time[stm], limits.movetime) {
        (Some(t), _) => ((t + 40 * limits.inc[stm]) / 250).clamp(20, 1500).min(t / 20).max(1),
        (None, Some(mt)) => (mt / 4).max(1),
        _ => 300,
    }
}

enum CoordCmd {
    Run(Box<SearchTask>),
    Quit,
}

struct CoordState {
    cmd: Option<CoordCmd>,
    result: Option<ThreadPool>,
    busy: bool,
}

pub struct Engine {
    net: Arc<Network>,
    tt: Arc<TT>,
    shared: Arc<Shared>,
    pool: Option<ThreadPool>,
    coord: Arc<(Mutex<CoordState>, Condvar)>,
    coord_thread: Option<JoinHandle<()>>,
    /// The WebAssembly build has no threads: the search runs inside `go`.
    #[cfg(target_arch = "wasm32")]
    inline: Box<dyn FnMut()>,
    pos: Position,
    keys: Vec<u64>,
    threads: usize,
    /// Thread count given on the command line; advertised as the UCI default.
    default_threads: usize,
    multipv: usize,
    overhead: u64,
    /// `Move Overhead` is raised to the measured cost of a move when that is higher.
    auto_overhead: bool,
    lag: Arc<Mutex<LagMeter>>,
    show_wdl: bool,
    contempt: i32,
    dynamic_contempt: bool,
    /// Our rating less the opponent's (`UCI_RatingAdv`); 0 when unknown.
    rating_adv: i32,
    /// Our own rating (`Rating`) and the opponent's (from `UCI_Opponent`,
    /// which is all that lichess-bot sends); 0 when unknown.
    own_rating: i32,
    opp_rating: i32,
    /// The opponent's name from `UCI_Opponent`, lower case; empty if unknown.
    opp_name: String,
    /// Derive contempt from `rating_adv` (`Rating Contempt`).
    rating_contempt: bool,
    exp: Arc<Mutex<Experience>>,
    exp_file: String,
    exp_write: bool,
    tb: TbConfig,
    /// Play from the opening book (`OwnBook`); off by default.
    own_book: bool,
    book_file: String,
    /// Loaded on first use, so an engine without OwnBook never touches it.
    book: Option<Book>,
    /// Always play the most heavily weighted book move instead of a weighted draw.
    book_best: bool,
    /// Weighted draws skip moves under this percentage of the heaviest one.
    book_min_weight: u32,
    /// Last move number played from the book; 0 means no limit.
    book_depth: u32,
    /// Check each book move with a short search before playing it.
    book_check: bool,
    /// Look a position up in the decisive-openings overlay before the book (`BookSharp`).
    book_sharp: bool,
    /// The overlay's own choices are only played against an opponent rated at
    /// least this much below us (`BookSharpAdv`; 0 plays them against anyone).
    book_sharp_adv: i32,
    sharp: Option<Book>,
    /// The engine's own preparation (`PrepFile`, written by `prepare`): looked
    /// up before the overlay and the book. Loaded on first use.
    prep_file: String,
    /// Where the opponents' preparation files are (`PrepDir`): NAME.bin each.
    prep_dir: String,
    prep: Option<Book>,
    prep_loaded: bool,
    /// The limits of a `go ponder` on a book position: nothing is searched
    /// then, and `ponderhit` answers from the book.
    ponder_book: Option<Limits>,
    cancel: Arc<AtomicBool>,
    /// The `Ponder` option (time management plans a little more when it is on).
    ponder_opt: bool,
    /// `UCI_LimitStrength`: play at about `elo` instead of full strength.
    limit_strength: bool,
    /// `UCI_Elo`.
    elo: i32,
    /// Hidden `Strength Override` option ("depth noise"), for calibration.
    strength_override: Option<Strength>,
}

pub fn load_default_network() -> Result<Network, String> {
    load_named_network(Network::embedded(), DEFAULT_NET_NAME)
}

/// Stockfish's network (`EvalFile <stockfish>`), which is never embedded.
pub fn load_stockfish_network() -> Result<Network, String> {
    load_named_network(None, STOCKFISH_NET_NAME)
}

/// `embedded` if this build has it, else the file `name` from the working
/// directory or beside the executable.
fn load_named_network(embedded: Option<Result<Network, String>>, name: &str) -> Result<Network, String> {
    if let Some(net) = embedded {
        return net;
    }
    let mut candidates = vec![std::path::PathBuf::from(name)];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(name));
        }
    }
    for c in &candidates {
        if c.exists() {
            return Network::from_file(&c.to_string_lossy());
        }
    }
    Err(format!("network file {name} not found; put it next to the executable or in the working directory"))
}

/// An opponent's name as a file name: lower case, nothing but letters, digits, `-` and `_`.
fn prep_name(name: &str) -> Option<String> {
    let n = name.to_ascii_lowercase();
    (!n.is_empty() && n != "none" && n.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')).then_some(n)
}

/// The file `name` in the working directory or beside the executable.
fn find_file(name: &str) -> Option<String> {
    let mut candidates = vec![std::path::PathBuf::from(name)];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(name));
        }
    }
    candidates.iter().find(|c| c.is_file()).map(|c| c.to_string_lossy().into_owned())
}

impl Engine {
    pub fn new(net: Network) -> Engine {
        crate::tune::apply_profile(net.profile());
        let net = Arc::new(net);
        let tt = Arc::new(TT::new(16));
        let shared = Arc::new(Shared::new());
        let pos = Position::startpos();
        let coord = Arc::new((Mutex::new(CoordState { cmd: None, result: None, busy: false }), Condvar::new()));
        let coord_bg = coord.clone();
        // Carries out the searches it is sent, one at a time.
        let coordinate = {
            move || loop {
                let cmd = {
                    let (lock, cv) = &*coord_bg;
                    let mut guard = lock.lock().unwrap();
                    while guard.cmd.is_none() {
                        // Without threads this is called for each search, not left running.
                        if cfg!(target_arch = "wasm32") {
                            return;
                        }
                        guard = cv.wait(guard).unwrap();
                    }
                    guard.cmd.take().unwrap()
                };
                match cmd {
                    CoordCmd::Quit => break,
                    CoordCmd::Run(task) => {
                        let SearchTask {
                            lag,
                            mut pool,
                            pos,
                            keys,
                            mut limits,
                            multipv,
                            overhead,
                            tb_cfg,
                            show_wdl,
                            contempt,
                            exp,
                            exp_file,
                            exp_write,
                            silent,
                            shared,
                            book,
                            cancel,
                            strength,
                        } = *task;
                        // A book move is played only if a short search finds nothing
                        // clearly better: books built from game statistics hold blunders.
                        let mut book_played = false;
                        if let Some((bm, bp, telem)) = book {
                            let ms = book_check_ms(&limits, pos.stm);
                            let mut probe = Limits { movetime: Some(ms), ..Limits::default() };
                            let (best, ..) =
                                pool.run(&pos, &keys, &probe, 1, 0, tb_cfg, true, show_wdl, contempt, &shared);
                            let top = pool.main.best_score;
                            let mut keep = best == bm || cancel.load(Relaxed);
                            if !keep {
                                shared.stop.0.store(false, Relaxed);
                                probe.searchmoves = vec![bm];
                                pool.run(&pos, &keys, &probe, 1, 0, tb_cfg, true, show_wdl, contempt, &shared);
                                let gap = (top - pool.main.best_score) * 100 / search::NORMALIZE_PAWN;
                                keep = gap <= BOOK_CHECK_MARGIN || cancel.load(Relaxed);
                                if !keep {
                                    println!(
                                        "info string book move {} rejected: {} is {} cp better",
                                        to_san(&pos, bm),
                                        to_san(&pos, best),
                                        gap
                                    );
                                }
                            }
                            if keep {
                                if !telem.is_empty() {
                                    println!("{telem}");
                                }
                                println!("info string book move {}", to_san(&pos, bm));
                                match bp {
                                    Some(p) => println!("bestmove {} ponder {}", pos.move_to_uci(bm), pos.move_to_uci(p)),
                                    None => println!("bestmove {}", pos.move_to_uci(bm)),
                                }
                                lag.lock().unwrap().on_bestmove();
                                book_played = true;
                            } else {
                                shared.stop.0.store(false, Relaxed);
                            }
                        }
                        // A weakened engine works its endgames out for itself.
                        let strength = strength.filter(|_| !silent);
                        let mut root_tb = if !book_played
                            && !silent
                            && multipv == 1
                            && limits.searchmoves.is_empty()
                            && strength.is_none()
                        {
                            tb::probe_root(&pos, &tb_cfg)
                        } else {
                            None
                        };
                        if let Some(r) = &root_tb {
                            if tb::outcome(r.wdl, &tb_cfg) == 0 && r.keeping.len() > 1 {
                                limits.searchmoves = r.keeping.clone();
                                root_tb = None;
                            }
                        }
                        let hold = limits.infinite;
                        if book_played {
                        } else if let Some(r) = root_tb {
                            let outcome = tb::outcome(r.wdl, &tb_cfg);
                            let score = match outcome {
                                1 => search::TB_CP - r.dtz as i32,
                                -1 => -search::TB_CP + r.dtz as i32,
                                _ => 0,
                            };
                            let wdl_str = if show_wdl {
                                match outcome {
                                    1 => " wdl 1000 0 0",
                                    -1 => " wdl 0 0 1000",
                                    _ => " wdl 0 1000 0",
                                }
                            } else {
                                ""
                            };
                            println!(
                                "info depth 1 seldepth 1 multipv 1 score cp {score}{wdl_str} nodes 0 nps 0 tbhits 1 time 0 pv {}",
                                pos.move_to_uci(r.mv)
                            );
                            while (shared.pondering.0.load(Relaxed) || hold) && !shared.stop.0.load(Relaxed) {
                                std::thread::sleep(std::time::Duration::from_millis(1));
                            }
                            println!("bestmove {}", pos.move_to_uci(r.mv));
                            lag.lock().unwrap().on_bestmove();
                        } else {
                            if !silent {
                                if let Some(entry) = exp.lock().unwrap().probe(pos.key) {
                                    if entry.depth >= 8 && pos.is_pseudo_legal(entry.mv) {
                                        pool.main.tt.store(
                                            pos.tt_key(),
                                            entry.mv,
                                            entry.score as i32,
                                            search::NONE,
                                            entry.depth as i32,
                                            BOUND_EXACT,
                                            true,
                                        );
                                    }
                                }
                            }
                            if let Some(st) = &strength {
                                let depth = st.search_depth();
                                limits.depth = Some(limits.depth.map_or(depth, |d| d.min(depth)));
                            }
                            let (mut best, mut ponder, nodes) = pool.run(
                                &pos,
                                &keys,
                                &limits,
                                strength.map_or(multipv, |st| st.multipv()),
                                overhead,
                                tb_cfg,
                                silent || strength.is_some(),
                                show_wdl,
                                contempt,
                                &shared,
                            );
                            if let Some(st) = &strength {
                                // The search ran silently: its lines are the engine's
                                // private view. Report only the move it settles on.
                                let lines = &pool.main.root_lines;
                                if !lines.is_empty() {
                                    let (mv, score, reply) = lines[st.pick(lines)];
                                    (best, ponder) = (mv, reply);
                                    let ms = limits.received.map_or(0, |t| t.elapsed().as_millis() as u64);
                                    let reply =
                                        if reply.is_none() { String::new() } else { format!(" {}", pos.move_to_uci(reply)) };
                                    println!(
                                        "info depth {} score {} nodes {nodes} time {ms} pv {}{reply}",
                                        pool.main.completed_depth,
                                        search::score_to_uci(score),
                                        pos.move_to_uci(mv)
                                    );
                                }
                            }
                            if !silent {
                                if best.is_none() {
                                    println!(
                                        "info depth 0 score {}",
                                        if pool.main.in_check_root() { "mate 0" } else { "cp 0" }
                                    );
                                    println!("bestmove 0000");
                                } else if ponder.is_none() {
                                    println!("bestmove {}", pos.move_to_uci(best));
                                } else {
                                    println!("bestmove {} ponder {}", pos.move_to_uci(best), pos.move_to_uci(ponder));
                                }
                                lag.lock().unwrap().on_bestmove();
                            }
                            if exp_write && !silent && strength.is_none() && pool.main.completed_depth >= 6 && !best.is_none() {
                                let target = if exp_file.is_empty() { "esper.exp" } else { exp_file.as_str() };
                                let mut guard = exp.lock().unwrap();
                                guard.record(pos.key, best, pool.main.best_score, pool.main.completed_depth);
                                if let Err(err) = guard.save(target) {
                                    println!("info string could not save experience: {err}");
                                }
                            }
                        }
                        let (lock, cv) = &*coord_bg;
                        let mut guard = lock.lock().unwrap();
                        guard.result = Some(pool);
                        guard.busy = false;
                        cv.notify_all();
                    }
                }
            }
        };
        #[cfg(not(target_arch = "wasm32"))]
        let coord_thread = Some(
            std::thread::Builder::new()
                .stack_size(SEARCH_STACK)
                .spawn(coordinate)
                .expect("failed to spawn search coordinator thread"),
        );
        #[cfg(target_arch = "wasm32")]
        let (coord_thread, inline) = (None, Box::new(coordinate) as Box<dyn FnMut()>);
        let mut e = Engine {
            net,
            tt,
            shared,
            pool: None,
            coord,
            coord_thread,
            #[cfg(target_arch = "wasm32")]
            inline,
            keys: vec![pos.key],
            pos,
            threads: 1,
            default_threads: 1,
            multipv: 1,
            overhead: 10,
            auto_overhead: true,
            lag: Arc::new(Mutex::new(LagMeter::default())),
            show_wdl: false,
            contempt: 0,
            dynamic_contempt: false,
            rating_adv: 0,
            own_rating: 0,
            opp_rating: 0,
            opp_name: String::new(),
            rating_contempt: true,
            exp: Arc::new(Mutex::new(Experience::empty())),
            exp_file: "esper.exp".to_string(),
            exp_write: false,
            tb: TbConfig::DEFAULT,
            own_book: false,
            book_file: book::EMBEDDED_NAME.to_string(),
            book: None,
            book_best: false,
            book_min_weight: 10,
            book_depth: 0,
            book_check: false,
            book_sharp: true,
            book_sharp_adv: 100,
            sharp: Book::sharp(),
            prep_file: "esper-prep.bin".to_string(),
            prep_dir: "prep".to_string(),
            prep: None,
            prep_loaded: false,
            ponder_book: None,
            cancel: Arc::new(AtomicBool::new(false)),
            ponder_opt: false,
            limit_strength: false,
            elo: strength::DEFAULT_ELO,
            strength_override: None,
        };
        e.rebuild_searchers();
        e
    }

    /// Evaluate with `net` from now on.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn set_network(&mut self, net: Network) {
        crate::tune::apply_profile(net.profile());
        self.net = Arc::new(net);
        self.rebuild_searchers();
    }

    /// Set the thread count from the command line. A later `setoption name Threads`
    /// overrides it.
    pub fn set_default_threads(&mut self, n: usize) {
        self.threads = n.clamp(1, 512);
        self.default_threads = self.threads;
        self.rebuild_searchers();
    }

    fn rebuild_searchers(&mut self) {
        self.wait();
        self.pool = None;
        // A weakened engine searches on one thread: its strength is set by
        // depth, and helper threads would only blur that.
        let threads = if self.strength().is_some() || cfg!(target_arch = "wasm32") { 1 } else { self.threads };
        self.pool = Some(ThreadPool::new(threads, self.net.clone(), self.tt.clone(), self.shared.clone()));
    }

    /// How searches are weakened, if they are.
    fn strength(&self) -> Option<Strength> {
        self.strength_override.or_else(|| self.limit_strength.then(|| Strength::from_elo(self.elo)))
    }

    /// Apply a change to the strength options made by `change`.
    fn set_strength(&mut self, change: impl FnOnce(&mut Engine)) {
        let was = self.strength().is_some();
        change(self);
        if was != self.strength().is_some() && self.threads > 1 {
            self.rebuild_searchers();
        }
    }

    /// Block until a running search has finished and handed its state back.
    fn wait(&mut self) {
        let (lock, cv) = &*self.coord;
        let mut guard = lock.lock().unwrap();
        while guard.busy {
            guard = cv.wait(guard).unwrap();
        }
        if let Some(pool) = guard.result.take() {
            self.pool = Some(pool);
        }
    }

    fn stop(&mut self) {
        self.cancel.store(true, Relaxed);
        self.shared.stop.0.store(true, Relaxed);
        self.shared.pondering.0.store(false, Relaxed);
        self.wait();
    }

    fn set_position(&mut self, args: &[&str]) {
        let i;
        let mut pos = match args.first() {
            Some(&"startpos") => {
                i = 1;
                Position::startpos()
            }
            Some(&"fen") => {
                let end = args.iter().position(|&a| a == "moves").unwrap_or(args.len());
                let fen = args[1..end].join(" ");
                i = end;
                match Position::from_fen(&fen) {
                    Ok(p) => p,
                    Err(e) => {
                        println!("info string invalid fen: {e}");
                        return;
                    }
                }
            }
            _ => return,
        };
        let mut keys = vec![pos.key];
        if args.get(i) == Some(&"moves") {
            for mv in &args[i + 1..] {
                match parse_move(&pos, mv) {
                    Some(m) => {
                        pos = pos.make(m);
                        if pos.rule50 == 0 {
                            keys.clear();
                        }
                        keys.push(pos.key);
                    }
                    None => {
                        println!("info string illegal move: {mv}");
                        break;
                    }
                }
            }
        }
        self.pos = pos;
        self.keys = keys;
    }

    fn go(&mut self, args: &[&str]) {
        if args.first() == Some(&"perft") {
            let depth = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1);
            return self.perft(depth);
        }
        let mut limits = Limits { received: Some(Instant::now()), ponder_option: self.ponder_opt, ..Limits::default() };
        let mut i = 0;
        let num = |i: usize| args.get(i + 1).and_then(|s| s.parse::<i64>().ok()).map(|v| v.max(0) as u64);
        while i < args.len() {
            match args[i] {
                "wtime" => limits.time[WHITE] = num(i),
                "btime" => limits.time[BLACK] = num(i),
                "winc" => limits.inc[WHITE] = num(i).unwrap_or(0),
                "binc" => limits.inc[BLACK] = num(i).unwrap_or(0),
                "movestogo" => limits.movestogo = num(i).filter(|&v| v > 0),
                "depth" => limits.depth = num(i).map(|v| v as i32),
                "nodes" => limits.nodes = num(i),
                "movetime" => limits.movetime = num(i),
                "infinite" => limits.infinite = true,
                "ponder" => limits.ponder = true,
                "searchmoves" => {
                    while let Some(m) = args.get(i + 1).and_then(|s| parse_move(&self.pos, s)) {
                        limits.searchmoves.push(m);
                        i += 1;
                    }
                }
                _ => {}
            }
            i += 1;
        }
        // The WebAssembly build searches inside this call, where no `stop` can
        // reach it: every search needs a limit of its own.
        if cfg!(target_arch = "wasm32") {
            let us = self.pos.stm;
            let limited =
                limits.depth.is_some() || limits.nodes.is_some() || limits.movetime.is_some() || limits.time[us].is_some();
            if limits.infinite || limits.ponder || !limited {
                limits.infinite = false;
                limits.ponder = false;
                if !limited {
                    limits.movetime = Some(1000);
                }
                println!(
                    "info string this build cannot be stopped while it searches: searching {}",
                    if limited { "to the limit given" } else { "for one second" }
                );
            }
        }
        self.go_limits(limits, false);
    }

    /// Start the search for `limits`, or answer from the book. `hit` marks the
    /// `ponderhit` on a book position: the clock in `limits` is the one that
    /// `go ponder` gave.
    fn go_limits(&mut self, mut limits: Limits, hit: bool) {
        self.ponder_book = None;
        if self.own_book && limits.ponder && limits.searchmoves.is_empty() && self.book_move().is_some() {
            // Pondering a book position: wait, and play from the book on `ponderhit`.
            self.stop();
            limits.ponder = false;
            self.ponder_book = Some(limits);
            return;
        }
        let mut book = None;
        if self.own_book && !limits.ponder && !limits.infinite && limits.searchmoves.is_empty() {
            if let Some((m, from)) = self.book_pick() {
                let telem = self.book_telemetry(m, &from);
                let next = self.pos.make(m);
                let seen = |key: u64| key == next.key || self.keys.contains(&key);
                let ponder = self.book.as_ref().and_then(|b| b.probe(&next, true, 0, |p| !seen(next.make(p).key)));
                if self.book_check {
                    book = Some((m, ponder, telem));
                } else {
                    if !telem.is_empty() {
                        println!("{telem}");
                    }
                    println!("info string book move {}", to_san(&self.pos, m));
                    match ponder {
                        Some(p) => println!("bestmove {} ponder {}", self.pos.move_to_uci(m), self.pos.move_to_uci(p)),
                        None => println!("bestmove {}", self.pos.move_to_uci(m)),
                    }
                    if let Some(t) = limits.time[self.pos.stm] {
                        let mut lag = self.lag.lock().unwrap();
                        let started = if hit { None } else { limits.received };
                        lag.on_go(self.pos.stm, self.pos.fullmove as u32, t, limits.inc[self.pos.stm], started);
                        if hit {
                            lag.on_ponderhit();
                        }
                        lag.on_bestmove();
                    }
                    return;
                }
            }
        }
        // The previous search must be over before this one is registered.
        self.stop();
        let mut overhead = self.overhead;
        {
            let us = self.pos.stm;
            let mut lag = self.lag.lock().unwrap();
            match limits.time[us] {
                Some(t) => {
                    let started = (!limits.ponder && !hit).then_some(limits.received.unwrap());
                    limits.time[us] = Some(lag.on_go(us, self.pos.fullmove as u32, t, limits.inc[us], started));
                    if hit {
                        lag.on_ponderhit();
                    }
                    if let Some(theirs) = limits.time[us ^ 1] {
                        // The moves the opponent has made; a ponder position
                        // holds one of theirs that is not yet played.
                        let full = self.pos.fullmove as u32;
                        let made = if us == WHITE { full.saturating_sub(1) } else { full };
                        lag.on_opp_clock(made.saturating_sub((limits.ponder || hit) as u32), theirs, limits.inc[us ^ 1]);
                    }
                    limits.opp_pace = lag.opp_pace();
                }
                None => lag.reset(),
            }
            if self.auto_overhead {
                overhead = lag.overhead(self.overhead);
                if overhead.abs_diff(lag.reported.max(self.overhead)) >= 10 {
                    lag.reported = overhead;
                    println!("info string measured move overhead {overhead} ms");
                }
            }
        }
        self.start_search_with(limits, false, overhead, book);
    }

    /// Load the book named by `BookFile` if it is not loaded yet.
    fn ensure_book(&mut self) -> bool {
        if self.book.is_none() {
            match Book::load(&self.book_file) {
                Ok(b) => {
                    println!("info string book {} loaded: {} entries", b.name, b.len());
                    self.book = Some(b);
                }
                Err(e) => {
                    println!("info string could not load book: {e}");
                    self.own_book = false;
                }
            }
        }
        self.book.is_some()
    }

    /// Load the preparation named by `PrepFile` if it exists and is not loaded yet.
    fn ensure_prep(&mut self) {
        if self.prep_loaded {
            return;
        }
        self.prep_loaded = true;
        self.prep = None;
        let against = prep_name(&self.opp_name).and_then(|n| find_file(&format!("{}/{n}.bin", self.prep_dir)));
        if let Some(path) = against.or_else(|| find_file(&self.prep_file)) {
            match Book::load(&path) {
                Ok(b) => {
                    println!("info string preparation {} loaded: {} entries", b.name, b.len());
                    self.prep = Some(b);
                }
                Err(e) => println!("info string could not load preparation: {e}"),
            }
        }
    }

    fn book_move(&mut self) -> Option<Move> {
        self.book_pick().map(|(m, _)| m)
    }

    /// The `info string esper telemetry` line for a move played from a book,
    /// or "" with `Telemetry` off: kind "book", the move (UCI), where it came
    /// from ("prep", "sharp" or "book") and that book's name.
    fn book_telemetry(&self, m: Move, from: &BookFrom) -> String {
        if !self.shared.telemetry.0.load(Relaxed) {
            return String::new();
        }
        let name: String = from.name.chars().flat_map(|c| match c {
            '"' => vec!['\\', '"'],
            '\\' => vec!['\\', '\\'],
            c if (c as u32) < 0x20 => vec![' '],
            c => vec![c],
        }).collect();
        format!(
            "info string esper telemetry {{\"v\":3,\"kind\":\"book\",\"move\":\"{}\",\"source\":\"{}\",\"book\":\"{}\"}}",
            self.pos.move_to_uci(m),
            from.source,
            name
        )
    }

    /// The book move for the current position and the book it came from.
    fn book_pick(&mut self) -> Option<(Move, BookFrom)> {
        // The book is for standard chess only.
        if chess960() {
            return None;
        }
        self.ensure_prep();
        let in_depth = self.book_depth == 0 || self.pos.fullmove as u32 <= self.book_depth;
        let booked = in_depth && self.ensure_book();
        // Book lines can loop (engines shuffled pieces in the source games), and
        // Polyglot keys know nothing of the game's history, so never let the book
        // repeat a position this game has already had.
        let (pos, keys) = (&self.pos, &self.keys);
        let fresh = |m: Move| !keys.contains(&pos.make(m).key);
        // The engine's own preparation first: inside the book it chooses among
        // the book's moves, and its lines run on past the book, so `BookDepth`
        // does not cut them. Only its move to play counts, never a candidate.
        // A file from `tools/repertoire.py` weighs several moves, and one is
        // drawn by weight; a move with weight zero is never played.
        if let Some(b) = &self.prep {
            if b.moves(pos).iter().any(|m| m.weight > 0) {
                if let Some(m) = b.probe(pos, false, 1, fresh) {
                    return Some((m, BookFrom::new("prep", &b.name)));
                }
            }
        }
        if !booked {
            return None;
        }
        // The overlay belongs to the embedded book: its moves are that book's moves.
        // Its moves trade draws for decisive games, which pays against a weaker
        // opponent and costs against an equal one: without a known rating gap of
        // `BookSharpAdv` only the choices made by hand (`learn` 1) are played.
        let gap = match (self.rating_adv, self.own_rating, self.opp_rating) {
            (0, own, opp) if own > 0 && opp > 0 => Some(own - opp),
            (0, ..) => None,
            (adv, ..) => Some(adv),
        };
        let weaker = self.book_sharp_adv <= 0 || gap.is_some_and(|g| g >= self.book_sharp_adv);
        let by_hand = |b: &Book| b.moves(pos).iter().any(|m| m.learn == 1);
        if self.book_sharp && self.book_file == book::EMBEDDED_NAME {
            if let Some(m) = self.sharp.as_ref().filter(|b| weaker || by_hand(b)).and_then(|b| b.probe(pos, self.book_best, self.book_min_weight, fresh)) {
                return Some((m, BookFrom::new("sharp", book::EMBEDDED_NAME)));
            }
        }
        let b = self.book.as_ref()?;
        b.probe(pos, self.book_best, self.book_min_weight, fresh).map(|m| (m, BookFrom::new("book", &b.name)))
    }

    /// The moves the book may play in `pos` with their weights: the overlay's
    /// for the steering side, the main book's otherwise.
    fn book_candidates(&self, pos: &Position, steering: bool) -> Vec<(Move, f64)> {
        let moves = |b: &Book| {
            let all = b.moves(pos);
            let top = all.first().map_or(0, |m| m.weight as u64);
            all.iter()
                .filter(|m| m.weight > 0 && 100 * m.weight as u64 >= self.book_min_weight as u64 * top)
                .map(|m| (m.mv, m.weight as f64))
                .collect::<Vec<_>>()
        };
        if steering && self.book_sharp && self.book_file == book::EMBEDDED_NAME {
            let sharp = self.sharp.as_ref().map(&moves).unwrap_or_default();
            if !sharp.is_empty() {
                return sharp;
            }
        }
        self.book.as_ref().map(&moves).unwrap_or_default()
    }

    /// `prepare [ms N] [budget S] [width K] [margin CP] [err CP] [contempt CP] [plies P]`:
    /// work out how to play the lines that start at the current position, and
    /// store the result in `PrepFile`, which is played from before the book.
    ///
    /// The tree follows the book's moves without searching and searches each
    /// position past the book for `ms` with `width` lines; the moves within
    /// `margin` centipawns of the best are the ones a player may choose, and
    /// the tree grows best first along them. After every search the whole tree
    /// is valued again (see `prep::choose`) and each position's move to play
    /// is the one with the best prospects against an opponent who errs by
    /// about `err` centipawns, a dead draw costing `contempt`. In a book
    /// position only book moves are candidates. Positions already in the file
    /// with at least `ms` behind them are not searched again, so a run
    /// continues where the last one stopped.
    fn prepare(&mut self, args: &[&str]) {
        let (mut ms, mut budget, mut width, mut plies) = (10_000u64, 600u64, 4usize, 16usize);
        let mut model = prep::Model { margin: 30, err: 40, contempt: 30, us: None, trap: 0.6 };
        let (mut opponent, mut beyond, mut plies_set) = (None::<String>, 0usize, false);
        let mut quick_nodes = 1_000_000u64;
        let mut side = self.pos.stm;
        for pair in args.chunks(2) {
            let v = pair.get(1).copied().unwrap_or("");
            match pair[0] {
                "ms" => ms = v.parse().unwrap_or(ms).max(100),
                "budget" => budget = v.parse().unwrap_or(budget),
                "width" => width = v.parse().unwrap_or(width).clamp(1, 8),
                "margin" => model.margin = v.parse().unwrap_or(model.margin).max(0),
                "err" => model.err = v.parse().unwrap_or(model.err).max(1),
                "contempt" => model.contempt = v.parse().unwrap_or(model.contempt),
                "plies" => {
                    plies = v.parse().unwrap_or(plies);
                    plies_set = true;
                }
                "opponent" => opponent = prep_name(v),
                "as" => side = if v.eq_ignore_ascii_case("black") { BLACK } else { WHITE },
                "beyond" => beyond = v.parse().unwrap_or(beyond),
                "quick" => quick_nodes = v.parse().unwrap_or(quick_nodes),
                "trap" => model.trap = v.parse::<f64>().unwrap_or(60.0).clamp(0.0, 100.0) / 100.0,
                other => {
                    println!("info string prepare: unknown argument {other}");
                    return;
                }
            }
        }
        // Against one opponent: their moves come from `prep/NAME.scout` (written
        // by tools/scout.py from their games) and the result goes beside it.
        let mut scout = None;
        let mut path = find_file(&self.prep_file).unwrap_or_else(|| self.prep_file.clone());
        if args.contains(&"opponent") {
            let Some(name) = &opponent else {
                println!("info string prepare: an opponent's name is letters, digits, - and _");
                return;
            };
            let Some(found) = find_file(&format!("{}/{name}.scout", self.prep_dir)) else {
                println!("info string prepare: no {}/{name}.scout; tools/scout.py writes it", self.prep_dir);
                return;
            };
            match Book::load(&found) {
                Ok(b) => scout = Some(b),
                Err(e) => {
                    println!("info string prepare: {e}");
                    return;
                }
            }
            path = format!("{}.bin", found.strip_suffix(".scout").unwrap_or(&found));
            model.us = Some(side);
            if !plies_set {
                plies = 60;
            }
        }
        let mut file = match Prep::load(&path) {
            Ok(p) => p,
            Err(e) => {
                println!("info string prepare: {e}");
                return;
            }
        };
        self.stop();
        self.ensure_book();
        let root = (self.pos, self.keys.clone());
        let saved_multipv = self.multipv;
        self.multipv = width;
        println!(
            "info string prepare: {ms} ms per position, {budget} s in all, {width} lines, {plies} plies, margin {} err {} contempt {}, file {path} ({} positions)",
            model.margin,
            model.err,
            model.contempt,
            file.positions()
        );
        let start = Instant::now();
        let mut tree: std::collections::HashMap<u64, prep::Node> = std::collections::HashMap::new();
        // Value the tree and write it out with each position's move to play.
        let store = |tree: &std::collections::HashMap<u64, prep::Node>, file: &mut Prep| {
            let choice = prep::choose(tree, &root.0, &model);
            for (&key, node) in tree {
                if let Some(first) = node.lines.first() {
                    let ours = model.us.map_or(true, |us| us == node.stm);
                    file.set(key, node, ours.then(|| choice.get(&key).copied().unwrap_or(first.0)));
                }
            }
            file.save(&path)
        };
        // A line, how likely it is, and how many of the opponent's positions on
        // it lie past what their games show.
        let mut frontier: Vec<(f64, Vec<Move>, usize)> = vec![(1.0, Vec::new(), 0)];
        let (mut searched, mut reused, mut booked, mut deepest, mut out_of_time) = (0u32, 0u32, 0u32, 0usize, false);
        let mut traps = 0u32;
        while !frontier.is_empty() {
            let at = (0..frontier.len()).max_by(|&a, &b| frontier[a].0.total_cmp(&frontier[b].0)).unwrap();
            let (prob, line, mut extra) = frontier.swap_remove(at);
            let (mut pos, mut keys) = (root.0, root.1.clone());
            let mut san = Vec::new();
            for &m in &line {
                san.push(to_san(&pos, m));
                pos = pos.make(m);
                if pos.rule50 == 0 {
                    keys.clear();
                }
                keys.push(pos.key);
            }
            let key = book::hash(&pos);
            if tree.contains_key(&key) || legal_moves(&pos).is_empty() {
                continue;
            }
            // The opponent's position: what they played there, if their games
            // show it; otherwise it is searched, in the book or not, since what
            // they do there is no longer known and the score of the position is
            // what the line leading to it is worth.
            let theirs = scout.is_some() && pos.stm != side;
            let known: Vec<book::BookMove> = if theirs { scout.as_ref().unwrap().moves(&pos) } else { Vec::new() };
            let in_book = if theirs { Vec::new() } else { self.book_candidates(&pos, false) };
            let node = if !known.is_empty() {
                booked += 1;
                prep::Node {
                    lines: known.iter().map(|m| (m.mv, None, m.weight as f64)).collect(),
                    ms: 0,
                    stm: pos.stm,
                    seen: known.iter().map(|m| (m.learn & 1023, m.learn >> 10 & 1023, m.learn >> 20 & 1023)).collect(),
                    predicted: None,
                }
            } else if !in_book.is_empty() {
                booked += 1;
                prep::Node { lines: in_book.iter().map(|&(m, w)| (m, None, w)).collect(), ms: 0, stm: pos.stm, seen: Vec::new(), predicted: None }
            } else if let Some((stored, quick)) = file.get(&pos, ms).filter(|s| s.1.is_some() || !theirs || quick_nodes == 0) {
                reused += 1;
                extra += theirs as usize;
                prep::Node::searched(&stored, model.margin, ms, pos.stm, quick)
            } else {
                if start.elapsed().as_secs() >= budget {
                    out_of_time = true;
                    break;
                }
                self.pos = pos;
                self.keys = keys;
                let cp = |s: i32| s * 100 / search::NORMALIZE_PAWN;
                // Where the opponent must think: what a quick search plays,
                // from an empty hash table, before the long one fills it.
                let mut quick = None;
                if theirs && quick_nodes > 0 {
                    self.new_game();
                    self.multipv = 1;
                    self.start_search(Limits { nodes: Some(quick_nodes), ..Limits::default() }, true);
                    self.wait();
                    quick = Some(self.pool.as_ref().unwrap().main.best_move).filter(|m| !m.is_none());
                    self.multipv = width;
                }
                self.start_search(Limits { movetime: Some(ms), ..Limits::default() }, true);
                self.wait();
                let main = &self.pool.as_ref().unwrap().main;
                let mut lines: Vec<(Move, i32)> = main.root_lines.iter().map(|&(m, s, _)| (m, cp(s))).collect();
                if lines.is_empty() && !main.best_move.is_none() {
                    lines.push((main.best_move, cp(main.best_score)));
                }
                if lines.is_empty() {
                    continue;
                }
                // The quick move's true worth, if the long search did not rate it.
                if let Some(q) = quick.filter(|q| !lines.iter().any(|l| l.0 == *q)) {
                    self.multipv = 1;
                    self.start_search(Limits { movetime: Some(ms / 2), searchmoves: vec![q], ..Limits::default() }, true);
                    self.wait();
                    self.multipv = width;
                    let main = &self.pool.as_ref().unwrap().main;
                    if main.best_move == q {
                        lines.push((q, cp(main.best_score)));
                    } else {
                        quick = None;
                    }
                }
                lines.sort_by_key(|l| -l.1);
                searched += 1;
                let slip = quick.and_then(|q| lines.iter().find(|l| l.0 == q)).map_or(0, |l| lines[0].1 - l.1);
                if slip >= 30 {
                    traps += 1;
                }
                let shown: Vec<String> = lines.iter().map(|&(m, s)| format!("{} {:+.2}", to_san(&pos, m), s as f64 / 100.0)).collect();
                println!(
                    "info string prepare {searched} ({} s): {} -> {}",
                    start.elapsed().as_secs(),
                    if san.is_empty() { "start".to_string() } else { san.join(" ") },
                    shown.join(", ") + &quick.map_or(String::new(), |q| format!(" | quick {}{}", to_san(&pos, q), if slip >= 30 { " TRAP" } else { "" }))
                );
                extra += theirs as usize;
                prep::Node::searched(&lines, model.margin, ms, pos.stm, quick)
            };
            let scouted = !node.seen.is_empty();
            let fresh = node.ms > 0 && file.get(&pos, ms).is_none();
            let mut children: Vec<(Move, f64)> = node.lines.iter().filter(|l| l.2 > 0.0).map(|l| (l.0, l.2)).collect();
            // Where the opponent had to think, the quick search's move is the
            // one to follow, sound or not.
            if let Some(q) = node.predicted.filter(|_| theirs) {
                let sum: f64 = children.iter().map(|c| c.1).sum();
                children.iter_mut().for_each(|c| c.1 *= (1.0 - model.trap) / sum.max(f64::MIN_POSITIVE));
                match children.iter_mut().find(|c| c.0 == q) {
                    Some(c) => c.1 += model.trap,
                    None => children.push((q, model.trap)),
                }
            }
            tree.insert(key, node);
            if fresh {
                if let Err(e) = store(&tree, &mut file) {
                    println!("info string prepare: {e}");
                    break;
                }
            }
            deepest = deepest.max(line.len() + 1);
            if line.len() + 1 >= plies || extra > beyond {
                continue;
            }
            let total: f64 = children.iter().map(|c| c.1).sum();
            let top = children.iter().map(|c| c.1).fold(0.0, f64::max);
            for &(m, w) in &children {
                let mut next = line.clone();
                next.push(m);
                // Against an opponent our own move is ours to choose, so every
                // candidate is worth a look, the book's main ones first.
                // Their moves count for less the fewer games show them: one
                // game is thin evidence of what they will do next time.
                let p = if scout.is_some() && pos.stm == side {
                    prob * (w / top).sqrt()
                } else if scouted {
                    prob * w / total * total / (total + 1.0)
                } else {
                    prob * w / total
                };
                frontier.push((p, next, extra));
            }
        }
        if let Err(e) = store(&tree, &mut file) {
            println!("info string prepare: {e}");
        }
        // The line each side is now set to play, the other side answering with its likeliest move.
        let choice = prep::choose(&tree, &root.0, &model);
        for side in [WHITE, BLACK].into_iter().filter(|&s| model.us.map_or(true, |us| us == s)) {
            let (mut pos, mut out) = (root.0, Vec::new());
            while let Some(node) = tree.get(&book::hash(&pos)) {
                let likeliest = node.predicted.or(node.lines.iter().max_by(|a, b| a.2.total_cmp(&b.2)).map(|l| l.0));
                let pick = if pos.stm == side { choice.get(&book::hash(&pos)).copied() } else { likeliest };
                let Some(m) = pick else { break };
                out.push(to_san(&pos, m));
                pos = pos.make(m);
                if out.len() >= plies {
                    break;
                }
            }
            println!("info string prepare: as {}: {}", if side == WHITE { "White" } else { "Black" }, out.join(" "));
        }
        (self.pos, self.keys) = root;
        self.multipv = saved_multipv;
        self.prep_loaded = false;
        println!(
            "info string prepare: {} after {} s: {searched} positions searched ({traps} traps), {reused} taken from the file, {booked} in the book, {deepest} plies deep; {path} holds {} positions",
            if out_of_time { "out of time" } else { "tree complete" },
            start.elapsed().as_secs(),
            file.positions()
        );
    }

    /// `book`: list the book moves of the current position with their weights.
    fn show_book(&mut self) {
        if !self.ensure_book() {
            return;
        }
        self.ensure_prep();
        let prepared = self.prep.as_ref().map(|b| b.moves(&self.pos)).unwrap_or_default();
        if let Some(m) = prepared.iter().find(|m| m.weight > 0) {
            println!("preparation plays: {}", to_san(&self.pos, m.mv));
        }
        if self.book_sharp && self.book_file == book::EMBEDDED_NAME {
            let sharp = self.sharp.as_ref().map(|b| b.moves(&self.pos)).unwrap_or_default();
            if !sharp.is_empty() {
                let names: Vec<String> = sharp.iter().map(|m| to_san(&self.pos, m.mv)).collect();
                println!("sharp overlay plays: {}", names.join(", "));
            }
        }
        let moves = self.book.as_ref().unwrap().moves(&self.pos);
        if moves.is_empty() {
            println!("no book moves (key {:016x})", book::hash(&self.pos));
            return;
        }
        let total: u64 = moves.iter().map(|m| m.weight as u64).sum::<u64>().max(1);
        for m in moves {
            println!("{:<8} {:>5}  {:5.1}%", to_san(&self.pos, m.mv), m.weight, 100.0 * m.weight as f64 / total as f64);
        }
    }

    fn start_search(&mut self, limits: Limits, silent: bool) {
        self.start_search_with(limits, silent, self.overhead, None)
    }

    fn start_search_with(
        &mut self,
        limits: Limits,
        silent: bool,
        overhead: u64,
        book: Option<(Move, Option<Move>, String)>,
    ) {
        self.stop();
        self.cancel.store(false, Relaxed);
        self.shared.stop.0.store(false, Relaxed);
        self.shared.pondering.0.store(limits.ponder, Relaxed);
        let pool = self.pool.take().unwrap();
        // Against a weaker opponent a draw is a poor result and against a
        // stronger one a good one: a known rating gap sets the contempt, an
        // eighth of a centipawn per point, on top of the `Contempt` option.
        let adv = match (self.rating_adv, self.own_rating, self.opp_rating) {
            (0, own, opp) if own > 0 && opp > 0 => own - opp,
            (adv, ..) => adv,
        };
        let rated = if self.rating_contempt { (adv / 8).clamp(-25, 50) } else { 0 };
        let contempt = if rated != 0 || self.dynamic_contempt {
            let prev = if pool.main.completed_depth > 0 { pool.main.avg_score } else { 0 };
            match self.contempt + rated {
                0 if !self.dynamic_contempt => 0,
                base => search::dynamic_contempt(&self.pos, &limits, prev, base),
            }
        } else {
            self.contempt * search::NORMALIZE_PAWN / 100
        };
        let task = Box::new(SearchTask {
            pool,
            pos: self.pos,
            keys: self.keys.clone(),
            limits,
            multipv: self.multipv,
            overhead,
            lag: self.lag.clone(),
            tb_cfg: self.tb,
            show_wdl: self.show_wdl,
            contempt,
            exp: self.exp.clone(),
            exp_file: self.exp_file.clone(),
            exp_write: self.exp_write,
            silent,
            shared: self.shared.clone(),
            book,
            cancel: self.cancel.clone(),
            strength: self.strength(),
        });
        let (lock, cv) = &*self.coord;
        let mut guard = lock.lock().unwrap();
        guard.busy = true;
        guard.cmd = Some(CoordCmd::Run(task));
        cv.notify_all();
        drop(guard);
        #[cfg(target_arch = "wasm32")]
        (self.inline)();
    }

    fn perft(&mut self, depth: u32) {
        let start = Instant::now();
        let mut total = 0;
        for m in legal_moves(&self.pos) {
            let n = if depth <= 1 { 1 } else { perft(&self.pos.make(m), depth - 1) };
            println!("{}: {}", self.pos.move_to_uci(m), n);
            total += n;
        }
        let secs = start.elapsed().as_secs_f64().max(1e-9);
        println!("\nNodes searched: {total}\nTime: {:.3}s  NPS: {:.0}", secs, total as f64 / secs);
    }

    fn set_option(&mut self, args: &[&str]) {
        let vi = args.iter().position(|&a| a == "value");
        let ni = args.iter().position(|&a| a == "name");
        let Some(ni) = ni else { return };
        let name = args[ni + 1..vi.unwrap_or(args.len())].join(" ").to_ascii_lowercase();
        let value = vi.map(|v| args[v + 1..].join(" ")).unwrap_or_default();
        self.stop();
        match name.as_str() {
            "hash" => {
                if let Ok(mb) = value.parse::<usize>() {
                    // Free the old table before allocating the new one.
                    self.pool = None;
                    self.tt = Arc::new(TT::new(1));
                    self.tt = Arc::new(TT::new(mb.clamp(1, 1 << 20)));
                    self.rebuild_searchers();
                }
            }
            "threads" => {
                if let Ok(n) = value.parse::<usize>() {
                    self.threads = n.clamp(1, 512);
                    self.rebuild_searchers();
                }
            }
            "multipv" => {
                if let Ok(n) = value.parse::<usize>() {
                    self.multipv = n.clamp(1, 256);
                }
            }
            "move overhead" => {
                if let Ok(n) = value.parse::<u64>() {
                    self.overhead = n.min(5000);
                }
            }
            "auto move overhead" => self.auto_overhead = value.trim().eq_ignore_ascii_case("true"),
            "uci_showwdl" => self.show_wdl = value.trim().eq_ignore_ascii_case("true"),
            "telemetry" => self.shared.telemetry.0.store(value.trim().eq_ignore_ascii_case("true"), Relaxed),
            "uci_chess960" => CHESS960.store(value.trim().eq_ignore_ascii_case("true"), Relaxed),
            "contempt" => {
                if let Ok(n) = value.parse::<i32>() {
                    self.contempt = n.clamp(-100, 100);
                }
            }
            "rating" => self.own_rating = value.trim().parse().unwrap_or(0),
            // "<title> <rating> <computer|human> <name>", each possibly `none`.
            "uci_opponent" => {
                let mut parts = value.split_whitespace();
                self.opp_rating = parts.nth(1).and_then(|r| r.parse().ok()).unwrap_or(0);
                let name = parts.nth(1).unwrap_or("").to_ascii_lowercase();
                // Preparation against this opponent takes the place of `PrepFile`.
                if name != self.opp_name {
                    self.opp_name = name;
                    self.prep_loaded = false;
                }
            }
            "uci_ratingadv" => self.rating_adv = value.trim().parse().unwrap_or(0),
            "rating contempt" => self.rating_contempt = value.trim().eq_ignore_ascii_case("true"),
            "dynamic contempt" => self.dynamic_contempt = value.trim().eq_ignore_ascii_case("true"),
            "experiencefile" => {
                let v = value.trim();
                self.exp_file = if v.is_empty() || v == "<empty>" { String::new() } else { v.to_string() };
                if self.exp_file.is_empty() {
                    *self.exp.lock().unwrap() = Experience::empty();
                } else {
                    match Experience::load(&self.exp_file) {
                        Ok(e) => {
                            println!("info string experience {} loaded: {} entries", self.exp_file, e.len());
                            *self.exp.lock().unwrap() = e;
                        }
                        Err(err) => println!("info string could not load experience: {err}"),
                    }
                }
            }
            "experiencewrite" => {
                self.exp_write = value.trim().eq_ignore_ascii_case("true");
                if self.exp_write && !self.exp_file.is_empty() {
                    if let Ok(e) = Experience::load(&self.exp_file) {
                        *self.exp.lock().unwrap() = e;
                    }
                }
            }
            "clear hash" => self.new_game(),
            "syzygypath" => {
                let n = tb::init(&value);
                if n > 0 {
                    println!("info string Syzygy tablebases loaded: up to {n} pieces");
                } else if !value.is_empty() && value != "<empty>" {
                    println!("info string no Syzygy tablebases found in {value}");
                }
            }
            "syzygyprobedepth" => {
                if let Ok(n) = value.parse::<i32>() {
                    self.tb.probe_depth = n.clamp(1, 100);
                }
            }
            "syzygy50moverule" => self.tb.rule50 = value.trim().eq_ignore_ascii_case("true"),
            "syzygyprobelimit" => {
                if let Ok(n) = value.parse::<u32>() {
                    self.tb.limit = n.min(7);
                }
            }
            "evalfile" => {
                let v = value.trim();
                // `<next>` is the old name of the default network, kept so
                // existing configurations still work.
                let net = if v.is_empty() || v == "<embedded>" || v == "<default>" || v == "<next>" {
                    load_default_network()
                } else if v == "<stockfish>" {
                    load_stockfish_network()
                } else {
                    Network::from_file(v)
                };
                match net {
                    Ok(n) => {
                        crate::tune::apply_profile(n.profile());
                        println!("info string loaded network: {}", n.description);
                        println!("info string search parameters: {} profile", n.profile().name());
                        self.net = Arc::new(n);
                        self.rebuild_searchers();
                    }
                    Err(e) => println!("info string could not load network: {e}"),
                }
            }
            "ownbook" => {
                self.own_book = value.trim().eq_ignore_ascii_case("true");
                if self.own_book {
                    self.ensure_book();
                }
            }
            "bookfile" => {
                let v = value.trim();
                self.book_file = if v.is_empty() || v == "<empty>" { book::EMBEDDED_NAME.to_string() } else { v.to_string() };
                self.book = None;
                if self.own_book {
                    self.ensure_book();
                }
            }
            "prepdir" => {
                let v = value.trim().trim_end_matches(['/', '\\']);
                self.prep_dir = if v.is_empty() || v == "<empty>" { "prep".to_string() } else { v.to_string() };
                self.prep_loaded = false;
            }
            "prepfile" => {
                let v = value.trim();
                self.prep_file = if v.is_empty() || v == "<empty>" { "esper-prep.bin".to_string() } else { v.to_string() };
                self.prep_loaded = false;
            }
            "booksharp" => self.book_sharp = value.trim().eq_ignore_ascii_case("true"),
            "booksharpadv" => self.book_sharp_adv = value.trim().parse().unwrap_or(100),
            "bookcheck" => self.book_check = value.trim().eq_ignore_ascii_case("true"),
            "bookbestmove" => self.book_best = value.trim().eq_ignore_ascii_case("true"),
            "bookminweight" => {
                if let Ok(n) = value.trim().parse::<u32>() {
                    self.book_min_weight = n.min(100);
                }
            }
            "bookdepth" => {
                if let Ok(n) = value.parse::<u32>() {
                    self.book_depth = n.min(1000);
                }
            }
            "ponder" => self.ponder_opt = value.trim().eq_ignore_ascii_case("true"),
            "uci_limitstrength" => {
                let on = value.trim().eq_ignore_ascii_case("true");
                self.set_strength(|e| e.limit_strength = on);
            }
            "uci_elo" => {
                if let Ok(n) = value.trim().parse::<i32>() {
                    self.elo = n.clamp(strength::MIN_ELO, strength::MAX_ELO);
                }
            }
            "strength override" => {
                let v: Vec<f64> = value.split_whitespace().filter_map(|s| s.parse().ok()).collect();
                let st = match v[..] {
                    [depth, noise] if depth >= 1.0 && noise >= 0.0 => Some(Strength { depth, noise }),
                    _ => None,
                };
                self.set_strength(|e| e.strength_override = st);
            }
            _ if crate::tune::set_by_name(&name, &value) => {}
            _ => println!("info string unknown option: {name}"),
        }
    }

    fn new_game(&mut self) {
        self.stop();
        if let Some(pool) = self.pool.as_mut() {
            pool.clear_tt(&self.tt);
            pool.clear();
        } else {
            self.tt.clear();
        }
    }

    /// Fast new-game reset for `ucinewgame`: ages all existing TT entries without
    /// zeroing potentially gigabytes of RAM synchronously, and clears history tables.
    fn uci_new_game(&mut self) {
        self.stop();
        self.lag.lock().unwrap().reset();
        self.tt.new_search();
        if let Some(pool) = self.pool.as_mut() {
            pool.clear();
        }
    }

    fn eval(&mut self) {
        self.wait();
        if self.pos.in_check() {
            println!("Evaluation: none (in check)");
            return;
        }
        let pos = self.pos;
        let s = &mut self.pool.as_mut().unwrap().main;
        let (raw, scaled) = s.eval_position(&pos);
        let sign = if pos.stm == WHITE { 1 } else { -1 };
        println!("NNUE raw output: {raw} (side to move, internal units)");
        println!(
            "Evaluation: {:+.2} pawns (white side, scaled)",
            (sign * scaled) as f64 / search::NORMALIZE_PAWN as f64
        );
    }

    fn run_bench_fens(&mut self, depth: i32, verbose: bool) -> (u64, u64) {
        let saved = (self.pos, self.keys.clone());
        self.new_game();
        let start = Instant::now();
        let mut nodes = 0;
        for fen in BENCH_FENS {
            self.pos = Position::from_fen(fen).unwrap();
            self.keys = vec![self.pos.key];
            let limits = Limits { depth: Some(depth), ..Limits::default() };
            self.start_search(limits, true);
            self.wait();
            let n = self.shared.total_nodes(self.threads);
            if verbose {
                let bm = self.pool.as_ref().unwrap().main.best_move;
                println!("{:<72} bestmove {:<6} nodes {}", fen, self.pos.move_to_uci(bm), n);
            }
            nodes += n;
        }
        let ms = start.elapsed().as_millis().max(1) as u64;
        self.new_game();
        self.pos = saved.0;
        self.keys = saved.1;
        (nodes, ms)
    }

    fn bench(&mut self, depth: i32) {
        let (nodes, ms) = self.run_bench_fens(depth, true);
        println!("\nTime: {ms} ms\nNodes: {nodes}\nNPS: {}", nodes * 1000 / ms);
    }

    /// Benchmark SMP scaling across thread counts up to `max_threads`.
    fn smp_bench(&mut self, depth: i32, max_threads: usize) {
        let saved_threads = self.threads;
        let max_t = max_threads.clamp(1, 512);
        let mut counts = Vec::new();
        let mut t = 1;
        while t < max_t {
            counts.push(t);
            t *= 2;
        }
        counts.push(max_t);

        println!("{:<8} {:>10} {:>12} {:>12} {:>8}", "Threads", "Time (ms)", "Nodes", "NPS", "Speedup");
        let mut base_nps = 0.0;
        for t in counts {
            self.threads = t;
            self.rebuild_searchers();
            let (nodes, ms) = self.run_bench_fens(depth, false);
            let nps = nodes * 1000 / ms;
            if base_nps == 0.0 {
                base_nps = nps as f64;
            }
            let speedup = nps as f64 / base_nps;
            println!("{:<8} {:>10} {:>12} {:>12} {:>7.2}x", t, ms, nodes, nps, speedup);
        }
        if self.threads != saved_threads {
            self.threads = saved_threads;
            self.rebuild_searchers();
        }
    }

    /// Micro-benchmark NNUE evaluation throughput across `BENCH_FENS`.
    fn eval_bench(&mut self, iters: usize) {
        self.wait();
        let positions: Vec<Position> = BENCH_FENS.iter().map(|f| Position::from_fen(f).unwrap()).collect();
        let s = &mut self.pool.as_mut().unwrap().main;
        let start = Instant::now();
        let mut acc: i64 = 0;
        for _ in 0..iters {
            for pos in &positions {
                acc += s.eval_position(pos).0 as i64;
            }
        }
        let secs = start.elapsed().as_secs_f64().max(1e-9);
        let total = (iters * positions.len()) as u64;
        println!(
            "Evals: {total}  Time: {:.3}s  Rate: {:.0} evals/s  (checksum {acc})",
            secs,
            total as f64 / secs
        );
    }

    /// Run standard perft positions, verifying node counts and measuring movegen speed.
    fn perft_bench(&mut self) {
        const SUITE: [(&str, u32, u64); 6] = [
            (START_FEN, 5, 4_865_609),
            ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4_085_603),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674_624),
            ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422_333),
            ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2_103_487),
            ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3_894_594),
        ];
        let start = Instant::now();
        let mut total = 0u64;
        let mut passed = 0usize;
        for (i, &(fen, depth, expected)) in SUITE.iter().enumerate() {
            let pos = Position::from_fen(fen).unwrap();
            let t0 = Instant::now();
            let n = perft(&pos, depth);
            let ms = t0.elapsed().as_millis().max(1) as u64;
            let ok = n == expected;
            if ok {
                passed += 1;
            }
            total += n;
            println!(
                "pos {} (d{}): {:>10} nodes  {:>4} ms  [{}]",
                i + 1,
                depth,
                n,
                ms,
                if ok { "PASS" } else { "FAIL" }
            );
        }
        let secs = start.elapsed().as_secs_f64().max(1e-9);
        println!(
            "\nPassed: {passed}/{}  Nodes: {total}  Time: {:.3}s  NPS: {:.0}",
            SUITE.len(),
            secs,
            total as f64 / secs
        );
    }

    /// Run a tactical test suite in EPD format: search each position for `ms`
    /// milliseconds and compare the move chosen with the `bm` (best move) and `am`
    /// (avoid move) operations.
    fn run_suite(&mut self, name: &str, epd: &str, ms: u64) {
        let saved = (self.pos, self.keys.clone());
        let start = Instant::now();
        let (mut total, mut solved, mut nodes) = (0u32, 0u32, 0u64);
        let mut failed: Vec<String> = Vec::new();
        for (line_no, line) in epd.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            // Four FEN fields, then `;`-separated operations.
            let fields: Vec<&str> = line.splitn(5, ' ').collect();
            if fields.len() < 5 {
                println!("info string line {}: not an EPD record", line_no + 1);
                continue;
            }
            let fen = format!("{} 0 1", fields[..4].join(" "));
            let pos = match Position::from_fen(&fen) {
                Ok(p) => p,
                Err(e) => {
                    println!("info string line {}: {e}", line_no + 1);
                    continue;
                }
            };
            let (mut bm, mut am, mut id) = (Vec::new(), Vec::new(), format!("#{}", line_no + 1));
            let mut bad_move = false;
            for op in fields[4].split(';') {
                let op = op.trim();
                let (code, rest) = op.split_once(' ').unwrap_or((op, ""));
                match code {
                    "bm" | "am" => {
                        for san in rest.split_whitespace() {
                            match parse_san(&pos, san) {
                                Some(m) if code == "bm" => bm.push(m),
                                Some(m) => am.push(m),
                                None => {
                                    println!("info string line {}: cannot read move {san}", line_no + 1);
                                    bad_move = true;
                                }
                            }
                        }
                    }
                    "id" => id = rest.trim_matches('"').to_string(),
                    _ => {}
                }
            }
            if bad_move || (bm.is_empty() && am.is_empty()) {
                continue;
            }

            self.new_game();
            self.pos = pos;
            self.keys = vec![pos.key];
            self.start_search(Limits { movetime: Some(ms), ..Limits::default() }, true);
            self.wait();
            nodes += self.shared.total_nodes(self.threads);
            let best = self.pool.as_ref().unwrap().main.best_move;
            let ok = !best.is_none() && (bm.is_empty() || bm.contains(&best)) && !am.contains(&best);
            total += 1;
            solved += ok as u32;
            let played = if best.is_none() { "none".to_string() } else { to_san(&pos, best) };
            let mut expect = bm.iter().map(|&m| to_san(&pos, m)).collect::<Vec<_>>().join(" ");
            if !am.is_empty() {
                let avoid = am.iter().map(|&m| to_san(&pos, m)).collect::<Vec<_>>().join(" ");
                expect = format!("{expect} (avoid {avoid})").trim().to_string();
            }
            println!("{:<10} {:<5} played {:<8} expected {}", id, if ok { "ok" } else { "FAIL" }, played, expect);
            if !ok {
                failed.push(id);
            }
        }
        let secs = start.elapsed().as_secs_f64().max(1e-9);
        println!(
            "\n{name}: solved {solved} of {total} ({:.1}%) at {ms} ms per position, {} thread(s)",
            100.0 * solved as f64 / total.max(1) as f64,
            self.threads
        );
        println!("Time: {:.1} s  Nodes: {nodes}  NPS: {:.0}", secs, nodes as f64 / secs);
        if !failed.is_empty() {
            println!("Failed: {}", failed.join(" "));
        }
        self.new_game();
        self.pos = saved.0;
        self.keys = saved.1;
    }

    /// Print the raw network output for every FEN in a file (for regression checks
    /// against a reference implementation).
    fn eval_file(&mut self, path: &str) {
        self.wait();
        let Ok(text) = std::fs::read_to_string(path) else {
            println!("info string cannot read {path}");
            return;
        };
        let s = &mut self.pool.as_mut().unwrap().main;
        for line in text.lines() {
            match Position::from_fen(line) {
                Ok(pos) if !pos.in_check() => println!("{}", s.eval_position(&pos).0),
                _ => println!("none"),
            }
        }
    }

    /// Check the incrementally updated accumulators against full refreshes, in
    /// random games from the current position (castling is favoured, so that
    /// Chess960 castles get tested too).
    fn selftest(&mut self, games: usize) {
        self.wait();
        let mut inc = NnueState::new(self.net.clone(), 520);
        let mut fresh = NnueState::new(self.net.clone(), 2);
        let mut seed = 0x1234_5678_9ABC_DEFu64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let (mut checked, mut bad) = (0u64, 0u64);
        for _ in 0..games {
            let mut stack = vec![self.pos];
            inc.reset();
            for ply in 0..500 {
                let pos = stack[ply];
                let moves = legal_moves(&pos);
                if moves.is_empty() || pos.rule50 >= 100 || pos.insufficient_material() {
                    break;
                }
                let caps: Vec<Move> = moves.iter().copied().filter(|m| m.is_capture()).collect();
                let castle = moves.iter().copied().find(|m| m.is_castle());
                let m = if let Some(c) = castle.filter(|_| rnd() % 2 == 0) {
                    c
                } else if !caps.is_empty() && rnd() % 3 == 0 {
                    caps[(rnd() % caps.len() as u64) as usize]
                } else {
                    moves[(rnd() % moves.len() as u64) as usize]
                };
                stack.push(pos.make(m));
                inc.push(&stack, ply + 1, m);
                // Evaluate only some plies so multi-ply lazy updates get exercised.
                if !stack[ply + 1].in_check() && rnd() % 3 != 0 {
                    let a = inc.evaluate(&stack, ply + 1);
                    fresh.reset();
                    let b = fresh.evaluate(&stack[ply + 1..], 0);
                    checked += 1;
                    if a != b {
                        bad += 1;
                        if bad <= 5 {
                            println!("mismatch {a} vs {b}: {}", stack[ply + 1].to_fen());
                        }
                    }
                }
            }
        }
        println!("selftest: {checked} positions checked, {bad} mismatches");
    }

    /// Execute one command line. Returns false on `quit`.
    pub fn command(&mut self, line: &str) -> bool {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = tokens.first() else { return true };
        let args = &tokens[1..];
        match cmd {
            "uci" => {
                println!("id name {NAME}");
                println!("id author the Esper developers");
                println!("option name Hash type spin default 16 min 1 max 1048576");
                println!("option name Threads type spin default {} min 1 max 512", self.default_threads);
                println!("option name MultiPV type spin default 1 min 1 max 256");
                println!("option name Move Overhead type spin default 10 min 0 max 5000");
                println!("option name Auto Move Overhead type check default true");
                println!("option name Ponder type check default false");
                println!("option name UCI_ShowWDL type check default false");
                println!("option name Telemetry type check default false");
                println!("option name UCI_Chess960 type check default false");
                println!("option name Contempt type spin default 0 min -100 max 100");
                println!("option name Dynamic Contempt type check default false");
                println!("option name Rating Contempt type check default true");
                println!("option name UCI_RatingAdv type spin default 0 min -4000 max 4000");
                println!("option name UCI_Opponent type string default <empty>");
                println!("option name Rating type spin default 0 min 0 max 4000");
                println!("option name ExperienceFile type string default esper.exp");
                println!("option name ExperienceWrite type check default false");
                println!("option name EvalFile type string default <embedded>");
                println!("option name SyzygyPath type string default <empty>");
                println!("option name SyzygyProbeDepth type spin default 1 min 1 max 100");
                println!("option name Syzygy50MoveRule type check default true");
                println!("option name SyzygyProbeLimit type spin default 7 min 0 max 7");
                println!("option name OwnBook type check default false");
                println!("option name BookFile type string default {}", book::EMBEDDED_NAME);
                println!("option name BookBestMove type check default false");
                println!("option name BookMinWeight type spin default 10 min 0 max 100");
                println!("option name BookCheck type check default false");
                println!("option name BookSharp type check default true");
                println!("option name BookSharpAdv type spin default 100 min 0 max 2000");
                println!("option name PrepFile type string default esper-prep.bin");
                println!("option name PrepDir type string default prep");
                println!("option name BookDepth type spin default 0 min 0 max 1000");
                println!("option name UCI_LimitStrength type check default false");
                println!(
                    "option name UCI_Elo type spin default {} min {} max {}",
                    strength::DEFAULT_ELO,
                    strength::MIN_ELO,
                    strength::MAX_ELO
                );
                println!("option name Clear Hash type button");
                crate::tune::print_uci_options();
                println!("info string SIMD path: {}", crate::simd::level().name());
                println!("uciok");
            }
            "isready" => println!("readyok"),
            "ucinewgame" => self.uci_new_game(),
            "position" => {
                self.ponder_book = None;
                self.stop();
                self.set_position(args);
            }
            "go" => self.go(args),
            "stop" => {
                if self.ponder_book.take().is_some() {
                    // Stopped while waiting on a book position: a move is still owed.
                    match self.book_pick() {
                        Some((m, from)) => {
                            let telem = self.book_telemetry(m, &from);
                            if !telem.is_empty() {
                                println!("{telem}");
                            }
                            println!("bestmove {}", self.pos.move_to_uci(m))
                        }
                        None => println!("bestmove 0000"),
                    }
                } else {
                    self.stop();
                }
            }
            "ponderhit" => {
                if let Some(limits) = self.ponder_book.take() {
                    self.go_limits(Limits { received: Some(Instant::now()), ..limits }, true);
                } else {
                    self.lag.lock().unwrap().on_ponderhit();
                    self.shared.pondering.0.store(false, Relaxed)
                }
            }
            "setoption" => self.set_option(args),
            "quit" => {
                self.stop();
                return false;
            }
            "d" => print!("{}", self.pos.pretty()),
            "eval" => self.eval(),
            "perft" => self.perft(args.first().and_then(|s| s.parse().ok()).unwrap_or(1)),
            "wac" => {
                let ms = args.first().and_then(|s| s.parse().ok()).unwrap_or(1000);
                self.run_suite("WAC", WAC_EPD, ms);
            }
            "epd" => match args.first().map(std::fs::read_to_string) {
                Some(Ok(text)) => {
                    let ms = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(1000);
                    self.run_suite(args[0], &text, ms);
                }
                _ => println!("info string usage: epd <file> [ms per position]"),
            },
            "datagen" => {
                self.wait();
                match crate::datagen::Config::parse(args).and_then(|c| crate::datagen::run(self.net.clone(), &c)) {
                    Ok(()) => {}
                    Err(e) => println!("info string datagen: {e}"),
                }
            }
            "netstats" => match crate::bucketed::stats_command(args) {
                Ok(done) => {
                    for line in done.lines() {
                        println!("info string netstats: {line}");
                    }
                }
                Err(e) => println!("info string netstats: {e}"),
            },
            "reordernet" => match crate::bucketed::reorder_command(args) {
                Ok(done) => println!("info string reordernet: {done}"),
                Err(e) => println!("info string reordernet: {e}"),
            },
            "bench" => self.bench(args.first().and_then(|s| s.parse().ok()).unwrap_or(13)),
            "smpbench" => {
                let depth = args.first().and_then(|s| s.parse().ok()).unwrap_or(12);
                let default_max = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
                let max_t = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(default_max);
                self.smp_bench(depth, max_t);
            }
            "evalbench" => self.eval_bench(args.first().and_then(|s| s.parse().ok()).unwrap_or(50_000)),
            "perftbench" => self.perft_bench(),
            "book" => self.show_book(),
            "prepare" => self.prepare(args),
            "tbprobe" => {
                let wdl = if self.pos.castling == 0 && self.pos.rule50 == 0 { tb::probe_wdl(&self.pos) } else { None };
                let root = tb::probe_root(&self.pos, &self.tb);
                println!(
                    "wdl {} root {}",
                    wdl.map_or("none".to_string(), |w| w.to_string()),
                    root.map_or("none".to_string(), |r| format!("{} wdl {} dtz {}", r.mv.to_uci(), r.wdl, r.dtz))
                );
            }
            "evalfile" => self.eval_file(args.first().copied().unwrap_or("")),
            "selftest" => self.selftest(args.first().and_then(|s| s.parse().ok()).unwrap_or(50)),
            _ => println!("info string unknown command: {cmd}"),
        }
        true
    }

    pub fn run(&mut self) {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            let Ok(line) = line else { break };
            if !self.command(&line) {
                return;
            }
        }
        // stdin closed: let a running search finish, then exit.
        self.wait();
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.stop();
        {
            let (lock, cv) = &*self.coord;
            let mut guard = lock.lock().unwrap();
            guard.cmd = Some(CoordCmd::Quit);
            cv.notify_all();
        }
        if let Some(h) = self.coord_thread.take() {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod lag_tests {
    use super::*;
    use std::time::Duration;

    fn ago(ms: u64) -> Option<Instant> {
        Instant::now().checked_sub(Duration::from_millis(ms))
    }

    /// A GUI that sends `go ponder` with our clock from before our move: every
    /// search takes 500 ms and every move costs 180 ms of lag on top.
    #[test]
    fn stale_ponder_clock_is_not_lag() {
        let mut m = LagMeter::default();
        let (spent, lag) = (500, 180);
        let mut real = 30_000i64; // our clock when the current search starts
        assert_eq!(m.on_go(0, 10, real as u64, 0, ago(spent)), real as u64);
        m.on_bestmove();
        for move_no in 11..30 {
            // The ponder `go` shows the clock our last search started with.
            let shown = real as u64;
            real -= spent as i64 + lag;
            let clock = m.on_go(0, move_no, shown, 0, None);
            // Planned with what is left, short only by the lag (which the
            // move overhead is for), never with the stale clock.
            assert!(clock as i64 >= real && clock as i64 <= real + lag + 5, "{clock} vs {real}");
            m.pending.as_mut().unwrap().3 = ago(spent); // ponderhit
            m.on_bestmove();
            // Every third move the reply is not the one pondered: a fresh `go`
            // with the true clock follows the stopped ponder search.
            if move_no % 3 == 0 {
                m.on_go(0, move_no, 0, 0, None);
                m.on_bestmove(); // stopped while pondering: nothing learned
                real -= spent as i64 + lag;
                let shown = real as u64;
                assert_eq!(m.on_go(0, move_no, shown, 0, ago(spent)), shown);
                m.on_bestmove();
            }
        }
        assert!(m.samples.len() <= 1, "{:?}", m.samples);
        assert_eq!(m.overhead(10), 10);
    }

    /// A GUI with current ponder clocks: lag is measured as before.
    #[test]
    fn current_ponder_clock_measures_lag() {
        let mut m = LagMeter::default();
        let (spent, lag) = (500, 180);
        let mut real = 30_000i64;
        m.on_go(0, 10, real as u64, 0, ago(spent));
        m.on_bestmove();
        for move_no in 11..30 {
            real -= spent as i64 + lag;
            assert_eq!(m.on_go(0, move_no, real as u64, 0, None), real as u64);
            m.pending.as_mut().unwrap().3 = ago(spent);
            m.on_bestmove();
        }
        let est = m.estimate();
        assert!((lag as f64 - 5.0..=lag as f64 + 5.0).contains(&est), "{est}");
    }
}
