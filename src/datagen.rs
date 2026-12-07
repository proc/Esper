//! Self-play training data for a new evaluation network.
//!
//!     esper datagen out=data.txt games=100000 nodes=5000 threads=8 format=text
//!
//! Each thread plays games against itself from short random openings, searching
//! a fixed number of nodes per move, and appends the positions it met to the
//! output file in one of two formats. Every run plays different games unless
//! `seed=N` is given, so stopping a run and starting another just adds more.
//!
//! `format=text` (the default; read by `tools/train.py` and by the bullet
//! trainer's tools), one quiet position per line:
//!
//!     <FEN> | <score> | <result>
//!
//! `score` is the search score in centipawns and `result` the game's outcome
//! (1.0, 0.5 or 0.0), both from White's point of view. A position is kept when
//! the side to move is not in check, the move played is not a capture or
//! promotion, and the score is not a mate score: a network learns static
//! evaluation from positions where the static value means something.
//!
//! `format=plain` (Stockfish's "plain" training text, which its tools convert to
//! the binpack files the nnue-pytorch trainer reads), every position of every
//! game in order, six lines each:
//!
//!     fen <FEN>
//!     move <move played, UCI>
//!     score <search score, internal units, side to move's view>
//!     ply <game ply>
//!     result <1, 0 or -1, side to move's view>
//!     e
//!
//! Nothing is filtered there: that trainer does its own position skipping.
//!
//! With `pgn=FILE` (repeatable, or comma separated) the games come from PGN
//! files instead of self-play: each game with a result is replayed and its
//! positions written with that result. `score=search` (the default) searches
//! every position for `nodes` nodes, as self-play does; `score=pgn` takes the
//! evaluations recorded in the PGN's comments (`[%eval 0.35]`, or an engine's
//! `{+0.35/12 ...}`) and drops positions without one, which needs no searching.
//! The first `skip` plies of each game (default 8) are left out: opening
//! positions repeat across games and their scores say little. `min-elo=N`
//! keeps only games whose `WhiteElo` and `BlackElo` tags are both at least N
//! (a game without them is left out). `analysed=skip`, with `score=search`,
//! leaves out games that already carry evaluations `score=pgn` would use, so
//! the two kinds of run over the same files never write the same game.
//!
//! A PGN run records how far it has got in `<out>.progress`. Run again with the
//! same files and settings, it carries on with the next game (or does nothing
//! if it had finished) rather than writing the earlier games a second time.

use crate::movegen::legal_moves;
use crate::nnue::Network;
use crate::position::*;
use crate::search::{Limits, Shared, ThreadPool, MATE_BOUND, NORMALIZE_PAWN};
use crate::tb::TbConfig;
use crate::tt::TT;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub struct Config {
    pub out: String,
    pub games: u64,
    pub nodes: u64,
    pub threads: usize,
    pub seed: u64,
    /// Write Stockfish's "plain" format instead of one line per quiet position.
    pub plain: bool,
    /// Read games from these PGN files instead of playing them.
    pub pgn: Vec<String>,
    /// Score PGN positions from the evaluations in its comments, not by searching.
    pub pgn_scores: bool,
    /// Plies left out at the start of each PGN game.
    pub skip: usize,
    /// PGN games are kept only when both players are rated at least this.
    pub min_elo: u32,
    /// Leave out PGN games that have evaluations in their comments.
    pub skip_analysed: bool,
}

impl Config {
    /// Read `key=value` arguments; unknown keys and bad values are errors.
    pub fn parse(args: &[&str]) -> Result<Config, String> {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let mut c = Config {
            out: String::new(),
            games: 1000,
            nodes: 5000,
            threads,
            // A different seed every run unless one is given: a second self-play
            // run with the same seed would play the same games again.
            seed: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(1, |d| d.as_nanos() as u64 | 1),
            plain: false,
            pgn: Vec::new(),
            pgn_scores: false,
            skip: 8,
            min_elo: 0,
            skip_analysed: false,
        };
        let mut games_given = false;
        for a in args {
            let (k, v) = a.split_once('=').ok_or_else(|| format!("expected key=value, got {a}"))?;
            let num = || v.parse::<u64>().map_err(|_| format!("{k} needs a number, got {v}"));
            match k {
                "out" => c.out = v.to_string(),
                "games" => {
                    c.games = num()?;
                    games_given = true;
                }
                "pgn" => c.pgn.extend(v.split(',').filter(|p| !p.is_empty()).map(str::to_string)),
                "score" => match v {
                    "search" => c.pgn_scores = false,
                    "pgn" => c.pgn_scores = true,
                    _ => return Err(format!("score is search or pgn, got {v}")),
                },
                "skip" => c.skip = num()? as usize,
                "min-elo" => c.min_elo = num()?.min(u32::MAX as u64) as u32,
                "analysed" => match v {
                    "keep" => c.skip_analysed = false,
                    "skip" => c.skip_analysed = true,
                    _ => return Err(format!("analysed is keep or skip, got {v}")),
                },
                "nodes" => c.nodes = num()?.max(1),
                "threads" => c.threads = (num()? as usize).clamp(1, 512),
                "seed" => c.seed = num()?,
                "format" => match v {
                    "text" => c.plain = false,
                    "plain" => c.plain = true,
                    _ => return Err(format!("format is text or plain, got {v}")),
                },
                _ => return Err(format!("unknown argument {k}")),
            }
        }
        if c.out.is_empty() {
            return Err("usage: datagen out=FILE [games=N] [nodes=N] [threads=N] [seed=N] [format=text|plain] \
                        [pgn=FILE[,FILE...]] [score=search|pgn] [skip=N] [min-elo=N] [analysed=keep|skip]"
                .to_string());
        }
        if c.skip_analysed && (c.pgn_scores || c.pgn.is_empty()) {
            return Err("analysed=skip needs pgn=FILE and score=search: it keeps only the games without evaluations".into());
        }
        if c.min_elo > 0 && c.pgn.is_empty() {
            return Err("min-elo needs pgn=FILE".into());
        }
        // Every game of the PGN files unless a limit was asked for.
        if !c.pgn.is_empty() && !games_given {
            c.games = u64::MAX / 4;
        }
        Ok(c)
    }
}

/// Random plies played before the engine takes over (one more in half the games,
/// so both colours get the first engine move).
const OPENING_PLIES: u64 = 8;
/// An opening the first search scores beyond this (centipawns) is thrown away.
const MAX_OPENING_CP: i32 = 400;
/// A side this far ahead (centipawns) for `WIN_PLIES` plies running wins.
const WIN_CP: i32 = 1500;
const WIN_PLIES: u32 = 4;
/// From ply `DRAW_FROM`, a score this close to zero for `DRAW_PLIES` plies is a draw.
const DRAW_CP: i32 = 8;
const DRAW_PLIES: u32 = 12;
const DRAW_FROM: usize = 80;
const MAX_PLIES: usize = 500;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// One searched position of a game.
struct Record {
    fen: String,
    white_to_move: bool,
    /// The move played.
    mv: Move,
    /// Search score for the side to move: centipawns (`None` for a mate or
    /// tablebase score) and internal units.
    cp: Option<i32>,
    raw: i32,
    /// Game ply (0 at the starting position).
    ply: usize,
    /// Not in check and the move played is neither a capture nor a promotion.
    quiet: bool,
}

impl Record {
    /// Append this position in the chosen format; `white_result` is the game's
    /// outcome for White (1.0, 0.5, 0.0).
    fn write(&self, plain: bool, white_result: f32, text: &mut String) {
        use std::fmt::Write;
        if plain {
            let stm_result = if self.white_to_move { white_result } else { 1.0 - white_result };
            let result = (stm_result * 2.0) as i32 - 1;
            let score = self.raw.clamp(-32000, 32000);
            let _ = write!(
                text,
                "fen {}\nmove {}\nscore {score}\nply {}\nresult {result}\ne\n",
                self.fen,
                self.mv.to_uci(),
                self.ply
            );
        } else if let (Some(cp), true) = (self.cp, self.quiet) {
            let white_cp = if self.white_to_move { cp } else { -cp };
            let _ = writeln!(text, "{} | {white_cp} | {white_result:.1}", self.fen);
        }
    }
}

struct Worker {
    pool: ThreadPool,
    tt: Arc<TT>,
    shared: Arc<Shared>,
    rng: Rng,
    nodes: u64,
}

impl Worker {
    /// Search `pos`; returns the best move and the score in centipawns for the
    /// side to move (`None` for a mate or tablebase score).
    fn search(&mut self, pos: &Position, keys: &[u64]) -> (Move, Option<i32>, i32) {
        self.shared.stop.0.store(false, Relaxed);
        self.shared.pondering.0.store(false, Relaxed);
        let limits = Limits { nodes: Some(self.nodes), ..Limits::default() };
        let (best, _, _) =
            self.pool.run(pos, keys, &limits, 1, 0, TbConfig::DEFAULT, true, false, 0, &self.shared.clone());
        let s = self.pool.main.best_score;
        let cp = (s.abs() < MATE_BOUND).then_some(s * 100 / NORMALIZE_PAWN);
        (best, cp, s)
    }

    /// The positions of a game read from a PGN file, scored by searching or, with
    /// `from_pgn`, from the evaluations in its comments. In the text format only
    /// positions that will be written are searched.
    fn replay(&mut self, game: &crate::pgn::Game, from_pgn: bool, skip: usize, plain: bool) -> Vec<Record> {
        use crate::pgn::Eval;
        // Only a search uses these; clearing them for every game when the scores
        // come from the PGN costs far more than the rest of the game's work.
        if !from_pgn {
            self.tt.clear();
            self.pool.clear();
        }
        let mut pos = game.start;
        let mut keys = vec![pos.key];
        let mut kept = Vec::new();
        for (i, &(mv, eval)) in game.moves.iter().enumerate() {
            let quiet = !pos.in_check() && !mv.is_noisy();
            if i >= skip && (plain || quiet) {
                // The side to move's score in centipawns, and in internal units.
                let score = if from_pgn {
                    let before = match eval {
                        Some(Eval::BeforeMover(cp)) => Some(cp),
                        Some(Eval::BeforeWhite(cp)) => Some(if pos.stm == WHITE { cp } else { -cp }),
                        _ => None,
                    };
                    // A Lichess evaluation belongs to the position after the previous move.
                    let after_previous = match i.checked_sub(1).and_then(|j| game.moves[j].1) {
                        Some(Eval::AfterWhite(cp)) => Some(if pos.stm == WHITE { cp } else { -cp }),
                        _ => None,
                    };
                    before.or(after_previous).map(|cp| (Some(cp), cp * NORMALIZE_PAWN / 100))
                } else {
                    let (_, cp, raw) = self.search(&pos, &keys);
                    Some((cp, raw))
                };
                if let Some((cp, raw)) = score {
                    kept.push(Record {
                        fen: pos.to_fen(),
                        white_to_move: pos.stm == WHITE,
                        mv,
                        cp,
                        raw,
                        ply: i,
                        quiet,
                    });
                }
            }
            pos = pos.make(mv);
            keys.push(pos.key);
        }
        kept
    }

    /// Play one game; its searched positions and White's result, or `None` when
    /// the random opening was unusable.
    fn play(&mut self) -> Option<(Vec<Record>, f32)> {
        self.tt.clear();
        self.pool.clear();
        let mut pos = Position::startpos();
        let mut keys = vec![pos.key];
        for _ in 0..OPENING_PLIES + (self.rng.next() & 1) {
            let moves = legal_moves(&pos);
            if moves.is_empty() {
                return None;
            }
            pos = pos.make(moves[(self.rng.next() % moves.len() as u64) as usize]);
            keys.push(pos.key);
        }
        let mut kept = Vec::new();
        let (mut win_run, mut draw_run) = (0u32, 0u32);
        let mut first = true;
        // White's result once the game is decided.
        let white = |pos: &Position, stm_result: f32| if pos.stm == WHITE { stm_result } else { 1.0 - stm_result };
        loop {
            if legal_moves(&pos).is_empty() {
                let result = if pos.in_check() { white(&pos, 0.0) } else { 0.5 };
                return Some((kept, result));
            }
            let repeats = keys.iter().filter(|&&k| k == pos.key).count();
            if pos.rule50 >= 100 || pos.insufficient_material() || repeats >= 3 || keys.len() > MAX_PLIES {
                return Some((kept, 0.5));
            }
            let (best, cp, raw) = self.search(&pos, &keys);
            if best.is_none() {
                return Some((kept, 0.5));
            }
            if first {
                first = false;
                if cp.map_or(true, |c| c.abs() > MAX_OPENING_CP) {
                    return None;
                }
            }
            // A mate score counts as decisive for whoever it favours.
            let decisive = cp.map_or(true, |c| c.abs() >= WIN_CP);
            win_run = if decisive { win_run + 1 } else { 0 };
            if win_run >= WIN_PLIES {
                return Some((kept, white(&pos, if raw > 0 { 1.0 } else { 0.0 })));
            }
            let level = cp.is_some_and(|c| c.abs() <= DRAW_CP);
            draw_run = if level && keys.len() >= DRAW_FROM { draw_run + 1 } else { 0 };
            if draw_run >= DRAW_PLIES {
                return Some((kept, 0.5));
            }
            kept.push(Record {
                fen: pos.to_fen(),
                white_to_move: pos.stm == WHITE,
                mv: best,
                cp,
                raw,
                ply: keys.len() - 1,
                quiet: !pos.in_check() && !best.is_noisy(),
            });
            pos = pos.make(best);
            keys.push(pos.key);
        }
    }
}

/// Where a PGN run has got to, kept next to the output as `<out>.progress` so
/// that a run stopped part-way resumes with the next game instead of writing
/// the earlier ones again. One line per run: the number of games dealt with, a
/// tab, and the run's key (its PGN files, their sizes and the scoring settings).
struct Progress {
    path: String,
    key: String,
    /// Lines belonging to other runs into the same output file.
    others: Vec<String>,
}

impl Progress {
    /// The progress record for this run and the number of games already done.
    fn open(cfg: &Config) -> (Progress, u64) {
        let sizes: Vec<u64> = cfg.pgn.iter().map(|p| std::fs::metadata(p).map_or(0, |m| m.len())).collect();
        let mut key = format!(
            "pgn={:?} sizes={:?} score={} nodes={} skip={} format={}",
            cfg.pgn,
            sizes,
            if cfg.pgn_scores { "pgn" } else { "search" },
            if cfg.pgn_scores { 0 } else { cfg.nodes },
            cfg.skip,
            if cfg.plain { "plain" } else { "text" }
        );
        // Only when set, so records written before the option existed still match.
        if cfg.min_elo > 0 {
            key.push_str(&format!(" min-elo={}", cfg.min_elo));
        }
        if cfg.skip_analysed {
            key.push_str(" analysed=skip");
        }
        let path = format!("{}.progress", cfg.out);
        let mut done = 0;
        let mut others = Vec::new();
        for line in std::fs::read_to_string(&path).unwrap_or_default().lines() {
            match line.split_once('\t') {
                Some((n, k)) if k == key => done = n.parse().unwrap_or(0),
                _ => others.push(line.to_string()),
            }
        }
        (Progress { path, key, others }, done)
    }

    /// Record that the first `done` games are dealt with. Written to a temporary
    /// file and renamed, so a stop mid-write cannot leave a broken record.
    fn save(&self, done: u64) -> std::io::Result<()> {
        let mut text = String::new();
        for o in &self.others {
            text.push_str(o);
            text.push('\n');
        }
        text.push_str(&format!("{done}\t{}\n", self.key));
        let tmp = format!("{}.tmp", self.path);
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, &self.path)
    }
}

/// The output file. A self-play game is written with one call as soon as it is
/// finished. PGN games, which come far faster, are collected in file order and
/// written together with their progress record about once a second, so a stop
/// loses at most that second's games, which the next run then does again. Half
/// a game is never left behind.
struct Output {
    file: std::fs::File,
    /// PGN runs write games in file order so progress is a single number.
    progress: Option<Progress>,
    /// The index of the next PGN game to add to `ready`.
    next: u64,
    /// Finished PGN batches waiting for earlier ones: first game, text, games.
    pending: std::collections::BTreeMap<u64, (String, u64)>,
    /// PGN games `0..next` not yet written, in file order.
    ready: String,
    /// The `next` of the last progress record written.
    saved: u64,
    flushed: Instant,
}

impl Output {
    /// Bytes of PGN output collected before they are written regardless of time.
    const BATCH_BYTES: usize = 8 << 20;

    /// Hand in finished games: a self-play game is written at once; `count` PGN
    /// games starting with game `index` of the files go out in file order.
    fn submit(&mut self, index: Option<u64>, text: String, count: u64) -> std::io::Result<()> {
        let (Some(index), Some(_)) = (index, &self.progress) else {
            return self.file.write_all(text.as_bytes());
        };
        self.pending.insert(index, (text, count));
        while let Some((t, n)) = self.pending.remove(&self.next) {
            self.ready.push_str(&t);
            self.next += n;
        }
        if self.ready.len() >= Self::BATCH_BYTES || self.flushed.elapsed().as_secs_f64() >= 1.0 {
            self.flush()?;
        }
        Ok(())
    }

    /// Write the collected PGN games and record that games `0..next` are done.
    fn flush(&mut self) -> std::io::Result<()> {
        self.flushed = Instant::now();
        let Some(progress) = &self.progress else { return Ok(()) };
        if self.next == self.saved {
            return Ok(());
        }
        // Progress first: a stop between the two steps then drops games rather
        // than writing them twice.
        progress.save(self.next)?;
        self.file.write_all(self.ready.as_bytes())?;
        self.ready.clear();
        self.saved = self.next;
        Ok(())
    }
}

/// Bytes of PGN games a thread takes from the reader at a time: a lot when the
/// scores come from the PGN and a game takes microseconds, a few games when
/// every position is searched, so that all threads have work even on a small file.
const PGN_BATCH: usize = 4 << 20;
const PGN_BATCH_SEARCH: usize = 16 << 10;
/// A PGN run reports its progress this often, in milliseconds.
const PGN_REPORT_MS: u64 = 5_000;

/// Play `cfg.games` games (or replay the PGN files' games) on `cfg.threads`
/// threads, appending to `cfg.out`.
pub fn run(net: Arc<Network>, cfg: &Config) -> Result<(), String> {
    use std::io::{Read, Seek, SeekFrom};
    let cannot_write = |e: std::io::Error| format!("cannot write {}: {e}", cfg.out);
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(&cfg.out)
        .map_err(|e| format!("cannot open {}: {e}", cfg.out))?;
    // A run that was killed mid-write can leave a partial last line: end it, so
    // the first new position does not run into it.
    if file.seek(SeekFrom::End(0)).map_err(cannot_write)? > 0 {
        let mut last = [0u8; 1];
        file.seek(SeekFrom::End(-1)).map_err(cannot_write)?;
        file.read_exact(&mut last).map_err(cannot_write)?;
        if last[0] != b'\n' {
            file.write_all(b"\n").map_err(cannot_write)?;
        }
    }
    let (started, games, positions) = (AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0));
    // Games skipped (no result, unreadable) and games cut short by a move the
    // parser could not read.
    let (skipped, truncated) = (AtomicU64::new(0), AtomicU64::new(0));
    // Games left out by `min-elo`.
    let rated_below = AtomicU64::new(0);
    // Games left out by `analysed=skip`.
    let analysed = AtomicU64::new(0);
    let mut progress = None;
    let mut resumed = 0;
    // The PGN reader, and the index of the game after the last one to hand out.
    let reader = if cfg.pgn.is_empty() {
        None
    } else {
        let mut r = crate::pgn::Reader::new(&cfg.pgn)?;
        let (p, done) = Progress::open(cfg);
        while resumed < done {
            let Some(b) = r.next_batch(PGN_BATCH, done - resumed) else { break };
            resumed += b.len() as u64;
        }
        progress = Some(p);
        Some(Mutex::new((r, resumed.saturating_add(cfg.games))))
    };
    let out = Mutex::new(Output {
        file,
        progress,
        next: resumed,
        pending: Default::default(),
        ready: String::new(),
        saved: resumed,
        flushed: Instant::now(),
    });
    let failed = Mutex::new(None::<String>);
    let start = Instant::now();
    // When the next PGN progress line is due, in milliseconds from `start`.
    let report_due = AtomicU64::new(PGN_REPORT_MS);
    if reader.is_some() {
        let how = if cfg.pgn_scores { "scores from the PGN".to_string() } else { format!("{} nodes per position", cfg.nodes) };
        println!("datagen: games from {}, {how}, {} thread(s), appending to {}", cfg.pgn.join(", "), cfg.threads, cfg.out);
        if resumed > 0 {
            println!(
                "datagen: resuming after the {resumed} games already done (delete {}.progress to start again from the first game)",
                cfg.out
            );
        }
    } else {
        println!(
            "datagen: {} games at {} nodes per move on {} thread(s), seed {}, appending to {}",
            cfg.games, cfg.nodes, cfg.threads, cfg.seed, cfg.out
        );
    }
    std::thread::scope(|scope| {
        for id in 0..cfg.threads {
            let (net, out, started, games, positions, failed) = (net.clone(), &out, &started, &games, &positions, &failed);
            let (reader, skipped, truncated, rated_below, analysed, report_due) =
                (&reader, &skipped, &truncated, &rated_below, &analysed, &report_due);
            // The search recurses deeply; give it the room the engine's own threads get.
            let spawned = std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(scope, move || {
                let tt = Arc::new(TT::new(16));
                let shared = Arc::new(Shared::new());
                let seed = cfg.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (id as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93);
                let mut w = Worker {
                    pool: ThreadPool::new(1, net, tt.clone(), shared.clone()),
                    tt,
                    shared,
                    rng: Rng(seed | 1),
                    nodes: cfg.nodes,
                };
                if let Some(reader) = reader {
                    // PGN games, a batch at a time: one lock for thousands of games.
                    while started.load(Relaxed) < u64::MAX / 2 {
                        let batch = {
                            let mut r = reader.lock().unwrap();
                            let left = r.1.saturating_sub(r.0.next_index());
                            r.0.next_batch(if cfg.pgn_scores { PGN_BATCH } else { PGN_BATCH_SEARCH }, left)
                        };
                        let Some(batch) = batch else { return };
                        let mut text = String::new();
                        let (mut counted, mut written) = (0u64, 0u64);
                        for i in 0..batch.len() {
                            let game = batch.game(i);
                            if cfg.min_elo > 0 && !crate::pgn::both_rated_at_least(&game, cfg.min_elo) {
                                rated_below.fetch_add(1, Relaxed);
                                continue;
                            }
                            // Without an evaluation in its comments a game gives no
                            // positions when the scores come from the PGN: do not
                            // replay it. With a result it is a game that counts.
                            if cfg.pgn_scores && crate::pgn::has_result_tag(&game) && !crate::pgn::may_have_eval(&game) {
                                counted += 1;
                                continue;
                            }
                            match crate::pgn::parse_game(&game) {
                                Some(g) if cfg.skip_analysed && g.moves.iter().any(|m| m.1.is_some()) => {
                                    analysed.fetch_add(1, Relaxed);
                                }
                                Some(g) => {
                                    truncated.fetch_add(g.truncated as u64, Relaxed);
                                    for r in &w.replay(&g, cfg.pgn_scores, cfg.skip, cfg.plain) {
                                        let at = text.len();
                                        r.write(cfg.plain, g.result, &mut text);
                                        written += (text.len() > at) as u64;
                                    }
                                    counted += 1;
                                }
                                None => {
                                    skipped.fetch_add(1, Relaxed);
                                }
                            }
                        }
                        if let Err(e) = out.lock().unwrap().submit(Some(batch.first), text, batch.len() as u64) {
                            *failed.lock().unwrap() = Some(format!("cannot write {}: {e}", cfg.out));
                            started.store(u64::MAX / 2, Relaxed);
                            return;
                        }
                        let p = positions.fetch_add(written, Relaxed) + written;
                        let g = games.fetch_add(counted, Relaxed) + counted;
                        let (now, due) = (start.elapsed().as_millis() as u64, report_due.load(Relaxed));
                        // One thread wins the right to print each report.
                        if now >= due && report_due.compare_exchange(due, now + PGN_REPORT_MS, Relaxed, Relaxed).is_ok() {
                            let (read, through) = {
                                let r = reader.lock().unwrap();
                                (r.0.next_index(), r.0.fraction_read())
                            };
                            let secs = (now as f64 / 1000.0).max(1e-9);
                            println!(
                                "datagen: {:.3}% of the files, {read} games read, {g} used, {p} positions ({:.0}/s)",
                                100.0 * through,
                                p as f64 / secs
                            );
                        }
                    }
                    return;
                }
                while started.fetch_add(1, Relaxed) < cfg.games {
                    // An unusable opening does not use up one of the requested games.
                    let (kept, result) = loop {
                        if let Some(g) = w.play() {
                            break g;
                        }
                    };
                    let mut text = String::with_capacity(kept.len() * 110);
                    let mut written = 0u64;
                    for r in &kept {
                        let at = text.len();
                        r.write(cfg.plain, result, &mut text);
                        written += (text.len() > at) as u64;
                    }
                    if let Err(e) = out.lock().unwrap().submit(None, text, 1) {
                        *failed.lock().unwrap() = Some(format!("cannot write {}: {e}", cfg.out));
                        started.store(u64::MAX / 2, Relaxed);
                        return;
                    }
                    let p = positions.fetch_add(written, Relaxed) + written;
                    let g = games.fetch_add(1, Relaxed) + 1;
                    if g % 100 == 0 || g == cfg.games {
                        let secs = start.elapsed().as_secs_f64().max(1e-9);
                        println!("datagen: {g} games, {p} positions, {:.0} positions/s", p as f64 / secs);
                    }
                }
            });
            if let Err(e) = spawned {
                *failed.lock().unwrap() = Some(format!("cannot start a thread: {e}"));
            }
        }
    });
    if let Some(e) = failed.into_inner().unwrap() {
        return Err(e);
    }
    out.into_inner().unwrap().flush().map_err(cannot_write)?;
    println!(
        "datagen: done, {} games and {} positions in {:.0} s",
        games.load(Relaxed),
        positions.load(Relaxed),
        start.elapsed().as_secs_f64()
    );
    if reader.is_some() {
        if resumed > 0 && games.load(Relaxed) + skipped.load(Relaxed) == 0 {
            println!("datagen: every game of these PGN files was already done; nothing was added");
        }
        if cfg.pgn_scores && positions.load(Relaxed) == 0 && resumed == 0 {
            println!("datagen: no evaluations found in the PGN comments; use score=search to have Esper score the positions");
        }
        println!(
            "datagen: {} games skipped (no result or unreadable), {} cut short at a move that could not be read",
            skipped.load(Relaxed),
            truncated.load(Relaxed)
        );
        if cfg.min_elo > 0 {
            println!("datagen: {} games left out by min-elo={}", rated_below.load(Relaxed), cfg.min_elo);
        }
        if cfg.skip_analysed {
            println!("datagen: {} games left out by analysed=skip (they have evaluations)", analysed.load(Relaxed));
        }
    }
    Ok(())
}
