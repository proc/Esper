//! Opening preparation: a small Polyglot book the engine writes for itself.
//!
//! `prepare` (see `Engine::prepare` in uci.rs) searches the positions of an
//! opening line far longer than a game allows and stores what it finds here.
//! Each position keeps the move to play with weight `BEST_WEIGHT` and its
//! other candidate moves with weight zero, which are never played. The `learn`
//! field of an entry holds how long the position was searched (tenths of a
//! second, bits 16 to 30; zero for a move taken from the book; bit 31 marks
//! the move a quick search played) and the move's
//! score in centipawns plus 32768 (low 16 bits), so a later run can pick the
//! tree up where an earlier one stopped.
//!
//! The move to play is not simply the one the search scored highest. `choose`
//! values every position of the tree for the side that is preparing, against
//! an opponent who sometimes goes wrong: the preparing side takes the move
//! with the best prospects among those the search or the book allows, the
//! other side's moves are weighted by how good they are, and a dead draw
//! counts as a small loss. A line in which the opponent must keep finding the
//! only move is thus worth more than one that is equal whatever they play.
//!
//! Against one opponent (`prepare opponent NAME`) the other side's moves are
//! not guessed but taken from that opponent's own games, as far as they go,
//! and a move of theirs that the tree does not follow is worth what their
//! games with it brought: see `Node::seen`. Where their games end they have
//! to think, and a quick search stands in for theirs: when it picks a move
//! that the long search knows to be wrong, the position is a trap, and lines
//! that lead to traps are worth more (`Node::predicted`, `Model::trap`).

use crate::book::{self, decode};
use crate::movegen::legal_moves;
use crate::position::*;
use std::collections::{BTreeMap, HashMap, HashSet};

pub const BEST_WEIGHT: u16 = 10000;

/// What `prepare` knows of a position.
pub struct Node {
    /// The candidate moves, best first: the move, its score in centipawns for
    /// the side to move (`None` for a book move, which is not searched) and its
    /// share among the moves a player is expected to choose from (zero for a
    /// move too weak to be played on purpose).
    pub lines: Vec<(Move, Option<i32>, f64)>,
    /// How long the position was searched; zero for a book position.
    pub ms: u64,
    /// The side to move.
    pub stm: usize,
    /// For a position from an opponent's games, beside each of `lines`: the
    /// games in which they played the move that the preparing side won, drew
    /// and lost. Empty otherwise.
    pub seen: Vec<(u32, u32, u32)>,
    /// The move a quick search plays here: what an opponent with little time
    /// is expected to play, right or wrong.
    pub predicted: Option<Move>,
}

impl Node {
    /// A searched position: `scored` best first; moves within `margin` of the
    /// best are the ones a player chooses from.
    pub fn searched(scored: &[(Move, i32)], margin: i32, ms: u64, stm: usize, predicted: Option<Move>) -> Node {
        let top = scored.first().map_or(0, |l| l.1);
        let share = |cp: i32| if top - cp <= margin { (-((top - cp) as f64) / margin.max(1) as f64).exp() } else { 0.0 };
        Node { lines: scored.iter().map(|&(m, cp)| (m, Some(cp), share(cp))).collect(), ms, stm, seen: Vec::new(), predicted }
    }
}

/// How `choose` values a tree.
pub struct Model {
    /// The preparing side only plays moves within this of the best (centipawns).
    pub margin: i32,
    /// The opponent's inaccuracy: a move this much worse than the best is
    /// played 1/e times as often.
    pub err: i32,
    /// What a dead draw (a score of exactly zero) costs the preparing side.
    pub contempt: i32,
    /// The side that prepares, against one opponent; `None` prepares both.
    pub us: Option<usize>,
    /// How far the opponent is taken to play the quick search's move where
    /// one is known (0 to 1); the rest goes by how good the moves are.
    pub trap: f64,
}

/// The move to play in every position of `tree`, keyed like the tree by
/// Polyglot key: each side's positions are decided as if that side prepared.
pub fn choose(tree: &HashMap<u64, Node>, root: &Position, model: &Model) -> HashMap<u64, Move> {
    let mut choice = HashMap::new();
    for side in [WHITE, BLACK].into_iter().filter(|&s| model.us.map_or(true, |us| us == s)) {
        value(tree, root, side, model, &mut HashMap::new(), &mut HashSet::new(), &mut choice);
    }
    choice
}

/// The worth of `pos` to `side` in centipawns, or `None` outside the tree.
fn value(
    tree: &HashMap<u64, Node>,
    pos: &Position,
    side: usize,
    model: &Model,
    memo: &mut HashMap<u64, f64>,
    path: &mut HashSet<u64>,
    choice: &mut HashMap<u64, Move>,
) -> Option<f64> {
    let key = book::hash(pos);
    let node = tree.get(&key)?;
    if let Some(&v) = memo.get(&key) {
        return Some(v);
    }
    if node.lines.is_empty() || !path.insert(key) {
        return None;
    }
    let ours = pos.stm == side;
    let top = node.lines.iter().filter_map(|l| l.1).max().unwrap_or(0);
    let (mut best, mut sum, mut total) = (None::<(f64, Move)>, 0.0, 0.0);
    let by_score = |c: i32| (-((top - c) as f64) / model.err.max(1) as f64).exp();
    let scores: f64 = node.lines.iter().filter_map(|l| l.1).map(by_score).sum();
    for (i, &(mv, cp, share)) in node.lines.iter().enumerate() {
        // Past the tree a move is worth what its search said; an unsearched
        // book move is an open question, better than a known draw; a move
        // from the opponent's games is worth what those games brought, a win
        // counting 400 and a draw what a dead draw costs, the fewer the games
        // the nearer to nothing.
        let leaf = || match (cp, node.seen.get(i)) {
            (Some(0), _) => -model.contempt as f64,
            (Some(c), _) => (if ours { c } else { -c }) as f64,
            (None, Some(&(w, d, l))) if w + d + l > 0 => {
                (400.0 * (w as f64 - l as f64) - model.contempt as f64 * d as f64) / (w + d + l + 2) as f64
            }
            (None, _) => 0.0,
        };
        let v = value(tree, &pos.make(mv), side, model, memo, path, choice).unwrap_or_else(leaf).clamp(-600.0, 600.0);
        if ours {
            if share > 0.0 && best.map_or(true, |b| v > b.0) {
                best = Some((v, mv));
            }
        } else {
            // A book position: the book's weights. A searched one: by score.
            // With a quick search's move known, that move above all.
            let p = match (cp, node.predicted) {
                (Some(c), Some(quick)) => (1.0 - model.trap) * by_score(c) / scores + if mv == quick { model.trap } else { 0.0 },
                (Some(c), None) => by_score(c),
                (None, _) => share,
            };
            sum += p * v;
            total += p;
        }
    }
    path.remove(&key);
    let v = if ours {
        let (v, mv) = best?;
        choice.insert(key, mv);
        v
    } else if total > 0.0 {
        sum / total
    } else {
        return None;
    };
    memo.insert(key, v);
    Some(v)
}

#[derive(Default)]
pub struct Prep {
    map: BTreeMap<u64, Vec<(u16, u16, u32)>>,
}

/// Polyglot move: to:6 from:6 promo:3; castling is the king taking its own rook.
fn encode(m: Move) -> u16 {
    let (from, mut to) = (m.from(), m.to());
    if m.is_castle() {
        to = if to > from { from + 3 } else { from - 4 };
    }
    let promo = if m.is_promo() { m.promo_type() - 1 } else { 0 };
    (to | from << 6 | promo << 12) as u16
}

impl Prep {
    /// The file's entries; a missing file is an empty preparation.
    pub fn load(path: &str) -> Result<Prep, String> {
        let data = match std::fs::read(path) {
            Ok(d) => d,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Prep::default()),
            Err(e) => return Err(format!("{path}: {e}")),
        };
        if data.len() % 16 != 0 {
            return Err(format!("{path}: not a Polyglot book ({} bytes)", data.len()));
        }
        let mut prep = Prep::default();
        for e in data.chunks_exact(16) {
            let key = u64::from_be_bytes(e[..8].try_into().unwrap());
            let raw = u16::from_be_bytes([e[8], e[9]]);
            let weight = u16::from_be_bytes([e[10], e[11]]);
            let learn = u32::from_be_bytes(e[12..].try_into().unwrap());
            prep.map.entry(key).or_default().push((raw, weight, learn));
        }
        Ok(prep)
    }

    /// Write the file through a temporary one, so a crash leaves the old file.
    pub fn save(&self, path: &str) -> Result<(), String> {
        let mut out = Vec::with_capacity(16 * self.entries());
        for (key, moves) in &self.map {
            for &(raw, weight, learn) in moves {
                out.extend_from_slice(&key.to_be_bytes());
                out.extend_from_slice(&raw.to_be_bytes());
                out.extend_from_slice(&weight.to_be_bytes());
                out.extend_from_slice(&learn.to_be_bytes());
            }
        }
        let tmp = format!("{path}.tmp");
        std::fs::write(&tmp, &out).map_err(|e| format!("{tmp}: {e}"))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("{path}: {e}"))
    }

    pub fn positions(&self) -> usize {
        self.map.len()
    }

    pub fn entries(&self) -> usize {
        self.map.values().map(Vec::len).sum()
    }

    /// The scored moves of `pos`, best first, and the quick search's move if
    /// one was stored, if the position was searched for at least `ms`.
    pub fn get(&self, pos: &Position, ms: u64) -> Option<(Vec<(Move, i32)>, Option<Move>)> {
        let stored = self.map.get(&book::hash(pos))?;
        let legal = legal_moves(pos);
        let (mut out, mut quick) = (Vec::new(), None);
        for &(raw, _, learn) in stored {
            if ((learn >> 16 & 0x7fff) as u64) * 100 < ms.max(1) {
                return None;
            }
            let mv = decode(pos, raw, &legal)?;
            if learn >> 31 != 0 {
                quick = Some(mv);
            }
            out.push((mv, (learn & 0xffff) as i32 - 32768));
        }
        out.sort_by_key(|m| -m.1);
        (!out.is_empty()).then_some((out, quick))
    }

    /// Store a position of the tree with `play` as the move to play; without
    /// one (the other side's position) no move is to be played, and what is
    /// stored for a position that has one is left alone.
    pub fn set(&mut self, key: u64, node: &Node, play: Option<Move>) {
        if play.is_none() && self.map.get(&key).is_some_and(|e| e.iter().any(|m| m.1 > 0)) {
            return;
        }
        let tenths = node.ms.div_ceil(100).min(0x7fff) as u32;
        let stored = node
            .lines
            .iter()
            .map(|&(mv, cp, _)| {
                let quick = (node.predicted == Some(mv)) as u32;
                let learn = quick << 31 | tenths << 16 | (cp.unwrap_or(0).clamp(-32000, 32000) + 32768) as u32;
                (encode(mv), if Some(mv) == play { BEST_WEIGHT } else { 0 }, learn)
            })
            .collect();
        self.map.insert(key, stored);
    }
}
