//! Opening preparation: a small Polyglot book the engine writes for itself.
//!
//! `prepare` (see `Engine::prepare` in uci.rs) searches the positions of an
//! opening line far longer than a game allows and stores what it finds here.
//! Each position keeps the move to play with weight `BEST_WEIGHT` and its
//! other candidate moves with weight zero, which are never played. The `learn`
//! field of an entry holds how long the position was searched (tenths of a
//! second, high 16 bits; zero for a move taken from the book) and the move's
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
}

impl Node {
    /// A searched position: `scored` best first; moves within `margin` of the
    /// best are the ones a player chooses from.
    pub fn searched(scored: &[(Move, i32)], margin: i32, ms: u64) -> Node {
        let top = scored.first().map_or(0, |l| l.1);
        let share = |cp: i32| if top - cp <= margin { (-((top - cp) as f64) / margin.max(1) as f64).exp() } else { 0.0 };
        Node { lines: scored.iter().map(|&(m, cp)| (m, Some(cp), share(cp))).collect(), ms }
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
}

/// The move to play in every position of `tree`, keyed like the tree by
/// Polyglot key: each side's positions are decided as if that side prepared.
pub fn choose(tree: &HashMap<u64, Node>, root: &Position, model: &Model) -> HashMap<u64, Move> {
    let mut choice = HashMap::new();
    for side in [WHITE, BLACK] {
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
    for &(mv, cp, share) in &node.lines {
        // Past the tree a move is worth what its search said; an unsearched
        // book move is an open question, better than a known draw.
        let leaf = || match cp {
            Some(0) => -model.contempt as f64,
            Some(c) => (if ours { c } else { -c }) as f64,
            None => 0.0,
        };
        let v = value(tree, &pos.make(mv), side, model, memo, path, choice).unwrap_or_else(leaf).clamp(-600.0, 600.0);
        if ours {
            if share > 0.0 && best.map_or(true, |b| v > b.0) {
                best = Some((v, mv));
            }
        } else {
            // A book position: the book's weights. A searched one: by score.
            let p = match cp {
                Some(c) => (-((top - c) as f64) / model.err.max(1) as f64).exp(),
                None => share,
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

    /// The scored moves of `pos`, best first, if it was searched for at least `ms`.
    pub fn get(&self, pos: &Position, ms: u64) -> Option<Vec<(Move, i32)>> {
        let stored = self.map.get(&book::hash(pos))?;
        let legal = legal_moves(pos);
        let mut out = Vec::new();
        for &(raw, _, learn) in stored {
            if ((learn >> 16) as u64) * 100 < ms.max(1) {
                return None;
            }
            out.push((decode(pos, raw, &legal)?, (learn & 0xffff) as i32 - 32768));
        }
        out.sort_by_key(|m| -m.1);
        (!out.is_empty()).then_some(out)
    }

    /// Store a position of the tree with `play` as the move to play.
    pub fn set(&mut self, key: u64, node: &Node, play: Move) {
        let tenths = node.ms.div_ceil(100).min(0xffff) as u32;
        let stored = node
            .lines
            .iter()
            .map(|&(mv, cp, _)| {
                let learn = tenths << 16 | (cp.unwrap_or(0).clamp(-32000, 32000) + 32768) as u32;
                (encode(mv), if mv == play { BEST_WEIGHT } else { 0 }, learn)
            })
            .collect();
        self.map.insert(key, stored);
    }
}
