//! Limited playing strength (`UCI_LimitStrength` / `UCI_Elo`).
//!
//! A weakened engine searches every root move to a shallow depth and then
//! plays the move whose score is highest after random noise has been added
//! to each. Depth and noise both follow the requested rating: a strong level
//! searches deeper and is disturbed less, a weak one looks one move ahead and
//! often prefers a move that loses material.
//!
//! The rating scale is the one Stockfish's `UCI_Elo` uses, where the two
//! overlap; [`TABLE`] was measured in matches against Stockfish at several
//! `UCI_Elo` settings and, below Stockfish's minimum of 1320, between
//! neighbouring levels of this engine (see `tools/calibrate.py`).

use crate::position::Move;
use crate::search::{MATE, MATE_IN_MAX, NORMALIZE_PAWN};

pub const MIN_ELO: i32 = 400;
pub const MAX_ELO: i32 = 2800;
pub const DEFAULT_ELO: i32 = 1500;

/// How a search is weakened.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strength {
    /// Search depth; the fraction is the chance of searching one ply deeper.
    pub depth: f64,
    /// Standard deviation, in centipawns, of the noise added to each move's score.
    pub noise: f64,
}

/// Measured levels, weakest first: (Elo, depth, noise).
const TABLE: [(i32, f64, f64); 21] = [
    (383, 1.00, 350.0),
    (450, 1.00, 300.0),
    (550, 1.00, 250.0),
    (654, 1.00, 210.0),
    (797, 1.00, 170.0),
    (914, 1.00, 140.0),
    (1042, 1.00, 110.0),
    (1199, 1.50, 80.0),
    (1276, 2.00, 60.0),
    (1413, 2.23, 56.3),
    (1434, 2.50, 52.0),
    (1448, 2.90, 46.4),
    (1517, 3.00, 45.0),
    (1599, 3.50, 38.0),
    (1831, 4.00, 32.0),
    (2080, 4.50, 27.0),
    (2166, 4.75, 24.5),
    (2316, 5.00, 22.0),
    (2513, 6.00, 14.0),
    (2653, 7.00, 8.0),
    (2835, 8.00, 0.0),
];

impl Strength {
    /// The level that plays at `elo`, interpolated between the measured ones.
    pub fn from_elo(elo: i32) -> Strength {
        let elo = elo.clamp(MIN_ELO, MAX_ELO);
        let i = TABLE.windows(2).position(|w| elo <= w[1].0).unwrap_or(TABLE.len() - 2);
        let ((e0, d0, n0), (e1, d1, n1)) = (TABLE[i], TABLE[i + 1]);
        let t = (elo - e0) as f64 / (e1 - e0) as f64;
        Strength { depth: d0 + t * (d1 - d0), noise: n0 + t * (n1 - n0) }
    }

    /// Depth for one search: `depth` rounded up or down at random, so that the
    /// average over a game is the fractional value.
    pub fn search_depth(&self) -> i32 {
        let whole = self.depth.floor();
        (whole as i32 + (uniform() < self.depth - whole) as i32).max(1)
    }

    /// Root moves to score: all of them, unless the best is played anyway.
    pub fn multipv(&self) -> usize {
        if self.noise <= 0.0 {
            1
        } else {
            256
        }
    }

    /// Choose among root moves given with their search scores, best first.
    pub fn pick(&self, lines: &[(Move, i32, Move)]) -> usize {
        if self.noise <= 0.0 {
            return 0;
        }
        let mut best = (0, f64::NEG_INFINITY);
        for (i, &(_, score, _)) in lines.iter().enumerate() {
            let v = perceived(score) + self.noise * gaussian();
            if v > best.1 {
                best = (i, v);
            }
        }
        best.0
    }
}

/// A search score in centipawns as a fallible player sees it: beyond six
/// pawns the differences are compressed, so that a decided game stays decided
/// whichever winning move is played, while a quick mate still stands out.
fn perceived(score: i32) -> f64 {
    let cp = if score >= MATE_IN_MAX {
        3000.0 - 50.0 * ((MATE - score + 1) / 2).min(40) as f64
    } else if score <= -MATE_IN_MAX {
        -3000.0 + 50.0 * ((MATE + score) / 2).min(40) as f64
    } else {
        (score as f64 * 100.0 / NORMALIZE_PAWN as f64).clamp(-1000.0, 1000.0)
    };
    const KNEE: f64 = 600.0;
    if cp.abs() <= KNEE {
        cp
    } else {
        cp.signum() * (KNEE + (cp.abs() - KNEE) / 4.0)
    }
}

fn random() -> u64 {
    use std::cell::Cell;
    thread_local! {
        static STATE: Cell<u64> = Cell::new(crate::clock::seed());
    }
    STATE.with(|s| {
        let mut x = s.get();
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        s.set(x);
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    })
}

/// Uniform in [0, 1).
fn uniform() -> f64 {
    (random() >> 11) as f64 / (1u64 << 53) as f64
}

/// Standard normal deviate (Box-Muller).
fn gaussian() -> f64 {
    let u = (1.0 - uniform()).max(f64::MIN_POSITIVE);
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * uniform()).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_monotonic() {
        for w in TABLE.windows(2) {
            assert!(w[0].0 < w[1].0 && w[0].1 <= w[1].1 && w[0].2 >= w[1].2, "{w:?}");
        }
        assert!(TABLE[0].0 <= MIN_ELO && MAX_ELO <= TABLE[TABLE.len() - 1].0);
    }

    #[test]
    fn interpolates_between_levels() {
        for elo in MIN_ELO..=MAX_ELO {
            let (a, b) = (Strength::from_elo(elo), Strength::from_elo((elo + 1).min(MAX_ELO)));
            assert!(a.depth <= b.depth && a.noise >= b.noise);
        }
        let (e, d, n) = TABLE[3];
        assert_eq!(Strength::from_elo(e), Strength { depth: d, noise: n });
    }

    #[test]
    fn perceived_keeps_the_order() {
        let scores = [-MATE + 2, -MATE + 20, -5000, -2000, -300, 0, 300, 2000, 5000, MATE - 21, MATE - 1];
        for w in scores.windows(2) {
            assert!(perceived(w[0]) <= perceived(w[1]), "{w:?}");
        }
        assert!(perceived(MATE - 1) > perceived(MATE - 21));
    }

    #[test]
    fn no_noise_plays_the_best_move() {
        let lines = [(Move::NONE, 50, Move::NONE), (Move::NONE, 40, Move::NONE)];
        assert_eq!(Strength { depth: 5.0, noise: 0.0 }.pick(&lines), 0);
    }
}
