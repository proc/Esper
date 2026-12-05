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
///
/// A fractional depth plays nearer its lower whole depth than its higher one
/// (the shallower searches make the mistakes that decide games), so strength
/// climbs steeply just below each whole depth; the rows between whole depths
/// are there to follow that curve.
const TABLE: [(i32, f64, f64); 21] = [
    (329, 1.0, 350.0),
    (415, 1.0, 300.0),
    (551, 1.0, 250.0),
    (663, 1.0, 210.0),
    (775, 1.0, 170.0),
    (872, 1.0, 140.0),
    (1005, 1.0, 110.0),
    (1176, 1.5, 80.0),
    (1267, 2.0, 60.0),
    (1440, 2.61, 50.4),
    (1559, 3.0, 45.0),
    (1628, 3.38, 40.2),
    (1839, 3.67, 36.0),
    (1875, 3.88, 33.5),
    (2093, 4.0, 32.0),
    (2139, 4.5, 27.0),
    (2205, 4.7, 25.0),
    (2417, 5.0, 22.0),
    (2581, 6.0, 14.0),
    (2695, 7.0, 8.0),
    (2828, 8.0, 0.0),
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

    /// Root moves to score. Small noise only ever reaches the best few moves.
    pub fn multipv(&self) -> usize {
        if self.noise <= 0.0 {
            1
        } else if self.noise < 25.0 {
            4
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
