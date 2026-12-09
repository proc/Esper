//! Threat inputs: one network input for each "this piece on this square attacks
//! that piece on that square", so the network is told about attacks and
//! defences instead of having to work them out from where the pieces stand.
//!
//! This file only numbers the inputs (and, further down, the pawn-pair inputs
//! and the kinds of position the network's heads are chosen by). It depends on
//! nothing else, because the trainer (`trainer/src/main.rs`) compiles the same
//! file: the two must agree on every index.
//!
//! Everything here is from one perspective, on that perspective's oriented
//! board: its own pieces move up the board (a black perspective is flipped top
//! to bottom) and its king is on files a-d (otherwise the board is mirrored
//! left to right), exactly as for the piece inputs.
//!
//! An attack is a real one on the current board: a pawn's two capture squares,
//! a knight's moves, a slider's ray up to and including the first piece on it.
//! The attacked piece may be of either colour (a defence counts). Which pairs
//! count is Stockfish's choice for its own threat inputs, the same one the
//! embedded network in nnue.rs uses, so the engine can share that code:
//!
//!   - kings neither attack nor are attacked;
//!   - a pawn's attacks count on knights and rooks only, a bishop's and a
//!     rook's on everything but queens, a knight's and a queen's on everything;
//!   - two pieces of one type attacking each other are one fact, not two: it
//!     is counted from the higher square (except own pawns, which never attack
//!     each other, so "own pawn defends own pawn" counts whichever way).
//!
//! The numbering is Stockfish's too:
//!
//!   index = OFFSET[attacker] + SLOT[attacker type][attacked] * PAIRS[geometry]
//!           + FIRST[geometry][from] + (attack squares of `from` below `to`)

/// Attack geometries: own pawn, enemy pawn, knight, bishop, rook, queen, king.
const GEOMETRIES: usize = 7;

struct Tables {
    /// Squares a piece of this geometry on `from` attacks on an empty board.
    attacks: [[u64; 64]; GEOMETRIES],
    /// How many (from, to) pairs of the geometry come before `from`'s.
    first: [[u16; 64]; GEOMETRIES],
    /// (from, to) pairs of the geometry.
    pairs: [usize; GEOMETRIES],
    /// First index of each kind of piece as attacker: own pawn..king, enemy
    /// pawn..king.
    offset: [usize; 12],
    count: usize,
}

const fn ray(sq: usize, df: i32, dr: i32, far: bool) -> u64 {
    let (mut f, mut r) = ((sq % 8) as i32 + df, (sq / 8) as i32 + dr);
    let mut bb = 0u64;
    while f >= 0 && f < 8 && r >= 0 && r < 8 {
        bb |= 1 << (r * 8 + f);
        if !far {
            break;
        }
        f += df;
        r += dr;
    }
    bb
}

const fn steps(sq: usize, dirs: &[(i32, i32)], far: bool) -> u64 {
    let (mut bb, mut i) = (0u64, 0);
    while i < dirs.len() {
        bb |= ray(sq, dirs[i].0, dirs[i].1, far);
        i += 1;
    }
    bb
}

const DIAGONAL: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const STRAIGHT: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const KNIGHT: [(i32, i32); 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];

/// Which types (pawn..king) each attacker type's attacks count on, as the slot
/// the attacked type takes in the numbering, and how many slots that is.
const SLOT: [[i8; 6]; 6] = [
    [-1, 0, -1, 1, -1, -1],
    [0, 1, 2, 3, 4, -1],
    [0, 1, 2, 3, -1, -1],
    [0, 1, 2, 3, -1, -1],
    [0, 1, 2, 3, 4, -1],
    [-1, -1, -1, -1, -1, -1],
];
const SLOTS: [usize; 6] = [2, 5, 4, 4, 5, 0];

/// The geometry of a kind of piece (own pawn..king, enemy pawn..king).
const fn geometry(attacker: usize) -> usize {
    match attacker {
        0 => 0,
        6 => 1,
        a => a % 6 + 1,
    }
}

const fn build() -> Tables {
    let mut t = Tables {
        attacks: [[0; 64]; GEOMETRIES],
        first: [[0; 64]; GEOMETRIES],
        pairs: [0; GEOMETRIES],
        offset: [0; 12],
        count: 0,
    };
    let mut sq = 0;
    while sq < 64 {
        // Pawns stand on the second to seventh ranks only.
        if sq >= 8 && sq < 56 {
            t.attacks[0][sq] = steps(sq, &[(-1, 1), (1, 1)], false);
            t.attacks[1][sq] = steps(sq, &[(-1, -1), (1, -1)], false);
        }
        t.attacks[2][sq] = steps(sq, &KNIGHT, false);
        t.attacks[3][sq] = steps(sq, &DIAGONAL, true);
        t.attacks[4][sq] = steps(sq, &STRAIGHT, true);
        t.attacks[5][sq] = t.attacks[3][sq] | t.attacks[4][sq];
        t.attacks[6][sq] = steps(sq, &DIAGONAL, false) | steps(sq, &STRAIGHT, false);
        sq += 1;
    }
    let mut g = 0;
    while g < GEOMETRIES {
        let mut sq = 0;
        while sq < 64 {
            t.first[g][sq] = t.pairs[g] as u16;
            t.pairs[g] += t.attacks[g][sq].count_ones() as usize;
            sq += 1;
        }
        g += 1;
    }
    let mut a = 0;
    while a < 12 {
        t.offset[a] = t.count;
        t.count += 2 * SLOTS[a % 6] * t.pairs[geometry(a)];
        a += 1;
    }
    t
}

static TABLES: Tables = build();

/// Number of threat inputs per perspective.
pub const COUNT: usize = build().count;

/// The input for a piece of kind `attacker` on `from` attacking a piece of
/// kind `attacked` on `to`, or none if that pair does not count. Kinds are own
/// pawn..king 0..6, enemy pawn..king 6..12; squares are oriented.
#[inline(always)]
pub fn index(attacker: usize, from: usize, attacked: usize, to: usize) -> Option<usize> {
    let (at, vt) = (attacker % 6, attacked % 6);
    let slot = SLOT[at][vt];
    let enemy = attacker / 6 != attacked / 6;
    if slot < 0 || (at == vt && (enemy || at != 0) && from < to) {
        return None;
    }
    let g = geometry(attacker);
    let below = TABLES.attacks[g][from] & ((1u64 << to) - 1);
    let slot = attacked / 6 * SLOTS[at] + slot as usize;
    Some(TABLES.offset[attacker] + slot * TABLES.pairs[g] + TABLES.first[g][from] as usize + below.count_ones() as usize)
}

/// Every threat input of an oriented board, the plain way: `board[sq]` is 0
/// for an empty square, else 1 + the piece's kind. The trainer uses this; the
/// engine keeps its inputs up to date move by move and is tested against it.
pub fn for_each(board: &[u8; 64], mut f: impl FnMut(usize)) {
    for from in 0..64 {
        if board[from] == 0 {
            continue;
        }
        let attacker = board[from] as usize - 1;
        let mut hit = |to: usize| {
            if let Some(i) = index(attacker, from, board[to] as usize - 1, to) {
                f(i);
            }
        };
        let g = geometry(attacker);
        if g == 6 {
            continue;
        }
        if g < 3 {
            let mut bb = TABLES.attacks[g][from];
            while bb != 0 {
                let to = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                if board[to] != 0 {
                    hit(to);
                }
            }
            continue;
        }
        let dirs = [DIAGONAL, STRAIGHT];
        for (d, set) in dirs.iter().enumerate() {
            if (d == 0 && g == 4) || (d == 1 && g == 3) {
                continue;
            }
            for &(df, dr) in set {
                let (mut file, mut rank) = ((from % 8) as i32 + df, (from / 8) as i32 + dr);
                while (0..8).contains(&file) && (0..8).contains(&rank) {
                    let to = (rank * 8 + file) as usize;
                    if board[to] != 0 {
                        hit(to);
                        break;
                    }
                    file += df;
                    rank += dr;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pawn-pair inputs: one input for each two pawns (of either colour) standing
// on the same file or on neighbouring files, so the network is told about
// pawn structure (doubled, connected, blocked, passed) two pawns at a time.
// Stockfish's choice and numbering again: a pawn's number is its square less
// 8 (pawns stand on the second to seventh ranks), plus 48 for an enemy pawn,
// and the pair of pawns `hi > lo` is input `hi * (hi - 1) / 2 + lo`. Pairs
// more than a file apart have numbers too, which are never used.
// ---------------------------------------------------------------------------

/// Number of pawn-pair inputs per perspective.
pub const PAIRS: usize = 96 * 95 / 2;

/// The input for the pawns numbered `a` and `b` (see above; `a != b`).
#[inline(always)]
pub fn pair_index(a: usize, b: usize) -> usize {
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    hi * (hi - 1) / 2 + lo
}

/// Every pawn-pair input of an oriented board (as for `for_each`), numbered
/// from 0.
pub fn for_each_pair(board: &[u8; 64], mut f: impl FnMut(usize)) {
    // Each pawn's file and number, in square order.
    let mut pawns = [(0usize, 0usize); 48];
    let mut n = 0;
    for sq in 8..56 {
        match board[sq] {
            1 => pawns[n] = (sq % 8, sq - 8),
            7 => pawns[n] = (sq % 8, 48 + sq - 8),
            _ => continue,
        }
        n += 1;
    }
    for a in 1..n {
        for b in 0..a {
            if pawns[a].0.abs_diff(pawns[b].0) <= 1 {
                f(pair_index(pawns[a].1, pawns[b].1));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Material heads: which of the network's sets of later layers evaluates a
// position, chosen by what is on the board and not only by how much. This is
// Stockfish's choice of 192 kinds of position:
//
//   8 bands of piece count (1-4, 5-8, ... 29-32)
//   x 4: whether the side to move has a queen, and whether the other side has
//   x 3: pawns on both wings (files a-d and e-h), on one wing only, or none
//   x 2: whether either side has two or more pieces besides king and pawns
//
// Many of the 192 are rare or cannot happen, so a network keeps a set of
// layers for the common ones only, with a table from each kind to the set it
// uses (the trainer chooses; the table is in the network file).
// ---------------------------------------------------------------------------

/// Kinds of position `raw_head` tells apart.
pub const RAW_HEADS: usize = 192;

/// The kind of a position: `pieces` on the board, kings included; whether the
/// side to move and the other side have a queen; all pawns as a bitboard
/// (bit 0 = a1; mirroring and flipping the board do not change the answer);
/// and the larger of the two sides' counts of knights, bishops, rooks and
/// queens.
#[inline(always)]
pub fn raw_head(pieces: u32, queens: [bool; 2], pawns: u64, officers: u32) -> usize {
    const WING: u64 = 0x0F0F_0F0F_0F0F_0F0F;
    let band = ((pieces - 1) / 4) as usize;
    let queens = 2 * queens[0] as usize + queens[1] as usize;
    let layout = if pawns == 0 {
        2
    } else if pawns & WING != 0 && pawns & !WING != 0 {
        0
    } else {
        1
    };
    ((band * 4 + queens) * 3 + layout) * 2 + (officers >= 2) as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pawn_pairs_are_numbered_apart() {
        let mut seen = vec![false; PAIRS];
        for a in 0..96 {
            for b in 0..a {
                let i = pair_index(a, b);
                assert_eq!(i, pair_index(b, a));
                assert!(!seen[i]);
                seen[i] = true;
            }
        }
        assert!(seen.iter().all(|&s| s));
        // Own pawns a2, b3, d2 and an enemy pawn on b7: a2-b3, a2-b7 and
        // b3-b7 are within a file of each other; d2 is not within one of any.
        let mut board = [0u8; 64];
        (board[8], board[17], board[11], board[49]) = (1, 1, 1, 7);
        let mut got = Vec::new();
        for_each_pair(&board, |i| got.push(i));
        got.sort_unstable();
        let mut want = vec![pair_index(0, 9), pair_index(0, 48 + 41), pair_index(9, 48 + 41)];
        want.sort_unstable();
        assert_eq!(got, want);
    }

    #[test]
    fn heads_follow_the_material() {
        // The starting position: 32 pieces, both queens, pawns on both wings.
        assert_eq!(raw_head(32, [true, true], 0x00FF_0000_0000_FF00, 7), ((7 * 4 + 3) * 3) * 2 + 1);
        // King and pawn against king, the pawn on the h-file.
        assert_eq!(raw_head(3, [false, false], 1 << 15, 0), 2);
        // Bare queen against rook, the side to move having the rook.
        assert_eq!(raw_head(4, [false, true], 0, 1), (1 * 3 + 2) * 2);
        assert!(raw_head(32, [true, true], 1, 9) < RAW_HEADS);
    }

    #[test]
    fn the_count_is_what_the_geometry_says() {
        assert_eq!(TABLES.pairs, [84, 84, 336, 560, 896, 1456, 420]);
        assert_eq!(COUNT, 59_808);
    }

    #[test]
    fn every_pair_that_counts_has_its_own_index() {
        let mut seen = vec![false; COUNT];
        for attacker in 0..12 {
            for from in 0..64 {
                let mut bb = TABLES.attacks[geometry(attacker)][from];
                while bb != 0 {
                    let to = bb.trailing_zeros() as usize;
                    bb &= bb - 1;
                    for attacked in 0..12 {
                        if let Some(i) = index(attacker, from, attacked, to) {
                            assert!(!seen[i], "index {i} used twice");
                            seen[i] = true;
                        }
                    }
                }
            }
        }
        // Two pieces of one type facing each other use one of their two
        // indices, so the numbering has gaps; nothing reaches past its end.
        assert!(seen.iter().filter(|&&s| s).count() > COUNT * 4 / 5);
    }

    #[test]
    fn sliders_stop_at_the_first_piece() {
        // Own rook a1, own pawn a4, enemy queen a6 behind it, enemy knight d1.
        let mut board = [0u8; 64];
        board[0] = 1 + 3;
        board[24] = 1;
        board[40] = 1 + 6 + 4;
        board[3] = 1 + 6 + 1;
        let mut got = Vec::new();
        for_each(&board, |i| got.push(i));
        got.sort_unstable();
        // Rook on pawn, rook on knight, queen on pawn (down the file), and the
        // knight's own attacks hit nothing.
        let mut want = vec![index(3, 0, 0, 24).unwrap(), index(3, 0, 7, 3).unwrap(), index(10, 40, 0, 24).unwrap()];
        want.sort_unstable();
        assert_eq!(got, want);
    }
}
