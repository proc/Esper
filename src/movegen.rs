//! Pseudo-legal move generation (check-evasion aware) and perft.

use crate::bitboard::*;
use crate::position::*;

pub const MAX_MOVES: usize = 256;

/// Fixed-capacity move list. Slots past `len` are never read, so they are left
/// uninitialised: filling 256 moves on every creation showed up in profiles.
#[derive(Clone, Copy)]
pub struct MoveList {
    moves: [std::mem::MaybeUninit<Move>; MAX_MOVES],
    pub len: usize,
}

impl Default for MoveList {
    fn default() -> Self {
        Self::new()
    }
}

impl MoveList {
    #[inline(always)]
    pub fn new() -> MoveList {
        MoveList { moves: [std::mem::MaybeUninit::uninit(); MAX_MOVES], len: 0 }
    }
    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        // SAFETY: the first `len` slots have been written by `push`.
        unsafe { std::slice::from_raw_parts(self.moves.as_ptr() as *const Move, self.len) }
    }
}

/// Destination cursor for `generate_into`, allowing callers such as the search
/// move picker to stream generated moves straight into scored-move buffers
/// while keeping the write pointer in a register.
pub trait MoveSink {
    fn push(&mut self, m: Move);
}

/// Where `generate` writes next. A local of the generator, so the position
/// stays in a register: pushing through the list itself reloaded and stored
/// its length around every move, as the compiler cannot tell the two apart.
struct MoveCursor {
    p: *mut Move,
}

impl MoveSink for MoveCursor {
    #[inline(always)]
    fn push(&mut self, m: Move) {
        // SAFETY: a position has fewer pseudo-legal moves than the list holds.
        unsafe {
            self.p.write(m);
            self.p = self.p.add(1);
        }
    }
}

#[inline(always)]
fn push_promos<S: MoveSink>(list: &mut S, from: usize, to: usize, capture: bool) {
    let base = FLAG_PROMO | if capture { FLAG_CAPTURE } else { 0 };
    list.push(Move::new(from, to, base | 3));
    list.push(Move::new(from, to, base));
    list.push(Move::new(from, to, base | 2));
    list.push(Move::new(from, to, base | 1));
}

/// Generate pseudo-legal moves. `noisy` selects captures and promotions,
/// `quiet` everything else. When in check only evasions are produced.
pub fn generate(pos: &Position, list: &mut MoveList, noisy: bool, quiet: bool) {
    let base = list.moves.as_mut_ptr() as *mut Move;
    // SAFETY: `len <= MAX_MOVES`.
    let mut cur = MoveCursor { p: unsafe { base.add(list.len) } };
    generate_into(pos, &mut cur, noisy, quiet);
    // SAFETY: the cursor only moved forward from `base`.
    list.len = unsafe { cur.p.offset_from(base) } as usize;
    debug_assert!(list.len <= MAX_MOVES);
}

#[inline(always)]
pub fn generate_into<S: MoveSink>(pos: &Position, list: &mut S, noisy: bool, quiet: bool) {
    let us = pos.stm;
    let them = us ^ 1;
    let occ = pos.occ();
    let ours = pos.by_color[us];
    let theirs = pos.by_color[them];
    let empty = !occ;
    let ksq = pos.king_sq(us);

    // King moves are never restricted by the evasion target.
    let mut kmask = 0;
    if noisy {
        kmask |= theirs;
    }
    if quiet {
        kmask |= empty;
    }
    let mut katt = king_attacks(ksq) & kmask;
    while katt != 0 {
        let to = pop_lsb(&mut katt);
        list.push(Move::new(ksq, to, if theirs & bit(to) != 0 { FLAG_CAPTURE } else { FLAG_QUIET }));
    }

    let mut target = !0u64;
    if pos.checkers != 0 {
        if more_than_one(pos.checkers) {
            return;
        }
        target = between(ksq, lsb(pos.checkers)) | pos.checkers;
    }

    // Pawns
    let pawns = pos.pieces(us, PAWN);
    let (rank7, rank3) = if us == WHITE { (RANK_7, RANK_3) } else { (RANK_2, RANK_6) };
    let fwd = |b: u64| if us == WHITE { b << 8 } else { b >> 8 };
    let back = |s: usize, d: usize| if us == WHITE { s - d } else { s + d };
    let promo_pawns = pawns & rank7;
    let other_pawns = pawns & !rank7;

    // Promotion pushes: the queen promotion is noisy, under-promotions are quiet
    // (Stockfish's split).
    if noisy || quiet {
        let mut b = fwd(promo_pawns) & empty & target;
        while b != 0 {
            let to = pop_lsb(&mut b);
            let from = back(to, 8);
            if noisy {
                list.push(Move::new(from, to, FLAG_PROMO | 3));
            }
            if quiet {
                list.push(Move::new(from, to, FLAG_PROMO));
                list.push(Move::new(from, to, FLAG_PROMO | 2));
                list.push(Move::new(from, to, FLAG_PROMO | 1));
            }
        }
    }
    if noisy {
        let mut pp = promo_pawns;
        while pp != 0 {
            let from = pop_lsb(&mut pp);
            let mut att = pawn_attacks(us, from) & theirs & target;
            while att != 0 {
                push_promos(list, from, pop_lsb(&mut att), true);
            }
        }
        // Captures (bitboard-parallel shifts)
        let cap_target = theirs & target;
        let (mut cap_l, mut cap_r) = if us == WHITE {
            (((other_pawns & !FILE_A) << 7) & cap_target, ((other_pawns & !FILE_H) << 9) & cap_target)
        } else {
            (((other_pawns & !FILE_A) >> 9) & cap_target, ((other_pawns & !FILE_H) >> 7) & cap_target)
        };
        while cap_l != 0 {
            let to = pop_lsb(&mut cap_l);
            let from = if us == WHITE { to - 7 } else { to + 9 };
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
        while cap_r != 0 {
            let to = pop_lsb(&mut cap_r);
            let from = if us == WHITE { to - 9 } else { to + 7 };
            list.push(Move::new(from, to, FLAG_CAPTURE));
        }
        // En passant
        if pos.ep != NO_SQ {
            let ep = pos.ep as usize;
            // When in check, ep is only useful if it captures the checker or blocks.
            if pos.checkers == 0 || target & (bit(ep) | bit(ep ^ 8)) != 0 {
                let mut att = pawn_attacks(them, ep) & other_pawns;
                while att != 0 {
                    list.push(Move::new(pop_lsb(&mut att), ep, FLAG_EP));
                }
            }
        }
    }
    if quiet {
        let single = fwd(other_pawns) & empty;
        let mut b = single & target;
        while b != 0 {
            let to = pop_lsb(&mut b);
            list.push(Move::new(back(to, 8), to, FLAG_QUIET));
        }
        let mut d = fwd(single & rank3) & empty & target;
        while d != 0 {
            let to = pop_lsb(&mut d);
            list.push(Move::new(back(to, 16), to, FLAG_DOUBLE));
        }
    }

    let mut mask = 0;
    if noisy {
        mask |= theirs;
    }
    if quiet {
        mask |= empty;
    }
    mask &= target;

    let mut knights = pos.pieces(us, KNIGHT);
    while knights != 0 {
        let from = pop_lsb(&mut knights);
        let mut att = knight_attacks(from) & mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from, to, if theirs & bit(to) != 0 { FLAG_CAPTURE } else { FLAG_QUIET }));
        }
    }
    let mut diag = ours & (pos.by_type[BISHOP] | pos.by_type[QUEEN]);
    while diag != 0 {
        let from = pop_lsb(&mut diag);
        let mut att = bishop_attacks(from, occ) & mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from, to, if theirs & bit(to) != 0 { FLAG_CAPTURE } else { FLAG_QUIET }));
        }
    }
    let mut orth = ours & (pos.by_type[ROOK] | pos.by_type[QUEEN]);
    while orth != 0 {
        let from = pop_lsb(&mut orth);
        let mut att = rook_attacks(from, occ) & mask;
        while att != 0 {
            let to = pop_lsb(&mut att);
            list.push(Move::new(from, to, if theirs & bit(to) != 0 { FLAG_CAPTURE } else { FLAG_QUIET }));
        }
    }

    if quiet && pos.checkers == 0 {
        // Castling is encoded as the king's move to the g- or c-file (in
        // Chess960 that can be its own square).
        if pos.can_castle(true) {
            list.push(Move::new(ksq, 56 * us + 6, FLAG_KCASTLE));
        }
        if pos.can_castle(false) {
            list.push(Move::new(ksq, 56 * us + 2, FLAG_QCASTLE));
        }
    }
}

pub fn legal_moves(pos: &Position) -> Vec<Move> {
    let mut list = MoveList::new();
    generate(pos, &mut list, true, true);
    list.as_slice().iter().copied().filter(|&m| pos.is_legal(m)).collect()
}

pub fn has_legal_move(pos: &Position) -> bool {
    let mut list = MoveList::new();
    generate(pos, &mut list, true, true);
    list.as_slice().iter().any(|&m| pos.is_legal(m))
}

/// Read a UCI move. Castling is accepted as the king taking its own rook, and
/// also as the king's two-square move unless `UCI_Chess960` is on (there that
/// string can be an ordinary king move).
pub fn parse_move(pos: &Position, s: &str) -> Option<Move> {
    parse_move_as(pos, s, chess960())
}

/// `parse_move` with the `UCI_Chess960` setting given.
pub fn parse_move_as(pos: &Position, s: &str, c960: bool) -> Option<Move> {
    let s = s.to_ascii_lowercase();
    legal_moves(pos).into_iter().find(|&m| {
        if m.is_castle() {
            let rsq = pos.castle_rook(pos.stm, m.flag() == FLAG_KCASTLE);
            Move::new(m.from(), rsq, FLAG_QUIET).to_uci() == s || (!c960 && m.to_uci() == s)
        } else {
            m.to_uci() == s
        }
    })
}

/// Standard algebraic notation for a legal move.
pub fn to_san(pos: &Position, m: Move) -> String {
    let (from, to) = (m.from(), m.to());
    let sq = |s: usize| format!("{}{}", (b'a' + (s & 7) as u8) as char, (b'1' + (s >> 3) as u8) as char);
    let mut san = String::new();
    if m.flag() == FLAG_KCASTLE {
        san.push_str("O-O");
    } else if m.flag() == FLAG_QCASTLE {
        san.push_str("O-O-O");
    } else {
        let pt = piece_type(pos.board[from]);
        if pt == PAWN {
            if m.is_capture() {
                san.push((b'a' + (from & 7) as u8) as char);
            }
        } else {
            san.push(b" PNBRQK"[pt] as char);
            // Disambiguate against other pieces of the same kind that can go there.
            let others: Vec<usize> = legal_moves(pos)
                .into_iter()
                .filter(|o| o.to() == to && o.from() != from && piece_type(pos.board[o.from()]) == pt)
                .map(|o| o.from())
                .collect();
            if !others.is_empty() {
                if others.iter().all(|&o| o & 7 != from & 7) {
                    san.push((b'a' + (from & 7) as u8) as char);
                } else if others.iter().all(|&o| o >> 3 != from >> 3) {
                    san.push((b'1' + (from >> 3) as u8) as char);
                } else {
                    san.push_str(&sq(from));
                }
            }
        }
        if m.is_capture() {
            san.push('x');
        }
        san.push_str(&sq(to));
        if m.is_promo() {
            san.push('=');
            san.push(b" PNBRQK"[m.promo_type()] as char);
        }
    }
    let next = pos.make(m);
    if next.in_check() {
        san.push(if legal_moves(&next).is_empty() { '#' } else { '+' });
    }
    san
}

/// Find the legal move a SAN string refers to (check marks and annotations are
/// ignored, as is surplus disambiguation).
pub fn parse_san(pos: &Position, san: &str) -> Option<Move> {
    let clean = |s: &str| s.chars().filter(|c| !"+#!?=".contains(*c)).collect::<String>().replace('0', "O");
    let want = clean(san);
    let moves = legal_moves(pos);
    if let Some(&m) = moves.iter().find(|&&m| clean(&to_san(pos, m)) == want) {
        return Some(m);
    }
    // Fully disambiguated form, e.g. "Nb1d2".
    moves.into_iter().find(|&m| {
        let pt = piece_type(pos.board[m.from()]);
        if pt == PAWN || m.is_castle() {
            return false;
        }
        let u = m.to_uci();
        let full = format!("{}{}{}{}", b" PNBRQK"[pt] as char, &u[..2], if m.is_capture() { "x" } else { "" }, &u[2..4]);
        full == want
    })
}

pub fn perft(pos: &Position, depth: u32) -> u64 {
    let mut list = MoveList::new();
    generate(pos, &mut list, true, true);
    let mut nodes = 0;
    for &m in list.as_slice() {
        if !pos.is_legal(m) {
            continue;
        }
        if depth <= 1 {
            nodes += 1;
        } else {
            nodes += perft(&pos.make(m), depth - 1);
        }
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Positions from the published Chess960 perft suite, and hand-made ones
    /// for king/rook swaps, a king that castles in place and a castling rook
    /// shielding the king's landing square (counts checked with python-chess).
    const CHESS960_PERFT: [(&str, [u64; 4]); 10] = [
        ("bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 0 1", [21, 528, 12189, 326672]),
        ("2nnrbkr/p1qppppp/8/1ppb4/6PP/3PP3/PPP2P2/BQNNRBKR w HEhe - 0 1", [21, 807, 18002, 667366]),
        ("qnr1bkrb/pppp2pp/3np3/5p2/8/P2P2P1/NPP1PP1P/QN1RBKRB w GDg - 0 1", [33, 823, 26895, 713420]),
        ("bnqnrbkr/1pp2pp1/p7/3pP2p/4P1P1/8/PPPP3P/BNQNRBKR w HEhe d6 0 1", [31, 984, 28677, 962591]),
        ("nqn2krb/p1prpppp/1pbp4/7P/5P2/8/PPPPPKP1/NQNRB1RB w g - 0 1", [21, 461, 10608, 248069]),
        ("1r3kr1/8/8/8/8/8/8/1R3KR1 w GBgb - 0 1", [23, 439, 9836, 209468]),
        ("1rk3r1/8/8/8/8/8/8/1RK3R1 w GBgb - 0 1", [23, 442, 9940, 214105]),
        ("k7/8/8/8/8/8/8/qRK5 w B - 0 1", [4, 47, 592, 11702]),
        ("k7/8/8/8/8/8/8/4KRr1 w F - 0 1", [5, 51, 736, 10460]),
        ("2k5/8/8/8/8/8/8/1RK2b2 w B - 0 1", [13, 125, 1995, 22661]),
    ];

    #[test]
    fn chess960_perft() {
        crate::bitboard::init();
        for (fen, counts) in CHESS960_PERFT {
            let pos = Position::from_fen(fen).unwrap();
            for (d, &n) in counts.iter().enumerate() {
                assert_eq!(perft(&pos, d as u32 + 1), n, "{fen} depth {}", d + 1);
            }
        }
    }

    /// Random Chess960 games: keys, FEN round trips, check detection and
    /// hash-move validation must agree with a plain make.
    #[test]
    fn chess960_consistency() {
        crate::bitboard::init();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut castles = 0;
        for (fen, _) in CHESS960_PERFT {
            for _ in 0..20 {
                let mut pos = Position::from_fen(fen).unwrap();
                for _ in 0..40 {
                    let moves = legal_moves(&pos);
                    if moves.is_empty() {
                        break;
                    }
                    for &m in &moves {
                        let next = pos.make(m);
                        assert!(pos.is_pseudo_legal(m), "{} {}", pos.to_fen(), m.to_uci());
                        assert_eq!(pos.key_after(m), next.key);
                        assert_eq!(Position::from_fen(&next.to_fen()).unwrap().key, next.key, "{}", next.to_fen());
                        assert_eq!(pos.gives_check(m), next.checkers != 0);
                        assert!(parse_move_as(&pos, &pos.move_to_uci_as(m, true), true) == Some(m));
                    }
                    // A castle that is not legal here must not pass as a hash move.
                    let us = pos.stm;
                    for (to, flag) in [(56 * us + 6, FLAG_KCASTLE), (56 * us + 2, FLAG_QCASTLE)] {
                        let m = Move::new(pos.king_sq(us), to, flag);
                        assert_eq!(pos.is_pseudo_legal(m) && pos.is_legal(m), moves.contains(&m));
                    }
                    let castle = moves.iter().copied().find(|m| m.is_castle());
                    let m = match castle {
                        Some(c) if rnd() % 2 == 0 => {
                            castles += 1;
                            c
                        }
                        _ => moves[(rnd() % moves.len() as u64) as usize],
                    };
                    pos = pos.make(m);
                }
            }
        }
        assert!(castles > 50);
    }

    #[test]
    fn castling_notation() {
        crate::bitboard::init();
        let std = Position::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1").unwrap();
        let oo = parse_move_as(&std, "e1g1", false).unwrap();
        assert!(oo.is_castle());
        assert_eq!(std.move_to_uci_as(oo, false), "e1g1");
        assert_eq!(std.move_to_uci_as(oo, true), "e1h1");
        assert_eq!(parse_move_as(&std, "e1a1", false).map(|m| m.flag()), Some(FLAG_QCASTLE));
        assert!(parse_move_as(&std, "e1g1", true).is_none());
        // King f1, rook g1: "f1g1" is the king taking its rook, i.e. castling.
        let p = Position::from_fen("1r3kr1/pppppppp/8/8/8/8/PPPPPPPP/1R3KR1 w GBgb - 0 1").unwrap();
        let m = parse_move_as(&p, "f1g1", true).unwrap();
        assert_eq!(m.flag(), FLAG_KCASTLE);
        let next = p.make(m);
        assert_eq!(next.to_fen(), "1r3kr1/pppppppp/8/8/8/8/PPPPPPPP/1R3RK1 b kq - 1 1");
        assert_eq!(p.make(parse_move_as(&p, "f1b1", true).unwrap()).to_fen(), "1r3kr1/pppppppp/8/8/8/8/PPPPPPPP/2KR2R1 b kq - 1 1");
    }
}
