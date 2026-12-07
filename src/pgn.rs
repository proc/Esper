//! Reading games from PGN files, for `datagen pgn=...`.
//!
//! Only what training data needs: the result, the starting position (the `FEN`
//! tag, when present), the main line's moves, and any evaluation recorded in a
//! comment after a move. Variations, annotation glyphs and other comments are
//! skipped.

use crate::movegen::parse_san;
use crate::position::*;

/// An evaluation found in the comment after a move.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Eval {
    /// `[%eval 0.35]` (Lichess): the position after the move, in centipawns
    /// from White's point of view.
    AfterWhite(i32),
    /// `{+0.35/12 0.5s}` (cutechess, fastchess, most GUIs): the engine's search
    /// score for the position before its move, in centipawns from the mover's
    /// point of view.
    BeforeMover(i32),
    /// The same kind of score from White's point of view, as some GUIs write it
    /// (much of CCRL). [`parse_game`] tells the two apart game by game.
    BeforeWhite(i32),
}

pub struct Game {
    pub start: Position,
    /// The main line, each move with the evaluation in its comment, if any.
    pub moves: Vec<(Move, Option<Eval>)>,
    /// White's result: 1.0, 0.5 or 0.0.
    pub result: f32,
    /// A move the parser could not read cut the game short.
    pub truncated: bool,
}

/// Games handed out together: game `i` of the batch is
/// `data[ends[i - 1]..ends[i]]` (from 0 for the first), and is game
/// `first + i` of the files.
pub struct Batch {
    pub first: u64,
    pub data: Vec<u8>,
    pub ends: Vec<usize>,
}

impl Batch {
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// The text of game `i` of the batch.
    pub fn game(&self, i: usize) -> std::borrow::Cow<'_, str> {
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        String::from_utf8_lossy(&self.data[start..self.ends[i]])
    }
}

/// Hands out the games of a list of PGN files, read as if the files were one.
/// A game is its tag lines and its movetext; it ends where a tag line follows
/// movetext. The files are read in large blocks and split into games without
/// copying each line, since one reader feeds every thread.
pub struct Reader {
    paths: std::vec::IntoIter<String>,
    file: Option<std::fs::File>,
    /// Bytes read but not handed out yet; they start at the start of a game.
    buf: Vec<u8>,
    /// Where the scan for game ends has got to in `buf`: always a line start.
    scanned: usize,
    /// The ends, in `buf`, of the complete games found so far.
    ends: Vec<usize>,
    /// The game being scanned has movetext, so the next tag line starts another.
    in_moves: bool,
    /// Every file has been read to its end.
    done: bool,
    /// The index of the next game to hand out.
    next: u64,
    /// Bytes of the files handed out so far, and the files' total size.
    handed: u64,
    total: u64,
}

impl Reader {
    /// Bytes read from a file at a time.
    const READ: usize = 8 << 20;

    pub fn new(paths: &[String]) -> Result<Reader, String> {
        let mut total = 0;
        for p in paths {
            std::fs::File::open(p).map_err(|e| format!("cannot open {p}: {e}"))?;
            total += std::fs::metadata(p).map_or(0, |m| m.len());
        }
        Ok(Reader {
            paths: paths.to_vec().into_iter(),
            file: None,
            buf: Vec::new(),
            scanned: 0,
            ends: Vec::new(),
            in_moves: false,
            done: false,
            next: 0,
            handed: 0,
            total,
        })
    }

    /// Read the next block into `buf`; false once every file is read.
    fn fill(&mut self) -> bool {
        use std::io::Read;
        loop {
            if self.file.is_none() {
                let Some(path) = self.paths.next() else {
                    self.done = true;
                    return false;
                };
                self.file = std::fs::File::open(path).ok();
                continue;
            }
            let at = self.buf.len();
            self.buf.resize(at + Self::READ, 0);
            let n = self.file.as_mut().unwrap().read(&mut self.buf[at..]).unwrap_or(0);
            self.buf.truncate(at + n);
            if n > 0 {
                return true;
            }
            // End of this file (or a read error): the next file starts a new line.
            self.file = None;
            if self.buf.last().is_some_and(|&b| b != b'\n') {
                self.buf.push(b'\n');
            }
        }
    }

    /// Find the ends of the games in `buf` until `want` games are complete,
    /// reading more as needed; fewer only at the end of the files.
    fn scan(&mut self, want: usize) {
        while self.ends.len() < want {
            let rest = &self.buf[self.scanned..];
            let Some(nl) = rest.iter().position(|&b| b == b'\n') else {
                if self.done || !self.fill() {
                    // The last game, unless only blank lines are left.
                    let start = self.ends.last().copied().unwrap_or(0);
                    if self.buf[start..].iter().any(|b| !b.is_ascii_whitespace()) {
                        self.ends.push(self.buf.len());
                    }
                    self.scanned = self.buf.len();
                    return;
                }
                continue;
            };
            let line = rest[..nl].trim_ascii();
            let is_tag = line.first() == Some(&b'[') && line.last() == Some(&b']');
            if is_tag && self.in_moves {
                self.ends.push(self.scanned);
                self.in_moves = false;
            } else if !is_tag && !line.is_empty() {
                self.in_moves = true;
            }
            self.scanned += nl + 1;
        }
    }

    /// The next games: as many as fill about `bytes`, at least one and at most
    /// `max`. `None` at the end of the files.
    pub fn next_batch(&mut self, bytes: usize, max: u64) -> Option<Batch> {
        if max == 0 {
            return None;
        }
        loop {
            let enough = self.ends.last().is_some_and(|&e| e >= bytes) || self.ends.len() as u64 >= max;
            if enough || (self.done && self.scanned == self.buf.len()) {
                break;
            }
            self.scan(self.ends.len() + 1);
        }
        let n = self.ends.len().min(max as usize);
        if n == 0 {
            return None;
        }
        let cut = self.ends[n - 1];
        let mut ends: Vec<usize> = self.ends.drain(..n).collect();
        let data = self.buf.drain(..cut).collect::<Vec<u8>>();
        for e in &mut self.ends {
            *e -= cut;
        }
        self.scanned -= cut;
        ends.shrink_to_fit();
        let first = self.next;
        self.next += n as u64;
        self.handed += cut as u64;
        Some(Batch { first, data, ends })
    }

    /// The index of the next game to hand out.
    pub fn next_index(&self) -> u64 {
        self.next
    }

    /// How far through the files the games handed out reach, from 0 to 1.
    pub fn fraction_read(&self) -> f64 {
        if self.total == 0 { 1.0 } else { (self.handed as f64 / self.total as f64).min(1.0) }
    }

    /// The text of the next game.
    #[cfg(test)]
    pub fn next_game(&mut self) -> Option<String> {
        self.next_batch(0, 1).map(|b| b.game(0).into_owned())
    }
}

/// The value of tag `name` among the game's tag lines.
fn tag<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if !(t.starts_with('[') && t.ends_with(']')) {
            break; // the movetext: no more tags
        }
        let inner = &t[1..t.len() - 1];
        let (key, rest) = inner.split_once(char::is_whitespace).unwrap_or((inner, ""));
        if key == name {
            return Some(rest.trim().trim_matches('"'));
        }
    }
    None
}

/// Whether both players' rating tags are present and at least `min`.
pub fn both_rated_at_least(text: &str, min: u32) -> bool {
    let rated = |name| tag(text, name).and_then(|v| v.parse::<u32>().ok()).is_some_and(|r| r >= min);
    rated("WhiteElo") && rated("BlackElo")
}

/// Whether the game has a `Result` tag with a win, loss or draw.
pub fn has_result_tag(text: &str) -> bool {
    ["[Result \"1-0\"]", "[Result \"0-1\"]", "[Result \"1/2-1/2\"]"].iter().any(|t| text.contains(t))
}

/// Whether some comment in the game might hold an evaluation that
/// [`parse_game`] reads, judged without parsing the game: a `[%eval`, or a
/// comment starting with a sign or a digit. False means it certainly has none.
pub fn may_have_eval(text: &str) -> bool {
    if text.contains("[%eval") {
        return true;
    }
    let b = text.as_bytes();
    let mut i = 0;
    while let Some(o) = b[i..].iter().position(|&c| c == b'{') {
        i += o + 1;
        let mut j = i;
        while j < b.len() && b[j].is_ascii_whitespace() {
            j += 1;
        }
        if j < b.len() && (b[j].is_ascii_digit() || b[j] == b'+' || b[j] == b'-') {
            return true;
        }
    }
    false
}

/// The value of a number of pawns as centipawns, or `None` for a mate score.
fn pawns_to_cp(s: &str) -> Option<i32> {
    let v: f64 = s.parse().ok()?;
    v.is_finite().then(|| (v * 100.0).round().clamp(-30_000.0, 30_000.0) as i32)
}

/// The evaluation in a comment's text, if it has one.
fn comment_eval(c: &str) -> Option<Eval> {
    if let Some(i) = c.find("[%eval") {
        let v = c[i + 6..].trim_start().split(|ch: char| ch == ']' || ch.is_whitespace()).next()?;
        return pawns_to_cp(v).map(Eval::AfterWhite);
    }
    // "+0.35/12 0.5s": a signed number of pawns, then the depth; some GUIs put
    // the expected reply first, "(Rd8) +0.71/14 171s".
    let mut c = c.trim_start();
    if c.starts_with('(') {
        c = &c[c.find(')')? + 1..];
    }
    let first = c.trim_start().split(|ch: char| ch == '/' || ch.is_whitespace()).next()?;
    let body = first.strip_prefix(['+', '-']).unwrap_or(first);
    if body.is_empty() || !body.contains('.') || !body.bytes().all(|c| c.is_ascii_digit() || c == b'.') {
        return None;
    }
    pawns_to_cp(first).map(Eval::BeforeMover)
}

fn result_of(s: &str) -> Option<f32> {
    match s {
        "1-0" => Some(1.0),
        "0-1" => Some(0.0),
        "1/2-1/2" => Some(0.5),
        _ => None,
    }
}

/// Parse one game's text. `None` when it has no decisive or drawn result, an
/// unreadable starting position, or no moves.
pub fn parse_game(text: &str) -> Option<Game> {
    let mut result = None;
    let mut start = Position::startpos();
    let mut movetext = String::new();
    for line in text.lines() {
        let t = line.trim();
        if t.starts_with('[') && t.ends_with(']') {
            let inner = &t[1..t.len() - 1];
            let (key, rest) = inner.split_once(char::is_whitespace).unwrap_or((inner, ""));
            let value = rest.trim().trim_matches('"');
            match key {
                "Result" => result = result_of(value),
                "FEN" => start = Position::from_fen(value).ok()?,
                _ => {}
            }
        } else {
            movetext.push_str(line);
            movetext.push('\n');
        }
    }
    let mut pos = start;
    let mut moves: Vec<(Move, Option<Eval>)> = Vec::new();
    let mut truncated = false;
    let mut end_result = None;
    let b = movetext.as_bytes();
    let mut i = 0;
    let mut depth = 0usize; // nesting of variations
    while i < b.len() {
        match b[i] {
            b'{' => {
                let end = movetext[i..].find('}').map_or(b.len(), |e| i + e);
                if depth == 0 {
                    if let (Some(last), Some(ev)) = (moves.last_mut(), comment_eval(&movetext[i + 1..end])) {
                        last.1.get_or_insert(ev);
                    }
                }
                i = end + 1;
            }
            b';' => i = movetext[i..].find('\n').map_or(b.len(), |e| i + e + 1),
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                depth = depth.saturating_sub(1);
                i += 1;
            }
            c if c.is_ascii_whitespace() => i += 1,
            _ => {
                let end = movetext[i..]
                    .find(|ch: char| ch.is_whitespace() || matches!(ch, '{' | '(' | ')' | ';'))
                    .map_or(b.len(), |e| i + e);
                let token = &movetext[i..end];
                i = end;
                if depth > 0 || truncated {
                    continue;
                }
                if let Some(r) = result_of(token) {
                    end_result = Some(r);
                    break;
                }
                if token == "*" {
                    break;
                }
                // "12.", "12...", "12.e4": keep what follows the move number.
                let raw = token.rsplit('.').next().unwrap_or("").trim_end_matches(['!', '?']);
                if raw.is_empty() || raw.starts_with('$') || raw.bytes().all(|c| c.is_ascii_digit()) {
                    continue;
                }
                // Castling is sometimes written with zeros.
                let san = if raw.starts_with("0-0") { raw.replace('0', "O") } else { raw.to_string() };
                match parse_san(&pos, &san) {
                    Some(m) => {
                        moves.push((m, None));
                        pos = pos.make(m);
                    }
                    None => truncated = true,
                }
            }
        }
    }
    let result = result.or(end_result)?;
    settle_viewpoint(&mut moves);
    (!moves.is_empty()).then_some(Game { start, moves, result, truncated })
}

/// Search scores written after moves (`BeforeMover`) are from the mover's point
/// of view in most GUIs but from White's in others, and a file can mix games
/// from both (CCRL does). Within one game, two engines' consecutive scores
/// mostly agree in sign when they are White's view and mostly differ when they
/// are each mover's. Clearly White's view: converted to `BeforeWhite`. Unclear:
/// dropped, unless every score is within a third of a pawn of zero, where the
/// reading hardly matters.
fn settle_viewpoint(moves: &mut [(Move, Option<Eval>)]) {
    let (mut same, mut opposite, mut any, mut big) = (0, 0, false, false);
    for w in moves.windows(2) {
        if let (Some(Eval::BeforeMover(a)), Some(Eval::BeforeMover(b))) = (w[0].1, w[1].1) {
            if a.abs() >= 30 && b.abs() >= 30 {
                if (a > 0) == (b > 0) {
                    same += 1;
                } else {
                    opposite += 1;
                }
            }
        }
    }
    for (_, e) in moves.iter() {
        if let Some(Eval::BeforeMover(v)) = e {
            any = true;
            big |= v.abs() >= 33;
        }
    }
    if !any {
        return;
    }
    let white_view = same >= 4 && same >= 4 * opposite;
    let mover_view = opposite >= 4 && opposite >= 4 * same;
    for (_, e) in moves.iter_mut() {
        if let Some(Eval::BeforeMover(v)) = *e {
            *e = if white_view {
                Some(Eval::BeforeWhite(v))
            } else if mover_view || !big {
                *e
            } else {
                None
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_moves_comments_and_variations() {
        crate::bitboard::init();
        let g = parse_game(
            "[Event \"x\"]\n[Result \"1-0\"]\n\n1. e4 {+0.30/12 0.5s} e5 {[%eval -0.25] [%clk 0:05:00]} 2. Nf3! (2. Bc4 Nf6 {+9.99/3}) \
             2... Nc6 $1 3. Bb5 ; rest of line\n a6 {book} 4. O-O 1-0\n",
        )
        .unwrap();
        assert_eq!(g.result, 1.0);
        assert!(!g.truncated);
        let uci: Vec<String> = g.moves.iter().map(|(m, _)| m.to_uci()).collect();
        assert_eq!(uci, ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "e1g1"]);
        assert_eq!(g.moves[0].1, Some(Eval::BeforeMover(30)));
        assert_eq!(g.moves[1].1, Some(Eval::AfterWhite(-25)));
        assert!(g.moves[2..].iter().all(|(_, e)| e.is_none()));
    }

    #[test]
    fn tells_white_view_scores_from_mover_view() {
        crate::bitboard::init();
        let moves = "1. e4 {A} e5 {B} 2. Nf3 {A} Nc6 {B} 3. Bb5 {A} a6 {B} 4. Ba4 {A} Nf6 {B} 5. O-O {A} Be7 {B}";
        let game = |a: &str, b: &str| {
            let text = format!("[Result \"1-0\"]

{} 1-0", moves.replace("{A}", a).replace("{B}", b));
            parse_game(&text).unwrap().moves.iter().map(|m| m.1).collect::<Vec<_>>()
        };
        // Both engines say White is better: White's view.
        let e = game("{+0.80/20 5s}", "{(d6) +0.75/19 4s}");
        assert_eq!((e[0], e[1]), (Some(Eval::BeforeWhite(80)), Some(Eval::BeforeWhite(75))));
        // Each says its own side is worse: the mover's view.
        let e = game("{+0.80/20 5s}", "{-0.75/19 4s}");
        assert_eq!((e[0], e[1]), (Some(Eval::BeforeMover(80)), Some(Eval::BeforeMover(-75))));
        // Small scores either way: kept as they are.
        let e = game("{+0.10/20 5s}", "{+0.12/19 4s}");
        assert_eq!(e[1], Some(Eval::BeforeMover(12)));
        // No telling: dropped.
        let mixed = "1. e4 {+0.80/20} e5 {+0.70/20} 2. Nf3 {+0.80/20} Nc6 {-0.70/20} 1-0";
        let g = parse_game(&format!("[Result \"1-0\"]

{mixed}")).unwrap();
        assert!(g.moves.iter().all(|m| m.1.is_none()));
    }

    #[test]
    fn handles_results_start_positions_and_bad_moves() {
        crate::bitboard::init();
        assert!(parse_game("[Result \"*\"]\n\n1. e4 e5 *\n").is_none());
        // No Result tag: the movetext's own result is used.
        assert_eq!(parse_game("1. d4 d5 1/2-1/2").unwrap().result, 0.5);
        let g = parse_game("[FEN \"4k3/8/8/8/8/8/4P3/4K3 w - - 0 1\"]\n[Result \"0-1\"]\n\n1. e4 Kd7 2. Qh5 Kd6 0-1").unwrap();
        assert_eq!(g.moves.len(), 2);
        assert!(g.truncated);
        assert_eq!(g.result, 0.0);
        // Castling written with zeros, and mate scores, which carry no number.
        let g = parse_game("[Result \"1-0\"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. 0-0 {+M5/20} Nf6 {[%eval #-3]} 1-0").unwrap();
        assert_eq!(g.moves[6].0.to_uci(), "e1g1");
        assert!(g.moves[6].1.is_none() && g.moves[7].1.is_none());
    }

    #[test]
    fn filters_by_rating() {
        let g = "[Event \"x\"]
[WhiteElo \"2250\"]
[BlackElo \"2199\"]

1. e4 e5 1-0
";
        assert!(both_rated_at_least(g, 2199));
        assert!(!both_rated_at_least(g, 2200));
        assert!(!both_rated_at_least("[WhiteElo \"2500\"]
[BlackElo \"?\"]

1. e4 1-0", 1000));
        assert!(!both_rated_at_least("[WhiteElo \"2500\"]

1. e4 1-0", 1000));
        // Only tags count, not text in the movetext.
        assert!(!both_rated_at_least("[WhiteElo \"2500\"]

1. e4 {[BlackElo \"2500\"]} 1-0", 1000));
    }

    #[test]
    fn spots_games_without_evaluations() {
        assert!(may_have_eval("1. e4 { [%clk 0:05:00] [%eval 0.2] } e5"));
        assert!(may_have_eval("1. e4 {+0.30/12 0.5s} e5"));
        assert!(may_have_eval("1. e4 { -1.5/3 } e5"));
        assert!(!may_have_eval("1. e4 { [%clk 0:05:00] } e5 {book} 1-0"));
        assert!(!may_have_eval("1. e4 e5 1-0 {"));
    }

    #[test]
    fn splits_a_file_into_games() {
        let dir = std::env::temp_dir().join(format!("esper-pgn-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("two.pgn");
        std::fs::write(&path, "[Result \"1-0\"]\n\n1. e4 e5 1-0\n\n[Result \"0-1\"]\n[Event \"b\"]\n\n1. d4 d5\n2. c4 0-1\n").unwrap();
        let mut r = Reader::new(&[path.to_string_lossy().into_owned()]).unwrap();
        let a = r.next_game().unwrap();
        let b = r.next_game().unwrap();
        assert!(r.next_game().is_none());
        assert!(a.contains("1. e4") && !a.contains("d4"));
        assert!(b.contains("2. c4") && b.contains("Event"));
        // Batches: the same games, whatever the batch size, across files, and
        // a last file without a final newline.
        let p2 = dir.join("three.pgn");
        std::fs::write(&p2, "[Result \"1/2-1/2\"]

1. c4 c5 1/2-1/2").unwrap();
        let paths = [path.to_string_lossy().into_owned(), p2.to_string_lossy().into_owned()];
        let mut r = Reader::new(&paths).unwrap();
        let mut one = Vec::new();
        while let Some(g) = r.next_game() {
            one.push(g);
        }
        assert_eq!(one.len(), 3);
        assert!(one[2].contains("1. c4"));
        for bytes in [0, 1, 40, 1 << 20] {
            let mut r = Reader::new(&paths).unwrap();
            let mut all = Vec::new();
            while let Some(b) = r.next_batch(bytes, u64::MAX) {
                assert_eq!(b.first, all.len() as u64);
                all.extend((0..b.len()).map(|i| b.game(i).into_owned()));
            }
            assert_eq!(all, one);
        }
        let mut r = Reader::new(&paths).unwrap();
        assert_eq!(r.next_batch(1 << 20, 2).unwrap().len(), 2);
        assert_eq!(r.next_index(), 2);
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(Reader::new(&["/nonexistent/x.pgn".to_string()]).is_err());
    }
}
