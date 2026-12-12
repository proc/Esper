#!/usr/bin/env python3
"""Build books/sharp.bin: a small Polyglot book that steers toward decisive openings.

The overlay holds no theory of its own. For every position of the main book
(books/esper.bin) with more than one playable move it looks at how the games of
a PGN collection (the CCRL 40/40 database) ended after each of those moves, and
keeps the moves that give the side playing them the best mix of score and
decisiveness:

    worth = score + DECISIVE * (wins + losses) / games

with score = (wins + draws / 2) / games from the mover's side. A move with a
50% score in games that are seldom drawn is thus preferred to one with a
slightly better score in games that mostly are. Small samples are pulled toward
the position's own average (PRIOR games). Only main-book moves weighing at
least MIN_PCT percent of the position's heaviest move are candidates, so the
overlay never plays a line the main book would not. The engine looks a position
up here first (option BookSharp) and in the main book otherwise. A few choices
are made by hand instead (PREFER).

    python tools/sharpbook.py --pgn CCRL-4040.pgn      # count (slow), then build
    python tools/sharpbook.py                          # rebuild from the saved counts

Counting walks each game only while it stays inside the main book, in parallel,
and saves the result (--counts) so the selection can be rerun. Needs python-chess.
"""
import argparse
import os
import pickle
import re
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import chess
import chess.polyglot

MIN_PCT = 10      # same floor as the BookMinWeight default
DECISIVE = 0.5    # what a decisive game is worth next to the score
PRIOR = 30        # games of the position's average mixed into every move
KEEP = 0.03       # keep the moves within this of the best worth
MIN_GAIN = 0.01   # leave a position alone unless the choice matters this much

# Choices made by hand, from the engine's own games rather than the PGN's:
# (moves leading to the position, the move to play there). The move must be one
# the main book would play.
# These are played against any opponent (learn = 1 in the file); the rest of
# the overlay only against a weaker one (the engine's BookSharpAdv).
#   Italian, not Ruy Lopez: against opponents rated 2900 and up on Lichess the
#   Ruy Lopez (mostly the Berlin) won 21 of 247 games, the Italian 19 of 99.
PREFER = [
    ("e4 e5 Nf3 Nc6", "Bc4"),
]

TOKEN = re.compile(r"\{[^}]*\}|\([^)]*\)|\$\d+|\d+\.(?:\.\.)?|[^\s]+")
RESULTS = {"1-0": 0, "1/2-1/2": 1, "0-1": 2}


def raw_move(board, move):
    """The move as Polyglot writes it (castling is the king taking its rook)."""
    to = move.to_square
    if board.is_castling(move):
        to = chess.square(7 if chess.square_file(to) > 4 else 0, chess.square_rank(to))
    promo = move.promotion - 1 if move.promotion else 0
    return to | move.from_square << 6 | promo << 12


def load_book(path):
    """key -> {raw move: weight}"""
    book = {}
    with open(path, "rb") as f:
        data = f.read()
    for i in range(0, len(data), 16):
        key, raw, weight = struct.unpack_from(">QHH", data, i)
        if weight:
            book.setdefault(key, {})[raw] = weight
    return book


def count_chunk(args):
    """Count the games that start in [lo, hi) of the PGN: (key, raw) -> [1-0, draw, 0-1]."""
    pgn, book_path, lo, hi = args
    book = load_book(book_path)
    counts = {}
    with open(pgn, "rb") as f:
        f.seek(lo)
        result, moves, games, skip = None, [], 0, False

        def flush():
            nonlocal games
            if result is None or not moves:
                return
            games += 1
            board = chess.Board()
            for tok in TOKEN.findall(" ".join(moves)):
                if tok[0] in "{($" or tok[0].isdigit() or tok == "*":
                    continue
                key = chess.polyglot.zobrist_hash(board)
                known = book.get(key)
                if known is None:
                    return
                try:
                    move = board.parse_san(tok)
                except ValueError:
                    return
                raw = raw_move(board, move)
                if raw not in known:
                    return
                counts.setdefault((key, raw), [0, 0, 0])[result] += 1
                board.push(move)

        active = False
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                break
            if line.startswith(b"[Event "):
                if active:
                    flush()
                active = start < hi
                if not active:
                    break
                result, moves = None, []
                skip = False
            elif not active or skip:
                continue
            elif line.startswith(b"[Result "):
                result = RESULTS.get(line.split(b'"')[1].decode())
            elif line.startswith(b"[FEN ") or line.startswith(b"[Variant "):
                skip, result = True, None  # not from the start position
            elif not line.startswith(b"["):
                moves.append(line.decode("latin-1").strip())
        if active:
            flush()
    return counts, games


def count(pgn, book_path, workers):
    size = os.path.getsize(pgn)
    bounds = [size * i // (4 * workers) for i in range(4 * workers + 1)]
    # Move every boundary to the start of a game.
    with open(pgn, "rb") as f:
        for i in range(1, len(bounds) - 1):
            f.seek(bounds[i])
            f.readline()
            while True:
                at = f.tell()
                line = f.readline()
                if not line or line.startswith(b"[Event "):
                    bounds[i] = at
                    break
    jobs = [(pgn, book_path, bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i] < bounds[i + 1]]
    total, games = {}, 0
    with ProcessPoolExecutor(workers) as ex:
        for n, (part, g) in enumerate(ex.map(count_chunk, jobs), 1):
            games += g
            for k, v in part.items():
                t = total.setdefault(k, [0, 0, 0])
                for i in range(3):
                    t[i] += v[i]
            print(f"counted {n}/{len(jobs)} parts, {games} games", flush=True)
    return total, games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", default="books/esper.bin")
    ap.add_argument("--out", default="books/sharp.bin")
    ap.add_argument("--pgn", help="game collection to count; without it the saved counts are used")
    ap.add_argument("--counts", default="training/sharp-counts.pickle")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()

    if args.pgn:
        counts, games = count(args.pgn, args.book, args.workers)
        with open(args.counts, "wb") as f:
            pickle.dump((counts, games), f)
    else:
        with open(args.counts, "rb") as f:
            counts, games = pickle.load(f)
    print(f"{games} games, {len(counts)} book moves seen")

    book = load_book(args.book)
    # Which side moves in a position: walk the book from the start.
    white_to_move = {}
    stack, board = [chess.Board()], None
    reader = chess.polyglot.open_reader(args.book)
    seen = set()
    while stack:
        board = stack.pop()
        key = chess.polyglot.zobrist_hash(board)
        if key in seen:
            continue
        seen.add(key)
        white_to_move[key] = board.turn
        for e in reader.find_all(board):
            if board.is_legal(e.move):
                nxt = board.copy(stack=False)
                nxt.push(e.move)
                stack.append(nxt)

    out, changed, draw_before, draw_after, weight_sum = [], 0, 0.0, 0.0, 0.0
    for key, moves in book.items():
        if key not in white_to_move or len(moves) < 2:
            continue
        white = white_to_move[key]
        top = max(moves.values())
        cands = []
        for raw, weight in moves.items():
            if 100 * weight < MIN_PCT * top:
                continue
            w, d, l = counts.get((key, raw), (0, 0, 0))
            if not white:
                w, l = l, w
            cands.append((raw, weight, w, d, l))
        n_all = sum(c[2] + c[3] + c[4] for c in cands)
        if len(cands) < 2 or n_all == 0:
            continue
        avg_score = sum(c[2] + c[3] / 2 for c in cands) / n_all
        avg_dec = sum(c[2] + c[4] for c in cands) / n_all
        worth = {}
        for raw, weight, w, d, l in cands:
            n = w + d + l
            score = (w + d / 2 + PRIOR * avg_score) / (n + PRIOR)
            dec = (w + l + PRIOR * avg_dec) / (n + PRIOR)
            worth[raw] = score + DECISIVE * dec
        best = max(worth.values())
        usual = sum(c[1] * worth[c[0]] for c in cands) / sum(c[1] for c in cands)
        if best - usual < MIN_GAIN:
            continue
        kept = [(raw, max(1, round(10000 * (1 - (best - v) / KEEP) ** 2))) for raw, v in worth.items() if best - v <= KEEP]
        changed += 1
        out.extend((key, raw, w, 0) for raw, w in kept)
        # How drawish the choice is before and after, weighted by how often the position occurs.
        tot_w = sum(c[1] for c in cands)
        rate = {c[0]: c[3] / max(1, c[2] + c[3] + c[4]) for c in cands}
        draw_before += n_all * sum(c[1] * rate[c[0]] for c in cands) / tot_w
        draw_after += n_all * sum(w * rate[raw] for raw, w in kept) / sum(w for _, w in kept)
        weight_sum += n_all

    for line, san in PREFER:
        board = chess.Board()
        for m in line.split():
            board.push_san(m)
        key, raw = chess.polyglot.zobrist_hash(board), raw_move(board, board.parse_san(san))
        moves = book.get(key, {})
        if 100 * moves.get(raw, 0) < MIN_PCT * max(moves.values(), default=1):
            sys.exit(f"{line} {san}: not a move the main book plays")
        out = [e for e in out if e[0] != key] + [(key, raw, 10000, 1)]
        print(f"by hand: {line} {san}")

    out.sort()
    with open(args.out, "wb") as f:
        for key, raw, w, learn in out:
            f.write(struct.pack(">QHHI", key, raw, w, learn))
    print(f"wrote {args.out}: {len(out)} entries in {changed} positions")
    if weight_sum:
        print(f"draw rate of the games behind the chosen moves, in those positions: "
              f"{100 * draw_before / weight_sum:.1f}% by book weight -> {100 * draw_after / weight_sum:.1f}% with the overlay")


if __name__ == "__main__":
    main()
