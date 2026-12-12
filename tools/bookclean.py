#!/usr/bin/env python3
"""Take the bad moves out of the opening book with Stockfish.

    python3 tools/bookclean.py                         # reach 1/1000, depth 20
    python3 tools/bookclean.py --reach 0.0001          # go deeper into the book
    python3 tools/bookclean.py --stockfish /usr/bin/stockfish --threads 16

The book was checked once with the engine's own 40,000-node search, which let
some poor moves through (after 1.d4 Nf6 2.c4 e6 3.Nf3 b6 4.g3 Ba6 5.b3 Bb4+
6.Bd2 Be7 7.Bg2 c6 8.O-O d5 9.Bc3 Ne4 10.Ne5 Nxc3 11.Nxc3 the book plays
11...f6 a third of the time, about two pawns worse than 11...O-O).

This walks the book from the start position along every move it may play
(weight at least --min-weight percent of the position's heaviest), with each
move followed as often as its weight says, and stops where a line is reached
less often than --reach. In every position reached with more than one move to
choose from, Stockfish searches each of those moves to --depth, and a move
scoring --margin centipawns or more below the best is given weight 0, which
the engine never plays. Nothing else in the book changes.

Scores are kept in --cache (one JSON line a position), so the pass can be
stopped and started again, and a later pass with a smaller --reach only
searches the new positions. The result is written to --out; check it, then
copy it over books/esper.bin and rebuild. Needs python-chess.
"""

import argparse, json, os, struct, sys, time
from collections import defaultdict

import chess, chess.engine, chess.polyglot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_book(path):
    data = open(path, "rb").read()
    entries = [list(struct.unpack(">QHHI", data[i:i + 16])) for i in range(0, len(data) - 15, 16)]
    by_key = defaultdict(list)
    for i, e in enumerate(entries):
        by_key[e[0]].append(i)
    return entries, by_key


def to_move(board, raw):
    """A Polyglot move as python-chess's (castling is the king taking its rook)."""
    frm, to, promo = (raw >> 6) & 63, raw & 63, (raw >> 12) & 7
    if board.piece_type_at(frm) == chess.KING and board.color_at(to) == board.turn:
        to = chess.square(6 if chess.square_file(to) > chess.square_file(frm) else 2, chess.square_rank(frm))
    m = chess.Move(frm, to, promotion=promo + 1 if promo else None)
    return m if m in board.legal_moves else None


def playable(board, entries, idx, min_weight):
    """(entry index, move, weight) of the moves the engine may play here."""
    moves = []
    for i in idx:
        m = to_move(board, entries[i][1])
        if m and entries[i][2] > 0 and all(m != x for _, x, _ in moves):
            moves.append((i, m, entries[i][2]))
    top = max((w for _, _, w in moves), default=0)
    return [(i, m, w) for i, m, w in moves if 100 * w >= min_weight * top]


def walk(entries, by_key, reach, min_weight):
    """Book positions reached at least `reach` of the time with a real choice,
    most likely first: [(probability, fen)]."""
    best = {}
    stack = [(chess.Board(), 1.0)]
    while stack:
        board, p = stack.pop()
        key = chess.polyglot.zobrist_hash(board)
        if best.get(key, (0,))[0] >= p:
            continue
        idx = by_key.get(key)
        if not idx:
            continue
        moves = playable(board, entries, idx, min_weight)
        best[key] = (p, board.fen(), len(moves) > 1)
        total = sum(w for _, _, w in moves)
        for _, m, w in moves:
            q = p * w / total
            if q >= reach:
                nb = board.copy(stack=False)
                nb.push(m)
                stack.append((nb, q))
    return sorted(((p, fen) for p, fen, choice in best.values() if choice), reverse=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--book", default=os.path.join(ROOT, "books/esper.bin"))
    ap.add_argument("--out", default=os.path.join(ROOT, "books/esper-clean.bin"))
    ap.add_argument("--cache", default=os.path.join(ROOT, "books/bookclean.jsonl"))
    ap.add_argument("--stockfish", default="stockfish")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--hash", type=int, default=1024, help="MB")
    ap.add_argument("--depth", type=int, default=20)
    ap.add_argument("--reach", type=float, default=0.001)
    ap.add_argument("--margin", type=int, default=50, help="centipawns below the best that removes a move")
    ap.add_argument("--min-weight", type=int, default=10, help="the engine's BookMinWeight")
    ap.add_argument("--limit", type=int, default=0, help="search at most this many new positions (for a test)")
    args = ap.parse_args()

    entries, by_key = read_book(args.book)
    todo = walk(entries, by_key, args.reach, args.min_weight)
    print(f"{len(entries)} book entries; {len(todo)} positions with a choice reached at least {args.reach:g} of the time", flush=True)

    # fen -> {uci: centipawns for the side to move}; a cached position counts only at this depth or more.
    done = {}
    if os.path.exists(args.cache):
        for line in open(args.cache):
            r = json.loads(line)
            if r["depth"] >= args.depth:
                done[r["fen"]] = r["scores"]

    new = [(p, fen) for p, fen in todo if fen not in done]
    if args.limit:
        new = new[:args.limit]
    if new:
        eng = chess.engine.SimpleEngine.popen_uci(args.stockfish)
        eng.configure({"Threads": args.threads, "Hash": args.hash})
        start = time.time()
        with open(args.cache, "a") as cache:
            for n, (p, fen) in enumerate(new, 1):
                board = chess.Board(fen)
                moves = [m for _, m, _ in playable(board, entries, by_key[chess.polyglot.zobrist_hash(board)], args.min_weight)]
                infos = eng.analyse(board, chess.engine.Limit(depth=args.depth), multipv=len(moves), root_moves=moves)
                scores = {i["pv"][0].uci(): i["score"].relative.score(mate_score=10000) for i in infos if i.get("pv")}
                done[fen] = scores
                cache.write(json.dumps({"fen": fen, "depth": args.depth, "scores": scores}) + "\n")
                cache.flush()
                if n % 25 == 0 or n == len(new):
                    rate = (time.time() - start) / n
                    print(f"{n}/{len(new)} searched, {rate:.1f}s each, about {rate * (len(new) - n) / 60:.0f} min left", flush=True)
        eng.quit()

    removed = 0
    for p, fen in todo:
        scores = done.get(fen)
        if not scores:
            continue
        board = chess.Board(fen)
        top = max(scores.values())
        for i, m, _ in playable(board, entries, by_key[chess.polyglot.zobrist_hash(board)], args.min_weight):
            s = scores.get(m.uci())
            if s is not None and top - s >= args.margin:
                print(f"remove {board.san(m):7} ({top - s:+} cp) in {fen}")
                entries[i][2] = 0
                removed += 1
    with open(args.out, "wb") as f:
        for e in entries:
            f.write(struct.pack(">QHHI", *e))
    print(f"{removed} moves removed; wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
