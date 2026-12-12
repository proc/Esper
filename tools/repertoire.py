#!/usr/bin/env python3
"""Learn an opening repertoire from the engine's own results.

Downloads the recent Lichess games of the accounts the engine plays under and,
for every position of the opening book (books/esper.bin) in which it had a
choice, weighs the book's moves by how its games with them went:

    worth of a move = (wins - losses) / games

A draw counts for nothing, so a move that wins more is preferred to one that
only draws, and one that loses more pays for it. Each move's worth is pulled
toward the position's average by PRIOR games, and a move's weight is the chance
that it is the best one given how few games stand behind the numbers, never
less than FLOOR: every sound move keeps being played now and then, so the
numbers stay current. A move with fewer than UNTRIED games of its own is played
no more often than the book plays it. Only book moves weighing at least SOUND percent of the
position's heaviest are candidates, and a position is left to the book until
MIN_GAMES games have passed through it.

Two kinds of file are written, both Polyglot books that the engine plays from
before its own book:

    esper-prep.bin      from the games against opponents rated --min-rating and up
    prep/NAME.bin       the same with the games against NAME counting first, for
                        every opponent met --min-opponent times; the engine
                        loads it when `UCI_Opponent` names that opponent

    python3 tools/repertoire.py Bot1 Bot2 ...        # download and learn
    python3 tools/repertoire.py --no-fetch           # learn from what is cached

Run it again whenever there are new games. Needs python-chess.
"""

import argparse, glob, json, math, os, random, struct, sys, time, urllib.request
from collections import defaultdict

import chess, chess.polyglot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOUND = 25        # a candidate weighs at least this percent of the book's heaviest move
PRIOR = 20        # games of the position's average mixed into every move
OPP_PRIOR = 12    # games of the pool's estimate mixed into an opponent's
MIN_GAMES = 30    # games through a position before its weights are touched
MIN_OPP = 12      # the same for one opponent
FLOOR = 0.04      # the least share of a sound move
UNTRIED = 15      # games before a move may be played more often than the book plays it
SPREAD = 0.45     # standard deviation of one game's outcome (win 1, draw 0, loss -1)
PLIES = 40


def fetch(name, limit, cache):
    path = os.path.join(cache, name + ".ndjson")
    url = f"https://lichess.org/api/games/user/{name}?max={limit}&moves=true&opening=false&clocks=false&evals=false"
    req = urllib.request.Request(url, headers={"Accept": "application/x-ndjson", "User-Agent": "chess-prep-script"})
    with urllib.request.urlopen(req, timeout=900) as r, open(path + ".tmp", "wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    os.replace(path + ".tmp", path)
    time.sleep(2)


def raw_move(board, move):
    to = move.to_square
    if board.is_castling(move):
        to = chess.square(7 if chess.square_file(to) > 4 else 0, chess.square_rank(to))
    promo = move.promotion - 1 if move.promotion else 0
    return to | move.from_square << 6 | promo << 12


def share_best(est, games, rng, samples=4000):
    """The chance that each move is the best one, its worth known only to
    about SPREAD / sqrt(games)."""
    wins = [0] * len(est)
    sd = [SPREAD / math.sqrt(n) for n in games]
    for _ in range(samples):
        draw = [rng.gauss(e, s) for e, s in zip(est, sd)]
        wins[draw.index(max(draw))] += 1
    share = [max(FLOOR, w / samples) for w in wins]
    total = sum(share)
    return [s / total for s in share]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="the engine's own Lichess accounts")
    ap.add_argument("--max", type=int, default=1000, help="games to download per account")
    ap.add_argument("--no-fetch", action="store_true", help="use the games already in --cache")
    ap.add_argument("--cache", default=os.path.join(ROOT, "training", "lichess"))
    ap.add_argument("--book", default=os.path.join(ROOT, "books", "esper.bin"))
    ap.add_argument("--out", default=ROOT, help="where esper-prep.bin and prep/ go")
    ap.add_argument("--min-rating", type=int, default=2850, help="the pool: opponents rated at least this")
    ap.add_argument("--min-opponent", type=int, default=40, help="games against an opponent before it gets its own file")
    ap.add_argument("--show", type=int, default=14, help="how many of the biggest changes to print")
    args = ap.parse_args()
    os.makedirs(args.cache, exist_ok=True)
    if not args.no_fetch:
        for name in args.names:
            fetch(name, args.max, args.cache)
            print(f"downloaded {name}", flush=True)
    files = sorted(glob.glob(os.path.join(args.cache, "*.ndjson")))
    mine = {os.path.basename(f)[:-7].lower() for f in files}
    reader = chess.polyglot.open_reader(args.book)
    book = {}  # key -> {raw: weight} of the sound moves, for positions with a choice

    def sound(board, key):
        if key not in book:
            moves = {raw_move(board, e.move): e.weight for e in reader.find_all(board) if board.is_legal(e.move)}
            top = max(moves.values(), default=0)
            book[key] = {r: w for r, w in moves.items() if 100 * w >= SOUND * top and w > 0}
        return book[key]

    pool = defaultdict(lambda: [0, 0, 0])            # (key, raw) -> wins, draws, losses
    versus = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
    met, lines, seen, games = defaultdict(int), {}, set(), 0
    for f in files:
        me = os.path.basename(f)[:-7].lower()
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            g = json.loads(line)
            if g["id"] in seen or g.get("variant") != "standard" or g.get("initialFen") or not g.get("moves"):
                continue
            seen.add(g["id"])
            players = g["players"]
            white = players["white"].get("user", {}).get("id") == me
            other = players["black" if white else "white"]
            opp = other.get("user", {}).get("id")
            if not opp or opp in mine:
                continue
            winner = g.get("winner")
            result = 1 if winner is None else (0 if (winner == "white") == white else 2)
            strong = other.get("rating", 0) >= args.min_rating
            games += 1
            met[opp] += 1
            board, said = chess.Board(), []
            for san in g["moves"].split()[:PLIES]:
                try:
                    move = board.parse_san(san)
                except ValueError:
                    break
                key = chess.polyglot.zobrist_hash(board)
                cands = sound(board, key)
                if not cands:
                    break
                raw = raw_move(board, move)
                if (board.turn == chess.WHITE) == white and len(cands) > 1 and raw in cands:
                    if strong:
                        pool[(key, raw)][result] += 1
                    versus[opp][(key, raw)][result] += 1
                    lines.setdefault(key, (" ".join(said), board.fen()))
                said.append(san)
                board.push(move)
    print(f"{games} games against {len(met)} opponents")

    rng = random.Random(1)
    net = lambda t: t[0] - t[2]
    count = lambda t: t[0] + t[1] + t[2]

    def weights(key, stats, prior_n, prior_of, need):
        """{raw: share} for a position, or None if too few games went through it."""
        cands = book[key]
        tallies = {r: stats.get((key, r), [0, 0, 0]) for r in cands}
        total = sum(count(t) for t in tallies.values())
        if total < need:
            return None
        mean = sum(net(t) for t in tallies.values()) / total
        raws = list(cands)
        est = [(net(tallies[r]) + prior_n * prior_of(r, mean)) / (count(tallies[r]) + prior_n) for r in raws]
        ns = [count(tallies[r]) + prior_n for r in raws]
        share = share_best(est, ns, rng)
        # A move with little of its own behind it is tried as often as the
        # book would play it, not more: preferring a move takes evidence.
        top = sum(cands.values())
        new = [count(tallies[r]) < UNTRIED for r in raws]
        share = [min(s, cands[r] / top) if n else s for r, s, n in zip(raws, share, new)]
        fixed, free = sum(s for s, n in zip(share, new) if n), sum(s for s, n in zip(share, new) if not n)
        if free > 0:  # the tried moves share what the untried ones leave
            share = [s if n else s * (1 - fixed) / free for s, n in zip(share, new)]
        total = sum(share)
        return dict(zip(raws, (s / total for s in share))), dict(zip(raws, est))

    def write(path, table):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rows = sorted((key, raw, max(1, round(10000 * s))) for key, shares in table.items() for raw, s in shares.items())
        with open(path, "wb") as f:
            for key, raw, w in rows:
                f.write(struct.pack(">QHHI", key, raw, w, 0))
        return len(table)

    keys = {k for k, _ in pool}
    general, estimate, changes = {}, {}, []
    for key in keys:
        got = weights(key, pool, PRIOR, lambda r, mean: mean, MIN_GAMES)
        if got:
            general[key], estimate[key] = got
            top = sum(book[key].values())
            for raw, s in got[0].items():
                changes.append((abs(s - book[key][raw] / top) * sum(count(pool.get((key, r), [0, 0, 0])) for r in book[key]), key, raw))
    n = write(os.path.join(args.out, "esper-prep.bin"), general)
    print(f"esper-prep.bin: {n} positions, from the games against opponents rated {args.min_rating}+")

    def san(key, raw):
        board = chess.Board(lines[key][1])
        for m in board.legal_moves:
            if raw_move(board, m) == raw:
                return board.san(m)
        return "?"

    shown = set()
    for _, key, _ in sorted(changes, reverse=True):
        if key in shown or len(shown) >= args.show:
            continue
        shown.add(key)
        top = sum(book[key].values())
        print(f"  after {lines[key][0] or 'the start'}:")
        for raw in sorted(book[key], key=lambda r: -general[key][r]):
            w, d, l = pool.get((key, raw), [0, 0, 0])
            print(f"      {san(key, raw):6s} book {100 * book[key][raw] / top:3.0f}% -> {100 * general[key][raw]:3.0f}%   W{w} D{d} L{l}")

    made = 0
    for opp, n_games in sorted(met.items(), key=lambda kv: -kv[1]):
        if n_games < args.min_opponent or not all(c.isalnum() or c in "-_" for c in opp):
            continue
        table = dict(general)
        stats = versus[opp]
        for key in {k for k, _ in stats}:
            prior = estimate.get(key)
            got = weights(key, stats, OPP_PRIOR, lambda r, mean: prior[r] if prior else mean, MIN_OPP)
            if got:
                table[key] = got[0]
        write(os.path.join(args.out, "prep", opp + ".bin"), table)
        made += 1
    print(f"prep/: {made} opponents with {args.min_opponent}+ games")


if __name__ == "__main__":
    main()
