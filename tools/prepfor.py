#!/usr/bin/env python3
"""Prepare for an opponent from its own Lichess games.

    python3 tools/prepfor.py coda_bot
    python3 tools/prepfor.py coda_bot abcd_engine TikiFish --max 2000

Downloads the opponent's recent games (against anyone) and looks at how the
players facing it fared with each move of the opening book (books/esper.bin):
in every book position where the side playing against the opponent had a
choice, the book's moves are weighed by

    (wins - losses) / games        from the side playing against the opponent

exactly as tools/repertoire.py weighs the engine's own results (see there for
the rules: only sound book moves, a position needs games before it is touched,
an untried move is played no more often than the book plays it, nothing is
searched). Only games in which the opponent faced a player rated at least
--min-rating count, since anything loses to a much weaker one.

The result is prep/NAME.bin, which the engine plays from before its book when
`UCI_Opponent` names that opponent. Positions the opponent's games say nothing
about keep the weights of the general repertoire (esper-prep.bin, written by
tools/repertoire.py) if there is one. Needs python-chess.
"""

import argparse, json, os, random, struct, sys, time, urllib.request
from collections import defaultdict

import chess, chess.polyglot

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from repertoire import FLOOR, PLIES, PRIOR, SOUND, UNTRIED, raw_move, share_best

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_GAMES = 20    # games through a position before its weights are touched


def fetch(name, limit, cache, fresh_hours):
    path = os.path.join(cache, name.lower() + ".ndjson")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < fresh_hours * 3600:
        return path
    url = f"https://lichess.org/api/games/user/{name}?max={limit}&moves=true&opening=false&clocks=false&evals=false&perfType=bullet,blitz,rapid,classical"
    req = urllib.request.Request(url, headers={"Accept": "application/x-ndjson", "User-Agent": "chess-prep-script"})
    with urllib.request.urlopen(req, timeout=1800) as r, open(path + ".tmp", "wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    os.replace(path + ".tmp", path)
    return path


def read_book(path):
    """{key: {raw: weight}} of a Polyglot file, or {} if there is none."""
    table = defaultdict(dict)
    try:
        data = open(path, "rb").read()
    except FileNotFoundError:
        return {}
    for i in range(0, len(data) - 15, 16):
        key, raw, weight, _ = struct.unpack(">QHHI", data[i:i + 16])
        if weight:
            table[key][raw] = weight
    return dict(table)


def prepare(name, args, reader, general):
    path = fetch(name, args.max, args.cache, args.fresh)
    book, tally, lines = {}, defaultdict(lambda: [0, 0, 0]), {}
    games, used, record = 0, 0, {True: [0, 0, 0], False: [0, 0, 0]}

    def sound(board, key):
        if key not in book:
            moves = {raw_move(board, e.move): e.weight for e in reader.find_all(board) if board.is_legal(e.move)}
            top = max(moves.values(), default=0)
            book[key] = {r: w for r, w in moves.items() if 100 * w >= SOUND * top and w > 0}
        return book[key]

    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        g = json.loads(line)
        if g.get("variant") != "standard" or g.get("initialFen") or not g.get("moves"):
            continue
        players = g["players"]
        opp_white = players["white"].get("user", {}).get("id") == name.lower()
        if not opp_white and players["black"].get("user", {}).get("id") != name.lower():
            continue
        games += 1
        if players["black" if opp_white else "white"].get("rating", 0) < args.min_rating:
            continue
        used += 1
        winner = g.get("winner")  # from the side playing against the opponent
        result = 1 if winner is None else (2 if (winner == "white") == opp_white else 0)
        record[not opp_white][result] += 1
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
            if (board.turn == chess.WHITE) != opp_white and len(cands) > 1 and raw in cands:
                tally[(key, raw)][result] += 1
                lines.setdefault(key, (" ".join(said), board.fen()))
            said.append(san)
            board.push(move)
    if not games:
        print(f"{name}: no standard games found")
        return
    print(f"{name}: {games} games, {used} against players rated {args.min_rating}+")
    for white in (True, False):
        w, d, l = record[white]
        print(f"  playing {'White' if white else 'Black'} against it: won {w}, drew {d}, lost {l}")

    rng = random.Random(1)
    count = lambda t: t[0] + t[1] + t[2]
    table, changes = dict(general), []
    for key in {k for k, _ in tally}:
        cands = book[key]
        stats = {r: tally.get((key, r), [0, 0, 0]) for r in cands}
        total = sum(count(t) for t in stats.values())
        if total < MIN_GAMES:
            continue
        mean = sum(t[0] - t[2] for t in stats.values()) / total
        raws = list(cands)
        est = [(stats[r][0] - stats[r][2] + PRIOR * mean) / (count(stats[r]) + PRIOR) for r in raws]
        share = share_best(est, [count(stats[r]) + PRIOR for r in raws], rng)
        top = sum(cands.values())
        new = [count(stats[r]) < UNTRIED for r in raws]
        share = [min(s, cands[r] / top) if n else s for r, s, n in zip(raws, share, new)]
        fixed, free = sum(s for s, n in zip(share, new) if n), sum(s for s, n in zip(share, new) if not n)
        if free > 0:
            share = [s if n else s * (1 - fixed) / free for s, n in zip(share, new)]
        norm = sum(share)
        table[key] = {r: max(1, round(10000 * s / norm)) for r, s in zip(raws, share)}
        changes.append((max(abs(s / norm - cands[r] / top) for r, s in zip(raws, share)) * total, key))

    out = os.path.join(args.out, "prep", name.lower() + ".bin")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        for key, raw, w in sorted((k, r, w) for k, moves in table.items() for r, w in moves.items()):
            f.write(struct.pack(">QHHI", key, raw, w, 0))
    print(f"  wrote {out}: {len(changes)} positions from its games, {len(table) - len(changes)} from the general repertoire")

    for _, key in sorted(changes, reverse=True)[:args.show]:
        board = chess.Board(lines[key][1])
        names = {raw_move(board, m): board.san(m) for m in board.legal_moves}
        top = sum(book[key].values())
        total = sum(table[key].values())
        print(f"  after {lines[key][0] or 'the start'}:")
        for raw in sorted(book[key], key=lambda r: -table[key][r]):
            w, d, l = tally.get((key, raw), [0, 0, 0])
            print(f"      {names.get(raw, '?'):6s} book {100 * book[key][raw] / top:3.0f}% -> {100 * table[key][raw] / total:3.0f}%   W{w} D{d} L{l}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", help="Lichess accounts to prepare for")
    ap.add_argument("--max", type=int, default=1000, help="games to download per opponent")
    ap.add_argument("--min-rating", type=int, default=2800, help="only games in which the opponent faced a player rated at least this")
    ap.add_argument("--fresh", type=float, default=12, help="reuse a download younger than this many hours")
    ap.add_argument("--show", type=int, default=6, help="how many of the biggest changes to print")
    ap.add_argument("--cache", default=os.path.join(ROOT, "training", "lichess", "opponents"))
    ap.add_argument("--book", default=os.path.join(ROOT, "books", "esper.bin"))
    ap.add_argument("--general", default=os.path.join(ROOT, "esper-prep.bin"), help="the general repertoire to start from")
    ap.add_argument("--out", default=ROOT, help="where prep/ goes")
    args = ap.parse_args()
    for name in args.names:
        if not all(c.isalnum() or c in "-_" for c in name):
            sys.exit(f"{name}: not a Lichess account name")
    os.makedirs(args.cache, exist_ok=True)
    reader = chess.polyglot.open_reader(args.book)
    general = read_book(args.general)
    for name in args.names:
        prepare(name, args, reader, general)


if __name__ == "__main__":
    main()
