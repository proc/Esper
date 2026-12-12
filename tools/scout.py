#!/usr/bin/env python3
"""Scout an opponent for `prepare opponent NAME`.

Downloads a Lichess account's recent games, writes what it plays to
prep/NAME.scout and, with --prepare, has the engine work out for each colour
how to play against it (prep/NAME.bin, which the engine loads by itself when
`UCI_Opponent` names that opponent).

prep/NAME.scout is a Polyglot file of the positions in which the opponent was
to move: one entry per move they played there, the weight the number of games,
and `learn` their results with it (wins << 20 | draws << 10 | losses, each at
most 1023).

    python3 tools/scout.py coda_bot --prepare --budget 1800
"""

import argparse, json, os, struct, subprocess, sys, time, urllib.request
from collections import defaultdict

import chess, chess.polyglot

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def fetch(name, limit, cache):
    path = os.path.join(cache, name.lower() + ".ndjson")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 12 * 3600:
        return path
    url = f"https://lichess.org/api/games/user/{name}?max={limit}&moves=true&opening=false&clocks=false&evals=false&perfType=bullet,blitz,rapid,classical"
    req = urllib.request.Request(url, headers={"Accept": "application/x-ndjson", "User-Agent": "chess-prep-script"})
    with urllib.request.urlopen(req, timeout=900) as r, open(path + ".tmp", "wb") as f:
        while chunk := r.read(1 << 16):
            f.write(chunk)
    os.replace(path + ".tmp", path)
    return path


def raw_move(board, move):
    """Polyglot's encoding: castling is the king taking its own rook."""
    to = move.to_square
    if board.is_castling(move):
        to = chess.square(7 if chess.square_file(to) > 4 else 0, chess.square_rank(to))
    promo = move.promotion - 1 if move.promotion else 0
    return to | move.from_square << 6 | promo << 12


def scout(path, name, plies):
    """{(key, raw move): [opponent wins, draws, losses]} and a summary."""
    seen, games, tally, firsts = defaultdict(lambda: [0, 0, 0]), 0, {True: [0, 0, 0], False: [0, 0, 0]}, defaultdict(int)
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        g = json.loads(line)
        if g.get("variant") != "standard" or g.get("initialFen") or not g.get("moves"):
            continue
        white = g["players"]["white"].get("user", {}).get("id") == name.lower()
        if not white and g["players"]["black"].get("user", {}).get("id") != name.lower():
            continue
        winner = g.get("winner")
        result = 1 if winner is None else (0 if (winner == "white") == white else 2)
        games += 1
        tally[white][result] += 1
        board, said = chess.Board(), []
        for san in g["moves"].split()[:plies]:
            try:
                move = board.parse_san(san)
            except ValueError:
                break
            if (board.turn == chess.WHITE) == white:
                seen[(chess.polyglot.zobrist_hash(board), raw_move(board, move))][result] += 1
            said.append(san)
            board.push(move)
        firsts[(white, " ".join(said[:6]))] += 1
    return seen, games, tally, firsts


def write(seen, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        for (key, raw), (w, d, l) in sorted(seen.items()):
            f.write(struct.pack(">QHHI", key, raw, min(w + d + l, 65535), min(w, 1023) << 20 | min(d, 1023) << 10 | min(l, 1023)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="+", help="Lichess account names")
    ap.add_argument("--max", type=int, default=1000, help="games to download per opponent")
    ap.add_argument("--plies", type=int, default=60, help="how far into each game to look")
    ap.add_argument("--cache", default=os.path.join(ROOT, "training", "lichess", "opponents"))
    ap.add_argument("--out", default=os.path.join(ROOT, "prep"))
    ap.add_argument("--prepare", action="store_true", help="run the engine's prepare for both colours")
    ap.add_argument("--engine", default=os.path.join(ROOT, "target", "release", "esper"))
    ap.add_argument("--ms", type=int, default=10000, help="search time per position")
    ap.add_argument("--budget", type=int, default=1800, help="seconds per opponent and colour")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--beyond", type=int, default=4, help="how many of their positions past their games to follow")
    ap.add_argument("--hash", type=int, default=2048)
    args = ap.parse_args()
    args.engine, args.out = os.path.abspath(args.engine), os.path.abspath(args.out)
    os.makedirs(args.cache, exist_ok=True)
    for name in args.names:
        path = fetch(name, args.max, args.cache)
        seen, games, tally, firsts = scout(path, name, args.plies)
        if not games:
            print(f"{name}: no standard games")
            continue
        out = os.path.join(args.out, name.lower() + ".scout")
        write(seen, out)
        print(f"{name}: {games} games, {len(seen)} moves -> {out}")
        for white in (True, False):
            w, d, l = tally[white]
            print(f"  as {'White' if white else 'Black'}: won {w}, drew {d}, lost {l}")
            for (_, line), n in sorted(((k, n) for k, n in firsts.items() if k[0] == white), key=lambda kv: -kv[1])[:4]:
                print(f"    {n:4d}  {line}")
        if args.prepare:
            for side in ("black", "white"):  # we are the other colour
                cmds = f"setoption name Threads value {args.threads}\nsetoption name Hash value {args.hash}\nposition startpos\nprepare opponent {name.lower()} as {side} ms {args.ms} budget {args.budget} beyond {args.beyond}\nquit\n"
                run = subprocess.run([args.engine], input=cmds, capture_output=True, text=True, cwd=os.path.dirname(args.out))
                for l in run.stdout.splitlines():
                    if "prepare: as" in l or "prepare: tree" in l or "prepare: out of" in l or "TRAP" in l:
                        print("  " + l.replace("info string prepare: ", ""))


if __name__ == "__main__":
    main()
