#!/usr/bin/env python3
"""SPSA tuner for Esper search parameters.

Each iteration perturbs every tunable by +/- c_k, plays a small batch of
paired games (theta+ as one side, theta- as the other, colours swapped
within each pair), and nudges theta toward whichever side scored better.
Same schedule as fishtest: a_k = a/(A+k)^0.602, c_k = c/k^0.101.

State is saved to --state after every iteration, so the run can be
interrupted and resumed.

    python3 -I tools/spsa.py --engine target/release/esper --iters 300 \
        --pairs 8 --concurrency 8 --movetime 0.1

--eval-file picks the network both sides play with, e.g. "<stockfish>" for
Stockfish's network (read from nn-cffaa7088d7d.nnue). Each network has its own profile of parameter
values (src/tune.rs), and tuning starts from that profile's values.

Requires python-chess.
"""
import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine

ALPHA, GAMMA = 0.602, 0.101

# Network for both sides (--eval-file); set before the tunables, since loading
# a network resets them to its profile.
EVAL_FILE = ""



def ply_of(board):
    """Half-moves since the start of the game (Board.ply() needs python-chess 1.0+)."""
    return 2 * (board.fullmove_number - 1) + (board.turn == chess.BLACK)

def uci_tunables(engine_path, eval_file=""):
    """Read the engine's tunable options (name -> (default, min, max)).

    Esper lists them only when built with `--features tune`; their names
    start with "T_".
    """
    pre = f"setoption name EvalFile value {eval_file}\n" if eval_file else ""
    out = subprocess.run([engine_path], input=pre + "uci\nquit\n", capture_output=True,
                         text=True, timeout=30).stdout
    opts = {}
    for line in out.splitlines():
        t = line.split()
        if len(t) >= 11 and t[0] == "option" and t[2].startswith("T_") and t[4] == "spin":
            opts[t[2]] = (int(t[6]), int(t[8]), int(t[10]))
    if not opts:
        sys.exit("engine lists no tunables; build it with: cargo build --release --features tune")
    return opts


def material(b):
    v = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}
    return sum(v[p.piece_type] * (1 if p.color else -1) for p in b.piece_map().values())


def random_opening(rng, plies=8):
    while True:
        b = chess.Board()
        for _ in range(plies):
            ms = list(b.legal_moves)
            if not ms:
                break
            b.push(rng.choice(ms))
        if not b.is_game_over() and abs(material(b)) <= 1:
            return b.fen()


def play_game(engine_path, fen, white_opts, black_opts, movetime, tc=None, nodes=None):
    es = []
    try:
        for opts in (white_opts, black_opts):
            e = chess.engine.SimpleEngine.popen_uci([engine_path, "-t", "1"])
            es.append(e)  # register before configure so a failure still quits it
            cfg = {"EvalFile": EVAL_FILE} if EVAL_FILE else {}
            cfg["Hash"] = 16
            cfg.update(opts)
            e.configure(cfg)
        b = chess.Board(fen)
        clocks = [tc[0], tc[0]] if tc else None
        inc = tc[1] if tc else 0.0
        win_streak = [0, 0]
        draw_streak = 0
        while not b.is_game_over(claim_draw=True) and ply_of(b) < 300:
            side = 0 if b.turn else 1
            if nodes:
                lim = chess.engine.Limit(nodes=nodes)
            elif clocks is not None:
                lim = chess.engine.Limit(
                    white_clock=max(0.01, clocks[0]),
                    black_clock=max(0.01, clocks[1]),
                    white_inc=inc,
                    black_inc=inc,
                )
            else:
                lim = chess.engine.Limit(time=movetime)
            t0 = time.monotonic()
            r = es[side].play(b, lim, info=chess.engine.INFO_SCORE)
            dt = time.monotonic() - t0
            if clocks is not None:
                clocks[side] -= dt
                if clocks[side] < -0.1:
                    return 0.0 if side == 0 else 1.0
                clocks[side] += inc
            b.push(r.move)
            sc = r.info.get("score")
            if sc is not None:
                cp = sc.white().score(mate_score=10000)
                if cp is not None:
                    if abs(cp) >= 600:
                        winner = 0 if cp > 0 else 1
                        win_streak[winner] += 1
                        win_streak[1 - winner] = 0
                        if win_streak[winner] >= 6:
                            return 1.0 if winner == 0 else 0.0
                    else:
                        win_streak = [0, 0]
                    if ply_of(b) >= 80 and abs(cp) <= 10:
                        draw_streak += 1
                        if draw_streak >= 10:
                            return 0.5
                    else:
                        draw_streak = 0
        return {"1-0": 1.0, "0-1": 0.0}.get(b.result(claim_draw=True), 0.5)
    finally:
        for e in es:
            try:
                e.quit()
            except Exception:
                pass


def play_pair(engine_path, fen, plus, minus, movetime, tc=None, nodes=None):
    """Returns theta+'s score over the pair, in [0, 2]."""
    s1 = play_game(engine_path, fen, plus, minus, movetime, tc=tc, nodes=nodes)
    s2 = 1 - play_game(engine_path, fen, minus, plus, movetime, tc=tc, nodes=nodes)
    return s1 + s2


def parse_tc(spec):
    if not spec:
        return None
    parts = spec.split("+")
    base = float(parts[0])
    inc = float(parts[1]) if len(parts) > 1 else 0.0
    return (base, inc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--state", default="spsa_state.json")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--pairs", type=int, default=8, help="game pairs per iteration")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--movetime", type=float, default=0.1)
    ap.add_argument("--tc", default="", help="base+increment in seconds (overrides --movetime)")
    ap.add_argument("--nodes", type=int, default=0, help="fixed nodes per move (overrides --movetime/--tc)")
    ap.add_argument("--openings", default="", help="file with one FEN per line")
    ap.add_argument("--params", default="", help="comma-separated subset of tunables")
    ap.add_argument("--c-frac", type=float, default=0.10,
                    help="final perturbation as a fraction of each parameter's range")
    ap.add_argument("--r-end", type=float, default=0.30,
                    help="final step per unit result, as a fraction of c_end")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--eval-file", default="",
                    help='network for both sides, e.g. "<stockfish>" (default: the engine\'s default)')
    args = ap.parse_args()
    tc = parse_tc(args.tc)
    nodes = args.nodes or None
    opening_book = [l.strip() for l in open(args.openings) if l.strip()] if args.openings else None

    global EVAL_FILE
    EVAL_FILE = args.eval_file
    tun = uci_tunables(args.engine, EVAL_FILE)
    names = [n for n in args.params.split(",") if n] or list(tun)
    for n in names:
        if n not in tun:
            sys.exit(f"unknown tunable {n}; engine offers: {', '.join(tun)}")

    if os.path.exists(args.state):
        st = json.load(open(args.state))
        theta = st["theta"]
        k0 = st["k"]
        print(f"resuming from iteration {k0}", flush=True)
    else:
        theta = {n: float(tun[n][0]) for n in names}
        k0 = 0
        st = {"theta": theta, "k": 0, "start": dict(theta), "history": []}

    rng = random.Random(args.seed + k0)
    N = args.iters
    A = 0.1 * N
    c_end = {n: max(1.0, args.c_frac * (tun[n][2] - tun[n][1])) for n in names}
    c0 = {n: c_end[n] * N ** GAMMA for n in names}
    # a chosen so that the step at k=N equals r_end * c_end per unit result
    a0 = {n: args.r_end * c_end[n] ** 2 * (A + N) ** ALPHA for n in names}

    t_all = time.time()
    for k in range(k0 + 1, N + 1):
        ck = {n: c0[n] / k ** GAMMA for n in names}
        ak = {n: a0[n] / (A + k) ** ALPHA for n in names}
        delta = {n: rng.choice((-1, 1)) for n in names}

        def clamp(n, v):
            return max(tun[n][1], min(tun[n][2], v))

        plus = {n: int(round(clamp(n, theta[n] + ck[n] * delta[n]))) for n in names}
        minus = {n: int(round(clamp(n, theta[n] - ck[n] * delta[n]))) for n in names}

        fens = [rng.choice(opening_book) if opening_book else random_opening(rng) for _ in range(args.pairs)]
        t0 = time.time()
        with ThreadPoolExecutor(args.concurrency) as ex:
            scores = list(ex.map(lambda f: play_pair(args.engine, f, plus, minus, args.movetime, tc=tc, nodes=nodes), fens))
        games = 2 * args.pairs
        # result in [-1, 1]: +1 means theta+ won every game
        result = (sum(scores) - args.pairs) / args.pairs

        for n in names:
            grad = result / (2 * ck[n] * delta[n])
            theta[n] = clamp(n, theta[n] + ak[n] * grad)

        st["theta"] = theta
        st["k"] = k
        st["history"].append({"k": k, "result": result, "theta": {n: round(theta[n], 2) for n in names}})
        tmp = args.state + ".tmp"
        # Flushed to disk before replacing, so a power cut or system crash
        # leaves either the old state or the new one, never an empty file.
        with open(tmp, "w") as f:
            json.dump(st, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, args.state)

        el = time.time() - t0
        print(f"iter {k}/{N} result {result:+.3f} ({games} games, {el:.0f}s) "
              + " ".join(f"{n}={theta[n]:.1f}" for n in names), flush=True)

    print(f"done in {(time.time() - t_all) / 60:.1f} min", flush=True)
    print("final:", {n: int(round(theta[n])) for n in names})
    print("start:", {n: int(round(v)) for n, v in st["start"].items()})


if __name__ == "__main__":
    main()
