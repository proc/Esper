#!/usr/bin/env python3
"""Measure the playing strength of Esper's weakened levels (src/strength.rs).

A level is a pair (depth, noise): the search depth and the standard deviation
in centipawns of the noise added to each root move's score. This script
rates levels on the scale of Stockfish's UCI_Elo option:

  * a level is played against Stockfish with UCI_LimitStrength on, at the
    UCI_Elo nearest to the level's current estimate;
  * a level weaker than Stockfish's minimum (1320) is played against levels
    of Esper that were rated before it, so levels are given strongest first.

After each round the next opponent is chosen from the result, until four
rounds have been played against opponents within 100 Elo of the level; the
rating is the one that best explains those games (maximum likelihood,
logistic model). Against Stockfish that is the UCI_Elo the level breaks even
with.

    python3 -I tools/calibrate.py --esper target/release/esper \
        --levels "8:0 4:32 2:60 1:110 1:250 1:500" --games 400

prints one `(elo, depth, noise)` row per level for TABLE in src/strength.rs.

    python3 -I tools/calibrate.py --esper target/release/esper --check "600 1000 1500 2000"

plays UCI_Elo settings of the finished table against the same anchors and
prints what they measure.

Each game starts after two random plies; every opening is played twice with
colours swapped. Requires python-chess and a Stockfish binary.
"""
import argparse
import math
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import chess
import chess.engine

SF_MIN, SF_MAX = 1320, 3190
MAX_PLIES = 400
# A level's rating comes from ROUNDS rounds against opponents within NEAR Elo of it.
ROUNDS, MAX_ROUNDS, NEAR = 4, 12, 100


def expected(diff):
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def mle(games):
    """Rating that best explains `games`: a list of (opponent elo, score)."""
    lo, hi = -2000.0, 5000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sum(s - expected(mid - opp) for opp, s in games) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def error95(games, elo):
    """Half-width of the 95% interval of the estimate (Fisher information)."""
    info = sum(expected(elo - o) * (1 - expected(elo - o)) for o, _ in games) * (math.log(10) / 400) ** 2
    return 1.96 / math.sqrt(info) if info > 0 else float("inf")


class Player:
    """One side of a match; `spec` is ("sf", elo), ("level", depth, noise) or ("elo", n)."""

    def __init__(self, args, spec):
        self.spec = spec
        path = args.stockfish if spec[0] == "sf" else args.esper
        self.engine = chess.engine.SimpleEngine.popen_uci(path)
        self.engine.configure({"Threads": 1, "Hash": 16})
        if spec[0] == "level":
            line = "setoption name Strength Override value {} {}".format(spec[1], spec[2])
            self.engine.protocol.loop.call_soon_threadsafe(self.engine.protocol.send_line, line)
            self.limit = chess.engine.Limit(time=5.0)
        else:
            self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": spec[1]})
            # Stockfish chooses its weakened move at a depth set by the level,
            # which it must be given the time to reach.
            ms = 20 if spec[1] <= 2400 else 100 if spec[1] <= 2800 else 250
            self.limit = chess.engine.Limit(time=ms / 1000 if spec[0] == "sf" else 5.0)

    def move(self, board, game):
        return self.engine.play(board, self.limit, game=game).move

    def quit(self):
        try:
            self.engine.quit()
        except Exception:
            pass


def play_game(white, black, opening, game):
    board = chess.Board()
    for mv in opening:
        board.push(mv)
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < MAX_PLIES:
        board.push((white if board.turn else black).move(board, game))
    return {"1-0": 1.0, "0-1": 0.0}.get(board.result(claim_draw=True), 0.5)


def random_opening(rng):
    board = chess.Board()
    for _ in range(2):
        board.push(rng.choice(list(board.legal_moves)))
    return list(board.move_stack)


def match(args, a, b, games, rng):
    """Score of spec `a` against spec `b`, each game counted from a's side."""
    openings = [random_opening(rng) for _ in range(games // 2)]
    jobs = [(o, flip) for o in openings for flip in (False, True)]
    local = threading.local()
    players, lock = [], threading.Lock()

    def run(job):
        if not hasattr(local, "pair"):
            local.pair = (Player(args, a), Player(args, b))
            with lock:
                players.extend(local.pair)
        opening, flip = job
        pa, pb = local.pair
        game = object()
        return 1.0 - play_game(pb, pa, opening, game) if flip else play_game(pa, pb, opening, game)

    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(run, jobs))
    for p in players:
        p.quit()
    return results


def opponent(estimate, rated):
    """The anchor nearest `estimate`: Stockfish in its range, else a rated level."""
    if estimate >= SF_MIN - 100 or not rated:
        elo = int(min(max(estimate, SF_MIN), SF_MAX))
        return ("sf", elo), elo
    spec, elo = min(rated, key=lambda r: abs(r[1] - estimate))
    return spec, elo


def rate(args, spec, guess, rated, rng):
    """Rate `spec`. Only rounds played against an opponent of about its own
    strength count: Stockfish's scale is not a logistic one against this
    engine (a level that scores 40% against UCI_Elo 2000 need not score 50%
    against 1930), so a lopsided round would pull the estimate off."""
    rounds, estimate = [], guess

    def near(elo):
        return [(o, s) for o, fixed, res in rounds if fixed or abs(o - elo) <= NEAR for s in res]

    for r in range(MAX_ROUNDS):
        opp, opp_elo = opponent(estimate, rated)
        # An opponent that cannot follow the estimate is all there is to go by.
        fixed = opp[0] != "sf" or opp_elo in (SF_MIN, SF_MAX)
        results = match(args, spec, opp, args.games // ROUNDS, rng)
        rounds.append((opp_elo, fixed, results))
        p = min(max(sum(results) / len(results), 0.03), 0.97)
        local = opp_elo + 400 * math.log10(p / (1 - p))
        games = near(local)
        # One win and one loss on top keep a clean sweep finite.
        estimate = mle(games + [(opp_elo, 1.0), (opp_elo, 0.0)]) if len(games) > len(results) else local
        counted = len(near(estimate)) // len(results)
        print(
            "  round {}: {:.1%} against {} ({:.0f}) -> {:.0f} from {} rounds".format(
                r + 1, sum(results) / len(results), opp, opp_elo, estimate, counted
            ),
            file=sys.stderr,
            flush=True,
        )
        if counted >= ROUNDS:
            break
    games = near(estimate)
    return mle(games), error95(games, estimate)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--esper", required=True)
    ap.add_argument("--stockfish", default="stockfish")
    ap.add_argument("--levels", default="", help='"depth:noise[:guess] ..." strongest first')
    ap.add_argument("--check", default="", help='UCI_Elo settings to measure, strongest first')
    ap.add_argument("--games", type=int, default=400, help="games per level")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--guess", type=float, default=2400, help="first guess for the strongest level")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    levels = [lv.split(":") for lv in args.levels.split()]
    specs = [("level", float(lv[0]), float(lv[1])) for lv in levels]
    guesses = [float(lv[2]) if len(lv) > 2 else None for lv in levels]
    specs += [("elo", int(e)) for e in args.check.split()]
    guesses += [int(e) for e in args.check.split()]
    rated, guess = [], args.guess
    for spec, own in zip(specs, guesses):
        print("rating {}".format(spec), file=sys.stderr, flush=True)
        if own is not None:
            guess = own
        elo, err = rate(args, spec, guess, rated, rng)
        rated.append((spec, elo))
        guess = elo - 50
        if spec[0] == "level":
            print("    ({:.0f}, {}, {}),   // +-{:.0f}".format(elo, spec[1], spec[2], err), flush=True)
        else:
            print("UCI_Elo {} measures {:.0f} +-{:.0f}".format(spec[1], elo, err), flush=True)


if __name__ == "__main__":
    main()
