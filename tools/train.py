#!/usr/bin/env python3
"""Train a small evaluation network for Esper on its own self-play data.

    target/release/esper datagen out=data.txt games=200000 nodes=5000
    python3 tools/train.py data.txt --out my.esprnet --engine target/release/esper

then, in the engine:   setoption name EvalFile value my.esprnet

The network is the one src/small.rs reads: 768 inputs per perspective (colour
relative to the perspective x piece type x square, the board flipped vertically
for Black) -> HIDDEN units with a squared clipped ReLU -> one output from both
perspectives, side to move first.

Data is the text format `esper datagen` writes, one position per line:

    <FEN> | <score in centipawns, White's view> | <result for White: 1.0, 0.5, 0.0>

The network learns a win probability: the target mixes the search score, squashed
by a sigmoid, with the game result (--lambda is the score's share). Its output
times --scale is the evaluation in centipawns.

Large data. Each text file is packed once into <file>.packed beside it, 32 bytes
a position (about half the text's size), and training reads the packed files
from disk a part at a time, so neither step needs the data to fit in memory:

* packing reads the text in pieces on --workers processes. When a text file has
  only grown since it was packed (datagen appends), only the new part is packed;
* a packed file can be given in place of its text file, so the text can be
  deleted, or kept elsewhere, once it is packed;
* each epoch visits the positions in a new order: the data is cut into runs of
  consecutive positions, and --buffer positions' worth of runs from all over the
  data are loaded and shuffled together at a time;
* whole runs are held out for validation (2% of the data, at most a million
  positions), so validation positions do not come from games trained on.

With --engine, the exported file is loaded into that Esper binary and its
evaluations are compared with this script's own integer arithmetic on a sample
of positions: they must agree exactly.

Training can be stopped and continued. The run saves a checkpoint, <out>.ckpt
(weights, optimiser state and how far it has got), every epoch and every
--checkpoint-minutes within one, and writes the network file every epoch:

    python3 tools/train.py more.txt --out my.esprnet --resume

* after a finished run, --resume trains for --epochs more, on whatever data files
  are given (the same, more, or different ones), on a new learning-rate schedule
  that starts at --lr, by default 0.3 times the rate the previous run started
  at, since refining a trained network wants a gentler rate than a first run;
* after a run that was stopped part-way (Ctrl-C, a crash), --resume carries on
  from the last checkpoint, within the epoch it was in, and --epochs and --lr
  are ignored until that run is complete. If the data is not what it was, the
  epoch that was in progress starts again;
* --resume FILE starts from another checkpoint, or from a network file
  (.esprnet) when the checkpoint is gone; a network file holds rounded weights
  and no optimiser state, so a checkpoint is the better starting point.

The network's width and --scale come from what is being continued.

Needs PyTorch and NumPy. Uses a CUDA or Apple GPU when there is one.
"""
import argparse
import math
import multiprocessing
import os
import queue
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib

import numpy as np

# PyTorch is imported in main(): the processes that pack text have no use for it.
torch = None

MAGIC = b"ESPRNET1"
INPUTS = 768
PAD = INPUTS  # index of the "no piece" column
QA, QB = 255, 64
INTERNAL_PER_100CP = 290  # search::NORMALIZE_PAWN
PIECES = {c: i for i, c in enumerate("PNBRQKpnbrqk")}
RESULTS = {"1.0": 2, "0.5": 1, "0.0": 0}
# The engine keeps its hidden-layer sums in 16 bits (src/small.rs). With every
# input weight inside +-FT_CLIP, 32 pieces cannot carry a sum past that.
FT_CLIP = 1.98
I16_MAX = 32767

# A packed file: a header, then one 32-byte record per position.
PACK_MAGIC = b"ESPRPOS1"
# magic, positions, bytes of the text packed so far, checksum of that text's ends
HEADER = struct.Struct("<8sQQQ")
RECORD = struct.Struct("<Q16shBB4x")
REC = np.dtype(
    [
        ("occ", "<u8"),  # occupied squares, bit 0 = a1
        ("pcs", "u1", (16,)),  # 4 bits per piece, in square order: PNBRQKpnbrqk
        ("score", "<i2"),  # centipawns, White's view
        ("result", "u1"),  # 0, 1, 2: White lost, drew, won
        ("stm", "u1"),  # 0 white to move, 1 black
        ("pad", "u1", (4,)),
    ]
)
assert REC.itemsize == RECORD.size == HEADER.size == 32

PACK_PIECE = 16 << 20  # bytes of text one packing job reads
MAX_CHUNK = 16384  # positions in a run of consecutive positions
MAX_VALIDATION = 1_000_000


# ---------------------------------------------------------------- packing text


def pack_line(line):
    """One text line as a packed record, or None when it is not a position."""
    parts = line.split("|")
    if len(parts) != 3:
        return None
    fields = parts[0].split()
    if len(fields) < 2 or fields[1] not in ("w", "b"):
        return None
    # Exactly as datagen writes it: a line cut short must not pass for a result.
    res = RESULTS.get(parts[2].strip())
    if res is None:
        return None
    try:
        sc = int(parts[1])
    except ValueError:
        return None
    ranks = fields[0].split("/")
    if len(ranks) != 8:
        return None
    occ = pcs = k = sq = kings = 0
    for r in range(7, -1, -1):  # the FEN starts at rank 8; squares count from a1
        end = sq + 8
        for ch in ranks[r]:
            p = PIECES.get(ch)
            if p is None:
                d = ord(ch) - 48
                if not 1 <= d <= 8:
                    return None
                sq += d
            else:
                if sq >= end or k == 32:
                    return None
                occ |= 1 << sq
                pcs |= p << (4 * k)
                kings += p % 6 == 5
                k += 1
                sq += 1
        if sq != end:
            return None
    if kings != 2:
        return None
    return RECORD.pack(occ, pcs.to_bytes(16, "little"), max(-32000, min(32000, sc)), res, fields[1] == "b")


def pack_piece(job):
    """Pack the lines in bytes [a, b) of a text file: (records, lines that were not positions)."""
    path, a, b = job
    with open(path, "rb") as f:
        f.seek(a)
        text = f.read(b - a).decode("ascii", "replace")
    out, bad = [], 0
    for line in text.split("\n"):
        if not line or line.isspace():
            continue
        rec = pack_line(line)
        if rec is None:
            bad += 1
        else:
            out.append(rec)
    return b"".join(out), bad


def text_checksum(f, upto):
    """A checksum of the first and last 4096 of the first `upto` bytes."""
    f.seek(0)
    head = f.read(min(4096, upto))
    f.seek(max(0, upto - 4096))
    return zlib.crc32(f.read(min(4096, upto)), zlib.crc32(head))


def last_line_end(f, size, floor):
    """The offset just past the last newline in [floor, size), or `floor`."""
    at = size
    while at > floor:
        start = max(floor, at - 65536)
        f.seek(start)
        i = f.read(at - start).rfind(b"\n")
        if i >= 0:
            return start + i + 1
        at = start
    return floor


def read_header(path):
    """(positions, text bytes packed, checksum) of a packed file, or None."""
    try:
        with open(path, "rb") as f:
            head = f.read(HEADER.size)
            size = os.fstat(f.fileno()).st_size
    except OSError:
        return None
    if len(head) < HEADER.size or head[:8] != PACK_MAGIC:
        return None
    _, count, upto, check = HEADER.unpack(head)
    if size < HEADER.size + count * REC.itemsize:
        return None
    return count, upto, check


def pack(path, workers):
    """Bring <path>.packed up to date with the text file `path`; returns its name."""
    packed = path + ".packed"
    size = os.path.getsize(path)
    with open(path, "rb") as src:
        count, start = 0, 0
        head = read_header(packed)
        if head and head[1] <= size and text_checksum(src, head[1]) == head[2]:
            count, start = head[0], head[1]  # the text has at most grown: keep what is packed
        end = last_line_end(src, size, start)  # a last line still being written waits
        if end == start:
            if count:
                print(f"{path}: {count:,} positions already packed")
            return packed
        # Line starts to cut the new text at.
        cuts = [start]
        while cuts[-1] < end:
            src.seek(min(end, cuts[-1] + PACK_PIECE) - 1)
            src.readline()
            cuts.append(min(end, src.tell()))
        check = text_checksum(src, end)
    need = (end - start) // 50 * REC.itemsize
    free = shutil.disk_usage(os.path.dirname(os.path.abspath(packed))).free
    if free < need + (64 << 20):
        sys.exit(f"not enough disk space to pack {path}: about {need / 1e9:.1f} GB needed, {free / 1e9:.1f} GB free")
    jobs = [(path, a, b) for a, b in zip(cuts, cuts[1:])]
    t0 = time.time()
    fresh = start == 0
    target = packed + ".tmp" if fresh else packed
    added = bad = 0
    try:
        with open(target, "wb" if fresh else "r+b") as out:
            # Records past the header's count are left from an append that was cut off.
            out.truncate(HEADER.size + count * REC.itemsize)
            out.seek(0, os.SEEK_END)
            shown = time.time()
            with multiprocessing.Pool(min(workers, len(jobs))) as pool:
                for i, (records, b) in enumerate(pool.imap(pack_piece, jobs)):
                    out.write(records)
                    added += len(records) // REC.itemsize
                    bad += b
                    if time.time() - shown > 10:
                        shown = time.time()
                        print(f"  packing {path}: {100 * (i + 1) // len(jobs)}%, {added:,} positions", flush=True)
            # The header last: until it is written the new records do not count.
            out.flush()
            os.fsync(out.fileno())
            out.seek(0)
            out.write(HEADER.pack(PACK_MAGIC, count + added, end, check))
            out.flush()
            os.fsync(out.fileno())
    except OSError as e:
        if fresh and os.path.exists(target):
            os.unlink(target)
        sys.exit(f"cannot write {target}: {e}")
    except KeyboardInterrupt:
        if fresh and os.path.exists(target):
            os.unlink(target)
        sys.exit("\nstopped while packing; nothing was lost, run again to pack")
    if fresh:
        os.replace(target, packed)
    what = "packed" if fresh else f"{count:,} positions already packed, added"
    print(f"{path}: {what} {added:,} positions in {time.time() - t0:.0f} s -> {packed}")
    if bad:
        print(f"  {bad:,} lines that are not positions were left out")
    return packed


# ------------------------------------------------------------------- the data


class Data:
    """The positions of some packed files, read from disk as they are needed."""

    def __init__(self, paths):
        self.maps = []
        seen = set()
        for p in paths:
            real = os.path.realpath(p)
            head = read_header(p)
            if head is None:
                sys.exit(f"{p} is not a packed position file (or is damaged: delete it to pack again)")
            if real in seen or head[0] == 0:
                continue
            seen.add(real)
            self.maps.append(np.memmap(p, dtype=REC, mode="r", offset=HEADER.size, shape=(head[0],)))
        self.total = sum(len(m) for m in self.maps)
        if self.total < 64:
            sys.exit(f"not enough positions to train on ({self.total})")
        # Runs of consecutive positions: (file, first, end).
        self.chunk = max(32, min(MAX_CHUNK, self.total // 512))
        self.chunks = np.array(
            [(i, a, min(a + self.chunk, len(m))) for i, m in enumerate(self.maps) for a in range(0, len(m), self.chunk)],
            dtype=np.int64,
        )

    def read(self, ids):
        """The records of the chunks `ids`, in file order, as an array in memory."""
        return np.concatenate([self.maps[i][a:b] for i, a, b in self.chunks[np.sort(ids)]])

    def count(self, ids):
        c = self.chunks[ids]
        return int((c[:, 2] - c[:, 1]).sum())


def decode(rec):
    """Records -> (feature index per square [B, 64] with PAD on empty squares, stm, score, result)."""
    n = len(rec)
    bits = np.unpackbits(np.ascontiguousarray(rec["occ"]).view(np.uint8).reshape(n, 8), axis=1, bitorder="little")
    pcs = rec["pcs"]
    nib = np.empty((n, 32), dtype=np.uint8)
    nib[:, 0::2] = pcs & 15
    nib[:, 1::2] = pcs >> 4
    # A piece's place among the pieces, in square order, is its place in `nib`.
    order = np.minimum(np.cumsum(bits, axis=1, dtype=np.int16) - 1, 31).clip(min=0)
    piece = np.take_along_axis(nib, order, axis=1).astype(np.int16)
    # colour * 384 + piece type * 64 + square, from White's side
    feats = np.where(bits == 1, piece * 64 + np.arange(64, dtype=np.int16), np.int16(PAD))
    return feats, rec["stm"].copy(), rec["score"].copy(), rec["result"].copy()


def decode_on(raw):
    """The records in `raw`, a [B, 32] uint8 tensor, decoded where the tensor is
    (the GPU, in training) as `decode` does: (feats, stm, score, result)."""
    raw = raw.long()
    n = raw.shape[0]
    shifts = torch.arange(64, device=raw.device)
    occ = (raw[:, 0:8] << (8 * shifts[:8])).sum(1)
    bits = (occ.unsqueeze(1) >> shifts) & 1
    pcs = raw[:, 8:24]
    nib = torch.stack([pcs & 15, pcs >> 4], dim=2).reshape(n, 32)
    order = (torch.cumsum(bits, dim=1) - 1).clamp(0, 31)
    piece = torch.gather(nib, 1, order)
    feats = torch.where(bits == 1, piece * 64 + shifts, torch.full_like(piece, PAD))
    score = raw[:, 24] | (raw[:, 25] << 8)
    score = torch.where(score >= 32768, score - 65536, score)
    return feats, raw[:, 27], score, raw[:, 26]


def feed(q, stop, data, train, epoch, first_group, group_chunks, batch, seed, pin):
    """Put an epoch's positions on `q`, from group `first_group` on, a group at a
    time: ("positions", records as an [N, 32] uint8 tensor, to be cut into batches
    of `batch` in order; pinned when `pin`, for one quick copy to the GPU), then
    ("group", groups finished), and at the end ("end", None)."""

    def put(item):
        while not stop.is_set():
            try:
                q.put(item, timeout=0.2)
                return
            except queue.Full:
                pass
        raise SystemExit

    try:
        # The order depends only on the seed, the epoch and the group, so a run
        # stopped part-way carries on with exactly the groups it had not reached.
        order = train[np.random.default_rng([seed, epoch]).permutation(len(train))]
        groups = [order[i : i + group_chunks] for i in range(0, len(order), group_chunks)]
        carry = None
        for g in range(first_group, len(groups)):
            buf = data.read(groups[g])
            buf = buf[np.random.default_rng([seed, epoch, g]).permutation(len(buf))]
            if carry is not None:
                buf = np.concatenate([carry, buf])
            # Positions short of a whole batch join the next group's.
            whole = len(buf) if g == len(groups) - 1 else len(buf) // batch * batch
            t = torch.from_numpy(buf[:whole].view(np.uint8).reshape(whole, REC.itemsize))
            put(("positions", t.pin_memory() if pin else t))
            carry = buf[whole:] if whole < len(buf) else None
            put(("group", g + 1))
        put(("end", None))
    except SystemExit:
        pass
    except BaseException as e:  # hand a failure (a read error, say) to the trainer
        try:
            put(("error", e))
        except SystemExit:
            pass


# ---------------------------------------------------------------- the network


def black_view(feats):
    """Feature indices from Black's side: colours swapped, board flipped vertically."""
    colour, rest = feats // 384, feats % 384
    flipped = (1 - colour) * 384 + (rest // 64) * 64 + ((rest % 64) ^ 56)
    return torch.where(feats == PAD, feats, flipped)


def make_net(hidden):
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ft = torch.nn.Linear(INPUTS, hidden)
            self.out = torch.nn.Linear(2 * hidden, 1)

        def forward(self, feats, stm):
            """`feats`: white-view indices [B, 64], PAD where empty; `stm`: 0 white, 1 black."""
            b = feats.shape[0]

            # A dense one-hot row times the weights: on a GPU this beats summing
            # the pieces' weights (embedding_bag), whose backward pass piles
            # every position's updates onto the same 768 rows.
            def side(idx):
                x = torch.zeros(b, INPUTS + 1, device=feats.device)
                x.scatter_(1, idx, 1.0)
                return torch.clamp(self.ft(x[:, :INPUTS]), 0.0, 1.0) ** 2

            white, black = side(feats), side(black_view(feats))
            white_to_move = (stm == 0).unsqueeze(1)
            us = torch.where(white_to_move, white, black)
            them = torch.where(white_to_move, black, white)
            return self.out(torch.cat([us, them], dim=1)).squeeze(1)

    return Net()


def quantise(net):
    r = lambda t, q: np.clip(np.round(t.detach().cpu().numpy().astype(np.float64) * q), -I16_MAX, I16_MAX)
    ft_w = r(net.ft.weight.t(), QA).astype(np.int16)  # [768, hidden]
    ft_b = r(net.ft.bias, QA).astype(np.int16)
    out_w = r(net.out.weight[0], QB).astype(np.int16)
    out_b = int(round(net.out.bias[0].item() * QA * QB))
    return ft_w, ft_b, out_w, out_b


def save(path, q, scale):
    """Write the network file, complete or not at all."""
    ft_w, ft_b, out_w, out_b = q
    with open(path + ".tmp", "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<4I", ft_b.shape[0], QA, QB, scale))
        f.write(ft_w.astype("<i2").tobytes())
        f.write(ft_b.astype("<i2").tobytes())
        f.write(out_w.astype("<i2").tobytes())
        f.write(struct.pack("<i", out_b))
    os.replace(path + ".tmp", path)


def overflow_risk(q):
    """Hidden units whose 16-bit sum in the engine could overflow with 32 pieces on the board."""
    ft_w, ft_b = q[0].astype(np.int64), q[1].astype(np.int64)
    return int((np.abs(ft_b) + 32 * np.abs(ft_w).max(axis=0) > I16_MAX).sum())


def load_start(path):
    """What to continue from: a checkpoint, or a network file turned back into weights."""
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            if head[:8] == MAGIC:
                hidden, qa, qb, scale = struct.unpack("<4I", head[8:24])
                i16 = lambda n: np.frombuffer(f.read(2 * n), dtype="<i2").astype(np.float32)
                ft_w, ft_b, out_w = i16(INPUTS * hidden), i16(hidden), i16(2 * hidden)
                (out_b,) = struct.unpack("<i", f.read(4))
                model = {
                    "ft.weight": torch.from_numpy(ft_w.reshape(INPUTS, hidden).T.copy() / qa),
                    "ft.bias": torch.from_numpy(ft_b / qa),
                    "out.weight": torch.from_numpy(out_w.reshape(1, 2 * hidden) / qb),
                    "out.bias": torch.tensor([out_b / (qa * qb)], dtype=torch.float32),
                }
                return {"model": model, "hidden": hidden, "scale": scale}
        return torch.load(path, map_location="cpu")
    except FileNotFoundError:
        sys.exit(f"nothing to resume from: {path} does not exist")
    except Exception as e:  # a truncated or foreign file
        sys.exit(f"cannot resume from {path}: {e}")


def trunc_div(a, b):
    """Integer division rounding towards zero, as Rust's `/` does."""
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def integer_eval(q, scale, feats, stm):
    """The engine's exact arithmetic (src/small.rs) for one position."""
    ft_w, ft_b, out_w, out_b = q
    h = ft_b.shape[0]
    idx = [int(i) for i in feats if i != PAD]
    flip = lambda i: (1 - i // 384) * 384 + ((i % 384) // 64) * 64 + ((i % 64) ^ 56)
    wrap = lambda v: (v + 32768) % 65536 - 32768  # the engine's sums are 16 bits wide
    white = wrap(ft_b.astype(np.int64) + ft_w[idx].astype(np.int64).sum(axis=0))
    black = wrap(ft_b.astype(np.int64) + ft_w[[flip(i) for i in idx]].astype(np.int64).sum(axis=0))
    us, them = (white, black) if stm == 0 else (black, white)
    total = 0
    for acc, w in ((us, out_w[:h]), (them, out_w[h:])):
        v = np.clip(acc, 0, QA)
        total += int((v * v * w.astype(np.int64)).sum())
    t = trunc_div(total, QA) + out_b
    return max(-30000, min(30000, trunc_div(t * scale * INTERNAL_PER_100CP, QA * QB * 100)))


def fen_of(feats, stm):
    """A FEN for a decoded position (castling and counters do not affect the evaluation)."""
    board = [None] * 64
    for i in feats:
        if i != PAD:
            board[int(i) % 64] = "PNBRQKpnbrqk"[int(i) // 384 * 6 + (int(i) % 384) // 64]
    rows = []
    for rank in range(7, -1, -1):
        row, empty = "", 0
        for file in range(8):
            c = board[rank * 8 + file]
            if c is None:
                empty += 1
            else:
                row += (str(empty) if empty else "") + c
                empty = 0
        rows.append(row + (str(empty) if empty else ""))
    return "/".join(rows) + (" w" if stm == 0 else " b") + " - - 0 1"


def verify(engine, net_path, q, scale, feats, stm):
    """Load the exported file into the engine and compare evaluations exactly."""
    fens = [fen_of(f, s) for f, s in zip(feats, stm)]
    with tempfile.NamedTemporaryFile("w", suffix=".fens", delete=False) as f:
        f.write("\n".join(fens) + "\n")
        fens_path = f.name
    try:
        script = f"setoption name EvalFile value {os.path.abspath(net_path)}\nevalfile {fens_path}\nquit\n"
        # A relative path with forward slashes does not start on Windows.
        exe = os.path.abspath(engine) if os.path.exists(engine) else engine
        out = subprocess.run([exe], input=script, capture_output=True, text=True, timeout=120).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        sys.exit(f"verification FAILED: could not run {engine}: {e}")
    finally:
        os.unlink(fens_path)
    if "could not load network" in out:
        sys.exit("verification FAILED: the engine could not load the exported network")
    got = [l.strip() for l in out.splitlines() if l.strip().lstrip("-").isdigit() or l.strip() == "none"]
    if len(got) != len(fens):
        sys.exit(f"verification FAILED: expected {len(fens)} evaluations from the engine, got {len(got)}")
    checked = bad = 0
    for f, s, g in zip(feats, stm, got):
        if g == "none":  # side to move in check: the engine does not evaluate it
            continue
        checked += 1
        want = integer_eval(q, scale, f, s)
        if int(g) != want:
            bad += 1
            if bad <= 5:
                print(f"  mismatch: engine {g}, trainer {want}: {fen_of(f, s)}")
    if bad or not checked:
        sys.exit(f"verification FAILED: {bad} of {checked} evaluations differ")
    print(f"verified: the engine's evaluation matches on all {checked} sampled positions")


# ------------------------------------------------------------------- training


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+", help="text files written by `esper datagen`, or their .packed files")
    ap.add_argument("--out", default="esper.esprnet", help="network file to write")
    ap.add_argument("--hidden", type=int, help="hidden units per perspective (default 256)")
    ap.add_argument("--epochs", type=int, help="passes over the data (default 20)")
    ap.add_argument("--batch", type=int, default=16384)
    ap.add_argument("--lr", type=float, help="starting learning rate, decaying to 1%% of it (default 0.001, or 0.3 times the previous run's with --resume)")
    ap.add_argument("--lambda", dest="lam", type=float, default=0.7, help="share of the search score in the target")
    ap.add_argument("--scale", type=int, help="centipawns per unit of network output (default 400)")
    ap.add_argument(
        "--resume",
        nargs="?",
        const="",
        metavar="FILE",
        help="continue from a checkpoint (default <out>.ckpt) or a network file instead of starting afresh",
    )
    ap.add_argument("--validation", type=float, default=0.02, help="fraction of positions held out (at most a million)")
    ap.add_argument("--buffer", type=int, default=4_000_000, help="positions loaded and shuffled together at a time (32 bytes each, held twice)")
    ap.add_argument("--checkpoint-minutes", type=float, default=10, help="save a checkpoint this often within an epoch")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1, help="processes for packing text")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--engine", help="Esper binary to verify the exported network with")
    ap.add_argument("--pack-only", action="store_true", help="pack the text files and stop")
    args = ap.parse_args()
    if args.batch < 1 or args.buffer < 1 or args.workers < 1 or not 0 < args.validation < 1:
        sys.exit("--batch, --buffer and --workers must be positive, --validation between 0 and 1")

    for p in args.data:
        if not os.path.isfile(p):
            sys.exit(f"no such data file: {p}")
    packed = [p if read_header(p) else pack(p, args.workers) for p in args.data]
    if args.pack_only:
        return

    global torch
    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(args.seed)

    ckpt_path = args.out + ".ckpt"
    start = load_start(args.resume or ckpt_path) if args.resume is not None else None
    for name, default in (("hidden", 256), ("scale", 400)):
        given = getattr(args, name)
        if start and given is not None and given != start[name]:
            sys.exit(f"--{name} {given} does not match what is being continued ({start[name]})")
        setattr(args, name, start[name] if start else given if given is not None else default)
    # A run that was stopped part-way is finished as it was planned.
    unfinished = bool(start) and start.get("epoch", 0) < start.get("epochs", 0)
    if unfinished:
        first, args.epochs, args.lr = start["epoch"] + 1, start["epochs"], start["lr"]
    else:
        first = 1
        args.epochs = args.epochs if args.epochs is not None else 20
        if args.lr is None:
            # Refining what is already trained wants a gentler rate than a first run.
            args.lr = start.get("lr", 1e-3) * 0.3 if start else 1e-3

    data = Data(packed)
    ids = np.random.default_rng(args.seed).permutation(len(data.chunks))
    held = max(1, min(len(ids) - 1, math.ceil(len(ids) * args.validation), MAX_VALIDATION // data.chunk))
    val_rec = data.read(ids[:held])
    train = ids[held:]
    n_train = data.count(train)
    group_chunks = max(1, args.buffer // data.chunk)
    n_groups = (len(train) + group_chunks - 1) // group_chunks
    # What a checkpoint taken within an epoch depends on.
    layout = [data.total, n_train, data.chunk, group_chunks, args.batch, args.seed]
    print(f"{n_train:,} training and {len(val_rec):,} validation positions, hidden {args.hidden}, device {device}")

    net = make_net(args.hidden).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2)
    first_group = 0
    if start:
        net.load_state_dict(start["model"])
        if "opt" in start:
            opt.load_state_dict(start["opt"])
    if unfinished:
        first_group = start.get("group", 0)
        if first_group and start.get("layout") != layout:
            print(f"the data or the settings are not what they were: epoch {first} starts again")
            first_group = 0
        if first_group >= n_groups:
            first_group = 0
        where = f", {100 * first_group // n_groups}% through" if first_group else ""
        print(f"continuing the unfinished run at epoch {first} of {args.epochs}{where} (--epochs and --lr wait until it is done)")
    elif start:
        kind = "checkpoint" if "opt" in start else "network file (rounded weights, fresh optimiser)"
        print(f"continuing from a {kind}: {args.epochs} more epoch(s) starting at learning rate {args.lr:g}")

    def checkpoint(epoch, group):
        """`epoch` epochs are finished, and `group` groups of the next one."""
        state = {
            "model": net.state_dict(),
            "opt": opt.state_dict(),
            "epoch": epoch,
            "group": group,
            "layout": layout,
            "epochs": args.epochs,
            "lr": args.lr,
            "hidden": args.hidden,
            "scale": args.scale,
        }
        # Written beside the target and renamed, so a stop mid-save keeps the old one.
        torch.save(state, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    def batch_loss(raw):
        """The loss on records `raw` ([B, 32] uint8, on any device)."""
        f, s, sc, res = decode_on(raw.to(device, non_blocking=True))
        sc, res = sc.float(), res.float() / 2.0
        # The data is from White's side; the network scores the side to move.
        black = s == 1
        sc = torch.where(black, -sc, sc)
        res = torch.where(black, 1.0 - res, res)
        target = args.lam * torch.sigmoid(sc / args.scale) + (1.0 - args.lam) * res
        return torch.mean((torch.sigmoid(net(f, s)) - target) ** 2)

    def validation_loss():
        net.eval()
        total = 0.0
        with torch.no_grad():
            for i in range(0, len(val_rec), args.batch):
                part = val_rec[i : i + args.batch]
                raw = torch.from_numpy(part.view(np.uint8).reshape(len(part), REC.itemsize))
                total += batch_loss(raw).item() * len(part)
        net.train()
        return total / len(val_rec)

    def export():
        q = quantise(net)
        save(args.out, q, args.scale)
        return q

    # The learning rate follows a cosine from --lr down to 1% of it over the run.
    planned = max(1, args.epochs * n_train)

    def rate(done):
        return args.lr * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, done / planned))))

    stopped = False
    stop = threading.Event()
    epoch, groups_done = first, first_group
    try:
        for epoch in range(first, args.epochs + 1):
            q = queue.Queue(maxsize=2)
            threading.Thread(
                target=feed,
                args=(q, stop, data, train, epoch, first_group, group_chunks, args.batch, args.seed, device == "cuda"),
                daemon=True,
            ).start()
            # Positions of the whole run trained on so far, for the learning rate.
            done = (epoch - 1) * n_train + min(n_train, first_group * group_chunks * data.chunk)
            t0 = saved = shown = time.time()
            total = torch.zeros((), device=device)
            count = 0
            groups_done = first_group
            while True:
                kind, item = q.get()
                if kind == "positions":
                    # One copy of the group to the device, then batches cut there.
                    item = item.to(device, non_blocking=True)
                    for i in range(0, item.shape[0], args.batch):
                        part = item[i : i + args.batch]
                        for group in opt.param_groups:
                            group["lr"] = rate(done)
                        loss = batch_loss(part)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                        with torch.no_grad():
                            net.ft.weight.clamp_(-FT_CLIP, FT_CLIP)
                        n = part.shape[0]
                        total += loss.detach() * n
                        count += n
                        done += n
                elif kind == "group":
                    groups_done = item
                    now = time.time()
                    if item < n_groups and now - saved >= args.checkpoint_minutes * 60:
                        checkpoint(epoch - 1, item)
                        saved = now
                    if item < n_groups and now - shown >= 60:
                        shown = now
                        print(
                            f"epoch {epoch:3d}/{args.epochs}  {100 * item // n_groups:3d}%  train loss {total.item() / max(1, count):.6f}  "
                            f"{count / (now - t0):,.0f} positions/s",
                            flush=True,
                        )
                elif kind == "end":
                    break
                else:
                    raise item
            secs = time.time() - t0
            print(
                f"epoch {epoch:3d}/{args.epochs}  train loss {total.item() / max(1, count):.6f}  "
                f"validation loss {validation_loss():.6f}  {count / secs:,.0f} positions/s",
                flush=True,
            )
            first_group = groups_done = 0
            checkpoint(epoch, 0)
            if epoch < args.epochs:
                export()
    except KeyboardInterrupt:
        stopped = True
        stop.set()
        # The groups finished so far; the one in progress is trained again.
        if groups_done < n_groups and epoch <= args.epochs:
            checkpoint(epoch - 1, groups_done)
        print("\nstopped; carry on with --resume")
    finally:
        stop.set()

    q = export()
    print(f"wrote {args.out} ({os.path.getsize(args.out):,} bytes)")
    risky = overflow_risk(q)
    if risky:
        print(f"warning: {risky} hidden unit(s) have weights large enough to overflow the engine's 16-bit sums")
    if not stopped:
        print(f"checkpoint {ckpt_path}: train further with --resume")
    if args.engine:
        feats, stm, _, _ = decode(val_rec[np.linspace(0, len(val_rec) - 1, num=min(500, len(val_rec)), dtype=np.int64)])
        verify(args.engine, args.out, q, args.scale, feats, stm)


if __name__ == "__main__":
    main()
