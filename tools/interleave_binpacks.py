#!/usr/bin/env python3
"""Mixes several Stockfish .binpack files into one.

A binpack is a run of independent chunks, each "BINP", a 4-byte little-endian
length and that many bytes.  This copies the chunks of every input to one output
in random order, each input chosen in proportion to the bytes it has left, so the
output draws on all of them evenly from start to end.  Nothing is re-encoded.

    python3 -I tools/interleave_binpacks.py OUT.binpack IN.binpack IN.binpack ...
"""
import os
import random
import struct
import sys
import time


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    out_path, in_paths = sys.argv[1], sys.argv[2:]
    if os.path.exists(out_path):
        sys.exit(f"{out_path} already exists")
    files = [open(p, "rb", buffering=1 << 24) for p in in_paths]
    left = [os.path.getsize(p) for p in in_paths]
    total, done, chunks, start = sum(left), 0, 0, time.time()
    rng = random.Random(0x5EED)
    next_report = 1 << 32
    with open(out_path, "wb", buffering=1 << 24) as out:
        while any(left):
            i = rng.choices(range(len(files)), weights=left)[0]
            header = files[i].read(8)
            if len(header) != 8 or header[:4] != b"BINP":
                sys.exit(f"{in_paths[i]}: bad chunk header {header!r} with {left[i]} bytes left")
            size = struct.unpack("<I", header[4:])[0]
            body = files[i].read(size)
            if len(body) != size:
                sys.exit(f"{in_paths[i]}: chunk cut short")
            out.write(header)
            out.write(body)
            left[i] -= 8 + size
            done += 8 + size
            chunks += 1
            if done >= next_report:
                next_report += 1 << 32
                print(f"{done / 2**30:.0f} of {total / 2**30:.0f} GiB, {chunks} chunks, "
                      f"{done / 2**20 / (time.time() - start):.0f} MiB/s", flush=True)
    print(f"{chunks} chunks, {done} bytes written to {out_path} in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
