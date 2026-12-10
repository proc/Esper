#!/usr/bin/env bash
# Profile-guided optimisation build of Esper.
#
#   tools/pgo.sh            # builds target/release/esper-pgo with PGO
#   tools/pgo.sh --install  # ... and copies it to target/release/esper
#
# 1. builds an instrumented binary, 2. runs the bench (single- and multi-threaded)
# to record which code is hot, 3. rebuilds the release binary using that profile.
# build.rs stops the cc crate from forwarding -Cprofile-generate to the C compiler
# (Fathom); otherwise the system clang's older profile format breaks the run.
# Needs an llvm-profdata whose LLVM major version matches rustc's; set
# LLVM_PROFDATA to choose one, otherwise rustup's llvm-tools or Homebrew's llvm
# is used.
set -euo pipefail
# --install also copies the result to target/release/esper, the path GUIs
# usually point at (a later plain `cargo build --release` overwrites it).
install=0
if [ "${1:-}" = "--install" ]; then
    install=1
    shift
fi
cd "$(dirname "$0")/.."

llvm_major() { "$1" --version 2>/dev/null | grep -oE 'LLVM version [0-9]+' | grep -oE '[0-9]+$' || true; }
want=$(rustc -vV | sed -n 's/^LLVM version: \([0-9]*\).*/\1/p')

profdata=${LLVM_PROFDATA:-}
if [ -z "$profdata" ]; then
    for c in "$(dirname "$(rustup which rustc 2>/dev/null || echo /nonexistent)")/../lib/rustlib/"*/bin/llvm-profdata \
             "$(brew --prefix llvm 2>/dev/null || echo /nonexistent)/bin/llvm-profdata" \
             "$(command -v llvm-profdata || true)"; do
        if [ -x "$c" ] && [ "$(llvm_major "$c")" = "$want" ]; then
            profdata=$c
            break
        fi
    done
fi
if [ -z "$profdata" ]; then
    echo "error: no llvm-profdata for LLVM $want found; set LLVM_PROFDATA" >&2
    exit 1
fi

# An explicit --target keeps RUSTFLAGS off build scripts, so only Esper itself
# is instrumented and optimised.
host=$(rustc -vV | sed -n 's/^host: //p')

# RUSTFLAGS replaces .cargo/config.toml's rustflags, so repeat its CPU target:
# the portable baseline, since the SIMD path is chosen at run time. Set
# PGO_TARGET_CPU (e.g. native) to build for one CPU instead.
case "$host" in
    x86_64-*) cpu=${PGO_TARGET_CPU:-x86-64-v2} ;;
    *) cpu=${PGO_TARGET_CPU:-} ;;
esac
base_flags=${cpu:+-C target-cpu=$cpu}
data=$(mktemp -d)
trap 'rm -rf "$data"' EXIT

echo "== instrumented build"
RUSTFLAGS="$base_flags -Cprofile-generate=$data" cargo build --release --target "$host" --target-dir target/pgo-gen "$@"

echo "== training run"
gen=target/pgo-gen/$host/release/esper
"$gen" bench 14 > /dev/null
"$gen" -t 4 bench 13 > /dev/null
"$gen" perftbench > /dev/null
# Networks loaded with EvalFile run other code (src/nnue.rs's Stockfish
# network, src/small.rs, src/bucketed.rs). Trained on the embedded network
# alone, that code is optimised as never run: the king-bucketed network once
# searched 2.4 times slower than in a plain build that way. So also train on
# every other network file in the repository (Stockfish's .nnue included), or
# on the files named in PGO_NETS (separated by spaces; empty for none).
shopt -s nullglob
if [ -n "${PGO_NETS+set}" ]; then
    read -r -a nets <<< "$PGO_NETS"
else
    nets=()
    for f in *.nnue *.esprnet; do
        # next.esprnet is the embedded network, already trained on above.
        [ "$f" = next.esprnet ] || nets+=("$f")
    done
fi
bench_net() { printf 'setoption name EvalFile value %s\nbench %s\nquit\n' "$1" "$2" | "$gen" > /dev/null; }
for net in ${nets[@]+"${nets[@]}"}; do
    bench_net "$net" 13
done
# Also exercise the SIMD paths below this machine's best, so the paths other
# CPUs will take are not left optimised as never-run code. A path this CPU
# cannot run (or a build that fixes the path at compile time) is skipped.
for level in avx512 avx2 neon; do
    if ESPER_SIMD=$level "$gen" uci | grep -q "SIMD path: $level\$"; then
        ESPER_SIMD=$level "$gen" bench 12 > /dev/null
        for net in ${nets[@]+"${nets[@]}"}; do
            ESPER_SIMD=$level bench_net "$net" 12
        done
    fi
done

echo "== merging profile with $profdata"
"$profdata" merge -o "$data/esper.profdata" "$data"
# A profile whose hottest function ran only a few hundred times means the
# profiling runtime and the instrumentation did not match (seen with both
# Homebrew and rustup Rust on macOS); building with it would only mislead LLVM.
max=$("$profdata" show "$data/esper.profdata" | sed -n 's/^Maximum function count: //p')
if [ "${max:-0}" -lt 100000 ]; then
    echo "error: the profile looks broken (maximum function count $max); PGO is not usable with this toolchain" >&2
    exit 1
fi

echo "== optimised build"
RUSTFLAGS="$base_flags -Cprofile-use=$data/esper.profdata -Cllvm-args=-pgo-warn-missing-function=false" \
    cargo build --release --target "$host" --target-dir target/pgo-use "$@"
mkdir -p target/release
# Copy to a fresh file, never over an existing one: macOS caches the code
# signature of a binary that has run, and a binary rewritten in place is then
# killed on launch (SIGKILL, exit 137) even though its signature is valid.
install_bin() { rm -f "$2" && cp "$1" "$2"; }
install_bin "target/pgo-use/$host/release/esper" target/release/esper-pgo
echo "== done: target/release/esper-pgo"
if [ "$install" = 1 ]; then
    install_bin target/release/esper-pgo target/release/esper
    echo "== installed as target/release/esper"
fi
