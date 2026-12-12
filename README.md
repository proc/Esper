<p align="center">
  <img src="esper.svg" alt="Esper logo" width="200" />
</p>

<h1 align="center">Esper</h1>

Esper is a UCI chess engine written in Rust. It evaluates positions with its own
NNUE network, `next.esprnet`, trained with the trainer in `trainer/`, and has a
Stockfish-style search with Lazy SMP, Syzygy tablebase support, and NEON, AVX2
and AVX-512 code paths.

## Quick start

```bash
cargo build --release
```

```bash
./target/release/esper bench
```

The binary is `target/release/esper`. The network is embedded in it, so that one
file is all a GUI (Ponder) needs. Add it as a
UCI engine. It plays standard chess and Chess960 (turn on `UCI_Chess960` for
Chess960; FENs can give castling rights as `KQkq` or as rook files, Shredder-FEN).

## Building

| Command | Result |
|---|---|
| `cargo build --release` | Optimised build, network (`next.esprnet`) and opening book embedded; picks its SIMD path at run time |
| `cargo build --release --no-default-features` | Network and opening book left out; the network is loaded from `next.esprnet` in the working directory or next to the binary |
| `cargo build --release --no-default-features --features embed` | Network embedded, opening book left out |
| `cargo build --release --features portable` | Hand-written SIMD left unused (for checking the SIMD paths) |
| `cargo build --release --features tune` | Search parameters exposed as `T_*` UCI options for SPSA |
| `tools/pgo.sh` (`tools\pgo.ps1` on Windows) | Profile-guided build (`target/release/esper-pgo`; with `--install` also copied to `target/release/esper`): instruments, runs the bench (with the embedded network and with every other network file in the repository, or those in `PGO_NETS`), rebuilds with the profile. Needs an `llvm-profdata` matching rustc's LLVM (rustup's `llvm-tools` or Homebrew's `llvm`) |

Building needs Rust (2021 edition) and a C compiler, since `build.rs` compiles the
vendored Fathom tablebase prober. The release profile uses fat LTO, one codegen
unit and `panic = "abort"`.

The build does not target the build machine's CPU: the binary detects what the
CPU it runs on supports and uses the best SIMD path for it (see below), so one
binary can be copied to other machines. On x86-64, `.cargo/config.toml` sets
`-C target-cpu=x86-64-v2` (SSE4.2 and POPCNT, every CPU since about 2009), which
the board code needs for a fast population count; a CPU older than that gets an
error message at startup. Building with `RUSTFLAGS="-C target-cpu=native"` still
works and is a little faster on x86-64 (the board code can then use BMI2), at
the cost of a binary tied to that CPU.

### SIMD

Every path for the architecture is compiled in; `src/simd.rs` picks one when the
engine starts and reports it as `info string SIMD path: …` in reply to `uci`:

| CPU | Path |
|---|---|
| aarch64 with the dot-product instructions (Apple silicon, Graviton 2+…) | `neon-dot` |
| other aarch64 | `neon` |
| x86-64 with AVX-512F, BW and VNNI | `avx512-vnni` (compiles, but has not been run by the author) |
| x86-64 with AVX-512F and BW | `avx512` (compiles, but has not been run by the author) |
| x86-64 with AVX2 | `avx2` |
| anything else | `scalar`: portable loops |

All paths produce identical evaluations. Setting the environment variable
`ESPER_SIMD` to one of those names selects a lower path than the detected one
(for testing); a path the CPU cannot run is never selected. A build whose target
already guarantees the best path (Apple silicon) has the choice fixed at compile
time and ignores the variable.

## Training your own network

`esper datagen` plays self-play games and writes the positions it meets, scored
by the search, with the game result. Two trainers can use them: `tools/train.py`
for a small network, and `trainer/` for the kind of network Esper ships with.

Games can also come from PGN files instead of self-play:

```bash
target/release/esper datagen pgn=games.pgn out=data.txt nodes=5000
```

replays every game that has a result and writes its positions with that result
(`pgn=` can be repeated or given a comma-separated list; the first `skip=8`
plies of each game are left out; `min-elo=2200` keeps only games where both
players are rated 2200 or more; `analysed=skip`, with `score=search`, leaves
out games that already have evaluations, so a `score=pgn` run and a
`score=search` run over the same files never write the same game). By default Esper searches each position for
`nodes` nodes to score it. `score=pgn` instead uses the evaluations recorded in
the PGN's comments (Lichess's `[%eval 0.35]`, or an engine's `{+0.35/12 …}`) and
drops positions without one, which needs no searching. Output from PGN files and
from self-play can be appended to the same file.

A run can be stopped at any time. Each finished self-play game is written at
once, so nothing but the games in progress is lost. A PGN run writes its games
about once a second and records how far it got in `<out>.progress`; run again
with the same files and settings, it carries on from there instead of writing
the earlier games twice (delete that file to start over). Self-play uses a new random seed each run, so a second run adds
different games; `seed=N` makes a run repeatable.

### A small network of your own

```bash
target/release/esper datagen out=data.txt games=200000 nodes=5000
python3 tools/train.py data.txt --out my.esprnet --engine target/release/esper
```

then `setoption name EvalFile value my.esprnet`. `tools/train.py` (PyTorch; uses
a CUDA or Apple GPU when present) trains the network `src/small.rs` reads: 768
inputs per perspective, one hidden layer (`--hidden`, default 256) with a squared
clipped ReLU, one output. With `--engine` it loads the exported file into that
Esper binary and checks that the engine's evaluation matches its own integer
arithmetic exactly on a sample of positions.

The data does not have to fit in memory. Each text file is packed once into
`data.txt.packed` beside it, 32 bytes a position (about half the text's size),
and training reads the packed files from disk a part at a time. When a text file
has only grown since it was packed, as it does when `datagen` appends to it,
only the new part is packed. A packed file can be given in place of its text
file, so the text can be deleted once it is packed (`--pack-only` packs and
stops).

Training can be continued rather than started afresh. The run saves a
checkpoint, `my.esprnet.ckpt`, every epoch and every ten minutes within one, and

```bash
python3 tools/train.py more.txt --out my.esprnet --resume
```

trains the same network further: for `--epochs` more on whatever data files are
given after a finished run, or from where it had got to after a run that was
stopped part-way. `--resume FILE` starts from another checkpoint or from a
network file. `python3 tools/train.py --help` has the details.

Expect far less strength than the embedded network: this is a much simpler
network, and it needs a lot of data (a hundred million positions is a sensible
start; `datagen` produces roughly a thousand a second on eight cores at 5000
nodes). Compare networks with
`tools/sprt.py --new-option EvalFile=my.esprnet`.

### A king-bucketed network, trained with bullet

This is how `next.esprnet` is made. For data in the billions of positions,
`trainer/` trains a larger network with
[bullet](https://github.com/jw1912/bullet) on the GPU: Apple Metal on macOS, NVIDIA CUDA
elsewhere (needs the CUDA toolkit; `trainer/Cargo.toml` says how to switch to
AMD's ROCm). `src/bucketed.rs` reads it. The plain architecture:

* inputs: 768 per perspective in each of 10 king buckets, with the board
  mirrored left-right when that side's king is on files e-h;
* a 1024-wide first layer, clipped, with its two halves multiplied pairwise;
* then 16 -> 32 -> 1, with a separate set of these layers for each of 8
  buckets chosen by how many pieces are on the board.

```bash
cd trainer && cargo build --release
```

```bash
trainer/target/release/esper-trainer convert out=data.bin data.txt more.txt
```

converts `datagen`'s text to bullet's 32-byte format without holding it in
memory. It also reads the `.packed` files `tools/train.py` makes; give either a
text file or its `.packed` copy, not both, or those positions count twice. Shuffle it with bullet's own tool (build it from a bullet checkout with
`cargo build --release -p bullet-utils`), which also works on files larger than
memory:

```bash
bullet-utils shuffle --input data.bin --output shuffled.bin --mem-used-mb 16000
```

```bash
trainer/target/release/esper-trainer train data=shuffled.bin out=checkpoints superbatches=200
```

A superbatch is 100 million positions (`batches=6104` of 16384). The learning
rate falls along a cosine to `lr * 0.3^5` by the last superbatch. A checkpoint
is saved every `save=10` superbatches, and `resume=checkpoints/esper-100
start=101` carries on from one. An M1 Max trains about 240,000 positions a
second, so a superbatch takes about 7 minutes and 200 of them about a day.

Stockfish's published training data (`.binpack` files, on Hugging Face) can be
trained on as it is, with no converting or shuffling first:

```bash
trainer/target/release/esper-trainer train binpack=data/ out=checkpoints superbatches=200
```

`binpack=` takes files or a directory of `.binpack` files, in place of `data=`.
Positions are filtered as they are read (not the first 16 plies, not in check,
not where the move played is a capture or promotion, no mate scores) and
shuffled `buffer-mb=4096` megabytes at a time. Stockfish scores positions in
its own units, about 2.7 to one of Esper's centipawns (by how often a score
goes on to win), so they are divided by `units-per-cp=2.7`. `arch=small` with `train`, `pack`
and `eval` trains the small network of the previous section instead.

Then:

```bash
trainer/target/release/esper-trainer pack checkpoints/esper-200 big.esprnet
```

and `setoption name EvalFile value big.esprnet`. `esper-trainer eval CHECKPOINT
FEN...` prints bullet's own evaluation of positions, for checking the engine's
(`eval` after `position fen ...`); the two agree to within a few centipawns,
which is rounding in the integer network.

`qat=1` (quantisation-aware training) makes the training forward pass round as
the engine does: feature weights and biases to multiples of 1/255, and the
pairwise products to the engine's bytes, with gradients passing straight
through the rounding. The network then learns around the rounding instead of
having it added afterwards by `pack`. Layer 1's i8 weights are not simulated
(`pack` gives each row its own step). Training from scratch with it is noisy, so
train most of the run without it and switch it on for the end, resuming with the
same `superbatches=` so the learning rate carries on along its curve
(`stop=N` ends a run at superbatch N without changing that curve):

```bash
trainer/target/release/esper-trainer train data=shuffled.bin out=checkpoints superbatches=200 stop=180
trainer/target/release/esper-trainer train data=shuffled.bin out=checkpoints superbatches=200 resume=checkpoints/esper-180 start=181 qat=1
```

`eval ... qat=1` gives the same rounded evaluation, which is closer to the
engine's than the plain one.

`buckets=16` (with `train`, `pack` and `eval`) uses 16 king buckets instead of
10: every king square of the first two ranks has its own, and the rest of the
board is split more finely. The engine reads the layout from the file.

`arch=threats` (with `train`, `pack` and `eval`) adds threat inputs to the
network: one input for each "this piece on this square attacks that piece on
that square", 59,808 of them per perspective, defined as in Stockfish's
networks (`src/threats.rs` numbers them; the engine finds them with the code in
`src/nnue.rs`). The network sees attacks and defences
directly instead of working them out from the pieces. It costs speed in both
places: training runs at about a third of the pace, and the engine searches
about 35% fewer nodes per second, because one move changes many threats. The
file is about 87 MB with 16 buckets. `qat=1`, `stop=` and `reordernet` work on it
as on the plain network:

```bash
trainer/target/release/esper-trainer train arch=threats buckets=16 binpack=data.binpack out=checkpoints superbatches=200
trainer/target/release/esper-trainer pack arch=threats buckets=16 checkpoints/esper-200 threats.esprnet
```

Three more things can be added to `arch=threats`, each with its own switch
(on `train`, `pack` and `eval` alike) and each modelled on Stockfish's networks:

- `pairs=1`: pawn-pair inputs, one for each two pawns of either colour on the
  same or neighbouring files (4,560 per perspective), so the network is told
  about pawn structure two pawns at a time.
- `wide=1`: the output layer reads both hidden layers instead of the last one
  only, and two of the first hidden layer's sums go straight to the output.
- `heads=1`: the layers after the first are chosen by material instead of by
  piece count alone. Stockfish tells 192 kinds of position apart (piece count,
  which sides have a queen, pawns on one wing or both, pieces left); the 43
  that are common in the training data get layers of their own, and a rare
  kind uses the nearest one's. `esper-trainer heads binpack=FILE` counts the
  kinds in a data file.

With all three, this is the recipe for the embedded network:

```bash
trainer/target/release/esper-trainer train arch=threats buckets=16 pairs=1 wide=1 heads=1 binpack=data.binpack out=checkpoints superbatches=400
trainer/target/release/esper-trainer pack arch=threats buckets=16 pairs=1 wide=1 heads=1 checkpoints/esper-400 next.esprnet
```

Several binpack files are read one after another, not mixed, so a run sees one
month at a time. `tools/interleave_binpacks.py OUT IN...` copies their chunks
into one file in random order first.

`datagen ... format=plain` writes Stockfish's "plain" training text instead
(every position, with the move played), for Stockfish's own data tools.

## In a web page (WebAssembly)

```bash
rustup target add wasm32-unknown-unknown
```

```bash
cargo build --release --target wasm32-unknown-unknown --no-default-features
```

writes `target/wasm32-unknown-unknown/release/esper.wasm` (about 560 KB), the
whole engine as a WebAssembly module with no network inside it: the page hands
it one. That is what a small network of your own is for (a few hundred
kilobytes); the 92 MB `next.esprnet` loads too, but is slow here, since the
module has none of the hand-written SIMD.

`web/` has what a page needs. `esper.mjs` wraps the module for JavaScript (a
browser or Node), `worker.mjs` runs it in a worker so that a search does not
hold up the page, and `index.html` is a UCI console to try it with: copy
`esper.wasm` and a network named `esper.esprnet` into `web/` and serve the
folder (`python3 -m http.server --directory web`).

```js
const esper = new Worker("worker.mjs", { type: "module" });
esper.onmessage = ({ data }) => console.log(data); // lines the engine prints
esper.postMessage({ wasm: "esper.wasm", network: "esper.esprnet" });
esper.postMessage("position startpos moves e2e4");
esper.postMessage("go movetime 500");
```

The module has one thread and no files, which sets it apart from the native
engine in a few ways:

- a search runs to its end before anything else happens, so `stop` cannot
  interrupt it. Give every `go` a limit (`movetime`, `depth`, `nodes` or clock
  times); `go infinite` and `go ponder` are searched to the limit given, or for
  one second;
- `Threads` stays at 1;
- there are no tablebases, experience file or book file.

Given the same commands it searches exactly as the native engine does on one
thread. `src/wasm.rs` describes the module's interface for hosts other than
JavaScript.

## Command line

```bash
esper -t 8
```

`-t N` (or `--threads N`) starts the engine with N search threads, and becomes the
default the `Threads` option reports. A `setoption name Threads` from the GUI
overrides it. Any other arguments are run as a single command, after which the
engine exits:

```bash
esper -t 4 bench
```

## UCI options

| Option | Default | Meaning |
|---|---|---|
| `Hash` | 16 | Transposition table size in MB |
| `Threads` | 1 (or `-t N`) | Search threads (Lazy SMP) |
| `MultiPV` | 1 | Number of principal variations reported |
| `Move Overhead` | 10 | Milliseconds held back per move for GUI and network lag |
| `Auto Move Overhead` | true | Measure what each move really costs on the clock (from the times the GUI or server reports) and use that when it is more than `Move Overhead` |
| `Ponder` | false | Pondering is supported through `go ponder` and `ponderhit` |
| `UCI_ShowWDL` | false | Adds `wdl` win/draw/loss figures to `info` lines |
| `UCI_Chess960` | false | Write and read castling as the king taking its own rook, as Chess960 GUIs expect. Castling itself works the same either way |
| `EvalFile` | `<embedded>` | `<embedded>` for the embedded network (`next.esprnet`; `<next>` is accepted as an old name for it), or a path to a network file. Loading a network also sets the search parameters to that kind of network's profile (see `src/tune.rs`). Stockfish-format `.nnue` files still load, by path or as `<stockfish>` for `nn-cffaa7088d7d.nnue`, but Esper no longer uses one |
| `SyzygyPath` | `<empty>` | Syzygy table directories, separated by `:` (`;` on Windows) |
| `SyzygyProbeDepth` | 1 | Minimum remaining depth for probing inside the search |
| `Syzygy50MoveRule` | true | Treat wins and losses that the 50-move rule would draw as draws |
| `SyzygyProbeLimit` | 7 | Only probe positions with at most this many pieces |
| `Contempt` | 0 | Centipawns a draw by repetition, the fifty-move rule or stalemate is scored against the engine; negative values make it welcome draws |
| `Dynamic Contempt` | false | Scale the contempt by the position: less with little material, none when clearly worse or very short of time, more when ahead on the clock (a base of 20 when `Contempt` is 0) |
| `Rating Contempt` | true | When the rating gap to the opponent is known, add an eighth of a centipawn of contempt per rating point (at most 50, at least -25), scaled like `Dynamic Contempt`: avoid draws against weaker opponents, accept them against stronger ones |
| `UCI_RatingAdv` | 0 | The engine's rating less the opponent's; 0 when unknown |
| `UCI_Opponent` | | The opponent as `title rating computer\|human name`; with `Rating` it gives the rating gap when `UCI_RatingAdv` is not set |
| `Rating` | 0 | The engine's own rating, for use with `UCI_Opponent` |
| `OwnBook` | false | Play opening moves from the book |
| `BookFile` | `<embedded>` | The built-in book, or the path of any Polyglot `.bin` book |
| `BookBestMove` | false | Always play the most heavily weighted book move instead of choosing at random by weight |
| `BookMinWeight` | 10 | Never draw a book move weighing less than this percentage of the position's heaviest one |
| `BookDepth` | 0 | Last move number taken from the book; 0 means no limit |
| `BookSharp` | true | With the embedded book, prefer the book moves whose games were drawn least often |
| `BookSharpAdv` | 100 | Play those moves only against an opponent known (`UCI_RatingAdv`, or `Rating` and `UCI_Opponent`) to be rated this much lower; 0 plays them against anyone. The few choices made by hand are played regardless |
| `PrepFile` | `esper-prep.bin` | The engine's own preparation, written by `prepare` and played from before the book |
| `PrepDir` | `prep` | The folder with one preparation file per opponent (`NAME.bin`), used in place of `PrepFile` when `UCI_Opponent` names that opponent. Like `PrepFile` it may be an absolute path; a relative one is looked up in the working directory and beside the executable |
| `BookCheck` | false | Check each book move with a short search first, and think normally instead when the search finds a move at least 50 centipawns better |
| `UCI_LimitStrength` | false | Play at the rating set by `UCI_Elo` instead of full strength |
| `UCI_Elo` | 1500 | Rating to play at when `UCI_LimitStrength` is on, from 400 to 2800 |
| `Clear Hash` | | Clears the hash table and the history tables |

`go` understands `wtime`, `btime`, `winc`, `binc`, `movestogo`, `depth`, `nodes`,
`movetime`, `infinite`, `ponder` and `searchmoves`.

## Extra commands

These are typed at the engine prompt (or given on the command line).

| Command | What it does |
|---|---|
| `d` | Prints the board, FEN and key |
| `eval` | Prints the network's evaluation of the current position |
| `perft N` | Counts leaf nodes to depth N (`go perft N` works too) |
| `perftbench` | Runs the standard perft positions, checks the counts and reports speed |
| `bench [depth]` | Searches a fixed set of positions (default depth 13) and prints nodes and NPS |
| `smpbench [depth] [threads]` | Times the same search at 1, 2, 4… threads and reports the speed-up |
| `evalbench [n]` | Measures NNUE evaluation throughput |
| `wac [ms]` | Runs the 300 "Win at Chess" positions (built in from `suites/wac.epd`) at `ms` per position, default 1000, and reports the number solved |
| `epd <file> [ms]` | The same for any EPD file with `bm` or `am` operations |
| `book` | Lists the book moves for the current position with their weights |
| `prepare [ms N] [budget S] [width K] [margin CP] [err CP] [contempt CP] [plies P]` | Works out how to play the lines from the current position, favouring winning chances over forced draws, and stores them in `PrepFile` |
| `prepare opponent NAME as white\|black [beyond N] ...` | The same against one opponent, whose moves come from `prep/NAME.scout` (see `tools/scout.py`); the result is `prep/NAME.bin` |
| `tbprobe` | Shows the tablebase WDL and root DTZ result for the current position |
| `datagen out=FILE [games=N] [nodes=N] [threads=N] [seed=N] [format=text\|plain] [pgn=FILE] [score=search\|pgn] [skip=N] [min-elo=N] [analysed=keep\|skip]` | Plays self-play games and appends training positions to FILE (see Training your own network) |
| `selftest [games]` | Plays random games and checks incremental NNUE updates against full refreshes |
| `evalfile <fens.txt>` | Prints the raw network output for each FEN in a file |

## How it works

### Board and move generation

Bitboards with hard-coded magic numbers for sliding pieces (checked at start-up),
copy-make positions, and pseudo-legal generation that produces only evasions when
in check. Zobrist keys are kept for the whole position, the pawns, each side's
non-pawn pieces and the minor pieces, the last three feeding the correction
histories. Perft matches the published counts for the standard test positions.

### Evaluation

The network, `next.esprnet` (92 MB), is Esper's own, trained with bullet as
described under "Training your own network" above and evaluated by
`src/bucketed.rs`. Each side's 1024-wide first layer (int16) is fed by three
sets of inputs:

- piece-squares in 16 king buckets (768 inputs each), the board mirrored
  left-right when that side's king is on files e-h;
- piece-attacks-piece threats (59,808 inputs);
- pawn pairs (4,560 inputs).

The two halves of each side's sums are clipped and multiplied pairwise into
1024 bytes, which feed layer 1 (int8 weights, 16 outputs) four at a time,
skipping groups that are all zero. Each layer 1 output is used both squared and
plain, giving 32 inputs to layer 2 (32 outputs); the output layer reads both
hidden layers, and two of layer 1's sums go straight to it. The layers after the
first come in 43 sets ("heads"), chosen by the material on the board. Layers 2
and 3 work in floats, added in one fixed order, so every SIMD path gives exactly
the same evaluation.

Accumulators are updated lazily and incrementally. A move does no network work;
the accumulators of a node are brought up to date, from the nearest ancestor
that has them, only when it is evaluated, adding and removing just the rows of
the pieces and threats that changed. When a king changes bucket or crosses between the d- and
e-files (which flips the mirroring), that side's sums are rebuilt from a cache
kept per side, king bucket and mirroring, which holds the piece and threat sums
apart.

The raw score is then scaled: adjusted for the material on the board and damped
as the 50-move counter rises, and the search blends it with its correction
histories.

### Search

Iterative deepening with aspiration windows and principal variation search. The
search was compared with Stockfish's current source line by line and follows it
closely, down to its constants; the remaining differences are deliberate (killer
and countermove ordering, and the switches below).

- **Move ordering**: a staged move picker (hash move, good captures, quiets,
  bad captures) with butterfly, low-ply, capture, continuation (1, 2, 3, 4 and 6
  plies back) and pawn histories, updated where Stockfish updates them.
- **Pruning**: reverse futility pruning, razoring, null-move pruning with
  verification, ProbCut and its hash-entry variant, futility, history and SEE
  pruning of quiet moves and captures, late move pruning, and quiescence search
  with futility and SEE pruning.
- **Reductions and extensions**: Stockfish's late move reduction formula (history,
  PV, cut-node and correction terms, extending by up to two plies near the root),
  hindsight depth adjustment from the parent's reduction and the change in
  evaluation, internal iterative reductions, and singular extensions of up to
  three plies with negative extensions.
- **Repetitions**: cuckoo tables detect when the side to move can repeat a position
  with its next move, so a draw is known to be available before it is played.
- **Correction histories** keyed by pawns, non-pawns, minor pieces and the
  continuation, which adjust the static evaluation from search results.
- **Transposition table**: lock-free, five entries per 64-byte bucket with 32-bit checks, shared by
  all threads, with Stockfish's replacement and aging rules.
- **Root**: each root move keeps effort-weighted averages of its scores, which
  centre the aspiration window.

`src/search.rs` begins with a block of constants that switch individual features
on or off (for example `MULTI_CUT`, `SF_NMP`, `SF_PARITY`, `SHARED_HISTORY`), so each one can be
measured by playing a build with it against a build without.

### Lazy SMP

Helper threads search the same tree from a persistent thread pool, sharing the
transposition table and, as Stockfish does, the continuation, pawn and correction
histories. When the search ends, the reported move comes from a
vote among the threads, weighted by depth and score.

### Time management

Following Stockfish, each move gets an optimum and a maximum time from the clock,
increment, `movestogo`, the game ply and the opponent's clock (less time when
behind), plus a quarter more when `Ponder` is on. The search stops early or runs
longer depending on how stable the best move is, whether the score is falling, and
what share of the nodes went to the best move; past half the planned time it stops
deepening. Some of this state carries over from move to move. Esper adds one
safeguard: under a second on the clock it never plans to use more than half of it.

### Opening book

The book is off by default; `setoption name OwnBook value true` turns it on.
While the position is in the book, `go` answers at once with a book move (and a
book reply as the ponder move) instead of searching. With `BookCheck` on, the
position is searched briefly first, and if the search prefers another move by
50 centipawns or more the book move is dropped and the engine thinks as usual.
`go ponder` on a book position waits without searching and answers from the
book on `ponderhit`. `go infinite` and `go searchmoves` always search. Moves are drawn at random in proportion to
their weights unless `BookBestMove` is set, leaving out moves that weigh less
than `BookMinWeight` percent of the heaviest one, so rare sidelines in the
source games are not played.

The embedded book (`books/esper.bin`, 1.65 million entries, 26 MB) is built from
the first 40 plies of all 2,483,177 games in the CCRL 40/40 database
(`CCRL-4040-commented.[2483177].pgn`). A move is included if engines played it in
at least 3 games, it scored at least 20% for the side playing it, and it scored
within 30 points per 100 games of the best such move in its position. Only
positions reachable from the start through book moves are kept. A move's weight
is its game count times the square of its score, so popular, successful moves are
chosen most often. The book was made with `pgn2book` from the devilfish project:

```bash
pgn2book -in CCRL-4040.pgn -plies 40 -min-games 3 -min-share 0 -max-loss 0.30 -min-score 0.20 -out books/esper.bin
```

The book was then checked with the engine itself: every position was searched,
and a move was removed when it scored 80 centipawns or more below the best move
in a 40,000-node search. That took out about 6,800 moves and the 49,000 entries
that could only be reached through them.

#### Decisive openings

With `BookSharp` on (the default), the embedded book is steered toward openings
that are drawn less often. `books/sharp.bin` (150,211 entries, 2.4 MB, also
embedded) is an overlay built from the results of the same CCRL 40/40 games
(2,511,001 of them): for each book position with a real choice it keeps the
book moves that give the side playing them the best mix of score and
decisiveness,

    worth = score + 0.5 * (wins + losses) / games

so a move with a 50% score in games that are seldom drawn is preferred to one
with a slightly better score in games that mostly are. It holds no moves of its
own: every move in it is a move of the main book that passes `BookMinWeight`.
In the 98,136 positions it changes, the games behind the moves the book would
play were drawn 53.2% of the time, and those behind the overlay's moves 46.5%.
Fewer draws mean more losses as well as more wins in those games, so the
overlay's choices are only played against an opponent known to be rated at
least `BookSharpAdv` (100) lower: against an equal one they cost more than
they bring. A few choices are made
by hand from the engine's own games (`PREFER` in the script): after 1.e4 e5
2.Nf3 Nc6 it plays the Italian, which won about twice as often as the Ruy
Lopez against its strongest opponents. It is built by:

```bash
python3 tools/sharpbook.py --pgn CCRL-4040.pgn
```

#### Preparation

`prepare` lets the engine work out for itself how to play an opening, with far
more time than a game allows and with winning in mind. Set up the opening with
`position`, then:

```
setoption name Threads value 16
setoption name Hash value 4096
position startpos moves e2e4 c7c5 g1f3 d7d6 d2d4 c5d4 f3d4 g8f6 b1c3 a7a6 c1g5 e7e6 f2f4 d8b6
prepare ms 30000 budget 28800 plies 40
```

From the current position it builds a tree of lines. Book positions are not
searched: their candidates are the book's moves. Past the book each position is
searched for `ms` milliseconds (default 10000) with `width` lines (default 4),
and the moves within `margin` centipawns of the best (default 30) are the ones
a player may choose. The tree grows best first, the position most likely to
occur next, until `budget` seconds (default 600) are used or every line is
`plies` deep (default 16).

The move stored for a position is not simply the one the search scored highest.
After every search the whole tree is valued again for each colour, as if that
side were the one preparing: it takes the candidate with the best prospects,
while the other side's replies are weighted by how good they are, a move `err`
centipawns (default 40) below the best being played 1/e times as often, and a
score of exactly zero, a dead draw, costs the preparing side `contempt`
centipawns (default 30). So a line where the opponent has to keep finding the
only move is preferred to one that is equal whatever they play, and a forced
draw is avoided when something else is within `margin`. Inside the book the
choice is only ever among book moves. One file serves both colours.

The result is saved after every search to `PrepFile` (a Polyglot file, looked
up in the working directory and beside the executable; the move to play has
weight 10000 and the other candidates weight 0), and a later run does not
search again what an earlier one stored with at least the same `ms`, so
preparation can be stopped and continued. The command cannot be interrupted
with `stop`; end the process instead. When it ends normally it prints the line
each colour is set to play.

With `OwnBook` on, a prepared position is played from the preparation before
the overlay and the book are consulted.

#### A repertoire learned from results

`tools/repertoire.py` learns which of the book's moves to play from how the
engine's own games went. It downloads the recent Lichess games of the accounts
the engine plays under and, in every book position where there was a choice,
weighs the book's moves by `(wins - losses) / games`: a draw counts for
nothing, so a move that wins more is preferred to one that only draws, and one
that loses more pays for it.

```bash
python3 tools/repertoire.py Account1 Account2      # download and learn
python3 tools/repertoire.py --no-fetch             # learn again from the cache
```

A move's weight is the chance that it is the best one given how few games
stand behind the numbers, so a difference has to be real to move much weight,
and every candidate keeps at least a 4% share so that the numbers stay current.
Only book moves weighing at least a quarter of the position's heaviest are
candidates, a position is left to the book until 30 games have gone through
it, and a move with fewer than 15 games of its own is played no more often
than the book plays it. Nothing is searched and no move outside the book is
ever added.

It writes `esper-prep.bin` from the games against opponents rated 2850 and up,
and `prep/NAME.bin` for every opponent met 40 times or more, in which the
games against that opponent count first. The engine plays from these before
its book, drawing among a position's moves by weight (see `PrepFile` and
`UCI_Opponent`). Run it again whenever there are new games.

`tools/prepfor.py` does the same for one opponent from that opponent's own
games against anyone, which are far more than the engine's games against it:

```bash
python3 tools/prepfor.py coda_bot abcd_engine
```

It downloads each account's recent games, weighs the book's moves by how the
players facing it fared (only those rated 2800 and up), and writes
`prep/NAME.bin`, keeping the general repertoire's weights where the opponent's
games say nothing. It replaces the file `repertoire.py` wrote for that
opponent, so run it after `repertoire.py`.

#### Preparing for an opponent

`prepare opponent NAME as white|black` prepares the way a player does for a
known opponent: from that opponent's own games. `tools/scout.py` downloads a
Lichess account's recent games and writes what it played to `prep/NAME.scout`:

```bash
python3 tools/scout.py coda_bot --prepare --budget 1800
```

With `--prepare` it then runs the command for both colours. In the opponent's
positions the tree follows the moves their games show, each as often as they
played it, and no longer the book or a search; a move seen in only a few games
counts for less. Where their games end the position is searched, and its score
is what the line leading there is worth (`beyond N` lets the tree run N of
their positions further). Our own moves are the book's while the book lasts
and searched ones after it, and every one of them is looked at, the book's
main moves first. A move of theirs the tree does not get to is worth what
their games with it brought: a win 400, a draw what a dead draw costs. So the
line chosen is the one with the best prospects against what this opponent
actually plays, not against the best replies.

Where the opponent has to think, the command first runs a quick search from
an empty hash table (`quick N` nodes, a million by default; 0 turns it off) to
stand in for theirs, and then the long one. The quick search's move is taken to
be what they play, with weight `trap` (percent, 60 by default), and the tree
follows it. A position where that move is 30 centipawns or more worse than the
best one is reported as a `TRAP`, and lines leading to traps are worth more.
Traps are rare: in the main lines of the book a million-node search and a
five-second one choose the same move or one within 15 centipawns nearly every
time, so most of what preparation finds is a line that is merely comfortable.

The result goes to `prep/NAME.bin`, which holds a move to play only for the
side that prepared. When the client names the opponent through `UCI_Opponent`
(the last word, lower case) and `prep/NAME.bin` exists in the working directory
or beside the executable, that file is the preparation for the game in place of
`PrepFile`. Engines that play a fixed book repeat themselves (the usual move
in 95 to 99% of the positions one of them met five times or more), which is
what makes this worth doing; one that varies its openings gives little to aim
at, and one that changes its book makes the file stale.

Any Polyglot book can be used instead through `BookFile`. Books are looked up in
place (a binary search over the raw entries), so the embedded one costs no
loading time or extra memory.

### Limited strength

`setoption name UCI_LimitStrength value true` makes the engine play at the
rating given by `UCI_Elo`, anywhere from 400 to 2800; both are standard UCI
options, so most GUIs show them as a strength setting. Stockfish's own range
stops at 1320.

A weakened engine searches every legal move to a shallow depth, adds random
noise to each move's score and plays the move that then looks best. Depth and
noise both follow the rating: at 2800 it searches about eight plies with
almost no noise, at 1500 about three plies with 46 centipawns of noise, and
from 1050 down a single ply with more and more noise, so that it overlooks
replies and leaves pieces hanging the way a beginner does. Large advantages are compressed
before the noise is added, which lets a weak level miss a mate in one or let a
won game slip. It searches on one thread, answers at once whatever the clock
says, and ignores the tablebases at the root.

The ratings are on the scale of Stockfish's `UCI_Elo`. `tools/calibrate.py`
measured the levels in `src/strength.rs` in 480 games each: down to 1320 a
level's rating is the Stockfish `UCI_Elo` it breaks even against, and below
that each level is rated against the one above it. Settings in between are
interpolated. The scale is an engine scale, anchored by Stockfish to computer
rating lists; ratings from a human pool such as a chess site's will differ.
Checked against the same anchors, settings from 1750 to 2750 measured within
20 Elo of their value; below 1320 there is no Stockfish to compare with, and
two ways of chaining the levels disagree by about 100 Elo.

### Tablebases

With `SyzygyPath` set, a won or lost root position within the tables is played
straight from the distance-to-zero tables, and a drawn one is searched over only
the moves that keep the draw. Inside the search, positions within the tables (no
castling rights, half-move clock at zero) are resolved by a win/draw/loss probe.
Tablebase wins score just below mates and are reported as `cp 20000` minus the
distance. `info` lines include `tbhits`.

## Source layout

| Path | Contents |
|---|---|
| `src/main.rs` | Start-up and command-line arguments |
| `src/bitboard.rs` | Attack tables and magic bitboards |
| `src/position.rs` | Board state, copy-make, legality, SEE, FEN and Zobrist keys |
| `src/movegen.rs` | Move generation, SAN, perft |
| `src/nnue.rs` | Network loading, the threat-input code, and Stockfish-format networks |
| `src/bucketed.rs` | The embedded network's format and inference, with SIMD paths |
| `src/threats.rs` | Numbering of the threat inputs |
| `src/small.rs` | The small trainable network: loading and inference |
| `trainer/` | The bullet trainer for the embedded network's format |
| `next.esprnet` | The embedded network (Git LFS) |
| `src/datagen.rs` | Training data generation from self-play or PGN files |
| `src/pgn.rs` | PGN reading for data generation |
| `tools/train.py` | Trainer for the small network |
| `src/tt.rs` | Transposition table |
| `src/search.rs` | Search, move ordering, histories, time management, Lazy SMP |
| `src/tb.rs` | Syzygy probing (bindings to Fathom) |
| `src/book.rs`, `src/polyglot_keys.rs` | Polyglot opening book |
| `books/esper.bin` | The embedded opening book |
| `books/sharp.bin`, `tools/sharpbook.py` | The decisive-openings overlay and the script that builds it |
| `src/prep.rs` | The preparation file written by `prepare` |
| `src/strength.rs` | Limited playing strength (`UCI_LimitStrength`, `UCI_Elo`) |
| `src/tune.rs` | Tunable search parameters |
| `src/uci.rs` | UCI front end and the extra commands |
| `suites/wac.epd` | Win at Chess test suite |
| `tools/` | SPRT and SPSA scripts |
| `esper.svg`, `esper.ico`, `esper.rc` | Logo, and the Windows icon made from it (built into `esper.exe` by `build.rs`) |
| `third_party/fathom/` | Vendored Fathom tablebase prober (C, MIT) |

## Testing and tuning

`tools/sprt.py` plays one build against another using paired openings and a
pentanomial sequential probability ratio test, and stops once the change is shown
better or worse:

```bash
python3 -I tools/sprt.py --new ./esper-new --base ./esper --tc 8+0.08 --concurrency 4 --elo0 0 --elo1 5
```

`tools/spsa.py` tunes the parameters defined in `src/tune.rs`. They appear as UCI
options (names starting with `T_`) only in builds made with `--features tune`.
Each kind of network has its own profile of values: `BUCKETED` holds the values
for king-bucketed networks such as `next.esprnet` where they differ from the
defaults in `params!`. The defaults were tuned when Esper used Stockfish's
network, and `BUCKETED` is still empty, so for now `next.esprnet` searches with
them. Tuning with the embedded network starts from its profile, and the results
go into `BUCKETED`.
Both scripts need python-chess and are adapted from the devilfish project.

`tools/calibrate.py` rates the weakened levels of `src/strength.rs` against
Stockfish's `UCI_Elo` (it needs python-chess and a Stockfish binary):

```bash
python3 -I tools/calibrate.py --esper target/release/esper --check "2400 2000 1600 1200 800"
```

## License

GPL-3.0-or-later. The search follows
[Stockfish](https://github.com/official-stockfish/Stockfish) (GPL-3.0) closely,
and the network's threat and pawn-pair inputs and its material heads are
modelled on Stockfish's networks. `nn-cffaa7088d7d.nnue`, still in the
repository for `EvalFile <stockfish>`, comes from the Stockfish project and is
not part of the binary. `third_party/fathom` is MIT licensed (see the headers of
its files).
