# Ninth Notch Compression (NNC)

**Ninth Notch Compression (NNC)** is an experimental bit-level lossless compressor implemented in both **Go** (primary native binary) and **Python** (prototyping reference), sharing a wire-compatible `NNC1` binary container format.

Unlike standard byte-oriented compressors, NNC decomposes an input bitstream into the count of `1`-bits and the exact sequence of `0`-bit intervals between them, discovers repeated interval patterns with iterative sequence pairing (Re-Pair / BPE), and serializes the resulting dictionary, `1`-count, and entropy-coded token stream into chunked `NNC1` blocks.

---

## Building & Testing

### Go (recommended for performance)
Requires Go `1.22+` (uses only the Go standard library):

```bash
# Build the native binary (named nnc-cli to avoid colliding with the Python nnc/ directory)
go build -o nnc-cli ./cmd/nnc

# Run Go unit tests
go test -v ./...
```

*(In sandboxed or VCS-restricted environments, pass `-buildvcs=false` to `go build`.)*

### Python (reference prototype)
Requires Python `3.10+` (tested on `3.14.6`, zero external dependencies):

```bash
# Run Python unit tests
python3 -m unittest discover -s tests -v

# Run CLI directly
python3 -m nnc --help
```

---

## Usage

Both `./nnc-cli` (Go) and `python3 -m nnc` (Python) expose the same four subcommands and produce identical, mutually decodable `.nnc` files.

### 1. Compress (`compress`)

```bash
./nnc-cli compress input.bin
./nnc-cli compress input.bin -o output.nnc --stats
./nnc-cli compress input.bin --bit-order lsb --chunk-size 8192 --stats
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-o`, `--output` | `<input>.nnc` | Output `.nnc` file path |
| `--bit-order` | `msb` | Bit ordering within each byte (`msb` or `lsb`) |
| `--chunk-size` | `32768` | Streaming chunk size in bytes (`0` disables chunking) |
| `--min-pair-count` | `3` | Minimum non-overlapping pair frequency to tokenize in Stage 3 |
| `--max-merges` | unlimited | Cap on Stage 3 dictionary pair merges |
| `--no-zero-rle` | `false` | Disable bijective zero-interval run-length pre-pass |
| `--no-huffman` | `false` | Disable Canonical Huffman entropy coding |
| `--no-raw-fallback` | `false` | Disable early entropy pre-check and raw-block fallback |
| `--stats` | `false` | Print per-stage counts, mode, ratio, and timings |

### 2. Decompress (`decompress`)

```bash
./nnc-cli decompress output.nnc
./nnc-cli decompress output.nnc -o restored.bin
```

If `-o` / `--output` is omitted, `.nnc` is stripped (or `.out` is appended if the filename does not end in `.nnc`). Bit order (`msb`/`lsb`), chunking, zero-RLE, Huffman, and raw-fallback flags are read automatically from the `NNC1` header.

### 3. Inspect (`inspect`)

```bash
./nnc-cli inspect output.nnc
./nnc-cli inspect output.nnc --dump-dict --dump-chunks
./nnc-cli inspect output.nnc --dump-intervals
```

| Flag | Description |
| :--- | :--- |
| `--dump-dict` | Print the base interval table (`id -> zero_count`) and Re-Pair dictionary (`token_id -> (left, right)`) |
| `--dump-chunks` | Print per-chunk sizes, modes, `1`-counts, and `U/D/L` metrics for chunked containers |
| `--dump-intervals` | Reconstruct and print the full `N + 1` zero-interval sequence |

### 4. Benchmark (`benchmark`)

```bash
# Run built-in synthetic workloads (MSB)
./nnc-cli benchmark

# Sweep bit orders and min-pair-count thresholds
./nnc-cli benchmark --bit-orders msb,lsb --min-pair-counts 2,3,4

# Benchmark specific files alongside synthetic datasets with JSON output
./nnc-cli benchmark path/to/file.bin --synthetic --chunk-size 8192 --json
```

---

## How NNC Works

NNC processes each chunk (`<= 32 KiB` by default) in four stages (with an early incompressibility gate ahead of Stage 1–3):

1. **Early Incompressibility Pre-Check (when raw fallback is enabled):**
   For chunks `>= 256` bytes, NNC computes order-0 byte Shannon entropy and 2-byte bigram uniqueness across up to 4 KB sampled from the head and tail. Only chunks with both high byte entropy (`>= 7.75` bits/byte) **and** high bigram uniqueness (`>= 94%`) skip directly to raw storage (`FLAG_RAW`, `+5` bytes framing), avoiding wasted tokenization on random/encrypted inputs while still compressing uniform periodic data like `bytes(range(256)) * N`.
2. **Stage 1 & Stage 2 — Count of `1`s & Zero-Intervals:**
   Counts total `1`-bits (`N`) and extracts `N + 1` non-negative intervals representing leading `0`s before the first `1`, `0`s between consecutive `1`s, and trailing `0`s after the final `1` (exact invariant: `N + sum(intervals) == 8 * len(bytes)`). A single-pass $O(N)$ heuristic selects the bijective zero-run-length pre-pass (`FLAG_ZERO_RLE`) whenever consecutive `0`s collapse at least `5%` of the interval stream.
3. **Stage 3 — Iterative Sequence Pairing (Re-Pair / BPE) & Dictionary Reuse:**
   Unique interval values are frequency-ranked into `base_intervals[0..U-1]`. A flat-array Larsson–Moffat Re-Pair engine (doubly-linked position chains, open-addressed pair hash table, and bucketed priority queue) repeatedly replaces the most frequent non-overlapping adjacent pair `(a, b)` with token `U + k` whenever `count >= min_pair_count` and stream bit savings exceed the dictionary entry's varint cost. In chunked streams, subsequent chunks reuse the prior chunk's dictionary (`FLAG_REUSE_DICT = 0x20`) by replaying `pair_dictionary` directly in one pass when it achieves strong token reduction.
4. **Stage 4 — `NNC1` Serialization, Entropy Coding & Adaptive Chunking:**
   Writes magic `NNC1`, flags (`LSB`, `RAW`, `HUFFMAN`, `ZERO_RLE`, `CHUNKED`, `REUSE_DICT`), `ones_count`, `base_intervals`, `pair_dictionary`, and the `token_stream` using whichever is smaller: fixed `ceil(log2(U + D))`-bit packing or Canonical Huffman (`FLAG_HUFFMAN`). Multi-chunk files stream in `O(chunk_size)` memory as length-prefixed `NNC1` blocks terminated by `0x00`, splitting early at `2 KiB` compressible ↔ incompressible window transitions.

**Decompression** reverses the pipeline: it reads the `NNC1` header and flags, decodes the Huffman or bit-packed token stream, expands pair tokens bottom-up/iteratively into intervals (inverting zero-RLE if flagged), validates `len(intervals) == ones_count + 1` and byte alignment, and emits `intervals[i]` zero-bits followed by a `1`-bit.

---

## Benchmarks vs. Standard Compression Programs

All benchmarks below were measured on `darwin/amd64` (`go1.27.5`) using subprocess invocations of `./nnc-cli`, `gzip -9`, `bzip2 -9`, `xz`, `zstd`, and `lz4` on 128 KB (`131,072 B`) files, with every run verified lossless (`OK=yes`).

### Datasets (`131,072` bytes each)
- **`sparse_128k`**: `(0x00 * 31 + 0x01) * 4096` (sparse `1`-bits).
- **`text_128k`**: Repeated 81-byte English phrase truncated to 128 KB.
- **`mixed_128k`**: 48 KB repetitive text + 32 KB `0x00` + 48 KB pseudo-random bytes (heterogeneous file).
- **`random_128k`**: Deterministic pseudo-random bytes (`incompressible`).

### Compression Size & Ratio

| Program | `sparse_128k` | `text_128k` | `mixed_128k` | `random_128k` |
| :--- | ---: | ---: | ---: | ---: |
| **`nnc-cli` (8K chunks)** | 229 B (`0.002`) | 1,500 B (`0.011`) | 49,665 B (`0.379`) | 131,190 B (`1.001`) |
| **`nnc-cli` (32K chunks)** | **81 B (`0.001`)** | **523 B (`0.004`)** | 49,537 B (`0.378`) | 131,110 B (`1.000`) |
| **`gzip -9`** | 356 B (`0.003`) | 551 B (`0.004`) | 49,714 B (`0.379`) | 131,130 B (`1.000`) |
| **`bzip2 -9`** | 49 B (`0.000`) | 278 B (`0.002`) | 49,992 B (`0.381`) | 132,050 B (`1.007`) |
| **`xz`** | 164 B (`0.001`) | 240 B (`0.002`) | 50,012 B (`0.382`) | 131,148 B (`1.001`) |
| **`zstd`** | **29 B (`0.000`)** | **90 B (`0.001`)** | **49,220 B (`0.376`)** | **131,085 B (`1.000`)** |
| **`lz4`** | 552 B (`0.004`) | 626 B (`0.005`) | 49,734 B (`0.379`) | 131,091 B (`1.000`) |

### Compression & Decompression Time (ms, subprocess wall time)

| Program | `sparse_128k` (C / D) | `text_128k` (C / D) | `mixed_128k` (C / D) | `random_128k` (C / D) |
| :--- | ---: | ---: | ---: | ---: |
| **`nnc-cli` (8K)** | 9.6 / 7.8 | 52.8 / 18.8 | 28.5 / 12.8 | 9.1 / 8.2 |
| **`nnc-cli` (32K)** | 8.8 / 7.7 | 58.2 / 18.7 | 33.4 / 13.1 | 8.8 / 8.1 |
| **`gzip -9`** | 5.6 / 5.4 | 5.5 / 4.8 | 6.9 / 5.2 | 7.9 / 5.4 |
| **`bzip2 -9`** | 9.8 / 7.3 | 31.3 / 8.0 | 27.3 / 9.8 | 22.6 / 13.5 |
| **`xz`** | 19.1 / 6.5 | 10.0 / 6.5 | 25.4 / 8.4 | 39.7 / 7.6 |
| **`zstd`** | 8.5 / 7.2 | 8.4 / 7.4 | 8.8 / 7.1 | 9.4 / 7.5 |
| **`lz4`** | 6.1 / 6.0 | 5.8 / 6.5 | 5.7 / 6.2 | 5.7 / 6.2 |

*(Go microbenchmarks via `go test -bench=. ./internal/nnc` measure `45.4 ms/op` for `BenchmarkText128K` and `23.0 ms/op` for `BenchmarkMixed128K`; 4 KB synthetic benchmarks run in `0.01–1.72 ms` tokenize and `0.00–0.58 ms` decompress.)*

---

## How NNC Differs from Standard Compression Algorithms

| Dimension | NNC (`NNC1`) | `gzip` / `zstd` / `lz4` / `xz` | `bzip2` |
| :--- | :--- | :--- | :--- |
| **Input representation** | Bit-level `1`-count + `N + 1` zero-intervals (+ optional zero-RLE) | Byte-oriented sliding window | Byte-oriented blocks (BWT + Move-to-Front) |
| **Redundancy model** | Context-free binary pair grammar (Re-Pair / BPE) stored explicitly in each chunk | LZ77 `(distance, length)` back-references (plus match-finder chains/trees) | Burrows-Wheeler block sorting + zero-run-length encoding |
| **Entropy coder** | Canonical Huffman (or fixed-width bit-packing when smaller) | Huffman (`gzip`), Huffman + FSE/tANS (`zstd`), Range coder (`xz`), raw (`lz4`) | Huffman tables |
| **Incompressible handling** | Early Shannon entropy + bigram pre-check → `FLAG_RAW` (`+5 B`/chunk) | Uncompressed/stored block fallback | Raw/fallback block |

### Key Implementation Trade-offs
1. **Bit-level decomposition removes byte alignment:**
   On sparse or homogeneous bitstreams (`all_zeros`, `all_ones`, `sparse_128k`), NNC beats `lz4`, `gzip -9`, and `xz` (**`81 B`** vs `164–552 B` on `sparse_128k`) because zero-intervals directly encode bit geometry. Conversely, on general byte-aligned text/structs (`text_128k`, prose), each byte contains ~3–5 `1`-bits, expanding `B` bytes into `3B–5B` intervals before Stage 3 must spend dictionary entries reconstructing byte boundaries.
2. **Explicit grammar tree vs. LZ77 pointers:**
   LZ77 copies an entire repeated multi-byte phrase with a single `(offset, length)` token and zero dictionary header. NNC's Re-Pair builds a binary pair-tree dictionary (`(left, right)` entries) on the first chunk (`58.2 ms` across `text_128k` in Go) and replays it on subsequent chunks via `FLAG_REUSE_DICT` (`523 B` total on `text_128k`—smaller than `gzip -9`'s `551 B` and `lz4`'s `626 B`—with `18.7 ms` decompression).
3. **Transition-aware chunking helps heterogeneous data:**
   On `mixed_128k`, `2 KiB` transition detection flushes compressible text/zeros cleanly before the 48 KB random tail enters `FLAG_RAW`, achieving `49,537 B` (`0.378`) in `33.4 ms` at `32K` max chunks—beating `gzip -9` (`49,714 B`), `lz4` (`49,734 B`), `bzip2 -9` (`49,992 B`), and `xz` (`50,012 B`). On `text_128k`, `32K` chunks + `FLAG_REUSE_DICT` beat `8K` chunks `2.9×` (`523 B` vs `1,500 B`).
4. **Fast incompressible detection:**
   Because the entropy + bigram pre-check avoids building the interval doubly-linked list and pair heap on random chunks, `nnc-cli` processes `random_128k` in `8.8 ms` (`131,110 B`)—matching `gzip -9` (`7.9 ms` / `131,130 B`) and `zstd` (`9.4 ms` / `131,085 B`) and outperforming `bzip2 -9` (`22.6 ms` / `132,050 B`) and `xz` (`39.7 ms` / `131,148 B`).

---

## Best-Fit Real-World Workloads

Because NNC decomposes inputs into `0`-intervals between `1`-bits and discovers repeated structures with Re-Pair grammar rules, its compression ratio and throughput depend heavily on bit density and structural repetition:

### Where NNC Excels
1. **Sparse bitmaps, flag arrays, and zero-heavy binary data (strongest fit):**
   Every `1`-bit adds one entry to the interval stream (`len(intervals) == ones_count + 1`). When `1`-bits are sparse, the interval list is much smaller than the raw byte stream, making Stages 1–3 both fast and compact—ideal for sparse bitmap indexes, Bloom filter snapshots, occupancy grids, null-padded C structs, and zero-initialized memory/core dumps.
2. **Long runs of `1`-bits or solid bit-planes:**
   Consecutive `1`-bits emit consecutive `0`-intervals, which `FLAG_ZERO_RLE` collapses bijectively into a single symbol (`2*(run-2)+1`). This suits bilevel/1-bit images and masks (long white/black runs) as well as `0xFF`-erased flash/EEPROM images.
3. **Unaligned / sub-byte bit-packed streams:**
   Ignoring 8-bit byte boundaries avoids byte-phase shifts on repeating non-byte-aligned fields (such as 5-bit, 10-bit, or 12-bit packed sensor telemetry, hardware register traces, and logic-analyzer captures), allowing Re-Pair to capture repeating bit patterns directly.
4. **Highly repetitive structured records and logs:**
   Once the first chunk builds a Re-Pair dictionary, subsequent chunks reuse it in one pass via `FLAG_REUSE_DICT`, producing strong ratios on templated logs, telemetry batches, or repeated CSV/JSON/XML records (with higher initial dictionary-build CPU cost than LZ77).
5. **Heterogeneous / mixed payloads:**
   `2 KiB` transition-aware chunking (`nextAdaptiveChunkEnd`) and the entropy + bigram pre-check (`FLAG_RAW`) flush compressible headers/padding cleanly before passing encrypted or already-compressed tails through with `+5 B`/chunk framing—well suited to firmware images or archive blobs mixing code, zero-padding, and compressed assets.

### Where NNC Trades Off Performance
- **Dense, non-repetitive byte-aligned data** (diverse prose, compiled executables): Typical bytes average ~3–5 `1`-bits, expanding `B` bytes into `3B–5B` intervals before Stage 3 has to spend grammar merges reconstructing byte boundaries—slower to encode and less compact than `zstd` or `gzip`.
- **Random, encrypted, or already-compressed media** (`.zip`, `.jpg`, `.mp4`): Triggering `FLAG_RAW` keeps speed on par with `gzip`/`zstd` without expanding the data, though no size reduction is possible.

---

## Repository Layout

```text
.
├── go.mod                      # Go module definition (Go 1.22+)
├── cmd/nnc/main.go             # Go CLI entrypoint (compress, decompress, inspect, benchmark)
├── internal/nnc/
│   ├── bitstream.go            # Stages 1 & 2, MSB/LSB lookup tables, zero-RLE, reconstruction
│   ├── tokenizer.go            # Stage 3 flat-array Re-Pair/BPE, ApplyPairDictionary & expansion
│   ├── entropy.go              # Canonical Huffman encoder/decoder
│   ├── codec.go                # NNC1 format, pre-check, transition chunking, dict reuse & streaming I/O
│   ├── benchmark.go            # Synthetic workloads, parameter sweeps, table formatting
│   └── nnc_test.go             # Go unit & integration tests
├── nnc/                        # Python reference package (wire-compatible NNC1)
│   ├── __init__.py
│   ├── __main__.py
│   ├── bitstream.py
│   ├── tokenizer.py
│   ├── entropy.py
│   ├── codec.py
│   ├── benchmark.py
│   └── cli.py
└── tests/                      # Python unittest suite
    ├── test_bitstream.py
    ├── test_tokenizer.py
    ├── test_entropy.py
    ├── test_codec.py
    └── test_cli.py
```

---

## License

Licensed under the [MIT License](LICENSE).
