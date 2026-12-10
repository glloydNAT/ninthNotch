# Ninth Notch Compression (NNC)

## About

**Ninth Notch Compression (NNC)** is an experimental, zero-dependency bit-level lossless compressor with wire-compatible implementations in **C11** (static library & native CLI), **Go** (native binary), and **Python** (prototyping reference). Rather than scanning byte-aligned LZ77 windows, NNC transforms arbitrary bitstreams into adaptive `0`/`1` minority-bit interval runs (with optional bijective zero-RLE), compresses recurring patterns via iterative Re-Pair pair-tree grammars (`FLAG_REUSE_DICT`), and encodes tokens with Canonical Huffman or fixed-width packing—alongside `2 KiB` transition-aware raw fallback (`FLAG_RAW`) and built-in structural inspection (`inspect --dump-dict`, `--dump-chunks`, `--dump-intervals`).

---

## Building & Testing

### C (fastest native static library & CLI)
Requires a C11 compiler (`cc` / `clang` / `gcc`) and `make` (zero external dependencies):

```bash
# Build static library (c/libnnc.a), CLI binary (c/nnc-c), and run C unit tests
make -C c all test

# Run C CLI directly
./c/nnc-c --help
```

### Go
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

All three CLIs (`./c/nnc-c`, `./nnc-cli`, and `python3 -m nnc`) expose the same four subcommands and produce mutually decodable `.nnc` files.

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
| `--anchor` | `auto` | Interval anchor selection (`auto`, `ones`, or `zeros`) |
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

# Sweep bit orders, anchor modes, and min-pair-count thresholds
./nnc-cli benchmark --bit-orders msb,lsb --anchors auto,ones,zeros --min-pair-counts 2,3,4

# Benchmark specific files alongside synthetic datasets with JSON output
./nnc-cli benchmark path/to/file.bin --synthetic --chunk-size 8192 --json
```

---

## How NNC Works

NNC processes each chunk (`<= 32 KiB` by default) in four stages (with an early incompressibility gate ahead of Stage 1–3):

1. **Early Incompressibility Pre-Check (when raw fallback is enabled):**
   For chunks `>= 256` bytes, NNC computes order-0 byte Shannon entropy and 2-byte bigram uniqueness across up to 4 KB sampled from the head and tail. Only chunks with both high byte entropy (`>= 7.75` bits/byte) **and** high bigram uniqueness (`>= 94%`) skip directly to raw storage (`FLAG_RAW`, `+5` bytes framing), avoiding wasted tokenization on random/encrypted inputs while still compressing uniform periodic data like `bytes(range(256)) * N`.
2. **Stage 1 & Stage 2 — Adaptive `0`/`1` Anchor & Intervals:**
   Counts total `1`-bits (`N`) and selects whether to anchor on `1`-bits (`0`-intervals) or `0`-bits (`1`-intervals via bitwise inversion `^ 0xFF` and `FLAG_ZERO_ANCHOR = 0x40`). Under `--anchor auto`, NNC picks the minority bit on the first chunk and applies `40%–60%` hysteresis on subsequent chunks to preserve dictionary reuse on near-50/50 streams. It then extracts `A + 1` non-negative intervals (`A + sum(intervals) == 8 * len(bytes)`), and a single-pass $O(A)$ heuristic selects the bijective zero-run-length pre-pass (`FLAG_ZERO_RLE`) whenever consecutive `0`s collapse at least `5%` of the interval stream.
3. **Stage 3 — Iterative Sequence Pairing (Re-Pair / BPE) & Dictionary Reuse:**
   Unique interval values are frequency-ranked into `base_intervals[0..U-1]`. A flat-array Larsson–Moffat Re-Pair engine (doubly-linked position chains, open-addressed pair hash table, and bucketed priority queue) repeatedly replaces the most frequent non-overlapping adjacent pair `(a, b)` with token `U + k` whenever `count >= min_pair_count` and stream bit savings exceed the dictionary entry's varint cost. In chunked streams, subsequent chunks reuse the prior chunk's dictionary (`FLAG_REUSE_DICT = 0x20`) by replaying `pair_dictionary` directly in one pass when anchor, `FLAG_ZERO_RLE`, and token reduction align.
4. **Stage 4 — `NNC1` Serialization, Entropy Coding & Adaptive Chunking:**
   Writes magic `NNC1`, flags (`LSB`, `RAW`, `HUFFMAN`, `ZERO_RLE`, `CHUNKED`, `REUSE_DICT`, `ZERO_ANCHOR`), `anchor_count`, `base_intervals`, `pair_dictionary`, and the `token_stream` using whichever is smaller: fixed `ceil(log2(U + D))`-bit packing or Canonical Huffman (`FLAG_HUFFMAN`). Multi-chunk files stream in `O(chunk_size)` memory as length-prefixed `NNC1` blocks terminated by `0x00`, splitting early at `2 KiB` compressible ↔ incompressible transitions and (under `--anchor auto`) `1`-sparse (`<= 35%`) ↔ `0`-sparse (`>= 65%`) density flips.

**Decompression** reverses the pipeline: it reads the `NNC1` header and flags, decodes the Huffman or bit-packed token stream, expands pair tokens bottom-up/iteratively into intervals (inverting zero-RLE if flagged), validates `len(intervals) == anchor_count + 1` and byte alignment, emits `intervals[i]` run-bits followed by an anchor bit, and bitwise-inverts the chunk (`^ 0xFF`) if `FLAG_ZERO_ANCHOR` is set.

---

## Benchmarks vs. Standard Compression Programs

All benchmarks below were measured on `darwin/amd64` (`clang` / `go1.27.5`) using subprocess invocations of `./c/nnc-c`, `./nnc-cli`, `gzip -9`, `bzip2 -9`, `xz`, `zstd`, and `lz4` on 128 KB (`131,072 B`) files (median wall time over 9 runs after 1 warmup), with every run verified lossless (`OK=yes`).

### Datasets (`131,072` bytes each)
- **`sparse_128k`**: `(0x00 * 31 + 0x01) * 4096` (sparse `1`-bits).
- **`sparse_zeros_128k`**: `(0xFF * 31 + 0xFE) * 4096` (sparse `0`-bits / `1`-dense counterpart).
- **`text_128k`**: Repeated 81-byte English phrase truncated to 128 KB.
- **`mixed_128k`**: 48 KB repetitive text + 32 KB `0x00` + 48 KB pseudo-random bytes (heterogeneous file).
- **`random_128k`**: Deterministic pseudo-random bytes (`incompressible`).

### Compression Size & Ratio

![Compression Ratio and Output Size Comparison](docs/benchmark_ratio.png)

| Program | `sparse_128k` | `sparse_zeros_128k` | `text_128k` | `mixed_128k` | `random_128k` |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`nnc-c` / `nnc-cli` (8K chunks)** | 229 B (`0.002`) | 229 B (`0.002`) | 1,500 B (`0.011`) | 49,665 B (`0.379`) | 131,190 B (`1.001`) |
| **`nnc-c` / `nnc-cli` (32K chunks)** | **81 B (`0.001`)** | **81 B (`0.001`)** | **523 B (`0.004`)** | 49,537 B (`0.378`) | 131,110 B (`1.000`) |
| **`nnc-c` (32K, `--anchor ones`)** | 81 B (`0.001`) | 101 B (`0.001`) | 523 B (`0.004`) | 49,537 B (`0.378`) | 131,110 B (`1.000`) |
| **`gzip -9`** | 356 B (`0.003`) | 356 B (`0.003`) | 551 B (`0.004`) | 49,714 B (`0.379`) | 131,130 B (`1.000`) |
| **`bzip2 -9`** | 49 B (`0.000`) | 48 B (`0.000`) | 278 B (`0.002`) | 49,992 B (`0.381`) | 132,050 B (`1.007`) |
| **`xz`** | 164 B (`0.001`) | 164 B (`0.001`) | 240 B (`0.002`) | 50,012 B (`0.382`) | 131,148 B (`1.001`) |
| **`zstd`** | **32 B (`0.000`)** | **32 B (`0.000`)** | **93 B (`0.001`)** | **49,223 B (`0.376`)** | **131,088 B (`1.000`)** |
| **`lz4`** | 552 B (`0.004`) | 552 B (`0.004`) | 626 B (`0.005`) | 49,734 B (`0.379`) | 131,091 B (`1.000`) |

### Compression & Decompression Time (ms, median subprocess wall time)

![Compression and Decompression Speed Comparison](docs/benchmark_speed.png)

| Program | `sparse_128k` (C / D) | `sparse_zeros_128k` (C / D) | `text_128k` (C / D) | `mixed_128k` (C / D) | `random_128k` (C / D) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`nnc-c` (8K, C)** | 6.5 / 6.0 | 6.4 / 5.6 | 36.8 / 9.5 | 21.0 / 8.0 | 7.0 / 6.2 |
| **`nnc-c` (32K, C)** | 7.0 / 6.1 | 6.5 / 5.7 | 44.3 / 10.6 | 24.6 / 8.6 | 7.3 / 6.6 |
| **`nnc-c` (32K, `--anchor ones`)** | 7.0 / 6.1 | 10.7 / 12.4 | 44.3 / 10.6 | 24.6 / 8.6 | 7.3 / 6.6 |
| **`nnc-cli` (8K, Go)** | 9.6 / 8.5 | 9.6 / 8.8 | 46.0 / 15.7 | 25.5 / 12.2 | 10.1 / 9.1 |
| **`nnc-cli` (32K, Go)** | 9.2 / 8.6 | 9.4 / 8.7 | 50.0 / 14.9 | 33.1 / 12.5 | 9.9 / 8.8 |
| **`gzip -9`** | 6.1 / 5.4 | 6.0 / 5.8 | 5.6 / 5.4 | 7.9 / 6.8 | 9.0 / 5.6 |
| **`bzip2 -9`** | 10.5 / 7.4 | 10.8 / 7.4 | 33.0 / 8.2 | 28.8 / 10.4 | 23.6 / 14.4 |
| **`xz`** | 20.2 / 7.6 | 20.1 / 7.6 | 10.5 / 7.7 | 28.0 / 9.9 | 47.1 / 8.8 |
| **`zstd`** | 7.9 / 7.7 | 8.1 / 7.4 | 7.8 / 8.0 | 8.1 / 7.6 | 8.3 / 8.0 |
| **`lz4`** | 6.1 / 6.9 | 6.1 / 6.7 | 6.2 / 7.1 | 6.5 / 7.3 | 6.7 / 7.2 |

*(C 4 KB synthetic benchmarks via `./c/nnc-c benchmark` run in `0.00–1.60 ms` tokenize and `0.00–0.12 ms` decompress; Go microbenchmarks via `go test -bench=. -benchmem ./internal/nnc` measure `39.3 ms/op` / `8.3 MB/op` (`90 allocs`) for `BenchmarkText128K` and `20.3 ms/op` / `6.3 MB/op` (`94 allocs`) for `BenchmarkMixed128K`.)*

### Practical Utility vs. Standard CLI Tools

As a **general-purpose daily CLI compressor** for tarballs, backups, logs, or shell pipelines, standard tools (`zstd`, `gzip`, `lz4`, `xz`, `bzip2`) provide broader utility than NNC. Where NNC makes sense is in **zero-dependency embedded/cross-language pipelines, sub-byte bitstreams, and grammar-inspectable research**:

| Dimension | Standard CLI Tools (`zstd`, `gzip`, `lz4`, `xz`, `bzip2`) | NNC (`c/nnc-c`, `nnc-cli`, `python3 -m nnc`) |
| :--- | :--- | :--- |
| **Compression & Speed (128 KB)** | `zstd` leads across all five tested datasets in both size (`32 B` sparse, `93 B` text, `49,223 B` mixed) and subprocess speed (`7.8–8.3 ms` C / `7.4–8.0 ms` D). `gzip -9` and `lz4` are faster on prose (`5.6–6.2 ms` vs. `44.3 ms` for `nnc-c` 32K). | `nnc-c` beats `bzip2 -9` and `xz` in speed on sparse, mixed, and random inputs (`6.5–24.6 ms` vs. `10.5–47.1 ms`), and beats `gzip -9`, `xz`, and `lz4` in output size on sparse (`81 B` vs. `164–552 B`) and mixed (`49,537 B` vs. `49,714–50,012 B`) inputs. |
| **Streaming & Unix Pipes** | First-class `stdin`/`stdout` pipe mode (`-c`, `-d`), recursive utilities/`tar` filters, and universal OS support. | File-path CLI only (`<input>` + `-o <output>`), no `stdin`/`stdout` piping, and an experimental `NNC1` format. |
| **Reliability & Scaling** | Built-in CRC32/xxHash frame checksums, multi-threading (`zstd -T0`, `xz -T0`), and multi-megabyte windows. | Structural validation (counts, bit alignment, Canonical Huffman Kraft bounds) rather than payload checksums; single-threaded; default `32768 B` chunks. |
| **Introspection & Footprint** | Black-box compressed streams requiring external tooling to inspect. | Built-in grammar/chunk inspection (`inspect --dump-dict`, `--dump-chunks`, `--dump-intervals`) and wire-compatible zero-dependency C11, Go, and Python implementations. |

#### When to Use NNC Instead of Standard Tools
- **Zero-dependency C11 / Go / Python pipelines on sparse or mixed payloads (where `libzstd` is unavailable):** With `--anchor auto` (`32768 B` chunks), NNC beats `gzip -9`, `xz`, and `lz4` on both `0`-heavy and `1`-heavy sparse streams (`81 B` vs. `164–552 B`), beats `gzip -9`, `bzip2 -9`, `xz`, and `lz4` on `mixed_128k` (`49,537 B`), and runs faster in C than `bzip2 -9` and `xz` on sparse/mixed/random data (`6.5–24.6 ms`) with full wire parity across `c/libnnc.a`, Go, and Python.
- **Unaligned / sub-byte bit-packed streams:** Data packed on 5-, 7-, 10-, or 12-bit boundaries (sensor telemetry, hardware traces) often misaligns byte-oriented LZ77 windows; operating on raw bit intervals lets Re-Pair match repeating patterns independent of 8-bit framing.
- **Grammar-inspectable compression & education:** `inspect` exposes the exact interval sequence, chunk modes, and binary Re-Pair dictionary rules learned from an input stream.

#### When to Use Standard Tools Instead
- **Use `zstd`** for general-purpose file/stream compression (fastest overall combination of ratio, throughput, pipes, checksums, and multithreading).
- **Use `lz4`** when minimum latency is the priority (`6.1–7.3 ms` subprocess wall time).
- **Use `gzip`** when universal `.gz` / HTTP / OS tooling compatibility is required.
- **Use `xz`** when maximizing compression density on large byte-aligned archives matters more than encode speed.

---

## How NNC Differs from Standard Compression Algorithms

| Dimension | NNC (`NNC1`) | `gzip` / `zstd` / `lz4` / `xz` | `bzip2` |
| :--- | :--- | :--- | :--- |
| **Input representation** | Adaptive bit-level `0`/`1` minority anchor + `A + 1` intervals (+ optional zero-RLE) | Byte-oriented sliding window | Byte-oriented blocks (BWT + Move-to-Front) |
| **Redundancy model** | Context-free binary pair grammar (Re-Pair / BPE) stored explicitly in each chunk | LZ77 `(distance, length)` back-references (plus match-finder chains/trees) | Burrows-Wheeler block sorting + zero-run-length encoding |
| **Entropy coder** | Canonical Huffman (or fixed-width bit-packing when smaller) | Huffman (`gzip`), Huffman + FSE/tANS (`zstd`), Range coder (`xz`), raw (`lz4`) | Huffman tables |
| **Incompressible handling** | Early Shannon entropy + bigram pre-check → `FLAG_RAW` (`+5 B`/chunk) | Uncompressed/stored block fallback | Raw/fallback block |

### Key Implementation Trade-offs
1. **Adaptive minority-bit anchoring symmetrizes `0`-sparse and `1`-sparse streams:**
   On both `sparse_128k` (`1`-sparse) and `sparse_zeros_128k` (`0`-sparse), `--anchor auto` produces **`81 B`** (`0.001`)—beating `xz` (`164 B`), `gzip -9` (`356 B`), and `lz4` (`552 B`). In C (`nnc-c`), `0`-anchor on `sparse_zeros_128k` runs in **`6.5 / 5.7 ms`** (faster than `zstd`, `bzip2 -9`, and `xz`, and ~31%–34% faster than Go's `9.4 / 8.7 ms`), while cutting size 20% (`81 B` vs `101 B`) and decompress time **~2.2×** (`5.7 ms` vs `12.4 ms`) relative to forced `--anchor ones`. Conversely, on general byte-aligned text/structs (`text_128k`, prose), each byte contains ~3–5 `1`-bits, expanding `B` bytes into `3B–5B` intervals before Stage 3 must spend dictionary entries reconstructing byte boundaries.
2. **Explicit grammar tree vs. LZ77 pointers:**
   LZ77 copies an entire repeated multi-byte phrase with a single `(offset, length)` token and zero dictionary header. NNC's Re-Pair builds a binary pair-tree dictionary (`(left, right)` entries) on the first chunk (`44.3 ms` in C / `50.0 ms` in Go across `text_128k`) and replays it on subsequent chunks via `FLAG_REUSE_DICT` (`523 B` total on `text_128k`—smaller than `gzip -9`'s `551 B` and `lz4`'s `626 B`—with `10.6 ms` decompression in C / `14.9 ms` in Go).
3. **Transition-aware chunking helps heterogeneous data:**
   On `mixed_128k`, `2 KiB` transition detection flushes compressible text/zeros cleanly before the 48 KB random tail enters `FLAG_RAW`, achieving `49,537 B` (`0.378`) in `24.6 / 8.6 ms` in C (`21.0 / 8.0 ms` at `8K` chunks)—beating `gzip -9` (`49,714 B`), `lz4` (`49,734 B`), `bzip2 -9` (`49,992 B`), and `xz` (`50,012 B`) in size, and outperforming `bzip2 -9` (`28.8 / 10.4 ms`) and `xz` (`28.0 / 9.9 ms`) in both compression and decompression time.
4. **Fast incompressible detection:**
   Because the entropy + bigram pre-check avoids building the interval doubly-linked list and pair heap on random chunks, `nnc-c` processes `random_128k` in **`7.3 / 6.6 ms`** (`131,110 B`)—beating `gzip -9` (`9.0 ms` C), `zstd` (`8.3 / 8.0 ms`), `bzip2 -9` (`23.6 / 14.4 ms`), and `xz` (`47.1 / 8.8 ms`), and shaving ~2–3 ms of runtime startup relative to Go (`9.9 / 8.8 ms`).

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

### Real-World Use Cases
- **Embedded & IoT Telemetry / Firmware Tooling:**
  - *Sub-byte packed sensor frames:* Microcontrollers packing 5-, 7-, 10-, or 12-bit fields across byte boundaries where bit-level intervals capture repeating patterns without 8-bit framing losses.
  - *Firmware images & OTA staging:* Bootloader/flash dumps combining sparse headers, repetitive code/data, erased `0xFF` or `0x00` padding, and compressed/encrypted regions (`--anchor auto` + `2 KiB` transition-aware `FLAG_RAW` chunking).
  - *Microcontroller crash dumps & diagnostics:* Fixed-layout C register/state structs with large zeroed buffers compressed using the zero-dependency `c/libnnc.a` library.
- **Storage Engines, Databases & Indexing:**
  - *Sparse bitmap & tombstone persistence:* Archiving rare attribute bitmaps, deleted-row tombstones, or extent/block allocation bitmaps (`0`-heavy when empty, `1`-heavy when nearly full) in LSM or columnar storage engines.
  - *Cold Bloom filter checkpoints:* Compressing low-density SSTable Bloom filters for snapshot backups, replica sync, or shipping compact allow/blocklists to edge nodes.
  - *Mixed WAL & page archival:* Record buffers pairing templated headers and null-padded structs with opaque binary blobs.
- **Robotics, Mapping & Simulation State:**
  - *Occupancy grids & voxel costmaps:* Streaming or logging 2D/3D lidar occupancy masks with large contiguous free (`0x00`) or occupied (`0xFF`) regions over constrained wireless links.
  - *Game & simulation replays:* Checkpointing destructible-terrain masks, fog-of-war bitplanes, entity-dirty bitsets, and fixed C struct snapshots across simulation ticks.
- **Imaging & Hardware Verification:**
  - *Bilevel (1-bit) graphics & masks:* Thermal/label printer bitmaps, scanned OCR line-art masks, e-ink framebuffers, and CAD/PCB layer masks where long `0`/`1` runs benefit from `FLAG_ZERO_RLE` and adaptive anchoring.
  - *Logic-analyzer & FPGA trace captures:* Pin-level hardware traces and JTAG/SPI bitstreams with repeating idle gaps, clock edges, or unaligned serial frames.
- **Cross-Language Zero-Dependency IPC & Archival:**
  - *Polyglot C / Go / Python pipelines:* Projects sharing data across C extensions, Go services, and Python scripts without adding CGo bindings or external libraries (`libzstd`/`zlib`), backed by wire-compatible `NNC1` implementations (`c/libnnc.a`, Go stdlib, Python stdlib).
  - *Binary IPC logs & telemetry batches:* Fixed-width C event dumps (`char[N]` zero-padded strings, alignment padding) or templated records reusing a single first-chunk dictionary via `FLAG_REUSE_DICT`.
- **Compression Research & Education:**
  - *Grammar inspection & teaching:* Using `inspect --dump-dict`, `--dump-chunks`, and `--dump-intervals` to analyze bit-level intervals, Re-Pair pair trees, Canonical Huffman coding, and `FLAG_RAW` cutoffs across matching C, Go, and Python implementations.

### Potential Implementations & Future Research

The table below maps each use case above to a representative public open-source project where NNC could be evaluated or integrated cleanly:

| Domain | Use Case | Target Repository | Potential NNC Integration |
| :--- | :--- | :--- | :--- |
| **Embedded & IoT** | Sub-byte packed sensor frames | [`lobaro/util-lorawan-packets`](https://github.com/lobaro/util-lorawan-packets) (C) | Compress batched unaligned LoRaWAN sensor payloads at the bit level using zero-dependency `c/libnnc.a`. |
| **Embedded & IoT** | Firmware images & OTA staging | [`apache/mynewt-mcumgr-cli`](https://github.com/apache/mynewt-mcumgr-cli) (Go) | Stage MCU DFU images mixing sparse metadata, `0xFF`/`0x00` regions, and compressed blobs across BLE/serial with Go (`internal/nnc`) ↔ C (`c/libnnc.a`) wire parity. |
| **Embedded & IoT** | Microcontroller crash dumps | [`memfault/memfault-firmware-sdk`](https://github.com/memfault/memfault-firmware-sdk) (C) | Compress zero-heavy MCU core dumps (RAM regions, registers, FreeRTOS stacks) to flash with automatic `FLAG_RAW` fallback on random regions. |
| **Storage & Indexing** | Sparse bitmap & tombstone persistence | [`pilosa/pilosa`](https://github.com/pilosa/pilosa) (Go) | Compact cold/archived `0`-sparse and inverted `1`-dense distributed bitmap partitions using pure-Go `internal/nnc` without CGo. |
| **Storage & Indexing** | Cold Bloom filter checkpoints | [`bits-and-blooms/bloom`](https://github.com/bits-and-blooms/bloom) (Go) | Wrap `WriteTo`/`ReadFrom` binary Bloom filter snapshots in pure Go before disk persistence or cross-node transfer. |
| **Storage & Indexing** | Mixed WAL & page archival | [`dgraph-io/badger`](https://github.com/dgraph-io/badger) (Go) | Archive cold WAL segments mixing repetitive keys/zeroed headers and compressed values using `2 KiB` transition-aware `FLAG_RAW` chunking without CGo. |
| **Robotics & Simulation** | Occupancy grids & voxel costmaps | [`OctoMap/octomap`](https://github.com/OctoMap/octomap) (C++) | Compress serialized 3D occupancy sweeps/keyframes with large contiguous empty/solid regions via `c/libnnc.a` (`--anchor auto` + `FLAG_ZERO_RLE`). |
| **Robotics & Simulation** | Game & simulation replays | [`OpenRA/OpenRA`](https://github.com/OpenRA/OpenRA) | Pack replay state masks (fog-of-war planes, dirty entity bitsets, repeated tick batches) via `FLAG_REUSE_DICT` after the baseline chunk. |
| **Imaging & Hardware** | Bilevel (1-bit) graphics & masks | [`waveshareteam/e-Paper`](https://github.com/waveshareteam/e-Paper) (C / Python) | Compress 1-bit monochrome display masks/splash screens on host (`nnc`) and decode natively on MCUs via `c/libnnc.a` using `FLAG_ZERO_RLE` and `--anchor auto`. |
| **Imaging & Hardware** | Logic-analyzer & FPGA traces | [`sigrokproject/libsigrok`](https://github.com/sigrokproject/libsigrok) (C) | Compact raw multi-channel digital captures dominated by idle runs and repeating SPI/UART/JTAG bit patterns. |
| **Cross-Language IPC** | Polyglot C / Go / Python pipelines | [`edgexfoundry/edgex-go`](https://github.com/edgexfoundry/edgex-go) (Go + C/Python SDKs) | Pass wire-identical `NNC1` sparse/telemetry payloads across C device services, Go core routing, and Python app functions with zero external compression dependencies. |
| **Cross-Language IPC** | Binary IPC logs & telemetry | [`cilium/ebpf`](https://github.com/cilium/ebpf) (C + Go) | Archive batched `BPF_MAP_TYPE_RINGBUF` C event structs (zero-padded `comm[16]` buffers, alignment padding) in Go while reusing chunk 0's grammar via `FLAG_REUSE_DICT`. |
| **Research & Education** | Grammar inspection & teaching | [`ericsonweah/rawgo`](https://github.com/ericsonweah/rawgo) (Go) | Companion reference to SLP Re-Pair showing bit-interval decomposition, pair trees, and Canonical Huffman coding via `inspect --dump-dict` and `--dump-intervals`. |

---

## Repository Layout

```text
.
├── go.mod                      # Go module definition (Go 1.22+)
├── docs/                       # Benchmark comparison charts (PNG)
├── c/                          # Pure C11 library (libnnc.a) & native CLI (nnc-c)
│   ├── Makefile
│   ├── include/nnc.h           # Public C API header
│   ├── src/
│   │   ├── nnc_internal.h      # Shared workspace arenas & varint helpers
│   │   ├── bitstream.c         # Stages 1 & 2, popcountll, zero-RLE, reconstruction
│   │   ├── tokenizer.c         # Stage 3 reusable-arena Re-Pair, ApplyPairDictionary & expansion
│   │   ├── entropy.c           # Canonical Huffman encoder & 11-bit LUT decoder
│   │   ├── codec.c             # NNC1 format, pre-check, adaptive anchor, chunking & inspect
│   │   ├── benchmark.c         # Synthetic workloads, parameter sweeps & formatting
│   │   └── main.c              # C CLI entrypoint (compress, decompress, inspect, benchmark)
│   └── tests/test_nnc.c        # C unit & integration tests
├── cmd/nnc/main.go             # Go CLI entrypoint (compress, decompress, inspect, benchmark)
├── pkg/nnc/                    # Public importable Go library wrapper (`import "nnc/pkg/nnc"`)
│   ├── nnc.go
│   └── nnc_test.go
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
