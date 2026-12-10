package nnc

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math/rand"
	"strings"
	"time"
)

// BenchmarkDatasetEntry pairs a dataset name with its raw bytes.
type BenchmarkDatasetEntry struct {
	Name string
	Data []byte
}

// BenchmarkResult captures metrics and stage timings for one benchmark run.
type BenchmarkResult struct {
	Dataset           string     `json:"dataset"`
	BitOrder          BitOrder   `json:"bit_order"`
	AnchorMode        AnchorMode `json:"anchor_mode"`
	Anchor            string     `json:"anchor"`
	Mode              string     `json:"mode"`
	ZeroRLE           bool     `json:"zero_rle"`
	EntropyCoding     string   `json:"entropy_coding"`
	ChunkCount        int      `json:"chunk_count"`
	ChunkSize         int      `json:"chunk_size"`
	MinPairCount      int      `json:"min_pair_count"`
	MaxMerges         int      `json:"max_merges"`
	InputBytes        int      `json:"input_bytes"`
	CompressedBytes   int      `json:"compressed_bytes"`
	Ratio             float64  `json:"ratio"`
	SavingsPct        float64  `json:"savings_pct"`
	OnesCount         int      `json:"ones_count"`
	UniqueIntervals   int      `json:"unique_intervals"`
	DictionarySize    int      `json:"dictionary_size"`
	TokenStreamLength int      `json:"token_stream_length"`
	BitWidth          int      `json:"bit_width"`
	ExtractMs         float64  `json:"extract_ms"`
	TokenizeMs        float64  `json:"tokenize_ms"`
	SerializeMs       float64  `json:"serialize_ms"`
	DecompressMs      float64  `json:"decompress_ms"`
	RoundtripOK       bool     `json:"roundtrip_ok"`
}

// GenerateSyntheticDatasets returns deterministic synthetic workloads matching the Python suite.
func GenerateSyntheticDatasets() []BenchmarkDatasetEntry {
	repPhrase := []byte("Ninth Notch Compression encodes binary streams via zero-intervals and pair tokens. ")
	repBuf := bytes.Repeat(repPhrase, 50)[:4096]

	var structBuf bytes.Buffer
	for i := 0; i < 256; i++ {
		structBuf.Write([]byte{0xAA, 0x55, 0x00, 0x01})
		var idxBytes [2]byte
		binary.BigEndian.PutUint16(idxBytes[:], uint16(i))
		structBuf.Write(idxBytes[:])
		structBuf.Write([]byte{0x00, 0x00, 0x00, 0x00, 0x10, 0x20, 0x00, 0x00, 0xFF, 0x00})
	}

	sparseUnit := append(make([]byte, 31), 0x01)
	sparseBuf := bytes.Repeat(sparseUnit, 128)

	sparseZerosUnit := append(bytes.Repeat([]byte{0xFF}, 31), 0xFE)
	sparseZerosBuf := bytes.Repeat(sparseZerosUnit, 128)

	allOnes := bytes.Repeat([]byte{0xFF}, 4096)

	rng := rand.New(rand.NewSource(42))
	pseudoRandom := make([]byte, 2048)
	rng.Read(pseudoRandom)

	return []BenchmarkDatasetEntry{
		{Name: "all_zeros", Data: make([]byte, 4096)},
		{Name: "all_ones", Data: allOnes},
		{Name: "sparse_ones", Data: sparseBuf},
		{Name: "sparse_zeros", Data: sparseZerosBuf},
		{Name: "repetitive_text", Data: repBuf},
		{Name: "structured_binary", Data: structBuf.Bytes()},
		{Name: "pseudo_random", Data: pseudoRandom},
	}
}

// BenchmarkDataset runs compression + decompression + round-trip verification on one dataset.
func BenchmarkDataset(name string, data []byte, opts CompressOptions) (BenchmarkResult, error) {
	payload, metrics, err := CompressBytesWithStats(data, opts)
	if err != nil {
		return BenchmarkResult{}, err
	}

	t0 := time.Now()
	restored, err := DecompressBytes(payload)
	if err != nil {
		return BenchmarkResult{}, err
	}
	decMs := time.Since(t0).Seconds() * 1000.0

	savingsPct := 0.0
	if metrics.InputBytes > 0 {
		savingsPct = (1.0 - metrics.Ratio) * 100.0
	}

	return BenchmarkResult{
		Dataset:           name,
		BitOrder:          metrics.BitOrder,
		AnchorMode:        opts.Anchor,
		Anchor:            metrics.Anchor,
		Mode:              metrics.Mode,
		ZeroRLE:           metrics.ZeroRLE,
		EntropyCoding:     metrics.EntropyCoding,
		ChunkCount:        metrics.ChunkCount,
		ChunkSize:         metrics.ChunkSize,
		MinPairCount:      opts.MinPairCount,
		MaxMerges:         opts.MaxMerges,
		InputBytes:        metrics.InputBytes,
		CompressedBytes:   metrics.CompressedBytes,
		Ratio:             metrics.Ratio,
		SavingsPct:        savingsPct,
		OnesCount:         metrics.OnesCount,
		UniqueIntervals:   metrics.UniqueIntervals,
		DictionarySize:    metrics.DictionarySize,
		TokenStreamLength: metrics.TokenStreamLength,
		BitWidth:          metrics.BitWidth,
		ExtractMs:         metrics.ExtractSeconds * 1000.0,
		TokenizeMs:        metrics.TokenizeSeconds * 1000.0,
		SerializeMs:       metrics.SerializeSeconds * 1000.0,
		DecompressMs:      decMs,
		RoundtripOK:       bytes.Equal(restored, data),
	}, nil
}

// RunBenchmarks sweeps datasets, bitOrders, anchors, and minPairCounts.
func RunBenchmarks(
	datasets []BenchmarkDatasetEntry,
	bitOrders []BitOrder,
	anchors []AnchorMode,
	minPairCounts []int,
	baseOpts CompressOptions,
) ([]BenchmarkResult, error) {
	if len(anchors) == 0 {
		anchors = []AnchorMode{AnchorAuto}
	}
	results := make([]BenchmarkResult, 0, len(datasets)*len(bitOrders)*len(anchors)*len(minPairCounts))
	for _, ds := range datasets {
		for _, order := range bitOrders {
			for _, anchor := range anchors {
				for _, minCnt := range minPairCounts {
					opts := baseOpts
					opts.BitOrder = order
					opts.Anchor = anchor
					opts.MinPairCount = minCnt
					res, err := BenchmarkDataset(ds.Name, ds.Data, opts)
					if err != nil {
						return nil, err
					}
					results = append(results, res)
				}
			}
		}
	}
	return results, nil
}

// FormatBenchmarkTable renders benchmark results as an aligned ASCII table.
func FormatBenchmarkTable(results []BenchmarkResult) string {
	headers := []string{
		"Dataset", "Order", "Anchor", "Mode", "Chunks", "MinCnt", "InBytes", "OutBytes",
		"Ratio", "Saved", "1s", "U/D/L(W)", "Ext(ms)", "Tok(ms)", "Ser(ms)", "Dec(ms)", "OK",
	}
	rows := make([][]string, 0, len(results)+1)
	rows = append(rows, headers)

	for _, r := range results {
		modeTag := r.EntropyCoding
		switch r.Mode {
		case "raw":
			modeTag = "raw"
		case "chunked":
			modeTag = "chunked:" + r.EntropyCoding
		default:
			if r.ZeroRLE {
				modeTag = "rle+" + r.EntropyCoding
			}
		}
		anchorTag := r.Anchor
		if r.AnchorMode == AnchorAuto {
			anchorTag = "auto:" + r.Anchor
		} else if r.AnchorMode != "" && string(r.AnchorMode) != r.Anchor {
			anchorTag = string(r.AnchorMode) + ":" + r.Anchor
		}
		okStr := "NO"
		if r.RoundtripOK {
			okStr = "yes"
		}
		rows = append(rows, []string{
			r.Dataset,
			string(r.BitOrder),
			anchorTag,
			modeTag,
			fmt.Sprintf("%d", r.ChunkCount),
			fmt.Sprintf("%d", r.MinPairCount),
			fmt.Sprintf("%d", r.InputBytes),
			fmt.Sprintf("%d", r.CompressedBytes),
			fmt.Sprintf("%.3f", r.Ratio),
			fmt.Sprintf("%+.1f%%", r.SavingsPct),
			fmt.Sprintf("%d", r.OnesCount),
			fmt.Sprintf("%d/%d/%d(%db)", r.UniqueIntervals, r.DictionarySize, r.TokenStreamLength, r.BitWidth),
			fmt.Sprintf("%.2f", r.ExtractMs),
			fmt.Sprintf("%.2f", r.TokenizeMs),
			fmt.Sprintf("%.2f", r.SerializeMs),
			fmt.Sprintf("%.2f", r.DecompressMs),
			okStr,
		})
	}

	widths := make([]int, len(headers))
	for _, row := range rows {
		for col, cell := range row {
			if len(cell) > widths[col] {
				widths[col] = len(cell)
			}
		}
	}

	var lines []string
	for rowIdx, row := range rows {
		cells := make([]string, len(row))
		for col, cell := range row {
			pad := widths[col] - len(cell)
			if col <= 3 {
				cells[col] = cell + strings.Repeat(" ", pad)
			} else {
				cells[col] = strings.Repeat(" ", pad) + cell
			}
		}
		lines = append(lines, strings.Join(cells, "  "))
		if rowIdx == 0 {
			seps := make([]string, len(widths))
			for i, w := range widths {
				seps[i] = strings.Repeat("-", w)
			}
			lines = append(lines, strings.Join(seps, "  "))
		}
	}
	return strings.Join(lines, "\n")
}
