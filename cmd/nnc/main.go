package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"nnc/internal/nnc"
)

func reorderFlagsFirst(args []string, valueFlags map[string]bool) []string {
	var flags []string
	var positionals []string
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			positionals = append(positionals, args[i+1:]...)
			break
		}
		if strings.HasPrefix(arg, "-") && len(arg) > 1 {
			flags = append(flags, arg)
			name := strings.TrimLeft(arg, "-")
			if !strings.Contains(name, "=") && valueFlags[name] && i+1 < len(args) {
				i++
				flags = append(flags, args[i])
			}
		} else {
			positionals = append(positionals, arg)
		}
	}
	return append(flags, positionals...)
}

func defaultDecompressOutput(inputPath string) string {
	if filepath.Ext(inputPath) == ".nnc" {
		return strings.TrimSuffix(inputPath, ".nnc")
	}
	return inputPath + ".out"
}

func cmdCompress(args []string) int {
	fs := flag.NewFlagSet("compress", flag.ContinueOnError)
	output := fs.String("o", "", "Output .nnc path")
	outputLong := fs.String("output", "", "Output .nnc path")
	bitOrder := fs.String("bit-order", "msb", "Bit order: msb or lsb")
	anchor := fs.String("anchor", "auto", "Interval anchor bit: auto, ones, or zeros")
	minPair := fs.Int("min-pair-count", 3, "Minimum non-overlapping pair frequency")
	maxMerges := fs.Int("max-merges", -1, "Maximum merge iterations (-1 unlimited)")
	chunkSize := fs.Int("chunk-size", nnc.DefaultChunkSize, "Chunk size in bytes (0 disables)")
	noZeroRLE := fs.Bool("no-zero-rle", false, "Disable zero-interval RLE pre-pass")
	noHuffman := fs.Bool("no-huffman", false, "Disable Canonical Huffman coding")
	noRaw := fs.Bool("no-raw-fallback", false, "Disable raw fallback")
	stats := fs.Bool("stats", false, "Print stage metrics")

	ordered := reorderFlagsFirst(args, map[string]bool{
		"o": true, "output": true, "bit-order": true, "anchor": true,
		"min-pair-count": true, "max-merges": true, "chunk-size": true,
	})
	if err := fs.Parse(ordered); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "Usage: nnc compress <input> [-o <output.nnc>] [flags]")
		return 2
	}

	inPath := fs.Arg(0)
	outPath := *output
	if outPath == "" {
		outPath = *outputLong
	}
	if outPath == "" {
		outPath = inPath + ".nnc"
	}

	anchorMode, err := nnc.ValidateAnchorMode(nnc.AnchorMode(strings.ToLower(strings.TrimSpace(*anchor))))
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 2
	}

	opts := nnc.CompressOptions{
		BitOrder:           nnc.BitOrder(*bitOrder),
		Anchor:             anchorMode,
		MinPairCount:       *minPair,
		MaxMerges:          *maxMerges,
		DisableRawFallback: *noRaw,
		ChunkSize:          *chunkSize,
	}
	if *noZeroRLE {
		f := false
		opts.ZeroRLE = &f
	}
	if *noHuffman {
		f := false
		opts.UseHuffman = &f
	}

	metrics, err := nnc.CompressFile(inPath, outPath, opts)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}

	if *stats {
		savings := 0.0
		if metrics.InputBytes > 0 {
			savings = (1.0 - metrics.Ratio) * 100.0
		}
		fmt.Printf("Input:           %s (%d bytes)\n", inPath, metrics.InputBytes)
		fmt.Printf("Output:          %s (%d bytes)\n", outPath, metrics.CompressedBytes)
		fmt.Printf("Ratio / Saved:   %.4f (%+.2f%%)\n", metrics.Ratio, savings)
		fmt.Printf("Mode / BitOrder: %s / %s (anchor=%s, chunks=%d, zero_rle=%v, entropy=%s)\n",
			metrics.Mode, metrics.BitOrder, metrics.Anchor, metrics.ChunkCount, metrics.ZeroRLE, metrics.EntropyCoding)
		fmt.Printf("1s count:        %d\n", metrics.OnesCount)
		fmt.Printf("Intervals:       %d (unique=%d)\n", metrics.IntervalCount, metrics.UniqueIntervals)
		fmt.Printf("Dictionary:      %d pairs\n", metrics.DictionarySize)
		fmt.Printf("Token stream:    %d symbols @ %d bits/symbol\n", metrics.TokenStreamLength, metrics.BitWidth)
		fmt.Printf("Timings (ms):    extract=%.2f, tokenize=%.2f, serialize=%.2f\n",
			metrics.ExtractSeconds*1000, metrics.TokenizeSeconds*1000, metrics.SerializeSeconds*1000)
	}
	return 0
}

func cmdDecompress(args []string) int {
	fs := flag.NewFlagSet("decompress", flag.ContinueOnError)
	output := fs.String("o", "", "Output file path")
	outputLong := fs.String("output", "", "Output file path")

	ordered := reorderFlagsFirst(args, map[string]bool{"o": true, "output": true})
	if err := fs.Parse(ordered); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "Usage: nnc decompress <input.nnc> [-o <output>]")
		return 2
	}

	inPath := fs.Arg(0)
	outPath := *output
	if outPath == "" {
		outPath = *outputLong
	}
	if outPath == "" {
		outPath = defaultDecompressOutput(inPath)
	}

	if _, err := nnc.DecompressFile(inPath, outPath); err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	return 0
}

func cmdInspect(args []string) int {
	fs := flag.NewFlagSet("inspect", flag.ContinueOnError)
	dumpDict := fs.Bool("dump-dict", false, "Print base intervals and pair dictionary")
	dumpIntervals := fs.Bool("dump-intervals", false, "Print reconstructed intervals")
	dumpChunks := fs.Bool("dump-chunks", false, "Print per-chunk breakdown")

	ordered := reorderFlagsFirst(args, map[string]bool{})
	if err := fs.Parse(ordered); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "Usage: nnc inspect <input.nnc> [--dump-dict] [--dump-intervals] [--dump-chunks]")
		return 2
	}

	inPath := fs.Arg(0)
	payload, err := os.ReadFile(inPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}
	report, err := nnc.InspectNNC(payload, *dumpIntervals)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}

	savings := 0.0
	if report.ReconstructedBytes > 0 {
		savings = (1.0 - report.Ratio) * 100.0
	}
	fmt.Printf("File:                %s\n", inPath)
	fmt.Printf("Bit order:           %s (flags=0x%02x)\n", report.BitOrder, report.Flags)
	fmt.Printf("Mode / Entropy:      %s / %s (anchor=%s, chunks=%d, zero_rle=%v)\n",
		report.Mode, report.EntropyCoding, report.Anchor, report.ChunkCount, report.ZeroRLE)
	fmt.Printf("Compressed size:     %d bytes\n", report.CompressedBytes)
	fmt.Printf("Reconstructed size:  %d bytes\n", report.ReconstructedBytes)
	fmt.Printf("Ratio / Saved:       %.4f (%+.2f%%)\n", report.Ratio, savings)
	fmt.Printf("1s count:            %d\n", report.OnesCount)
	fmt.Printf("Unique intervals U:  %d\n", report.UniqueIntervals)
	fmt.Printf("Pair dictionary D:   %d\n", report.DictionarySize)
	fmt.Printf("Token stream len L:  %d (%d bits/symbol)\n", report.TokenStreamLength, report.BitWidth)

	if *dumpDict {
		fmt.Println("\nBase interval table (id -> zero_count):")
		for idx, val := range report.BaseIntervals {
			fmt.Printf("  [%d] -> %d\n", idx, val)
		}
		fmt.Println("\nPair dictionary (token_id -> (left, right)):")
		for idx, entry := range report.PairDictionary {
			fmt.Printf("  [%d] -> (%d, %d)\n", report.UniqueIntervals+idx, entry.Left, entry.Right)
		}
	}

	if *dumpChunks && len(report.Chunks) > 0 {
		fmt.Printf("\nChunks (%d):\n", len(report.Chunks))
		for _, ch := range report.Chunks {
			fmt.Printf("  chunk[%d]: %dB -> %dB mode=%s anchor=%s rle=%v reuse=%v entropy=%s 1s=%d U/D/L=%d/%d/%d\n",
				ch.Index, ch.ReconstructedBytes, ch.CompressedBytes, ch.Mode, ch.Anchor, ch.ZeroRLE, ch.ReusedDict,
				ch.EntropyCoding, ch.OnesCount, ch.UniqueIntervals, ch.DictionarySize, ch.TokenStreamLength)
		}
	}

	if *dumpIntervals && report.Intervals != nil {
		fmt.Printf("\nReconstructed intervals (%d):\n  %v\n", len(report.Intervals), report.Intervals)
	}
	return 0
}

func cmdBenchmark(args []string) int {
	fs := flag.NewFlagSet("benchmark", flag.ContinueOnError)
	synthetic := fs.Bool("synthetic", false, "Include built-in synthetic datasets")
	bitOrdersRaw := fs.String("bit-orders", "msb", "Comma-separated bit orders (msb,lsb)")
	anchorsRaw := fs.String("anchors", "auto", "Comma-separated anchor modes (auto,ones,zeros)")
	minPairsRaw := fs.String("min-pair-counts", "3", "Comma-separated min-pair-count values")
	maxMerges := fs.Int("max-merges", -1, "Maximum merge iterations (-1 unlimited)")
	chunkSize := fs.Int("chunk-size", nnc.DefaultChunkSize, "Chunk size in bytes (0 disables)")
	asJSON := fs.Bool("json", false, "Emit JSON output")

	ordered := reorderFlagsFirst(args, map[string]bool{
		"bit-orders": true, "anchors": true, "min-pair-counts": true, "max-merges": true, "chunk-size": true,
	})
	if err := fs.Parse(ordered); err != nil {
		return 2
	}

	var bitOrders []nnc.BitOrder
	for _, part := range strings.Split(*bitOrdersRaw, ",") {
		p := strings.TrimSpace(strings.ToLower(part))
		if p == "" {
			continue
		}
		valid, err := nnc.ValidateBitOrder(nnc.BitOrder(p))
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			return 2
		}
		bitOrders = append(bitOrders, valid)
	}
	if len(bitOrders) == 0 {
		fmt.Fprintln(os.Stderr, "Error: at least one bit order is required")
		return 2
	}

	var anchors []nnc.AnchorMode
	for _, part := range strings.Split(*anchorsRaw, ",") {
		p := strings.TrimSpace(strings.ToLower(part))
		if p == "" {
			continue
		}
		valid, err := nnc.ValidateAnchorMode(nnc.AnchorMode(p))
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			return 2
		}
		anchors = append(anchors, valid)
	}
	if len(anchors) == 0 {
		fmt.Fprintln(os.Stderr, "Error: at least one anchor mode is required")
		return 2
	}

	var minPairCounts []int
	for _, part := range strings.Split(*minPairsRaw, ",") {
		p := strings.TrimSpace(part)
		if p == "" {
			continue
		}
		val, err := strconv.Atoi(p)
		if err != nil || val < 2 {
			fmt.Fprintf(os.Stderr, "Error: invalid min-pair-count %q\n", p)
			return 2
		}
		minPairCounts = append(minPairCounts, val)
	}
	if len(minPairCounts) == 0 {
		fmt.Fprintln(os.Stderr, "Error: at least one min-pair-count is required")
		return 2
	}

	var datasets []nnc.BenchmarkDatasetEntry
	for _, path := range fs.Args() {
		data, err := os.ReadFile(path)
		if err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			return 1
		}
		datasets = append(datasets, nnc.BenchmarkDatasetEntry{Name: path, Data: data})
	}
	if *synthetic || len(fs.Args()) == 0 {
		datasets = append(datasets, nnc.GenerateSyntheticDatasets()...)
	}

	opts := nnc.CompressOptions{
		MaxMerges: *maxMerges,
		ChunkSize: *chunkSize,
	}
	results, err := nnc.RunBenchmarks(datasets, bitOrders, anchors, minPairCounts, opts)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Error: %v\n", err)
		return 1
	}

	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(results); err != nil {
			fmt.Fprintf(os.Stderr, "Error: %v\n", err)
			return 1
		}
	} else {
		fmt.Println(nnc.FormatBenchmarkTable(results))
	}

	for _, r := range results {
		if !r.RoundtripOK {
			return 1
		}
	}
	return 0
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "Usage: nnc <compress|decompress|inspect|benchmark> [options]")
		os.Exit(2)
	}
	sub := os.Args[1]
	rest := os.Args[2:]
	switch sub {
	case "compress":
		os.Exit(cmdCompress(rest))
	case "decompress":
		os.Exit(cmdDecompress(rest))
	case "inspect":
		os.Exit(cmdInspect(rest))
	case "benchmark":
		os.Exit(cmdBenchmark(rest))
	default:
		fmt.Fprintf(os.Stderr, "Unknown subcommand %q\n", sub)
		os.Exit(2)
	}
}
