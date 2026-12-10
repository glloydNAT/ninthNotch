package nnc

import (
	"bytes"
	"math/rand"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestBitstreamAndZeroRLE(t *testing.T) {
	for _, order := range []BitOrder{BitOrderMSB, BitOrderLSB} {
		ones, intervals, err := ExtractOnesAndIntervals([]byte{}, order)
		if err != nil {
			t.Fatalf("ExtractOnesAndIntervals empty: %v", err)
		}
		if ones != 0 || !slices.Equal(intervals, []int{0}) {
			t.Fatalf("unexpected empty result: ones=%d intervals=%v", ones, intervals)
		}
		restored, err := ReconstructBytes(ones, intervals, order)
		if err != nil || len(restored) != 0 {
			t.Fatalf("ReconstructBytes empty: len=%d err=%v", len(restored), err)
		}
	}

	onesMSB, intMSB, err := ExtractOnesAndIntervals([]byte{0x80}, BitOrderMSB)
	if err != nil || onesMSB != 1 || !slices.Equal(intMSB, []int{0, 7}) {
		t.Fatalf("MSB 0x80 mismatch: ones=%d int=%v err=%v", onesMSB, intMSB, err)
	}
	onesLSB, intLSB, err := ExtractOnesAndIntervals([]byte{0x80}, BitOrderLSB)
	if err != nil || onesLSB != 1 || !slices.Equal(intLSB, []int{7, 0}) {
		t.Fatalf("LSB 0x80 mismatch: ones=%d int=%v err=%v", onesLSB, intLSB, err)
	}

	seq := []int{0, 5, 0, 0, 3, 0, 0, 0, 1, 0}
	rle, err := EncodeZeroRLE(seq)
	if err != nil {
		t.Fatalf("EncodeZeroRLE: %v", err)
	}
	dec, err := DecodeZeroRLE(rle)
	if err != nil || !slices.Equal(dec, seq) {
		t.Fatalf("DecodeZeroRLE mismatch: got=%v want=%v err=%v", dec, seq, err)
	}
}

func TestTokenizerAndHuffman(t *testing.T) {
	pattern := make([]int, 0, 100)
	for i := 0; i < 25; i++ {
		pattern = append(pattern, 1, 2, 3, 4)
	}
	res, err := TokenizeIntervals(pattern, 3, -1)
	if err != nil {
		t.Fatalf("TokenizeIntervals: %v", err)
	}
	if len(res.PairDictionary) < 2 || len(res.TokenStream) >= len(pattern) {
		t.Fatalf("expected merges and shorter token stream, got D=%d L=%d", len(res.PairDictionary), len(res.TokenStream))
	}
	expanded, err := ExpandTokens(res.TokenStream, res.PairDictionary, res.BaseIntervals)
	if err != nil || !slices.Equal(expanded, pattern) {
		t.Fatalf("ExpandTokens mismatch: err=%v", err)
	}

	tokens := []int{5, 5, 5, 200, 200, 400, 5, 5, 200, 400}
	enc, err := EncodeHuffman(tokens, 512)
	if err != nil {
		t.Fatalf("EncodeHuffman: %v", err)
	}
	dec, off, err := DecodeHuffman(enc, 0, len(tokens), 512)
	if err != nil || off != len(enc) || !slices.Equal(dec, tokens) {
		t.Fatalf("DecodeHuffman mismatch: off=%d/%d err=%v", off, len(enc), err)
	}
}

func TestCodecPrecheckChunkingAndStreaming(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	incompressible := make([]byte, 1024)
	rng.Read(incompressible)

	opts := DefaultOptions()
	rawPayload, rawMetrics, err := CompressBytesWithStats(incompressible, opts)
	if err != nil {
		t.Fatalf("CompressBytesWithStats random: %v", err)
	}
	if rawMetrics.Mode != "raw" || rawMetrics.TokenizeSeconds != 0 {
		t.Fatalf("expected early raw fallback with zero tokenize time, got mode=%s tok=%v", rawMetrics.Mode, rawMetrics.TokenizeSeconds)
	}
	restored, err := DecompressBytes(rawPayload)
	if err != nil || !bytes.Equal(restored, incompressible) {
		t.Fatalf("DecompressBytes random mismatch: err=%v", err)
	}

	periodicUniform := make([]byte, 4096)
	for i := range periodicUniform {
		periodicUniform[i] = byte(i)
	}
	perPayload, perMetrics, err := CompressBytesWithStats(periodicUniform, opts)
	if err != nil {
		t.Fatalf("CompressBytesWithStats periodic: %v", err)
	}
	if perMetrics.Mode != "nnc" || len(perPayload) >= len(periodicUniform) {
		t.Fatalf("expected periodic uniform bytes to compress via NNC, got mode=%s len=%d", perMetrics.Mode, len(perPayload))
	}
	perRestored, err := DecompressBytes(perPayload)
	if err != nil || !bytes.Equal(perRestored, periodicUniform) {
		t.Fatalf("DecompressBytes periodic mismatch: err=%v", err)
	}

	// Heterogeneous chunked container + interval stitching
	c1 := make([]byte, 512)
	c2 := make([]byte, 512)
	rand.New(rand.NewSource(77)).Read(c2)
	c3 := bytes.Repeat([]byte("NNC chunked stream! "), 30)[:512]
	mixed := append(append(c1, c2...), c3...)

	chunkOpts := DefaultOptions()
	chunkOpts.ChunkSize = 512
	chunkPayload, chunkMetrics, err := CompressBytesWithStats(mixed, chunkOpts)
	if err != nil {
		t.Fatalf("CompressBytesWithStats chunked: %v", err)
	}
	if chunkMetrics.Mode != "chunked" || chunkMetrics.ChunkCount != 3 {
		t.Fatalf("expected chunked with 3 chunks, got mode=%s chunks=%d", chunkMetrics.Mode, chunkMetrics.ChunkCount)
	}
	mixedOut, err := DecompressBytes(chunkPayload)
	if err != nil || !bytes.Equal(mixedOut, mixed) {
		t.Fatalf("DecompressBytes chunked mismatch: err=%v", err)
	}

	report, err := InspectNNC(chunkPayload, true)
	if err != nil {
		t.Fatalf("InspectNNC chunked: %v", err)
	}
	expOnes, expIntervals, _ := ExtractOnesAndIntervals(mixed, BitOrderMSB)
	if report.OnesCount != expOnes || !slices.Equal(report.Intervals, expIntervals) {
		t.Fatalf("stitched intervals mismatch")
	}

	// Streaming file boundaries
	tmpDir := t.TempDir()
	for _, size := range []int{0, 255, 256, 257, 700} {
		raw := bytes.Repeat([]byte("ChunkBoundary!"), 60)[:size]
		inP := filepath.Join(tmpDir, "in.bin")
		nncP := filepath.Join(tmpDir, "out.nnc")
		outP := filepath.Join(tmpDir, "dec.bin")
		if err := os.WriteFile(inP, raw, 0o644); err != nil {
			t.Fatal(err)
		}
		fileOpts := DefaultOptions()
		fileOpts.ChunkSize = 256
		if _, err := CompressFile(inP, nncP, fileOpts); err != nil {
			t.Fatalf("CompressFile size=%d: %v", size, err)
		}
		nWritten, err := DecompressFile(nncP, outP)
		if err != nil || nWritten != size {
			t.Fatalf("DecompressFile size=%d: nWritten=%d err=%v", size, nWritten, err)
		}
		decData, err := os.ReadFile(outP)
		if err != nil || !bytes.Equal(decData, raw) {
			t.Fatalf("DecompressFile content mismatch size=%d: err=%v", size, err)
		}
	}
}

func TestSyntheticBenchmarks(t *testing.T) {
	datasets := GenerateSyntheticDatasets()
	results, err := RunBenchmarks(datasets, []BitOrder{BitOrderMSB, BitOrderLSB}, []int{3}, DefaultOptions())
	if err != nil {
		t.Fatalf("RunBenchmarks: %v", err)
	}
	for _, r := range results {
		if !r.RoundtripOK {
			t.Fatalf("roundtrip failed for %s (%s)", r.Dataset, r.BitOrder)
		}
	}
}

func TestTransitionSplittingAndDictReuse(t *testing.T) {
	// 16K zeros + 16K random inside a 32K max chunk size should split at the transition
	zeros := make([]byte, 16384)
	rnd := make([]byte, 16384)
	rand.New(rand.NewSource(11)).Read(rnd)
	mixed := append(zeros, rnd...)

	opts := DefaultOptions()
	opts.ChunkSize = 32768
	payload, metrics, err := CompressBytesWithStats(mixed, opts)
	if err != nil {
		t.Fatalf("CompressBytesWithStats: %v", err)
	}
	if metrics.Mode != "chunked" || metrics.ChunkCount < 2 {
		t.Fatalf("expected adaptive transition split, got mode=%s chunks=%d", metrics.Mode, metrics.ChunkCount)
	}
	if len(payload) > 16500 {
		t.Fatalf("expected transition split to save ~16K zeros, got %d bytes", len(payload))
	}
	restored, err := DecompressBytes(payload)
	if err != nil || !bytes.Equal(restored, mixed) {
		t.Fatalf("DecompressBytes transition mismatch: err=%v", err)
	}

	// Repetitive 128K text should trigger FLAG_REUSE_DICT on chunks 1..N
	rep := bytes.Repeat([]byte("Ninth Notch Compression encodes binary streams via zero-intervals and pair tokens. "), 1700)[:131072]
	repPayload, repMetrics, err := CompressBytesWithStats(rep, opts)
	if err != nil {
		t.Fatalf("CompressBytesWithStats rep: %v", err)
	}
	if len(repPayload) >= 800 {
		t.Fatalf("expected dict reuse to keep 128K repetitive text < 800B, got %dB", len(repPayload))
	}
	repReport, err := InspectNNC(repPayload, false)
	if err != nil || !repReport.ReusedDict {
		t.Fatalf("expected InspectNNC ReusedDict=true, err=%v", err)
	}
	repOut, err := DecompressBytes(repPayload)
	if err != nil || !bytes.Equal(repOut, rep) {
		t.Fatalf("DecompressBytes rep mismatch: err=%v", err)
	}
	_ = repMetrics
}

func BenchmarkText128K(b *testing.B) {
	data := bytes.Repeat([]byte("Ninth Notch Compression encodes binary streams via zero-intervals and pair tokens. "), 1700)[:131072]
	opts := DefaultOptions()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := CompressBytes(data, opts); err != nil {
			b.Fatal(err)
		}
	}
}

func BenchmarkMixed128K(b *testing.B) {
	part1 := bytes.Repeat([]byte("Ninth Notch Compression chunking test! "), 1265)[:49152]
	part2 := make([]byte, 32768)
	part3 := make([]byte, 49152)
	rand.New(rand.NewSource(1)).Read(part3)
	data := append(append(part1, part2...), part3...)
	opts := DefaultOptions()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		if _, err := CompressBytes(data, opts); err != nil {
			b.Fatal(err)
		}
	}
}
