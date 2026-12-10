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
	results, err := RunBenchmarks(
		datasets,
		[]BitOrder{BitOrderMSB, BitOrderLSB},
		[]AnchorMode{AnchorAuto, AnchorOnes, AnchorZeros},
		[]int{3},
		DefaultOptions(),
	)
	if err != nil {
		t.Fatalf("RunBenchmarks: %v", err)
	}
	if len(results) != len(datasets)*2*3 {
		t.Fatalf("unexpected benchmark count: got=%d want=%d", len(results), len(datasets)*6)
	}
	for _, r := range results {
		if !r.RoundtripOK {
			t.Fatalf("roundtrip failed for %s (%s, %s)", r.Dataset, r.BitOrder, r.AnchorMode)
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

func TestAdaptiveZeroAnchorHysteresisAndSplitting(t *testing.T) {
	// 0-anchor auto selection & explicit modes
	sparseZeros := bytes.Repeat(append(bytes.Repeat([]byte{0xFF}, 31), 0xFE), 16)
	allOnes := bytes.Repeat([]byte{0xFF}, 512)
	for _, sample := range [][]byte{allOnes, sparseZeros} {
		for _, order := range []BitOrder{BitOrderMSB, BitOrderLSB} {
			autoOpts := DefaultOptions()
			autoOpts.BitOrder = order
			autoOpts.Anchor = AnchorAuto
			pAuto, mAuto, err := CompressBytesWithStats(sample, autoOpts)
			if err != nil {
				t.Fatalf("CompressBytesWithStats auto: %v", err)
			}
			zerosOpts := autoOpts
			zerosOpts.Anchor = AnchorZeros
			pZeros, mZeros, err := CompressBytesWithStats(sample, zerosOpts)
			if err != nil {
				t.Fatalf("CompressBytesWithStats zeros: %v", err)
			}
			onesOpts := autoOpts
			onesOpts.Anchor = AnchorOnes
			pOnes, mOnes, err := CompressBytesWithStats(sample, onesOpts)
			if err != nil {
				t.Fatalf("CompressBytesWithStats ones: %v", err)
			}

			if mAuto.Anchor != "zeros" || mZeros.Anchor != "zeros" || mOnes.Anchor != "ones" {
				t.Fatalf("unexpected anchors: auto=%s zeros=%s ones=%s", mAuto.Anchor, mZeros.Anchor, mOnes.Anchor)
			}
			if !bytes.Equal(pAuto, pZeros) {
				t.Fatalf("expected auto payload to match explicit zeros on 1-dense data")
			}
			if pAuto[4]&FlagZeroAnchor == 0 || pOnes[4]&FlagZeroAnchor != 0 {
				t.Fatalf("unexpected FlagZeroAnchor bits: auto=0x%02x ones=0x%02x", pAuto[4], pOnes[4])
			}
			if out, err := DecompressBytes(pAuto); err != nil || !bytes.Equal(out, sample) {
				t.Fatalf("DecompressBytes auto mismatch: err=%v", err)
			}
			if out, err := DecompressBytes(pOnes); err != nil || !bytes.Equal(out, sample) {
				t.Fatalf("DecompressBytes ones mismatch: err=%v", err)
			}
			rep, err := InspectNNC(pAuto, true)
			if err != nil || rep.Anchor != "zeros" || rep.OnesCount != mAuto.OnesCount || len(rep.Intervals) != rep.OnesCount+1 {
				t.Fatalf("InspectNNC 0-anchor mismatch: err=%v rep=%+v", err, rep)
			}
		}
	}

	// Hysteresis unit checks (40%-60% band preserves prevDict.zeroAnchor)
	if chooseAnchor(450, 1000, AnchorAuto, nil) {
		t.Fatalf("expected 45%% 1s with no prevDict to choose 1-anchor")
	}
	if !chooseAnchor(550, 1000, AnchorAuto, nil) {
		t.Fatalf("expected 55%% 1s with no prevDict to choose 0-anchor")
	}
	prevOnes := &chunkDictState{zeroAnchor: false}
	if chooseAnchor(550, 1000, AnchorAuto, prevOnes) {
		t.Fatalf("expected 55%% 1s with prev 1-anchor to stay 1-anchor")
	}
	if !chooseAnchor(601, 1000, AnchorAuto, prevOnes) {
		t.Fatalf("expected 60.1%% 1s with prev 1-anchor to flip to 0-anchor")
	}
	prevZeros := &chunkDictState{zeroAnchor: true}
	if !chooseAnchor(450, 1000, AnchorAuto, prevZeros) {
		t.Fatalf("expected 45%% 1s with prev 0-anchor to stay 0-anchor")
	}
	if chooseAnchor(399, 1000, AnchorAuto, prevZeros) {
		t.Fatalf("expected 39.9%% 1s with prev 0-anchor to flip to 1-anchor")
	}

	// End-to-end chunked near-50/50 chunks: ~47.1% 1s -> 1-anchor, ~52.9% 1s -> keeps 1-anchor & reuses dict
	unit0 := append(append(bytes.Repeat([]byte{0x51, 0x5B}, 16), bytes.Repeat([]byte{0x51, 0x51}, 8)...), bytes.Repeat([]byte{0x5B, 0x5B}, 2)...)
	unit1 := append(append(bytes.Repeat([]byte{0x51, 0x5B}, 16), bytes.Repeat([]byte{0x5B, 0x5B}, 8)...), bytes.Repeat([]byte{0x51, 0x51}, 2)...)
	c0 := bytes.Repeat(unit0, 200)[:8192]
	c1 := bytes.Repeat(unit1, 200)[:8192]
	hystData := append(append([]byte(nil), c0...), c1...)
	hystOpts := DefaultOptions()
	hystOpts.ChunkSize = 8192
	hystOpts.Anchor = AnchorAuto
	hystPayload, hystMetrics, err := CompressBytesWithStats(hystData, hystOpts)
	if err != nil {
		t.Fatalf("CompressBytesWithStats hysteresis: %v", err)
	}
	if hystMetrics.Mode != "chunked" || hystMetrics.Anchor != "ones" {
		t.Fatalf("expected chunked ones anchor via hysteresis, got mode=%s anchor=%s", hystMetrics.Mode, hystMetrics.Anchor)
	}
	hystRep, err := InspectNNC(hystPayload, false)
	if err != nil || !hystRep.ReusedDict {
		t.Fatalf("expected hysteresis to preserve dict reuse, err=%v reused=%v", err, hystRep.ReusedDict)
	}
	if dec, err := DecompressBytes(hystPayload); err != nil || !bytes.Equal(dec, hystData) {
		t.Fatalf("DecompressBytes hysteresis mismatch: err=%v", err)
	}

	// Density-flip window splitting: 16K 0x00 + 16K 0xFF under 32K max chunk
	zeros16K := make([]byte, 16384)
	ones16K := bytes.Repeat([]byte{0xFF}, 16384)
	flipped := append(zeros16K, ones16K...)
	flipOpts := DefaultOptions()
	flipOpts.ChunkSize = 32768
	flipOpts.Anchor = AnchorAuto
	flipPayload, flipMetrics, err := CompressBytesWithStats(flipped, flipOpts)
	if err != nil {
		t.Fatalf("CompressBytesWithStats flip: %v", err)
	}
	if flipMetrics.Mode != "chunked" || flipMetrics.ChunkCount != 2 || flipMetrics.Anchor != "mixed" {
		t.Fatalf("expected 2 mixed-anchor chunks, got mode=%s chunks=%d anchor=%s", flipMetrics.Mode, flipMetrics.ChunkCount, flipMetrics.Anchor)
	}
	if len(flipPayload) >= 64 {
		t.Fatalf("expected density-flip payload < 64B, got %dB", len(flipPayload))
	}
	flipOut, err := DecompressBytes(flipPayload)
	if err != nil || !bytes.Equal(flipOut, flipped) {
		t.Fatalf("DecompressBytes flip mismatch: err=%v", err)
	}
	flipReport, err := InspectNNC(flipPayload, true)
	if err != nil || len(flipReport.Chunks) != 2 || flipReport.Chunks[0].Anchor != "ones" || flipReport.Chunks[1].Anchor != "zeros" {
		t.Fatalf("InspectNNC flip chunks mismatch: err=%v", err)
	}
	expOnes, expIntervals, _ := ExtractOnesAndIntervals(flipped, BitOrderMSB)
	if flipReport.OnesCount != expOnes || !slices.Equal(flipReport.Intervals, expIntervals) {
		t.Fatalf("stitched flip intervals mismatch")
	}

	// Streaming file parity on density-flip input
	tmpDir := t.TempDir()
	inP := filepath.Join(tmpDir, "flip.bin")
	nncP := filepath.Join(tmpDir, "flip.nnc")
	outP := filepath.Join(tmpDir, "flip.out")
	if err := os.WriteFile(inP, flipped, 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := CompressFile(inP, nncP, flipOpts); err != nil {
		t.Fatalf("CompressFile flip: %v", err)
	}
	fileNNC, err := os.ReadFile(nncP)
	if err != nil || !bytes.Equal(fileNNC, flipPayload) {
		t.Fatalf("streaming CompressFile payload differed from CompressBytesWithStats")
	}
	if _, err := DecompressFile(nncP, outP); err != nil {
		t.Fatalf("DecompressFile flip: %v", err)
	}

	// Corrupt FlagZeroAnchor + FlagRaw / FlagChunked / reserved bit 0x80 rejection
	if _, err := DecompressBytes(append([]byte(Magic), FlagRaw|FlagZeroAnchor, 'a', 'b')); err == nil {
		t.Fatalf("expected error for FlagRaw|FlagZeroAnchor")
	}
	if _, err := DecompressBytes([]byte{'N', 'N', 'C', '1', FlagChunked | FlagZeroAnchor, 5, 'N', 'N', 'C', '1', 0, 0}); err == nil {
		t.Fatalf("expected error for FlagChunked|FlagZeroAnchor")
	}
	if _, err := DecompressBytes([]byte{'N', 'N', 'C', '1', FlagReservedMask, 0}); err == nil {
		t.Fatalf("expected error for FlagReservedMask 0x80")
	}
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
