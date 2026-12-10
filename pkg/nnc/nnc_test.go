package nnc_test

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"nnc/pkg/nnc"
)

func TestPublicRoundtripAndInspect(t *testing.T) {
	opts := nnc.DefaultOptions()
	if opts.Anchor != nnc.AnchorAuto || opts.BitOrder != nnc.BitOrderMSB || opts.ChunkSize != nnc.DefaultChunkSize {
		t.Fatalf("unexpected DefaultOptions: %+v", opts)
	}

	// Sparse 0-heavy buffer -> "ones" anchor.
	sparseOnes := bytes.Repeat(append(bytes.Repeat([]byte{0x00}, 31), 0x01), 256)
	payload, metrics, err := nnc.CompressBytesWithStats(sparseOnes, opts)
	if err != nil {
		t.Fatalf("CompressBytesWithStats(sparseOnes): %v", err)
	}
	if metrics.Anchor != "ones" {
		t.Fatalf("expected anchor=ones, got %q", metrics.Anchor)
	}
	restored, err := nnc.DecompressBytes(payload)
	if err != nil {
		t.Fatalf("DecompressBytes(sparseOnes): %v", err)
	}
	if !bytes.Equal(restored, sparseOnes) {
		t.Fatal("sparseOnes roundtrip mismatch")
	}

	// Sparse 1-heavy buffer -> auto-flips to "zeros" anchor.
	sparseZeros := bytes.Repeat(append(bytes.Repeat([]byte{0xFF}, 31), 0xFE), 256)
	payloadZ, metricsZ, err := nnc.CompressBytesWithStats(sparseZeros, opts)
	if err != nil {
		t.Fatalf("CompressBytesWithStats(sparseZeros): %v", err)
	}
	if metricsZ.Anchor != "zeros" {
		t.Fatalf("expected anchor=zeros, got %q", metricsZ.Anchor)
	}
	if len(payloadZ) != len(payload) {
		t.Fatalf("expected symmetric compressed size (%d vs %d)", len(payloadZ), len(payload))
	}
	report, err := nnc.InspectNNC(payloadZ, false)
	if err != nil {
		t.Fatalf("InspectNNC(sparseZeros): %v", err)
	}
	if report.Anchor != "zeros" || report.ReconstructedBytes != len(sparseZeros) {
		t.Fatalf("unexpected inspect report: %+v", report)
	}
	restoredZ, err := nnc.DecompressBytes(payloadZ)
	if err != nil {
		t.Fatalf("DecompressBytes(sparseZeros): %v", err)
	}
	if !bytes.Equal(restoredZ, sparseZeros) {
		t.Fatal("sparseZeros roundtrip mismatch")
	}
}

func TestPublicFileAndRawFallback(t *testing.T) {
	// Deterministic LCG pseudo-random input should trigger raw fallback.
	raw := make([]byte, 8192)
	var state uint32 = 0x12345678
	for i := range raw {
		state = state*1664525 + 1013904223
		raw[i] = byte(state >> 24)
	}

	opts := nnc.DefaultOptions()
	opts.ChunkSize = 4096
	compressed, metrics, err := nnc.CompressBytesWithStats(raw, opts)
	if err != nil {
		t.Fatalf("CompressBytesWithStats(raw): %v", err)
	}
	if metrics.Anchor != "raw" {
		t.Fatalf("expected raw fallback, got anchor=%q mode=%q", metrics.Anchor, metrics.Mode)
	}
	restored, err := nnc.DecompressBytes(compressed)
	if err != nil {
		t.Fatalf("DecompressBytes(raw): %v", err)
	}
	if !bytes.Equal(restored, raw) {
		t.Fatal("raw roundtrip mismatch")
	}

	// File streaming roundtrip.
	dir := t.TempDir()
	inPath := filepath.Join(dir, "in.bin")
	nncPath := filepath.Join(dir, "out.nnc")
	outPath := filepath.Join(dir, "restored.bin")

	payload := bytes.Repeat([]byte("bloomfilter-checkpoint-padding-0000"), 512)
	fileMetrics, err := nnc.CompressBytes(payload, opts)
	if err != nil {
		t.Fatalf("CompressBytes: %v", err)
	}
	if err := os.WriteFile(inPath, payload, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := nnc.CompressFile(inPath, nncPath, opts); err != nil {
		t.Fatalf("CompressFile: %v", err)
	}
	written, err := nnc.DecompressFile(nncPath, outPath)
	if err != nil {
		t.Fatalf("DecompressFile: %v", err)
	}
	if written != len(payload) {
		t.Fatalf("expected %d written bytes, got %d", len(payload), written)
	}
	got, err := os.ReadFile(outPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, payload) {
		t.Fatal("CompressFile/DecompressFile mismatch")
	}
	diskNNC, err := os.ReadFile(nncPath)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(diskNNC, fileMetrics) {
		t.Fatalf("file output (%d B) differs from CompressBytes (%d B)", len(diskNNC), len(fileMetrics))
	}
}
