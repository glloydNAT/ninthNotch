// Package nnc exposes the public Go API for Ninth Notch Compression (NNC1).
package nnc

import nncinternal "nnc/internal/nnc"

const (
	// Bit ordering options for Stage 1/2 bitstream extraction.
	BitOrderMSB = nncinternal.BitOrderMSB
	BitOrderLSB = nncinternal.BitOrderLSB

	// Anchor mode options controlling 0/1 minority-bit selection.
	AnchorAuto  = nncinternal.AnchorAuto
	AnchorOnes  = nncinternal.AnchorOnes
	AnchorZeros = nncinternal.AnchorZeros

	// NNC1 wire format constants and flag bits.
	Magic            = nncinternal.Magic
	FlagLSB          = nncinternal.FlagLSB
	FlagRaw          = nncinternal.FlagRaw
	FlagHuffman      = nncinternal.FlagHuffman
	FlagZeroRLE      = nncinternal.FlagZeroRLE
	FlagChunked      = nncinternal.FlagChunked
	FlagReuseDict    = nncinternal.FlagReuseDict
	FlagZeroAnchor   = nncinternal.FlagZeroAnchor
	FlagReservedMask = nncinternal.FlagReservedMask
	DefaultChunkSize = nncinternal.DefaultChunkSize
)

// BitOrder specifies bit extraction ordering within each byte ("msb" or "lsb").
type BitOrder = nncinternal.BitOrder

// AnchorMode specifies which bit value anchors Stage 2 interval extraction.
type AnchorMode = nncinternal.AnchorMode

// PairEntry represents a single binary Re-Pair dictionary merge rule.
type PairEntry = nncinternal.PairEntry

// CompressOptions configures NNC compression stages and chunking.
type CompressOptions = nncinternal.CompressOptions

// ChunkSummary holds inspection metrics for one chunk in a chunked container.
type ChunkSummary = nncinternal.ChunkSummary

// CompressionMetrics records per-stage telemetry and sizes.
type CompressionMetrics = nncinternal.CompressionMetrics

// InspectReport holds parsed header, dictionary, and optional interval/chunk details.
type InspectReport = nncinternal.InspectReport

// ValidateBitOrder checks that order is "msb" or "lsb".
func ValidateBitOrder(order BitOrder) (BitOrder, error) {
	return nncinternal.ValidateBitOrder(order)
}

// ValidateAnchorMode checks that mode is "auto", "ones", or "zeros".
func ValidateAnchorMode(mode AnchorMode) (AnchorMode, error) {
	return nncinternal.ValidateAnchorMode(mode)
}

// CountOnes returns the total population count of 1-bits in data.
func CountOnes(data []byte) int {
	return nncinternal.CountOnes(data)
}

// DefaultOptions returns standard compression defaults.
func DefaultOptions() CompressOptions {
	return nncinternal.DefaultOptions()
}

// CompressBytes compresses data into an NNC1 payload and returns per-stage metrics.
func CompressBytesWithStats(data []byte, opts CompressOptions) ([]byte, CompressionMetrics, error) {
	return nncinternal.CompressBytesWithStats(data, opts)
}

// CompressBytes compresses data into an NNC1 payload.
func CompressBytes(data []byte, opts CompressOptions) ([]byte, error) {
	return nncinternal.CompressBytes(data, opts)
}

// CompressFile compresses inputPath to outputPath using chunked streaming when enabled.
func CompressFile(inputPath string, outputPath string, opts CompressOptions) (CompressionMetrics, error) {
	return nncinternal.CompressFile(inputPath, outputPath, opts)
}

// DecompressBytes restores raw bytes from an NNC1 payload.
func DecompressBytes(payload []byte) ([]byte, error) {
	return nncinternal.DecompressBytes(payload)
}

// DecompressFile decompresses inputPath to outputPath and returns written byte count.
func DecompressFile(inputPath string, outputPath string) (int, error) {
	return nncinternal.DecompressFile(inputPath, outputPath)
}

// InspectNNC parses NNC1 headers, dictionary metadata, and chunk summaries without writing output.
func InspectNNC(payload []byte, includeIntervals bool) (InspectReport, error) {
	return nncinternal.InspectNNC(payload, includeIntervals)
}
