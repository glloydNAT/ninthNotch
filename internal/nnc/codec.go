package nnc

import (
	"bufio"
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"math/bits"
	"os"
	"time"
)

const (
	Magic            = "NNC1"
	FlagLSB          = 0x01
	FlagRaw          = 0x02
	FlagHuffman      = 0x04
	FlagZeroRLE      = 0x08
	FlagChunked      = 0x10
	FlagReuseDict    = 0x20
	FlagZeroAnchor   = 0x40
	FlagReservedMask = 0x80

	DefaultChunkSize   = 32768
	subWindowSize      = 2048
	minAdaptiveChunkSz = 4096
)

// AnchorMode controls which bit value anchors Stage 2 interval extraction.
type AnchorMode string

const (
	AnchorAuto  AnchorMode = "auto"
	AnchorOnes  AnchorMode = "ones"
	AnchorZeros AnchorMode = "zeros"
)

// ValidateAnchorMode checks that mode is "auto", "ones", or "zeros".
func ValidateAnchorMode(mode AnchorMode) (AnchorMode, error) {
	switch mode {
	case AnchorAuto, AnchorOnes, AnchorZeros:
		return mode, nil
	default:
		return "", fmt.Errorf("unsupported anchor mode %q; expected \"auto\", \"ones\", or \"zeros\"", mode)
	}
}

// CompressOptions configures NNC compression stages.
type CompressOptions struct {
	BitOrder           BitOrder
	Anchor             AnchorMode
	MinPairCount       int
	MaxMerges          int // < 0 means unlimited
	ZeroRLE            *bool
	UseHuffman         *bool
	DisableRawFallback bool
	ChunkSize          int // <= 0 disables chunking
}

// DefaultOptions returns standard compression defaults.
func DefaultOptions() CompressOptions {
	return CompressOptions{
		BitOrder:     BitOrderMSB,
		Anchor:       AnchorAuto,
		MinPairCount: 3,
		MaxMerges:    -1,
		ChunkSize:    DefaultChunkSize,
	}
}

// ChunkSummary holds inspection metrics for one chunk in a chunked container.
type ChunkSummary struct {
	Index              int
	Mode               string
	BitOrder           BitOrder
	Anchor             string
	ZeroRLE            bool
	ReusedDict         bool
	EntropyCoding      string
	OnesCount          int
	CompressedBytes    int
	ReconstructedBytes int
	UniqueIntervals    int
	DictionarySize     int
	TokenStreamLength  int
	BitWidth           int
}

// CompressionMetrics records per-stage telemetry and sizes.
type CompressionMetrics struct {
	InputBytes        int
	CompressedBytes   int
	Ratio             float64
	BitOrder          BitOrder
	Anchor            string
	Mode              string
	ZeroRLE           bool
	EntropyCoding     string
	OnesCount         int
	IntervalCount     int
	UniqueIntervals   int
	DictionarySize    int
	TokenStreamLength int
	BitWidth          int
	ExtractSeconds    float64
	TokenizeSeconds   float64
	SerializeSeconds  float64
	ChunkCount        int
	ChunkSize         int
}

// InspectReport holds parsed header, dictionary, and optional interval/chunk details.
type InspectReport struct {
	BitOrder           BitOrder
	Flags              byte
	Anchor             string
	Mode               string
	ZeroRLE            bool
	ReusedDict         bool
	EntropyCoding      string
	OnesCount          int
	UniqueIntervals    int
	DictionarySize     int
	TokenStreamLength  int
	BitWidth           int
	CompressedBytes    int
	ReconstructedBytes int
	Ratio              float64
	BaseIntervals      []int
	PairDictionary     []PairEntry
	Intervals          []int
	ChunkCount         int
	Chunks             []ChunkSummary
}

type chunkDictState struct {
	zeroRLE        bool
	zeroAnchor     bool
	baseIntervals  []int
	pairDictionary []PairEntry
}

func buildChunkDictState(zeroRLE bool, zeroAnchor bool, tok TokenizationResult) *chunkDictState {
	return &chunkDictState{
		zeroRLE:        zeroRLE,
		zeroAnchor:     zeroAnchor,
		baseIntervals:  tok.BaseIntervals,
		pairDictionary: tok.PairDictionary,
	}
}

func invertBytesInPlace(data []byte) {
	i := 0
	for ; i+8 <= len(data); i += 8 {
		v := binary.LittleEndian.Uint64(data[i:]) ^ 0xFFFFFFFFFFFFFFFF
		binary.LittleEndian.PutUint64(data[i:], v)
	}
	for ; i < len(data); i++ {
		data[i] ^= 0xFF
	}
}

func decodeVarintInt(buf []byte, offset int) (int, int, error) {
	val, n := binary.Uvarint(buf[offset:])
	if n <= 0 {
		return 0, 0, errors.New("unexpected end of NNC1 data or overflow reading varint")
	}
	if val > uint64(math.MaxInt) {
		return 0, 0, errors.New("varint value exceeds platform int range")
	}
	return int(val), offset + n, nil
}

func packTokens(tokens []int, bitWidth int) []byte {
	if len(tokens) == 0 {
		return []byte{}
	}
	out := make([]byte, 0, (len(tokens)*bitWidth+7)/8)
	var acc uint64
	accBits := 0
	for _, sym := range tokens {
		acc = (acc << bitWidth) | uint64(sym)
		accBits += bitWidth
		for accBits >= 8 {
			accBits -= 8
			out = append(out, byte((acc>>accBits)&0xFF))
			acc &= (uint64(1) << accBits) - 1
		}
	}
	if accBits > 0 {
		out = append(out, byte((acc<<(8-accBits))&0xFF))
	}
	return out
}

func unpackTokens(buf []byte, offset int, count int, bitWidth int, vocabSize int) ([]int, int, error) {
	expectedBytes := (count*bitWidth + 7) / 8
	if offset+expectedBytes > len(buf) {
		return nil, 0, fmt.Errorf("truncated token stream: expected %d bytes, found %d", expectedBytes, len(buf)-offset)
	}
	if count == 0 {
		return []int{}, offset, nil
	}

	mask := (uint64(1) << bitWidth) - 1
	tokens := make([]int, 0, count)
	var acc uint64
	accBits := 0
	endOffset := offset + expectedBytes

	for idx := offset; idx < endOffset; idx++ {
		acc = (acc << 8) | uint64(buf[idx])
		accBits += 8
		for accBits >= bitWidth && len(tokens) < count {
			accBits -= bitWidth
			sym := int((acc >> accBits) & mask)
			if sym >= vocabSize {
				return nil, 0, fmt.Errorf("decoded token ID %d exceeds vocabulary size %d", sym, vocabSize)
			}
			tokens = append(tokens, sym)
			acc &= (uint64(1) << accBits) - 1
		}
	}
	return tokens, endOffset, nil
}

func serializeTokenBody(
	prefix []byte,
	tokenStream []int,
	vocabSize int,
	useHuffman *bool,
) ([]byte, int, string, error) {
	bitWidth := 1
	if vocabSize > 1 {
		bitWidth = bits.Len(uint(vocabSize - 1))
	}
	prefix = binary.AppendUvarint(prefix, uint64(len(tokenStream)))

	fixedBody := packTokens(tokenStream, bitWidth)
	chosenBody := fixedBody
	entropyMode := "fixed"

	allowHuff := useHuffman == nil || *useHuffman
	forceHuff := useHuffman != nil && *useHuffman
	if allowHuff && len(tokenStream) > 0 {
		huffBody, err := EncodeHuffman(tokenStream, vocabSize)
		if err != nil {
			return nil, 0, "", err
		}
		if forceHuff || len(huffBody) < len(fixedBody) {
			prefix[4] |= FlagHuffman
			chosenBody = huffBody
			entropyMode = "huffman"
		}
	}

	prefix = append(prefix, chosenBody...)
	return prefix, bitWidth, entropyMode, nil
}

func serializeNNCCandidate(
	order BitOrder,
	onesCount int,
	tok TokenizationResult,
	zeroRLE bool,
	zeroAnchor bool,
	useHuffman *bool,
) ([]byte, int, string, error) {
	var baseFlags byte
	if order == BitOrderLSB {
		baseFlags |= FlagLSB
	}
	if zeroRLE {
		baseFlags |= FlagZeroRLE
	}
	if zeroAnchor {
		baseFlags |= FlagZeroAnchor
	}

	prefix := make([]byte, 0, 64)
	prefix = append(prefix, Magic...)
	prefix = append(prefix, baseFlags)
	prefix = binary.AppendUvarint(prefix, uint64(onesCount))

	uSize := len(tok.BaseIntervals)
	prefix = binary.AppendUvarint(prefix, uint64(uSize))
	for _, iv := range tok.BaseIntervals {
		prefix = binary.AppendUvarint(prefix, uint64(iv))
	}

	dSize := len(tok.PairDictionary)
	prefix = binary.AppendUvarint(prefix, uint64(dSize))
	for _, entry := range tok.PairDictionary {
		prefix = binary.AppendUvarint(prefix, uint64(entry.Left))
		prefix = binary.AppendUvarint(prefix, uint64(entry.Right))
	}

	return serializeTokenBody(prefix, tok.TokenStream, uSize+dSize, useHuffman)
}

func serializeReusedDictBlock(
	order BitOrder,
	onesCount int,
	tokenStream []int,
	vocabSize int,
	zeroRLE bool,
	zeroAnchor bool,
	useHuffman *bool,
) ([]byte, int, string, error) {
	var baseFlags byte = FlagReuseDict
	if order == BitOrderLSB {
		baseFlags |= FlagLSB
	}
	if zeroRLE {
		baseFlags |= FlagZeroRLE
	}
	if zeroAnchor {
		baseFlags |= FlagZeroAnchor
	}

	prefix := make([]byte, 0, 32)
	prefix = append(prefix, Magic...)
	prefix = append(prefix, baseFlags)
	prefix = binary.AppendUvarint(prefix, uint64(onesCount))
	return serializeTokenBody(prefix, tokenStream, vocabSize, useHuffman)
}

func shouldUseZeroRLE(intervals []int) bool {
	if len(intervals) < 2 {
		return false
	}
	saved := 0
	run := 0
	for _, v := range intervals {
		if v == 0 {
			run++
		} else {
			if run >= 2 {
				saved += run - 1
			}
			run = 0
		}
	}
	if run >= 2 {
		saved += run - 1
	}
	return saved*20 >= len(intervals)
}

func isLikelyIncompressible(data []byte) bool {
	n := len(data)
	if n < 256 {
		return false
	}

	var counts [256]int
	for _, b := range data {
		counts[b]++
	}

	nf := float64(n)
	var entropy float64
	for _, c := range counts {
		if c > 0 {
			p := float64(c) / nf
			entropy -= p * math.Log2(p)
		}
	}
	if entropy < 7.75 {
		return false
	}

	var sample []byte
	if n <= 4096 {
		sample = data
	} else {
		sample = make([]byte, 4096)
		copy(sample[:2048], data[:2048])
		copy(sample[2048:], data[n-2048:])
	}

	var seen [1024]uint64
	unique := 0
	totalBigrams := len(sample) - 1
	for i := 0; i < totalBigrams; i++ {
		idx := (uint16(sample[i]) << 8) | uint16(sample[i+1])
		word := idx >> 6
		bit := uint64(1) << (idx & 63)
		if seen[word]&bit == 0 {
			seen[word] |= bit
			unique++
		}
	}
	return float64(unique)/float64(totalBigrams) >= 0.94
}

func chooseAnchor(onesCount int, totalBits int, mode AnchorMode, prevDict *chunkDictState) bool {
	if mode == AnchorOnes {
		return false
	}
	if mode == AnchorZeros {
		return true
	}
	if prevDict == nil {
		return onesCount > (totalBits / 2)
	}
	if prevDict.zeroAnchor {
		zerosCount := totalBits - onesCount
		return zerosCount*10 <= totalBits*6
	}
	return onesCount*10 > totalBits*6
}

type compressWorkspace struct {
	tok       tokenizerWorkspace
	intervals []int
	rleSeq    []int
	invertBuf []byte
}

func (ws *compressWorkspace) invertBytes(data []byte) []byte {
	n := len(data)
	var out []byte
	if cap(ws.invertBuf) >= n {
		out = ws.invertBuf[:n]
	} else {
		out = make([]byte, n)
		ws.invertBuf = out
	}
	i := 0
	for ; i+8 <= n; i += 8 {
		v := binary.LittleEndian.Uint64(data[i:]) ^ 0xFFFFFFFFFFFFFFFF
		binary.LittleEndian.PutUint64(out[i:], v)
	}
	for ; i < n; i++ {
		out[i] = data[i] ^ 0xFF
	}
	return out
}

func tryReusePrevDict(
	order BitOrder,
	onesCount int,
	seq []int,
	useRLE bool,
	zeroAnchor bool,
	prevDict *chunkDictState,
	useHuffman *bool,
	ws *compressWorkspace,
) ([]byte, int, int, string, bool, error) {
	if prevDict == nil || useRLE != prevDict.zeroRLE || zeroAnchor != prevDict.zeroAnchor {
		return nil, 0, 0, "", false, nil
	}

	var tokWS *tokenizerWorkspace
	if ws != nil {
		tokWS = &ws.tok
	}
	tokens, ok := applyPairDictionaryWithWorkspace(seq, prevDict.baseIntervals, prevDict.pairDictionary, tokWS)
	if !ok {
		return nil, 0, 0, "", false, nil
	}
	vocabSize := len(prevDict.baseIntervals) + len(prevDict.pairDictionary)
	payload, bitWidth, entropyMode, err := serializeReusedDictBlock(
		order,
		onesCount,
		tokens,
		vocabSize,
		useRLE,
		zeroAnchor,
		useHuffman,
	)
	if err != nil {
		return nil, 0, 0, "", false, err
	}
	return payload, len(tokens), bitWidth, entropyMode, true, nil
}

func compressBlockWithOptionalDict(
	data []byte,
	opts CompressOptions,
	prevDict *chunkDictState,
	ws *compressWorkspace,
) ([]byte, CompressionMetrics, *chunkDictState, error) {
	inputLen := len(data)
	if !opts.DisableRawFallback && isLikelyIncompressible(data) {
		t0 := time.Now()
		onesCount := CountOnes(data)
		t1 := time.Now()
		return makeRawFallback(data, opts.BitOrder, onesCount, onesCount+1, t1.Sub(t0).Seconds(), 0, prevDict)
	}

	if ws == nil {
		ws = &compressWorkspace{}
	}

	t0 := time.Now()
	var origOnes, anchorOnes int
	var rawIntervals []int
	var zeroAnchor bool
	var err error
	if opts.Anchor == AnchorAuto {
		origOnes = CountOnes(data)
		zeroAnchor = chooseAnchor(origOnes, inputLen*8, opts.Anchor, prevDict)
		working := data
		expectedOnes := origOnes
		if zeroAnchor {
			working = ws.invertBytes(data)
			expectedOnes = inputLen*8 - origOnes
		}
		anchorOnes, rawIntervals, err = extractOnesAndIntervalsWithBuf(working, opts.BitOrder, expectedOnes+1, ws.intervals)
	} else {
		zeroAnchor = opts.Anchor == AnchorZeros
		working := data
		if zeroAnchor {
			working = ws.invertBytes(data)
		}
		anchorOnes, rawIntervals, err = extractOnesAndIntervalsWithBuf(working, opts.BitOrder, len(data)*2+1, ws.intervals)
		if zeroAnchor {
			origOnes = inputLen*8 - anchorOnes
		} else {
			origOnes = anchorOnes
		}
	}
	if err != nil {
		return nil, CompressionMetrics{}, prevDict, err
	}
	ws.intervals = rawIntervals
	t1 := time.Now()
	anchorTag := "ones"
	if zeroAnchor {
		anchorTag = "zeros"
	}

	useRLE := false
	if opts.ZeroRLE != nil {
		useRLE = *opts.ZeroRLE
	} else {
		useRLE = shouldUseZeroRLE(rawIntervals)
	}

	tt0 := time.Now()
	seq := rawIntervals
	if useRLE {
		seq, err = encodeZeroRLEWithBuf(rawIntervals, ws.rleSeq)
		if err != nil {
			return nil, CompressionMetrics{}, prevDict, err
		}
		ws.rleSeq = seq
	}

	var reusePayload []byte
	var reuseTokLen, reuseBitWidth int
	var reuseEntropy string
	var reuseOK bool

	if prevDict != nil {
		reusePayload, reuseTokLen, reuseBitWidth, reuseEntropy, reuseOK, err = tryReusePrevDict(
			opts.BitOrder,
			anchorOnes,
			seq,
			useRLE,
			zeroAnchor,
			prevDict,
			opts.UseHuffman,
			ws,
		)
		if err != nil {
			return nil, CompressionMetrics{}, prevDict, err
		}
		// Fast path: if reused dict compressed tokens by >= 4x (or <= 128B), skip Stage 3 entirely.
		if reuseOK && (len(reusePayload) <= 128 || reuseTokLen*4 <= len(seq)) {
			tDone := time.Now()
			if !opts.DisableRawFallback && len(reusePayload) >= 5+inputLen {
				return makeRawFallback(data, opts.BitOrder, origOnes, origOnes+1, t1.Sub(t0).Seconds(), tDone.Sub(tt0).Seconds(), prevDict)
			}
			ratio := 0.0
			if inputLen > 0 {
				ratio = float64(len(reusePayload)) / float64(inputLen)
			}
			return reusePayload, CompressionMetrics{
				InputBytes:        inputLen,
				CompressedBytes:   len(reusePayload),
				Ratio:             ratio,
				BitOrder:          opts.BitOrder,
				Anchor:            anchorTag,
				Mode:              "nnc",
				ZeroRLE:           useRLE,
				EntropyCoding:     reuseEntropy,
				OnesCount:         origOnes,
				IntervalCount:     len(rawIntervals),
				UniqueIntervals:   0,
				DictionarySize:    0,
				TokenStreamLength: reuseTokLen,
				BitWidth:          reuseBitWidth,
				ExtractSeconds:    t1.Sub(t0).Seconds(),
				TokenizeSeconds:   tDone.Sub(tt0).Seconds(),
				SerializeSeconds:  0,
				ChunkCount:        1,
			}, prevDict, nil
		}
	}

	tok, err := tokenizeIntervalsWithWorkspace(seq, opts.MinPairCount, opts.MaxMerges, &ws.tok)
	if err != nil {
		return nil, CompressionMetrics{}, prevDict, err
	}
	tt1 := time.Now()

	ts0 := time.Now()
	payload, bitWidth, entropyMode, err := serializeNNCCandidate(
		opts.BitOrder,
		anchorOnes,
		tok,
		useRLE,
		zeroAnchor,
		opts.UseHuffman,
	)
	if err != nil {
		return nil, CompressionMetrics{}, prevDict, err
	}
	ts1 := time.Now()

	if reuseOK && len(reusePayload) <= len(payload) {
		if !opts.DisableRawFallback && len(reusePayload) >= 5+inputLen {
			return makeRawFallback(data, opts.BitOrder, origOnes, origOnes+1, t1.Sub(t0).Seconds(), tt1.Sub(tt0).Seconds(), prevDict)
		}
		ratio := 0.0
		if inputLen > 0 {
			ratio = float64(len(reusePayload)) / float64(inputLen)
		}
		return reusePayload, CompressionMetrics{
			InputBytes:        inputLen,
			CompressedBytes:   len(reusePayload),
			Ratio:             ratio,
			BitOrder:          opts.BitOrder,
			Anchor:            anchorTag,
			Mode:              "nnc",
			ZeroRLE:           useRLE,
			EntropyCoding:     reuseEntropy,
			OnesCount:         origOnes,
			IntervalCount:     len(rawIntervals),
			UniqueIntervals:   0,
			DictionarySize:    0,
			TokenStreamLength: reuseTokLen,
			BitWidth:          reuseBitWidth,
			ExtractSeconds:    t1.Sub(t0).Seconds(),
			TokenizeSeconds:   tt1.Sub(tt0).Seconds(),
			SerializeSeconds:  ts1.Sub(ts0).Seconds(),
			ChunkCount:        1,
		}, prevDict, nil
	}

	if !opts.DisableRawFallback && len(payload) >= 5+inputLen {
		return makeRawFallback(data, opts.BitOrder, origOnes, origOnes+1, t1.Sub(t0).Seconds(), tt1.Sub(tt0).Seconds(), prevDict)
	}

	newDict := buildChunkDictState(useRLE, zeroAnchor, tok)
	ratio := 0.0
	if inputLen > 0 {
		ratio = float64(len(payload)) / float64(inputLen)
	}
	return payload, CompressionMetrics{
		InputBytes:        inputLen,
		CompressedBytes:   len(payload),
		Ratio:             ratio,
		BitOrder:          opts.BitOrder,
		Anchor:            anchorTag,
		Mode:              "nnc",
		ZeroRLE:           useRLE,
		EntropyCoding:     entropyMode,
		OnesCount:         origOnes,
		IntervalCount:     len(rawIntervals),
		UniqueIntervals:   len(tok.BaseIntervals),
		DictionarySize:    len(tok.PairDictionary),
		TokenStreamLength: len(tok.TokenStream),
		BitWidth:          bitWidth,
		ExtractSeconds:    t1.Sub(t0).Seconds(),
		TokenizeSeconds:   tt1.Sub(tt0).Seconds(),
		SerializeSeconds:  ts1.Sub(ts0).Seconds(),
		ChunkCount:        1,
	}, newDict, nil
}

func makeRawFallback(
	data []byte,
	order BitOrder,
	onesCount int,
	intervalCount int,
	extractSec float64,
	tokenizeSec float64,
	prevDict *chunkDictState,
) ([]byte, CompressionMetrics, *chunkDictState, error) {
	ts0 := time.Now()
	var rawFlags byte = FlagRaw
	if order == BitOrderLSB {
		rawFlags |= FlagLSB
	}
	rawPayload := make([]byte, 5+len(data))
	copy(rawPayload[:4], Magic)
	rawPayload[4] = rawFlags
	copy(rawPayload[5:], data)
	serializeSec := time.Since(ts0).Seconds()

	ratio := 0.0
	if len(data) > 0 {
		ratio = float64(len(rawPayload)) / float64(len(data))
	}
	return rawPayload, CompressionMetrics{
		InputBytes:       len(data),
		CompressedBytes:  len(rawPayload),
		Ratio:            ratio,
		BitOrder:         order,
		Anchor:           "raw",
		Mode:             "raw",
		ZeroRLE:          false,
		EntropyCoding:    "raw",
		OnesCount:        onesCount,
		IntervalCount:    intervalCount,
		BitWidth:         8,
		ExtractSeconds:   extractSec,
		TokenizeSeconds:  tokenizeSec,
		SerializeSeconds: serializeSec,
		ChunkCount:       1,
	}, prevDict, nil
}

func classifySubWindow(win []byte, allowRawFallback bool) string {
	if allowRawFallback && isLikelyIncompressible(win) {
		return "raw"
	}
	totalBits := len(win) * 8
	if totalBits == 0 {
		return "neutral"
	}
	ones := CountOnes(win)
	if ones*100 <= totalBits*35 {
		return "ones"
	}
	if ones*100 >= totalBits*65 {
		return "zeros"
	}
	return "neutral"
}

func nextAdaptiveChunkEnd(data []byte, offset int, maxChunkSize int, disableRawFallback bool, anchor AnchorMode) int {
	limit := offset + maxChunkSize
	if limit > len(data) {
		limit = len(data)
	}
	adaptive := (!disableRawFallback || anchor == AnchorAuto) && maxChunkSize >= minAdaptiveChunkSz
	if !adaptive || limit-offset <= subWindowSize {
		return limit
	}

	firstCls := classifySubWindow(data[offset:offset+subWindowSize], !disableRawFallback)
	firstIsRaw := firstCls == "raw"
	activeBias := ""
	if firstCls == "ones" || firstCls == "zeros" {
		activeBias = firstCls
	}
	for pos := offset + subWindowSize; pos < limit; pos += subWindowSize {
		winEnd := pos + subWindowSize
		if winEnd > limit {
			winEnd = limit
		}
		if winEnd-pos < 256 {
			continue
		}
		cls := classifySubWindow(data[pos:winEnd], !disableRawFallback)
		if (cls == "raw") != firstIsRaw {
			return pos
		}
		if anchor == AnchorAuto && (cls == "ones" || cls == "zeros") {
			if activeBias == "" {
				activeBias = cls
			} else if cls != activeBias {
				return pos
			}
		}
	}
	return limit
}

func aggregateChunkMetrics(
	chunkMetrics []CompressionMetrics,
	inputBytes int,
	compressedBytes int,
	order BitOrder,
	chunkSize int,
	overheadSerializeSeconds float64,
) CompressionMetrics {
	entropyModes := make(map[string]struct{})
	anchorModes := make(map[string]struct{})
	var onesCount, intervalCount, uniqueIntervals, dictSize, tokenLen int
	maxBitWidth := 1
	anyZeroRLE := false
	var extractSec, tokenizeSec, serializeSec float64

	for _, m := range chunkMetrics {
		entropyModes[m.EntropyCoding] = struct{}{}
		anchorModes[m.Anchor] = struct{}{}
		onesCount += m.OnesCount
		intervalCount += m.IntervalCount
		uniqueIntervals += m.UniqueIntervals
		dictSize += m.DictionarySize
		tokenLen += m.TokenStreamLength
		if m.BitWidth > maxBitWidth {
			maxBitWidth = m.BitWidth
		}
		if m.ZeroRLE {
			anyZeroRLE = true
		}
		extractSec += m.ExtractSeconds
		tokenizeSec += m.TokenizeSeconds
		serializeSec += m.SerializeSeconds
	}

	entropy := "mixed"
	if len(entropyModes) == 1 {
		for k := range entropyModes {
			entropy = k
		}
	}
	anchor := "mixed"
	if len(anchorModes) == 1 {
		for k := range anchorModes {
			anchor = k
		}
	}

	ratio := 0.0
	if inputBytes > 0 {
		ratio = float64(compressedBytes) / float64(inputBytes)
	}

	return CompressionMetrics{
		InputBytes:        inputBytes,
		CompressedBytes:   compressedBytes,
		Ratio:             ratio,
		BitOrder:          order,
		Anchor:            anchor,
		Mode:              "chunked",
		ZeroRLE:           anyZeroRLE,
		EntropyCoding:     entropy,
		OnesCount:         onesCount,
		IntervalCount:     intervalCount,
		UniqueIntervals:   uniqueIntervals,
		DictionarySize:    dictSize,
		TokenStreamLength: tokenLen,
		BitWidth:          maxBitWidth,
		ExtractSeconds:    extractSec,
		TokenizeSeconds:   tokenizeSec,
		SerializeSeconds:  serializeSec + overheadSerializeSeconds,
		ChunkCount:        len(chunkMetrics),
		ChunkSize:         chunkSize,
	}
}

// CompressBytesWithStats compresses data according to opts and returns NNC1 bytes and telemetry.
func CompressBytesWithStats(data []byte, opts CompressOptions) ([]byte, CompressionMetrics, error) {
	if opts.BitOrder == "" {
		opts.BitOrder = BitOrderMSB
	}
	order, err := ValidateBitOrder(opts.BitOrder)
	if err != nil {
		return nil, CompressionMetrics{}, err
	}
	opts.BitOrder = order
	if opts.Anchor == "" {
		opts.Anchor = AnchorAuto
	}
	anchorMode, err := ValidateAnchorMode(opts.Anchor)
	if err != nil {
		return nil, CompressionMetrics{}, err
	}
	opts.Anchor = anchorMode
	if opts.MinPairCount == 0 {
		opts.MinPairCount = 3
	}

	var ws compressWorkspace
	if opts.ChunkSize <= 0 {
		payload, m, _, err := compressBlockWithOptionalDict(data, opts, nil, &ws)
		return payload, m, err
	}

	firstEnd := nextAdaptiveChunkEnd(data, 0, opts.ChunkSize, opts.DisableRawFallback, opts.Anchor)
	if firstEnd == len(data) {
		payload, m, _, err := compressBlockWithOptionalDict(data, opts, nil, &ws)
		return payload, m, err
	}

	t0 := time.Now()
	var outerFlags byte = FlagChunked
	if order == BitOrderLSB {
		outerFlags |= FlagLSB
	}
	var out []byte
	out = append(out, Magic...)
	out = append(out, outerFlags)
	ovSec := time.Since(t0).Seconds()

	var prevDict *chunkDictState
	var chunkMetrics []CompressionMetrics
	for offset := 0; offset < len(data); {
		end := nextAdaptiveChunkEnd(data, offset, opts.ChunkSize, opts.DisableRawFallback, opts.Anchor)
		chunkPayload, cm, nextDict, err := compressBlockWithOptionalDict(data[offset:end], opts, prevDict, &ws)
		if err != nil {
			return nil, CompressionMetrics{}, err
		}
		prevDict = nextDict
		tf := time.Now()
		out = binary.AppendUvarint(out, uint64(len(chunkPayload)))
		out = append(out, chunkPayload...)
		ovSec += time.Since(tf).Seconds()
		chunkMetrics = append(chunkMetrics, cm)
		offset = end
	}

	te := time.Now()
	out = append(out, 0x00)
	ovSec += time.Since(te).Seconds()

	return out, aggregateChunkMetrics(chunkMetrics, len(data), len(out), order, opts.ChunkSize, ovSec), nil
}

// CompressBytes compresses data into an NNC1 payload.
func CompressBytes(data []byte, opts CompressOptions) ([]byte, error) {
	payload, _, err := CompressBytesWithStats(data, opts)
	return payload, err
}

func readAdaptiveChunkFromStream(
	inF *os.File,
	carry []byte,
	maxChunkSize int,
	disableRawFallback bool,
	anchor AnchorMode,
) (chunk []byte, nextCarry []byte, err error) {
	adaptive := (!disableRawFallback || anchor == AnchorAuto) && maxChunkSize >= minAdaptiveChunkSz
	if !adaptive {
		buf := make([]byte, maxChunkSize)
		n, rerr := io.ReadFull(inF, buf)
		if rerr != nil && rerr != io.EOF && rerr != io.ErrUnexpectedEOF {
			return nil, nil, rerr
		}
		return buf[:n], nil, nil
	}

	chunkBuf := make([]byte, 0, maxChunkSize)
	var firstIsRaw bool
	var activeBias string
	hasFirst := false

	consumeWindow := func(win []byte) (flushed bool) {
		cls := classifySubWindow(win, !disableRawFallback)
		if !hasFirst {
			firstIsRaw = cls == "raw"
			if cls == "ones" || cls == "zeros" {
				activeBias = cls
			}
			hasFirst = true
			chunkBuf = append(chunkBuf, win...)
			return false
		}
		if len(win) >= 256 {
			if (cls == "raw") != firstIsRaw {
				return true
			}
			if anchor == AnchorAuto && (cls == "ones" || cls == "zeros") {
				if activeBias == "" {
					activeBias = cls
				} else if cls != activeBias {
					return true
				}
			}
		}
		chunkBuf = append(chunkBuf, win...)
		return false
	}

	if len(carry) > 0 {
		if consumeWindow(carry) {
			return nil, carry, nil
		}
	}

	winBuf := make([]byte, subWindowSize)
	for len(chunkBuf) < maxChunkSize {
		toRead := subWindowSize
		if len(chunkBuf)+toRead > maxChunkSize {
			toRead = maxChunkSize - len(chunkBuf)
		}
		n, rerr := io.ReadFull(inF, winBuf[:toRead])
		if rerr != nil && rerr != io.EOF && rerr != io.ErrUnexpectedEOF {
			return nil, nil, rerr
		}
		if n == 0 {
			break
		}
		if consumeWindow(winBuf[:n]) {
			flipped := make([]byte, n)
			copy(flipped, winBuf[:n])
			return chunkBuf, flipped, nil
		}
		if rerr == io.EOF || rerr == io.ErrUnexpectedEOF {
			break
		}
	}
	return chunkBuf, nil, nil
}

// CompressFile stream-compresses inputPath to outputPath using bounded O(ChunkSize) memory.
func CompressFile(inputPath string, outputPath string, opts CompressOptions) (CompressionMetrics, error) {
	if opts.BitOrder == "" {
		opts.BitOrder = BitOrderMSB
	}
	order, err := ValidateBitOrder(opts.BitOrder)
	if err != nil {
		return CompressionMetrics{}, err
	}
	opts.BitOrder = order
	if opts.Anchor == "" {
		opts.Anchor = AnchorAuto
	}
	anchorMode, err := ValidateAnchorMode(opts.Anchor)
	if err != nil {
		return CompressionMetrics{}, err
	}
	opts.Anchor = anchorMode
	if opts.MinPairCount == 0 {
		opts.MinPairCount = 3
	}

	var ws compressWorkspace
	if opts.ChunkSize <= 0 {
		data, err := os.ReadFile(inputPath)
		if err != nil {
			return CompressionMetrics{}, err
		}
		payload, metrics, _, err := compressBlockWithOptionalDict(data, opts, nil, &ws)
		if err != nil {
			return CompressionMetrics{}, err
		}
		if err := os.WriteFile(outputPath, payload, 0o644); err != nil {
			return CompressionMetrics{}, err
		}
		return metrics, nil
	}

	inF, err := os.Open(inputPath)
	if err != nil {
		return CompressionMetrics{}, err
	}
	defer inF.Close()

	firstChunk, carry, err := readAdaptiveChunkFromStream(inF, nil, opts.ChunkSize, opts.DisableRawFallback, opts.Anchor)
	if err != nil {
		return CompressionMetrics{}, err
	}
	var secondChunk []byte
	if len(carry) > 0 || len(firstChunk) > 0 {
		secondChunk, carry, err = readAdaptiveChunkFromStream(inF, carry, opts.ChunkSize, opts.DisableRawFallback, opts.Anchor)
		if err != nil {
			return CompressionMetrics{}, err
		}
	}

	if len(secondChunk) == 0 {
		payload, metrics, _, err := compressBlockWithOptionalDict(firstChunk, opts, nil, &ws)
		if err != nil {
			return CompressionMetrics{}, err
		}
		if err := os.WriteFile(outputPath, payload, 0o644); err != nil {
			return CompressionMetrics{}, err
		}
		return metrics, nil
	}

	outF, err := os.Create(outputPath)
	if err != nil {
		return CompressionMetrics{}, err
	}
	defer func() {
		if outF != nil {
			outF.Close()
		}
	}()

	bw := bufio.NewWriter(outF)
	t0 := time.Now()
	var outerFlags byte = FlagChunked
	if order == BitOrderLSB {
		outerFlags |= FlagLSB
	}
	if _, err := bw.WriteString(Magic); err != nil {
		return CompressionMetrics{}, err
	}
	if err := bw.WriteByte(outerFlags); err != nil {
		return CompressionMetrics{}, err
	}
	ovSec := time.Since(t0).Seconds()
	totalCompressed := 5
	totalInput := 0

	var prevDict *chunkDictState
	var chunkMetrics []CompressionMetrics
	pending := firstChunk
	nextChunk := secondChunk

	for len(pending) > 0 {
		totalInput += len(pending)
		chunkPayload, cm, nextDict, err := compressBlockWithOptionalDict(pending, opts, prevDict, &ws)
		if err != nil {
			return CompressionMetrics{}, err
		}
		prevDict = nextDict

		tf := time.Now()
		lenBytes := binary.AppendUvarint(nil, uint64(len(chunkPayload)))
		if _, err := bw.Write(lenBytes); err != nil {
			return CompressionMetrics{}, err
		}
		if _, err := bw.Write(chunkPayload); err != nil {
			return CompressionMetrics{}, err
		}
		totalCompressed += len(lenBytes) + len(chunkPayload)
		ovSec += time.Since(tf).Seconds()
		chunkMetrics = append(chunkMetrics, cm)

		pending = nextChunk
		if len(pending) > 0 {
			nextChunk, carry, err = readAdaptiveChunkFromStream(inF, carry, opts.ChunkSize, opts.DisableRawFallback, opts.Anchor)
			if err != nil {
				return CompressionMetrics{}, err
			}
		} else {
			nextChunk = nil
		}
	}

	te := time.Now()
	if err := bw.WriteByte(0x00); err != nil {
		return CompressionMetrics{}, err
	}
	if err := bw.Flush(); err != nil {
		return CompressionMetrics{}, err
	}
	totalCompressed++
	ovSec += time.Since(te).Seconds()

	if err := outF.Close(); err != nil {
		outF = nil
		return CompressionMetrics{}, err
	}
	outF = nil

	return aggregateChunkMetrics(chunkMetrics, totalInput, totalCompressed, order, opts.ChunkSize, ovSec), nil
}

type decodedDictState struct {
	baseIntervals  []int
	pairDictionary []PairEntry
}

type parsedBlock struct {
	order         BitOrder
	flags         byte
	mode          string
	zeroRLE       bool
	zeroAnchor    bool
	reusedDict    bool
	entropyCoding string
	onesCount     int
	tok           TokenizationResult
	bitWidth      int
	rawBytes      []byte
}

func parseSingleBlockPayload(payload []byte, prevDict *decodedDictState) (parsedBlock, *decodedDictState, error) {
	if len(payload) < 5 {
		return parsedBlock{}, prevDict, errors.New("payload too short to be a valid NNC1 container")
	}
	if string(payload[:4]) != Magic {
		return parsedBlock{}, prevDict, fmt.Errorf("invalid magic header %q; expected %q", payload[:4], Magic)
	}

	flags := payload[4]
	if flags&FlagReservedMask != 0 {
		return parsedBlock{}, prevDict, fmt.Errorf("unsupported reserved flag bits in flags=0x%02x", flags)
	}
	if flags&FlagChunked != 0 {
		return parsedBlock{}, prevDict, errors.New("nested chunked container is not allowed inside a chunk")
	}
	order := BitOrderMSB
	if flags&FlagLSB != 0 {
		order = BitOrderLSB
	}

	if flags&FlagRaw != 0 {
		if flags&(FlagHuffman|FlagZeroRLE|FlagReuseDict|FlagZeroAnchor) != 0 {
			return parsedBlock{}, prevDict, fmt.Errorf("invalid raw container flags=0x%02x", flags)
		}
		rawBytes := payload[5:]
		return parsedBlock{
			order:         order,
			flags:         flags,
			mode:          "raw",
			entropyCoding: "raw",
			onesCount:     CountOnes(rawBytes),
			bitWidth:      8,
			rawBytes:      rawBytes,
		}, prevDict, nil
	}

	zeroRLE := flags&FlagZeroRLE != 0
	useHuffman := flags&FlagHuffman != 0
	reusedDict := flags&FlagReuseDict != 0
	zeroAnchor := flags&FlagZeroAnchor != 0
	entropyMode := "fixed"
	if useHuffman {
		entropyMode = "huffman"
	}

	offset := 5
	onesCount, offset, err := decodeVarintInt(payload, offset)
	if err != nil {
		return parsedBlock{}, prevDict, err
	}

	var baseIntervals []int
	var pairDict []PairEntry
	nextDict := prevDict

	if reusedDict {
		if prevDict == nil {
			return parsedBlock{}, prevDict, errors.New("FLAG_REUSE_DICT set without a preceding chunk dictionary")
		}
		baseIntervals = prevDict.baseIntervals
		pairDict = prevDict.pairDictionary
	} else {
		uSize, nextOff, err := decodeVarintInt(payload, offset)
		if err != nil {
			return parsedBlock{}, prevDict, err
		}
		offset = nextOff
		if uSize < 1 {
			return parsedBlock{}, prevDict, errors.New("NNC1 container must contain at least 1 base interval")
		}

		baseIntervals = make([]int, uSize)
		for i := 0; i < uSize; i++ {
			val, noff, err := decodeVarintInt(payload, offset)
			if err != nil {
				return parsedBlock{}, prevDict, err
			}
			baseIntervals[i] = val
			offset = noff
		}

		dSize, nextOff, err := decodeVarintInt(payload, offset)
		if err != nil {
			return parsedBlock{}, prevDict, err
		}
		offset = nextOff
		pairDict = make([]PairEntry, dSize)
		for idx := 0; idx < dSize; idx++ {
			left, noff1, err := decodeVarintInt(payload, offset)
			if err != nil {
				return parsedBlock{}, prevDict, err
			}
			right, noff2, err := decodeVarintInt(payload, noff1)
			if err != nil {
				return parsedBlock{}, prevDict, err
			}
			limit := uSize + idx
			if left >= limit || right >= limit {
				return parsedBlock{}, prevDict, fmt.Errorf("dictionary entry %d (%d, %d) out of acyclic range < %d", idx, left, right, limit)
			}
			pairDict[idx] = PairEntry{Left: left, Right: right}
			offset = noff2
		}
		nextDict = &decodedDictState{
			baseIntervals:  baseIntervals,
			pairDictionary: pairDict,
		}
	}

	tokenLen, offset, err := decodeVarintInt(payload, offset)
	if err != nil {
		return parsedBlock{}, prevDict, err
	}
	vocabSize := len(baseIntervals) + len(pairDict)
	bitWidth := 1
	if vocabSize > 1 {
		bitWidth = bits.Len(uint(vocabSize - 1))
	}

	var tokenStream []int
	if useHuffman {
		tokenStream, offset, err = DecodeHuffman(payload, offset, tokenLen, vocabSize)
	} else {
		tokenStream, offset, err = unpackTokens(payload, offset, tokenLen, bitWidth, vocabSize)
	}
	if err != nil {
		return parsedBlock{}, prevDict, err
	}

	if offset != len(payload) {
		return parsedBlock{}, prevDict, fmt.Errorf("unexpected trailing bytes in NNC1 payload: %d bytes left", len(payload)-offset)
	}

	return parsedBlock{
		order:         order,
		flags:         flags,
		mode:          "nnc",
		zeroRLE:       zeroRLE,
		zeroAnchor:    zeroAnchor,
		reusedDict:    reusedDict,
		entropyCoding: entropyMode,
		onesCount:     onesCount,
		tok: TokenizationResult{
			BaseIntervals:  baseIntervals,
			PairDictionary: pairDict,
			TokenStream:    tokenStream,
		},
		bitWidth: bitWidth,
	}, nextDict, nil
}

func decompressSingleBlock(payload []byte, prevDict *decodedDictState) ([]byte, *decodedDictState, error) {
	blk, nextDict, err := parseSingleBlockPayload(payload, prevDict)
	if err != nil {
		return nil, prevDict, err
	}
	if blk.mode == "raw" {
		out := make([]byte, len(blk.rawBytes))
		copy(out, blk.rawBytes)
		return out, nextDict, nil
	}

	seq, err := ExpandTokens(blk.tok.TokenStream, blk.tok.PairDictionary, blk.tok.BaseIntervals)
	if err != nil {
		return nil, prevDict, err
	}
	intervals := seq
	if blk.zeroRLE {
		intervals, err = DecodeZeroRLE(seq)
		if err != nil {
			return nil, prevDict, err
		}
	}
	res, err := ReconstructBytes(blk.onesCount, intervals, blk.order)
	if err != nil {
		return nil, prevDict, err
	}
	if blk.zeroAnchor {
		invertBytesInPlace(res)
	}
	return res, nextDict, nil
}

func validateOuterChunkedHeader(magic []byte, flags byte) (BitOrder, error) {
	if string(magic) != Magic {
		return "", fmt.Errorf("invalid magic header %q; expected %q", magic, Magic)
	}
	if flags&FlagReservedMask != 0 {
		return "", fmt.Errorf("unsupported reserved flag bits in flags=0x%02x", flags)
	}
	if flags&(FlagRaw|FlagHuffman|FlagZeroRLE|FlagReuseDict|FlagZeroAnchor) != 0 {
		return "", fmt.Errorf("invalid chunked container flags=0x%02x", flags)
	}
	if flags&FlagLSB != 0 {
		return BitOrderLSB, nil
	}
	return BitOrderMSB, nil
}

func iterChunkPayloads(payload []byte) ([][]byte, error) {
	if len(payload) < 6 {
		return nil, errors.New("truncated chunked NNC1 container")
	}
	if _, err := validateOuterChunkedHeader(payload[:4], payload[4]); err != nil {
		return nil, err
	}

	offset := 5
	var chunks [][]byte
	for {
		chunkLen, nextOff, err := decodeVarintInt(payload, offset)
		if err != nil {
			return nil, err
		}
		offset = nextOff
		if chunkLen == 0 {
			break
		}
		if chunkLen < 5 || offset+chunkLen > len(payload) {
			return nil, fmt.Errorf("invalid or truncated chunk length %d at offset %d", chunkLen, offset)
		}
		chunks = append(chunks, payload[offset:offset+chunkLen])
		offset += chunkLen
	}

	if len(chunks) == 0 {
		return nil, errors.New("chunked NNC1 container contains zero chunks")
	}
	if offset != len(payload) {
		return nil, fmt.Errorf("unexpected trailing bytes after chunk terminator: %d", len(payload)-offset)
	}
	return chunks, nil
}

// DecompressBytes decodes a single-block or chunked NNC1 container.
func DecompressBytes(payload []byte) ([]byte, error) {
	if len(payload) < 5 {
		return nil, errors.New("payload too short to be a valid NNC1 container")
	}
	if string(payload[:4]) != Magic {
		return nil, fmt.Errorf("invalid magic header %q; expected %q", payload[:4], Magic)
	}
	if payload[4]&FlagChunked == 0 {
		out, _, err := decompressSingleBlock(payload, nil)
		return out, err
	}

	chunks, err := iterChunkPayloads(payload)
	if err != nil {
		return nil, err
	}
	var out bytes.Buffer
	var prevDict *decodedDictState
	for _, cp := range chunks {
		part, nextDict, err := decompressSingleBlock(cp, prevDict)
		if err != nil {
			return nil, err
		}
		prevDict = nextDict
		out.Write(part)
	}
	return out.Bytes(), nil
}

// DecompressFile stream-decompresses inputPath to outputPath in bounded memory.
func DecompressFile(inputPath string, outputPath string) (int, error) {
	inF, err := os.Open(inputPath)
	if err != nil {
		return 0, err
	}
	defer inF.Close()

	var header [5]byte
	if _, err := io.ReadFull(inF, header[:]); err != nil {
		return 0, errors.New("payload too short to be a valid NNC1 container")
	}
	if string(header[:4]) != Magic {
		return 0, fmt.Errorf("invalid magic header %q; expected %q", header[:4], Magic)
	}

	flags := header[4]
	if flags&FlagChunked == 0 {
		rest, err := io.ReadAll(inF)
		if err != nil {
			return 0, err
		}
		full := make([]byte, 5+len(rest))
		copy(full[:5], header[:])
		copy(full[5:], rest)
		restored, _, err := decompressSingleBlock(full, nil)
		if err != nil {
			return 0, err
		}
		if err := os.WriteFile(outputPath, restored, 0o644); err != nil {
			return 0, err
		}
		return len(restored), nil
	}

	if _, err := validateOuterChunkedHeader(header[:4], flags); err != nil {
		return 0, err
	}

	outF, err := os.Create(outputPath)
	if err != nil {
		return 0, err
	}
	defer func() {
		if outF != nil {
			outF.Close()
		}
	}()

	br := bufio.NewReader(inF)
	bw := bufio.NewWriter(outF)
	totalWritten := 0
	sawChunk := false
	var prevDict *decodedDictState

	for {
		chunkLen64, err := binary.ReadUvarint(br)
		if err != nil {
			return 0, fmt.Errorf("unexpected error reading chunk length: %w", err)
		}
		if chunkLen64 == 0 {
			break
		}
		if chunkLen64 < 5 || chunkLen64 > uint64(math.MaxInt) {
			return 0, fmt.Errorf("invalid chunk length %d", chunkLen64)
		}
		chunkBuf := make([]byte, int(chunkLen64))
		if _, err := io.ReadFull(br, chunkBuf); err != nil {
			return 0, fmt.Errorf("truncated chunk payload: %w", err)
		}
		restoredChunk, nextDict, err := decompressSingleBlock(chunkBuf, prevDict)
		if err != nil {
			return 0, err
		}
		prevDict = nextDict
		if _, err := bw.Write(restoredChunk); err != nil {
			return 0, err
		}
		totalWritten += len(restoredChunk)
		sawChunk = true
	}

	if !sawChunk {
		return 0, errors.New("chunked NNC1 container contains zero chunks")
	}
	if _, err := br.ReadByte(); err == nil {
		return 0, errors.New("unexpected trailing bytes after chunk terminator")
	} else if !errors.Is(err, io.EOF) {
		return 0, err
	}

	if err := bw.Flush(); err != nil {
		return 0, err
	}
	if err := outF.Close(); err != nil {
		outF = nil
		return 0, err
	}
	outF = nil
	return totalWritten, nil
}

func inspectSingleBlock(payload []byte, prevDict *decodedDictState, includeIntervals bool) (InspectReport, *decodedDictState, error) {
	blk, nextDict, err := parseSingleBlockPayload(payload, prevDict)
	if err != nil {
		return InspectReport{}, prevDict, err
	}
	compressedBytes := len(payload)

	if blk.mode == "raw" {
		reconstructed := len(blk.rawBytes)
		ratio := 0.0
		if reconstructed > 0 {
			ratio = float64(compressedBytes) / float64(reconstructed)
		}
		var intervals []int
		if includeIntervals {
			_, intervals, err = ExtractOnesAndIntervals(blk.rawBytes, blk.order)
			if err != nil {
				return InspectReport{}, prevDict, err
			}
		}
		return InspectReport{
			BitOrder:           blk.order,
			Flags:              blk.flags,
			Anchor:             "raw",
			Mode:               "raw",
			EntropyCoding:      "raw",
			OnesCount:          blk.onesCount,
			BitWidth:           8,
			CompressedBytes:    compressedBytes,
			ReconstructedBytes: reconstructed,
			Ratio:              ratio,
			Intervals:          intervals,
			ChunkCount:         1,
		}, nextDict, nil
	}

	seq, err := ExpandTokens(blk.tok.TokenStream, blk.tok.PairDictionary, blk.tok.BaseIntervals)
	if err != nil {
		return InspectReport{}, prevDict, err
	}
	intervals := seq
	if blk.zeroRLE {
		intervals, err = DecodeZeroRLE(seq)
		if err != nil {
			return InspectReport{}, prevDict, err
		}
	}
	if len(intervals) != blk.onesCount+1 {
		return InspectReport{}, prevDict, fmt.Errorf("decoded %d intervals, expected %d", len(intervals), blk.onesCount+1)
	}
	totalBits := blk.onesCount
	for _, z := range intervals {
		totalBits += z
	}
	if totalBits%8 != 0 {
		return InspectReport{}, prevDict, fmt.Errorf("decoded total bit length %d is not byte-aligned", totalBits)
	}

	reconstructed := totalBits / 8
	ratio := 0.0
	if reconstructed > 0 {
		ratio = float64(compressedBytes) / float64(reconstructed)
	}
	origOnes := blk.onesCount
	anchorTag := "ones"
	if blk.zeroAnchor {
		origOnes = totalBits - blk.onesCount
		anchorTag = "zeros"
	}

	var keptIntervals []int
	if includeIntervals {
		if blk.zeroAnchor {
			recBytes, err := ReconstructBytes(blk.onesCount, intervals, blk.order)
			if err != nil {
				return InspectReport{}, prevDict, err
			}
			invertBytesInPlace(recBytes)
			_, keptIntervals, err = ExtractOnesAndIntervals(recBytes, blk.order)
			if err != nil {
				return InspectReport{}, prevDict, err
			}
		} else {
			keptIntervals = intervals
		}
	}

	uCount := len(blk.tok.BaseIntervals)
	dCount := len(blk.tok.PairDictionary)
	var repBase []int
	var repDict []PairEntry
	if blk.reusedDict {
		uCount = 0
		dCount = 0
	} else {
		repBase = blk.tok.BaseIntervals
		repDict = blk.tok.PairDictionary
	}

	return InspectReport{
		BitOrder:           blk.order,
		Flags:              blk.flags,
		Anchor:             anchorTag,
		Mode:               "nnc",
		ZeroRLE:            blk.zeroRLE,
		ReusedDict:         blk.reusedDict,
		EntropyCoding:      blk.entropyCoding,
		OnesCount:          origOnes,
		UniqueIntervals:    uCount,
		DictionarySize:     dCount,
		TokenStreamLength:  len(blk.tok.TokenStream),
		BitWidth:           blk.bitWidth,
		CompressedBytes:    compressedBytes,
		ReconstructedBytes: reconstructed,
		Ratio:              ratio,
		BaseIntervals:      repBase,
		PairDictionary:     repDict,
		Intervals:          keptIntervals,
		ChunkCount:         1,
	}, nextDict, nil
}

// InspectNNC parses and validates a single-block or chunked NNC1 container.
func InspectNNC(payload []byte, includeIntervals bool) (InspectReport, error) {
	if len(payload) < 5 {
		return InspectReport{}, errors.New("payload too short to be a valid NNC1 container")
	}
	if string(payload[:4]) != Magic {
		return InspectReport{}, fmt.Errorf("invalid magic header %q; expected %q", payload[:4], Magic)
	}
	flags := payload[4]
	if flags&FlagChunked == 0 {
		rep, _, err := inspectSingleBlock(payload, nil, includeIntervals)
		return rep, err
	}

	order, err := validateOuterChunkedHeader(payload[:4], flags)
	if err != nil {
		return InspectReport{}, err
	}
	chunkPayloads, err := iterChunkPayloads(payload)
	if err != nil {
		return InspectReport{}, err
	}

	summaries := make([]ChunkSummary, 0, len(chunkPayloads))
	var allIntervals []int
	var totalOnes, totalReconstructed, totalUnique, totalDict, totalTokens int
	maxBitWidth := 1
	anyZeroRLE := false
	anyReusedDict := false
	entropyModes := make(map[string]struct{})
	anchorModes := make(map[string]struct{})
	var prevDict *decodedDictState

	for idx, cp := range chunkPayloads {
		sub, nextDict, err := inspectSingleBlock(cp, prevDict, includeIntervals)
		if err != nil {
			return InspectReport{}, err
		}
		prevDict = nextDict
		summaries = append(summaries, ChunkSummary{
			Index:              idx,
			Mode:               sub.Mode,
			BitOrder:           sub.BitOrder,
			Anchor:             sub.Anchor,
			ZeroRLE:            sub.ZeroRLE,
			ReusedDict:         sub.ReusedDict,
			EntropyCoding:      sub.EntropyCoding,
			OnesCount:          sub.OnesCount,
			CompressedBytes:    sub.CompressedBytes,
			ReconstructedBytes: sub.ReconstructedBytes,
			UniqueIntervals:    sub.UniqueIntervals,
			DictionarySize:     sub.DictionarySize,
			TokenStreamLength:  sub.TokenStreamLength,
			BitWidth:           sub.BitWidth,
		})
		totalOnes += sub.OnesCount
		totalReconstructed += sub.ReconstructedBytes
		totalUnique += sub.UniqueIntervals
		totalDict += sub.DictionarySize
		totalTokens += sub.TokenStreamLength
		if sub.BitWidth > maxBitWidth {
			maxBitWidth = sub.BitWidth
		}
		if sub.ZeroRLE {
			anyZeroRLE = true
		}
		if sub.ReusedDict {
			anyReusedDict = true
		}
		entropyModes[sub.EntropyCoding] = struct{}{}
		anchorModes[sub.Anchor] = struct{}{}

		if includeIntervals {
			if len(allIntervals) == 0 {
				allIntervals = append(allIntervals, sub.Intervals...)
			} else {
				allIntervals[len(allIntervals)-1] += sub.Intervals[0]
				allIntervals = append(allIntervals, sub.Intervals[1:]...)
			}
		}
	}

	entropy := "mixed"
	if len(entropyModes) == 1 {
		for k := range entropyModes {
			entropy = k
		}
	}
	anchor := "mixed"
	if len(anchorModes) == 1 {
		for k := range anchorModes {
			anchor = k
		}
	}
	ratio := 0.0
	if totalReconstructed > 0 {
		ratio = float64(len(payload)) / float64(totalReconstructed)
	}

	return InspectReport{
		BitOrder:           order,
		Flags:              flags,
		Anchor:             anchor,
		Mode:               "chunked",
		ZeroRLE:            anyZeroRLE,
		ReusedDict:         anyReusedDict,
		EntropyCoding:      entropy,
		OnesCount:          totalOnes,
		UniqueIntervals:    totalUnique,
		DictionarySize:     totalDict,
		TokenStreamLength:  totalTokens,
		BitWidth:           maxBitWidth,
		CompressedBytes:    len(payload),
		ReconstructedBytes: totalReconstructed,
		Ratio:              ratio,
		Intervals:          allIntervals,
		ChunkCount:         len(summaries),
		Chunks:             summaries,
	}, nil
}
