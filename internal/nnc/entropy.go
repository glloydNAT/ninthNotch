package nnc

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math/bits"
	"slices"
)

const (
	huffModeSingle = 0x00
	huffModeDense  = 0x01
	huffModeSparse = 0x02
	huffFastBits   = 11
)

type huffTreeNode struct {
	freq  int
	uid   int
	sym   int32
	left  int32
	right int32
}

type huffCode struct {
	code  uint64
	width int
}

type bitWriter struct {
	out  []byte
	acc  uint64
	bits int
}

func (w *bitWriter) write(val uint64, width int) {
	if width == 0 {
		return
	}
	w.acc = (w.acc << width) | val
	w.bits += width
	for w.bits >= 8 {
		w.bits -= 8
		w.out = append(w.out, byte((w.acc>>w.bits)&0xFF))
		w.acc &= (uint64(1) << w.bits) - 1
	}
}

func (w *bitWriter) finish() []byte {
	if w.bits > 0 {
		w.out = append(w.out, byte((w.acc<<(8-w.bits))&0xFF))
		w.acc = 0
		w.bits = 0
	}
	return w.out
}

func computeHuffmanLengths(counts []int, activeCount int) []int {
	nodes := make([]huffTreeNode, 0, activeCount*2)
	heapIdx := make([]int32, 0, activeCount)
	uid := 0
	for sym, cnt := range counts {
		if cnt > 0 {
			nid := int32(len(nodes))
			nodes = append(nodes, huffTreeNode{freq: cnt, uid: uid, sym: int32(sym), left: -1, right: -1})
			heapIdx = append(heapIdx, nid)
			uid++
		}
	}

	less := func(a, b int) bool {
		na := nodes[heapIdx[a]]
		nb := nodes[heapIdx[b]]
		if na.freq != nb.freq {
			return na.freq < nb.freq
		}
		return na.uid < nb.uid
	}
	siftDown := func(i, n int) {
		for {
			left := (i << 1) + 1
			if left >= n {
				break
			}
			best := left
			if right := left + 1; right < n && less(right, left) {
				best = right
			}
			if !less(best, i) {
				break
			}
			heapIdx[i], heapIdx[best] = heapIdx[best], heapIdx[i]
			i = best
		}
	}
	siftUp := func(i int) {
		for i > 0 {
			parent := (i - 1) >> 1
			if !less(i, parent) {
				break
			}
			heapIdx[i], heapIdx[parent] = heapIdx[parent], heapIdx[i]
			i = parent
		}
	}
	pop := func() int32 {
		n := len(heapIdx) - 1
		top := heapIdx[0]
		if n > 0 {
			heapIdx[0] = heapIdx[n]
		}
		heapIdx = heapIdx[:n]
		if n > 1 {
			siftDown(0, n)
		}
		return top
	}

	for i := len(heapIdx)/2 - 1; i >= 0; i-- {
		siftDown(i, len(heapIdx))
	}

	for len(heapIdx) > 1 {
		n1 := pop()
		n2 := pop()
		parentID := int32(len(nodes))
		nodes = append(nodes, huffTreeNode{
			freq:  nodes[n1].freq + nodes[n2].freq,
			uid:   uid,
			sym:   -1,
			left:  n1,
			right: n2,
		})
		uid++
		heapIdx = append(heapIdx, parentID)
		siftUp(len(heapIdx) - 1)
	}

	root := pop()
	type stackItem struct {
		nodeID int32
		depth  int
	}
	lengths := make([]int, len(counts))
	stack := make([]stackItem, 1, 64)
	stack[0] = stackItem{nodeID: root, depth: 0}
	for len(stack) > 0 {
		cur := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		nd := nodes[cur.nodeID]
		if nd.left == -1 && nd.right == -1 {
			lengths[nd.sym] = cur.depth
		} else {
			if nd.right != -1 {
				stack = append(stack, stackItem{nodeID: nd.right, depth: cur.depth + 1})
			}
			if nd.left != -1 {
				stack = append(stack, stackItem{nodeID: nd.left, depth: cur.depth + 1})
			}
		}
	}
	return lengths
}

func buildCanonicalCodes(lengths []int, activeCount int) []huffCode {
	type symLen struct {
		sym int
		len int
	}
	ordered := make([]symLen, 0, activeCount)
	for sym, l := range lengths {
		if l > 0 {
			ordered = append(ordered, symLen{sym: sym, len: l})
		}
	}
	slices.SortFunc(ordered, func(a, b symLen) int {
		if a.len != b.len {
			return a.len - b.len
		}
		return a.sym - b.sym
	})

	codes := make([]huffCode, len(lengths))
	var code uint64
	prevLen := 0
	for _, item := range ordered {
		code <<= (item.len - prevLen)
		codes[item.sym] = huffCode{code: code, width: item.len}
		code++
		prevLen = item.len
	}
	return codes
}

// EncodeHuffman encodes tokens (values in 0..vocabSize-1) using Canonical Huffman.
func EncodeHuffman(tokens []int, vocabSize int) ([]byte, error) {
	if len(tokens) == 0 {
		return []byte{}, nil
	}
	if vocabSize < 1 {
		return nil, fmt.Errorf("vocab_size must be >= 1, got %d", vocabSize)
	}

	counts := make([]int, vocabSize)
	activeCount := 0
	onlySym := 0
	for _, sym := range tokens {
		if sym < 0 || sym >= vocabSize {
			return nil, fmt.Errorf("token symbol %d out of vocab_size %d", sym, vocabSize)
		}
		if counts[sym] == 0 {
			activeCount++
			onlySym = sym
		}
		counts[sym]++
	}
	if activeCount == 1 {
		out := []byte{huffModeSingle}
		out = binary.AppendUvarint(out, uint64(onlySym))
		return out, nil
	}

	lengths := computeHuffmanLengths(counts, activeCount)
	codes := buildCanonicalCodes(lengths, activeCount)
	maxLen := 0
	for _, l := range lengths {
		if l > maxLen {
			maxLen = l
		}
	}
	if maxLen > 62 {
		return nil, fmt.Errorf("huffman code length %d exceeds 62-bit limit", maxLen)
	}

	lenBits := bits.Len(uint(maxLen))
	if lenBits < 1 {
		lenBits = 1
	}
	symBits := 1
	if vocabSize > 1 {
		symBits = bits.Len(uint(vocabSize - 1))
	}

	denseBits := vocabSize * lenBits
	sparseBits := 8 + activeCount*(symBits+lenBits)

	tableBytesEst := (denseBits + 7) / 8
	if sparseBits < denseBits {
		tableBytesEst = 4 + (activeCount*(symBits+lenBits)+7)/8
	}
	out := make([]byte, 0, 4+tableBytesEst+len(tokens))
	var bw bitWriter
	bw.out = out
	if denseBits <= sparseBits {
		bw.out = append(bw.out, huffModeDense, byte(maxLen))
		for sym := 0; sym < vocabSize; sym++ {
			bw.write(uint64(lengths[sym]), lenBits)
		}
	} else {
		bw.out = append(bw.out, huffModeSparse, byte(maxLen))
		bw.out = binary.AppendUvarint(bw.out, uint64(activeCount))
		for sym, l := range lengths {
			if l > 0 {
				bw.write(uint64(sym), symBits)
				bw.write(uint64(l), lenBits)
			}
		}
	}
	bw.finish()

	for _, sym := range tokens {
		c := codes[sym]
		bw.write(c.code, c.width)
	}
	return bw.finish(), nil
}

// DecodeHuffman decodes tokenCount Canonical Huffman symbols from buf starting at offset.
func DecodeHuffman(buf []byte, offset int, tokenCount int, vocabSize int) ([]int, int, error) {
	if tokenCount == 0 {
		return []int{}, offset, nil
	}
	if offset >= len(buf) {
		return nil, 0, errors.New("truncated huffman stream")
	}

	mode := buf[offset]
	offset++

	if mode == huffModeSingle {
		val, n := binary.Uvarint(buf[offset:])
		if n <= 0 {
			return nil, 0, errors.New("truncated or overflowed varint in huffman single-symbol header")
		}
		offset += n
		if val >= uint64(vocabSize) {
			return nil, 0, fmt.Errorf("huffman single symbol %d exceeds vocab_size %d", val, vocabSize)
		}
		tokens := make([]int, tokenCount)
		onlySym := int(val)
		for i := range tokens {
			tokens[i] = onlySym
		}
		return tokens, offset, nil
	}

	if mode != huffModeDense && mode != huffModeSparse {
		return nil, 0, fmt.Errorf("unsupported huffman mode 0x%02x", mode)
	}
	if offset >= len(buf) {
		return nil, 0, errors.New("truncated huffman max_len byte")
	}
	maxLen := int(buf[offset])
	offset++
	if maxLen < 1 || maxLen > 62 {
		return nil, 0, fmt.Errorf("invalid huffman max_len %d", maxLen)
	}

	lenBits := bits.Len(uint(maxLen))
	if lenBits < 1 {
		lenBits = 1
	}
	symBits := 1
	if vocabSize > 1 {
		symBits = bits.Len(uint(vocabSize - 1))
	}
	lengths := make([]int, vocabSize)
	activeSeen := 0

	if mode == huffModeDense {
		tableBytes := (vocabSize*lenBits + 7) / 8
		if offset+tableBytes > len(buf) {
			return nil, 0, errors.New("truncated dense huffman length table")
		}
		var acc uint64
		accBits := 0
		pos := offset
		mask := (uint64(1) << lenBits) - 1
		for sym := 0; sym < vocabSize; sym++ {
			for accBits < lenBits {
				acc = (acc << 8) | uint64(buf[pos])
				pos++
				accBits += 8
			}
			accBits -= lenBits
			bitLen := int((acc >> accBits) & mask)
			acc &= (uint64(1) << accBits) - 1
			if bitLen > maxLen {
				return nil, 0, fmt.Errorf("huffman length %d exceeds max_len %d", bitLen, maxLen)
			}
			if bitLen > 0 {
				lengths[sym] = bitLen
				activeSeen++
			}
		}
		offset += tableBytes
	} else {
		acVal, n := binary.Uvarint(buf[offset:])
		if n <= 0 {
			return nil, 0, errors.New("truncated or overflowed sparse huffman active_count")
		}
		offset += n
		if acVal < 2 || acVal > uint64(vocabSize) {
			return nil, 0, fmt.Errorf("invalid sparse huffman active_count %d", acVal)
		}
		activeCount := int(acVal)
		entryBits := symBits + lenBits
		tableBytes := (activeCount*entryBits + 7) / 8
		if offset+tableBytes > len(buf) {
			return nil, 0, errors.New("truncated sparse huffman length table")
		}
		var acc uint64
		accBits := 0
		pos := offset
		symMask := (uint64(1) << symBits) - 1
		lenMask := (uint64(1) << lenBits) - 1
		for i := 0; i < activeCount; i++ {
			for accBits < entryBits {
				acc = (acc << 8) | uint64(buf[pos])
				pos++
				accBits += 8
			}
			accBits -= symBits
			sym := int((acc >> accBits) & symMask)
			acc &= (uint64(1) << accBits) - 1
			accBits -= lenBits
			bitLen := int((acc >> accBits) & lenMask)
			acc &= (uint64(1) << accBits) - 1
			if sym >= vocabSize {
				return nil, 0, fmt.Errorf("invalid huffman symbol %d", sym)
			}
			if lengths[sym] != 0 {
				return nil, 0, fmt.Errorf("duplicate huffman symbol %d", sym)
			}
			if bitLen == 0 || bitLen > maxLen {
				return nil, 0, fmt.Errorf("invalid huffman length %d for symbol %d", bitLen, sym)
			}
			lengths[sym] = bitLen
			activeSeen++
		}
		offset += tableBytes
	}

	if activeSeen < 2 {
		return nil, 0, errors.New("huffman table must contain at least 2 active symbols")
	}

	var kraftSum uint64
	countsByLen := make([]int, maxLen+1)
	type symLen struct {
		sym int
		len int
	}
	ordered := make([]symLen, 0, activeSeen)
	for sym, bitLen := range lengths {
		if bitLen > 0 {
			kraftSum += uint64(1) << (maxLen - bitLen)
			countsByLen[bitLen]++
			ordered = append(ordered, symLen{sym: sym, len: bitLen})
		}
	}
	if kraftSum != (uint64(1) << maxLen) {
		return nil, 0, errors.New("invalid huffman code lengths (kraft sum mismatch)")
	}

	slices.SortFunc(ordered, func(a, b symLen) int {
		if a.len != b.len {
			return a.len - b.len
		}
		return a.sym - b.sym
	})
	sortedSyms := make([]int, len(ordered))
	var lut [1 << huffFastBits]uint32
	var canCode uint64
	prevLen := 0
	for i, item := range ordered {
		sortedSyms[i] = item.sym
		canCode <<= (item.len - prevLen)
		if item.len <= huffFastBits {
			shift := huffFastBits - item.len
			base := canCode << shift
			fillCnt := uint64(1) << shift
			entry := (uint32(item.sym) << 8) | uint32(item.len)
			for j := uint64(0); j < fillCnt; j++ {
				lut[base+j] = entry
			}
		}
		canCode++
		prevLen = item.len
	}

	tokens := make([]int, tokenCount)
	bytePos := offset
	bufLen := len(buf)
	var acc uint64
	bitsLeft := 0
	const fastMask = uint64((1 << huffFastBits) - 1)

	for t := 0; t < tokenCount; t++ {
		for bitsLeft < huffFastBits && bytePos < bufLen {
			acc = (acc << 8) | uint64(buf[bytePos])
			bytePos++
			bitsLeft += 8
		}
		if bitsLeft == 0 {
			return nil, 0, errors.New("truncated huffman bitstream")
		}
		var idx uint64
		if bitsLeft >= huffFastBits {
			idx = (acc >> (bitsLeft - huffFastBits)) & fastMask
		} else {
			idx = (acc << (huffFastBits - bitsLeft)) & fastMask
		}
		entry := lut[idx]
		entryLen := int(entry & 0xFF)
		if entryLen > 0 && entryLen <= bitsLeft {
			tokens[t] = int(entry >> 8)
			bitsLeft -= entryLen
			acc &= (uint64(1) << bitsLeft) - 1
			continue
		}

		var code int64
		var first int64
		index := 0
		decoded := -1
		for bitLen := 1; bitLen <= maxLen; bitLen++ {
			if bitsLeft == 0 {
				if bytePos >= bufLen {
					return nil, 0, errors.New("truncated huffman bitstream")
				}
				acc = uint64(buf[bytePos])
				bytePos++
				bitsLeft = 8
			}
			bitsLeft--
			bit := int64((acc >> bitsLeft) & 1)
			acc &= (uint64(1) << bitsLeft) - 1
			code = (code << 1) | bit
			cnt := int64(countsByLen[bitLen])
			if code-cnt < first {
				decoded = sortedSyms[index+int(code-first)]
				break
			}
			index += int(cnt)
			first = (first + cnt) << 1
		}
		if decoded < 0 {
			return nil, 0, errors.New("invalid huffman codeword encountered")
		}
		tokens[t] = decoded
	}
	bytePos -= bitsLeft / 8

	return tokens, bytePos, nil
}
