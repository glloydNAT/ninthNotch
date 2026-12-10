package nnc

import (
	"container/heap"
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
)

type huffTreeNode struct {
	freq  int
	uid   int
	sym   int
	left  *huffTreeNode
	right *huffTreeNode
}

type huffMinHeap []*huffTreeNode

func (h huffMinHeap) Len() int { return len(h) }
func (h huffMinHeap) Less(i, j int) bool {
	if h[i].freq != h[j].freq {
		return h[i].freq < h[j].freq
	}
	return h[i].uid < h[j].uid
}
func (h huffMinHeap) Swap(i, j int) { h[i], h[j] = h[j], h[i] }
func (h *huffMinHeap) Push(x any)   { *h = append(*h, x.(*huffTreeNode)) }
func (h *huffMinHeap) Pop() any     { old := *h; n := len(old); item := old[n-1]; *h = old[:n-1]; return item }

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

func computeHuffmanLengths(counts map[int]int) map[int]int {
	syms := make([]int, 0, len(counts))
	for sym := range counts {
		syms = append(syms, sym)
	}
	slices.Sort(syms)

	h := make(huffMinHeap, 0, len(syms))
	uid := 0
	for _, sym := range syms {
		h = append(h, &huffTreeNode{freq: counts[sym], uid: uid, sym: sym})
		uid++
	}
	heap.Init(&h)

	for h.Len() > 1 {
		n1 := heap.Pop(&h).(*huffTreeNode)
		n2 := heap.Pop(&h).(*huffTreeNode)
		heap.Push(&h, &huffTreeNode{
			freq:  n1.freq + n2.freq,
			uid:   uid,
			left:  n1,
			right: n2,
		})
		uid++
	}

	root := heap.Pop(&h).(*huffTreeNode)
	type stackItem struct {
		node  *huffTreeNode
		depth int
	}
	lengths := make(map[int]int, len(syms))
	stack := []stackItem{{node: root, depth: 0}}
	for len(stack) > 0 {
		cur := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if cur.node.left == nil && cur.node.right == nil {
			lengths[cur.node.sym] = cur.depth
		} else {
			if cur.node.right != nil {
				stack = append(stack, stackItem{node: cur.node.right, depth: cur.depth + 1})
			}
			if cur.node.left != nil {
				stack = append(stack, stackItem{node: cur.node.left, depth: cur.depth + 1})
			}
		}
	}
	return lengths
}

type huffCode struct {
	code  uint64
	width int
}

func buildCanonicalCodes(lengths map[int]int) map[int]huffCode {
	type symLen struct {
		sym int
		len int
	}
	ordered := make([]symLen, 0, len(lengths))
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

	codes := make(map[int]huffCode, len(ordered))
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

	counts := make(map[int]int)
	for _, sym := range tokens {
		counts[sym]++
	}
	if len(counts) == 1 {
		var onlySym int
		for k := range counts {
			onlySym = k
		}
		out := []byte{huffModeSingle}
		out = binary.AppendUvarint(out, uint64(onlySym))
		return out, nil
	}

	lengths := computeHuffmanLengths(counts)
	codes := buildCanonicalCodes(lengths)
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
	activeCount := len(lengths)

	denseBits := vocabSize * lenBits
	sparseBits := 8 + activeCount*(symBits+lenBits)

	var out []byte
	var tableWriter bitWriter
	if denseBits <= sparseBits {
		out = append(out, huffModeDense, byte(maxLen))
		for sym := 0; sym < vocabSize; sym++ {
			tableWriter.write(uint64(lengths[sym]), lenBits)
		}
	} else {
		out = append(out, huffModeSparse, byte(maxLen))
		out = binary.AppendUvarint(out, uint64(activeCount))
		activeSyms := make([]int, 0, activeCount)
		for sym := range lengths {
			activeSyms = append(activeSyms, sym)
		}
		slices.Sort(activeSyms)
		for _, sym := range activeSyms {
			tableWriter.write(uint64(sym), symBits)
			tableWriter.write(uint64(lengths[sym]), lenBits)
		}
	}
	out = append(out, tableWriter.finish()...)

	var streamWriter bitWriter
	for _, sym := range tokens {
		c := codes[sym]
		streamWriter.write(c.code, c.width)
	}
	out = append(out, streamWriter.finish()...)
	return out, nil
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
	lengths := make(map[int]int)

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
			if _, exists := lengths[sym]; exists {
				return nil, 0, fmt.Errorf("duplicate huffman symbol %d", sym)
			}
			if bitLen == 0 || bitLen > maxLen {
				return nil, 0, fmt.Errorf("invalid huffman length %d for symbol %d", bitLen, sym)
			}
			lengths[sym] = bitLen
		}
		offset += tableBytes
	}

	if len(lengths) < 2 {
		return nil, 0, errors.New("huffman table must contain at least 2 active symbols")
	}

	var kraftSum uint64
	for _, bitLen := range lengths {
		kraftSum += uint64(1) << (maxLen - bitLen)
	}
	if kraftSum != (uint64(1) << maxLen) {
		return nil, 0, errors.New("invalid huffman code lengths (kraft sum mismatch)")
	}

	countsByLen := make([]int, maxLen+1)
	type symLen struct {
		sym int
		len int
	}
	ordered := make([]symLen, 0, len(lengths))
	for sym, bitLen := range lengths {
		countsByLen[bitLen]++
		ordered = append(ordered, symLen{sym: sym, len: bitLen})
	}
	slices.SortFunc(ordered, func(a, b symLen) int {
		if a.len != b.len {
			return a.len - b.len
		}
		return a.sym - b.sym
	})
	sortedSyms := make([]int, len(ordered))
	for i, item := range ordered {
		sortedSyms[i] = item.sym
	}

	tokens := make([]int, 0, tokenCount)
	bytePos := offset
	bufLen := len(buf)
	var curByte byte
	bitsLeft := 0

	for t := 0; t < tokenCount; t++ {
		var code int64
		var first int64
		index := 0
		decoded := -1
		for bitLen := 1; bitLen <= maxLen; bitLen++ {
			if bitsLeft == 0 {
				if bytePos >= bufLen {
					return nil, 0, errors.New("truncated huffman bitstream")
				}
				curByte = buf[bytePos]
				bytePos++
				bitsLeft = 8
			}
			bitsLeft--
			bit := int64((curByte >> bitsLeft) & 1)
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
		tokens = append(tokens, decoded)
	}

	return tokens, bytePos, nil
}
