package nnc

import (
	"cmp"
	"container/heap"
	"fmt"
	"math/bits"
	"slices"
)

// PairEntry represents a binary pair (Left, Right) in the Stage 3 dictionary.
type PairEntry struct {
	Left  int
	Right int
}

// TokenizationResult holds the Stage 3 base interval table, pair dictionary, and token stream.
type TokenizationResult struct {
	BaseIntervals  []int
	PairDictionary []PairEntry
	TokenStream    []int
}

func varintByteLen(value int) int {
	if value <= 0 {
		return 1
	}
	bl := bits.Len(uint(value))
	return (bl + 6) / 7
}

const pairBucketCap = 4096

type pairRec struct {
	a, b       int32
	head, tail int32
	count      int32
	qPrev      int32
	qNext      int32
	inBucket   int32
	inHeap     bool
}

type largePairHeap struct {
	pids  []int32
	pairs *[]pairRec
}

func (h *largePairHeap) Len() int { return len(h.pids) }
func (h *largePairHeap) Less(i, j int) bool {
	pi := (*h.pairs)[h.pids[i]]
	pj := (*h.pairs)[h.pids[j]]
	if pi.count != pj.count {
		return pi.count > pj.count
	}
	return h.pids[i] < h.pids[j]
}
func (h *largePairHeap) Swap(i, j int) { h.pids[i], h.pids[j] = h.pids[j], h.pids[i] }
func (h *largePairHeap) Push(x any)    { h.pids = append(h.pids, x.(int32)) }
func (h *largePairHeap) Pop() any {
	n := len(h.pids)
	item := h.pids[n-1]
	h.pids = h.pids[:n-1]
	return item
}

type pairHashTable struct {
	keys []uint64
	vals []int32
	mask uint64
	used int
}

func newPairHashTable(expected int) pairHashTable {
	capPow2 := 16
	target := expected * 2
	if target < 16 {
		target = 16
	}
	for capPow2 < target {
		capPow2 <<= 1
	}
	vals := make([]int32, capPow2)
	for i := range vals {
		vals[i] = -1
	}
	return pairHashTable{
		keys: make([]uint64, capPow2),
		vals: vals,
		mask: uint64(capPow2 - 1),
	}
}

func packPairKey(a, b int32) uint64 {
	return ((uint64(uint32(a)) << 32) | uint64(uint32(b))) + 1
}

func hash64(x uint64) uint64 {
	x ^= x >> 33
	x *= 0xff51afd7ed558ccd
	x ^= x >> 33
	x *= 0xc4ceb9fe1a85ec53
	x ^= x >> 33
	return x
}

func (t *pairHashTable) rehash() {
	newCap := len(t.keys) * 2
	newKeys := make([]uint64, newCap)
	newVals := make([]int32, newCap)
	for i := range newVals {
		newVals[i] = -1
	}
	newMask := uint64(newCap - 1)
	for i, k := range t.keys {
		if k == 0 {
			continue
		}
		slot := hash64(k) & newMask
		for newKeys[slot] != 0 {
			slot = (slot + 1) & newMask
		}
		newKeys[slot] = k
		newVals[slot] = t.vals[i]
	}
	t.keys = newKeys
	t.vals = newVals
	t.mask = newMask
}

func (t *pairHashTable) lookup(a, b int32) int32 {
	k := packPairKey(a, b)
	slot := hash64(k) & t.mask
	for {
		existing := t.keys[slot]
		if existing == k {
			return t.vals[slot]
		}
		if existing == 0 {
			return -1
		}
		slot = (slot + 1) & t.mask
	}
}

func (t *pairHashTable) getOrInsert(a, b int32, pairs *[]pairRec) int32 {
	k := packPairKey(a, b)
	slot := hash64(k) & t.mask
	for {
		existing := t.keys[slot]
		if existing == k {
			return t.vals[slot]
		}
		if existing == 0 {
			if (t.used+1)*10 >= len(t.keys)*7 {
				t.rehash()
				return t.getOrInsert(a, b, pairs)
			}
			pid := int32(len(*pairs))
			*pairs = append(*pairs, pairRec{
				a:     a,
				b:     b,
				head:  -1,
				tail:  -1,
				qPrev: -1,
				qNext: -1,
			})
			t.keys[slot] = k
			t.vals[slot] = pid
			t.used++
			return pid
		}
		slot = (slot + 1) & t.mask
	}
}

type pairStreamState struct {
	syms      []int32
	prevIdx   []int32
	nextIdx   []int32
	occPrev   []int32
	occNext   []int32
	pairIDAt  []int32
	pairs     []pairRec
	pairTable pairHashTable

	useQueue  bool
	minCnt    int32
	buckets   [pairBucketCap]int32
	topBucket int32
	lHeap     largePairHeap
}

func newPairStreamState(syms []int32, minCnt int, useQueue bool) *pairStreamState {
	n := len(syms)
	st := &pairStreamState{
		syms:      syms,
		prevIdx:   make([]int32, n),
		nextIdx:   make([]int32, n),
		occPrev:   make([]int32, n),
		occNext:   make([]int32, n),
		pairIDAt:  make([]int32, n),
		pairs:     make([]pairRec, 0, min(n, 4096)),
		pairTable: newPairHashTable(min(n, 4096)),
		useQueue:  useQueue,
		minCnt:    int32(minCnt),
	}
	st.lHeap = largePairHeap{pairs: &st.pairs}
	if useQueue {
		for i := range st.buckets {
			st.buckets[i] = -1
		}
	}
	for i := 0; i < n; i++ {
		st.prevIdx[i] = int32(i - 1)
		st.nextIdx[i] = int32(i + 1)
		st.occPrev[i] = -1
		st.occNext[i] = -1
		st.pairIDAt[i] = -1
	}
	st.nextIdx[n-1] = -1

	for i := 0; i < n-1; i++ {
		st.addOcc(int32(i), syms[i], syms[i+1])
	}
	return st
}

func (st *pairStreamState) detachQueue(pid int32) {
	c := st.pairs[pid].inBucket
	if c == 0 {
		return
	}
	qp := st.pairs[pid].qPrev
	qn := st.pairs[pid].qNext
	if qp != -1 {
		st.pairs[qp].qNext = qn
	} else {
		st.buckets[c] = qn
	}
	if qn != -1 {
		st.pairs[qn].qPrev = qp
	}
	st.pairs[pid].qPrev = -1
	st.pairs[pid].qNext = -1
	st.pairs[pid].inBucket = 0
}

func (st *pairStreamState) attachQueue(pid int32) {
	if !st.useQueue {
		return
	}
	c := st.pairs[pid].count
	if c < st.minCnt {
		return
	}
	if c < pairBucketCap {
		oldHead := st.buckets[c]
		st.pairs[pid].qPrev = -1
		st.pairs[pid].qNext = oldHead
		if oldHead != -1 {
			st.pairs[oldHead].qPrev = pid
		}
		st.buckets[c] = pid
		st.pairs[pid].inBucket = c
		if c > st.topBucket {
			st.topBucket = c
		}
	} else if !st.pairs[pid].inHeap {
		st.pairs[pid].inHeap = true
		heap.Push(&st.lHeap, pid)
	}
}

func (st *pairStreamState) removeOcc(pos int32) {
	pid := st.pairIDAt[pos]
	if pid == -1 {
		return
	}
	st.pairIDAt[pos] = -1
	op := st.occPrev[pos]
	on := st.occNext[pos]
	if op != -1 {
		st.occNext[op] = on
	} else {
		st.pairs[pid].head = on
	}
	if on != -1 {
		st.occPrev[on] = op
	} else {
		st.pairs[pid].tail = op
	}
	st.occPrev[pos] = -1
	st.occNext[pos] = -1

	if st.useQueue {
		st.detachQueue(pid)
	}
	st.pairs[pid].count--
	st.attachQueue(pid)
}

func (st *pairStreamState) addOcc(pos int32, a, b int32) {
	pid := st.pairTable.getOrInsert(a, b, &st.pairs)
	oldHead := st.pairs[pid].head
	st.occPrev[pos] = -1
	st.occNext[pos] = oldHead
	if oldHead != -1 {
		st.occPrev[oldHead] = pos
	} else {
		st.pairs[pid].tail = pos
	}
	st.pairs[pid].head = pos
	st.pairIDAt[pos] = pid

	if st.useQueue {
		st.detachQueue(pid)
	}
	st.pairs[pid].count++
	st.attachQueue(pid)
}

func (st *pairStreamState) mergeSingle(i int32, newToken int32) int32 {
	j := st.nextIdx[i]
	left := st.prevIdx[i]
	right := st.nextIdx[j]

	if left != -1 {
		st.removeOcc(left)
	}
	st.removeOcc(i)
	if right != -1 {
		st.removeOcc(j)
	}

	st.syms[i] = newToken
	st.nextIdx[i] = right
	if right != -1 {
		st.prevIdx[right] = i
	}

	if left != -1 {
		st.addOcc(left, st.syms[left], newToken)
	}
	if right != -1 {
		st.addOcc(i, newToken, st.syms[right])
	}
	return right
}

func (st *pairStreamState) mergeAllOfPair(pid int32, newToken int32) {
	a := st.pairs[pid].a
	b := st.pairs[pid].b
	if a != b {
		for st.pairs[pid].head != -1 {
			st.mergeSingle(st.pairs[pid].head, newToken)
		}
		return
	}
	for st.pairs[pid].head != -1 {
		start := st.pairs[pid].head
		for st.prevIdx[start] != -1 && st.syms[st.prevIdx[start]] == a {
			start = st.prevIdx[start]
		}
		cur := start
		for cur != -1 && st.nextIdx[cur] != -1 && st.syms[cur] == a && st.syms[st.nextIdx[cur]] == a {
			cur = st.mergeSingle(cur, newToken)
		}
	}
}

func (st *pairStreamState) collectTokens() []int {
	tokenStream := make([]int, 0, len(st.syms))
	for cur := int32(0); cur != -1; cur = st.nextIdx[cur] {
		tokenStream = append(tokenStream, int(st.syms[cur]))
	}
	return tokenStream
}

// TokenizeIntervals finds repeated adjacent interval patterns using flat-array Re-Pair/BPE.
// maxMerges < 0 means unlimited merges.
func TokenizeIntervals(intervals []int, minPairCount int, maxMerges int) (TokenizationResult, error) {
	if minPairCount < 2 {
		return TokenizationResult{}, fmt.Errorf("min_pair_count must be >= 2, got %d", minPairCount)
	}

	counts := make(map[int]int, 64)
	for _, val := range intervals {
		counts[val]++
	}

	type valFreq struct {
		val  int
		freq int
	}
	unique := make([]valFreq, 0, len(counts))
	for val, freq := range counts {
		unique = append(unique, valFreq{val: val, freq: freq})
	}
	slices.SortFunc(unique, func(x, y valFreq) int {
		if x.freq != y.freq {
			return cmp.Compare(y.freq, x.freq)
		}
		return cmp.Compare(x.val, y.val)
	})

	baseIntervals := make([]int, len(unique))
	valToID := make(map[int]int32, len(unique))
	for idx, item := range unique {
		baseIntervals[idx] = item.val
		valToID[item.val] = int32(idx)
	}

	uSize := len(baseIntervals)
	n := len(intervals)
	if n < 2 || maxMerges == 0 {
		syms := make([]int, n)
		for idx, val := range intervals {
			syms[idx] = int(valToID[val])
		}
		return TokenizationResult{
			BaseIntervals:  baseIntervals,
			PairDictionary: nil,
			TokenStream:    syms,
		}, nil
	}

	syms := make([]int32, n)
	for i, val := range intervals {
		syms[i] = valToID[val]
	}
	st := newPairStreamState(syms, minPairCount, true)
	var pairDict []PairEntry

	for maxMerges < 0 || len(pairDict) < maxMerges {
		pid := int32(-1)
		for st.lHeap.Len() > 0 {
			cand := heap.Pop(&st.lHeap).(int32)
			st.pairs[cand].inHeap = false
			if st.pairs[cand].count >= pairBucketCap {
				pid = cand
				break
			}
		}
		if pid == -1 {
			for st.topBucket >= st.minCnt && st.buckets[st.topBucket] == -1 {
				st.topBucket--
			}
			if st.topBucket < st.minCnt {
				break
			}
			pid = st.buckets[st.topBucket]
			st.detachQueue(pid)
		}

		a := st.pairs[pid].a
		b := st.pairs[pid].b
		actualCnt := int(st.pairs[pid].count)
		if a == b {
			actualCnt = 0
			for p := st.pairs[pid].head; p != -1; p = st.occNext[p] {
				if st.prevIdx[p] == -1 || st.syms[st.prevIdx[p]] != a {
					runLen := 0
					for cur := p; cur != -1 && st.syms[cur] == a; cur = st.nextIdx[cur] {
						runLen++
					}
					actualCnt += runLen / 2
				}
			}
		}
		if actualCnt < minPairCount {
			continue
		}

		vocabSize := uSize + len(pairDict) + 1
		curBitWidth := 1
		if vocabSize > 1 {
			curBitWidth = bits.Len(uint(vocabSize - 1))
		}
		dictEntryBits := 8 * (varintByteLen(int(a)) + varintByteLen(int(b)))
		if actualCnt*curBitWidth <= dictEntryBits {
			continue
		}

		newToken := int32(uSize + len(pairDict))
		pairDict = append(pairDict, PairEntry{Left: int(a), Right: int(b)})
		st.mergeAllOfPair(pid, newToken)
	}

	return TokenizationResult{
		BaseIntervals:  baseIntervals,
		PairDictionary: pairDict,
		TokenStream:    st.collectTokens(),
	}, nil
}

// ApplyPairDictionary replays an existing (baseIntervals, pairDict) grammar on a new interval slice.
// Returns (tokens, true) if every value in intervals exists in baseIntervals, else (nil, false).
func ApplyPairDictionary(intervals []int, baseIntervals []int, pairDict []PairEntry) ([]int, bool) {
	valToID := make(map[int]int32, len(baseIntervals))
	for idx, v := range baseIntervals {
		valToID[v] = int32(idx)
	}
	n := len(intervals)
	syms := make([]int32, n)
	for i, v := range intervals {
		bID, ok := valToID[v]
		if !ok {
			return nil, false
		}
		syms[i] = bID
	}
	if n < 2 || len(pairDict) == 0 {
		out := make([]int, n)
		for i, s := range syms {
			out[i] = int(s)
		}
		return out, true
	}

	st := newPairStreamState(syms, 2, false)
	uSize := len(baseIntervals)
	for idx, entry := range pairDict {
		pid := st.pairTable.lookup(int32(entry.Left), int32(entry.Right))
		if pid == -1 || st.pairs[pid].head == -1 {
			continue
		}
		st.mergeAllOfPair(pid, int32(uSize+idx))
	}
	return st.collectTokens(), true
}

// ExpandTokens expands a tokenized stream back into raw zero-intervals.
func ExpandTokens(tokenStream []int, pairDictionary []PairEntry, baseIntervals []int) ([]int, error) {
	uSize := len(baseIntervals)
	vocabSize := uSize + len(pairDictionary)

	sizes := make([]int, vocabSize)
	for i := 0; i < uSize; i++ {
		sizes[i] = 1
	}
	for idx, entry := range pairDictionary {
		limit := uSize + idx
		if entry.Left < 0 || entry.Left >= limit || entry.Right < 0 || entry.Right >= limit {
			return nil, fmt.Errorf("invalid dictionary entry %d: (%d, %d) must reference symbols in [0, %d)", idx, entry.Left, entry.Right, limit)
		}
		sizes[limit] = sizes[entry.Left] + sizes[entry.Right]
	}

	const maxCachedLen = 1024
	cache := make(map[int][]int)

	expandSmall := func(sym int) []int {
		if cached, ok := cache[sym]; ok {
			return cached
		}
		stack := []int{sym}
		expanded := make([]int, 0, sizes[sym])
		for len(stack) > 0 {
			cur := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if cur < uSize {
				expanded = append(expanded, baseIntervals[cur])
			} else if cached, ok := cache[cur]; ok {
				expanded = append(expanded, cached...)
			} else {
				entry := pairDictionary[cur-uSize]
				stack = append(stack, entry.Right, entry.Left)
			}
		}
		cache[sym] = expanded
		return expanded
	}

	out := make([]int, 0, len(tokenStream))
	var stack []int
	for _, sym := range tokenStream {
		if sym < 0 || sym >= vocabSize {
			return nil, fmt.Errorf("token ID %d out of range [0, %d)", sym, vocabSize)
		}
		if sym < uSize {
			out = append(out, baseIntervals[sym])
		} else if sizes[sym] <= maxCachedLen {
			out = append(out, expandSmall(sym)...)
		} else {
			stack = append(stack[:0], sym)
			for len(stack) > 0 {
				cur := stack[len(stack)-1]
				stack = stack[:len(stack)-1]
				if cur < uSize {
					out = append(out, baseIntervals[cur])
				} else if cached, ok := cache[cur]; ok {
					out = append(out, cached...)
				} else {
					entry := pairDictionary[cur-uSize]
					stack = append(stack, entry.Right, entry.Left)
				}
			}
		}
	}

	return out, nil
}
