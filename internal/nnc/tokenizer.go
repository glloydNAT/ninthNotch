package nnc

import (
	"cmp"
	"fmt"
	"math"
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

type tokenizerWorkspace struct {
	syms         []int32
	prevIdx      []int32
	nextIdx      []int32
	occPrev      []int32
	occNext      []int32
	pairIDAt     []int32
	pairs        []pairRec
	tableKeys    []uint64
	tableVals    []int32
	lHeap        []int32
	largeCounts  map[int]int
	largeValToID map[int]int32
}

type pairHashTable struct {
	keys []uint64
	vals []int32
	mask uint64
	used int
}

func newPairHashTable(expected int, ws *tokenizerWorkspace) pairHashTable {
	capPow2 := 16
	target := expected * 2
	if target < 16 {
		target = 16
	}
	for capPow2 < target {
		capPow2 <<= 1
	}
	var keys []uint64
	var vals []int32
	if ws != nil && cap(ws.tableKeys) >= capPow2 {
		keys = ws.tableKeys[:capPow2]
		clear(keys)
	} else {
		keys = make([]uint64, capPow2)
	}
	if ws != nil && cap(ws.tableVals) >= capPow2 {
		vals = ws.tableVals[:capPow2]
	} else {
		vals = make([]int32, capPow2)
	}
	for i := range vals {
		vals[i] = -1
	}
	return pairHashTable{
		keys: keys,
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
	lHeap     []int32
}

func ensureInt32Slice(buf []int32, n int) []int32 {
	if cap(buf) >= n {
		return buf[:n]
	}
	return make([]int32, n)
}

func newPairStreamState(syms []int32, minCnt int, useQueue bool, ws *tokenizerWorkspace) *pairStreamState {
	n := len(syms)
	var prevIdx, nextIdx, occPrev, occNext, pairIDAt, lHeap []int32
	var pairs []pairRec
	if ws != nil {
		prevIdx = ensureInt32Slice(ws.prevIdx, n)
		nextIdx = ensureInt32Slice(ws.nextIdx, n)
		occPrev = ensureInt32Slice(ws.occPrev, n)
		occNext = ensureInt32Slice(ws.occNext, n)
		pairIDAt = ensureInt32Slice(ws.pairIDAt, n)
		pairs = ws.pairs[:0]
		lHeap = ws.lHeap[:0]
	} else {
		prevIdx = make([]int32, n)
		nextIdx = make([]int32, n)
		occPrev = make([]int32, n)
		occNext = make([]int32, n)
		pairIDAt = make([]int32, n)
		pairs = make([]pairRec, 0, min(n, 4096))
	}
	st := &pairStreamState{
		syms:      syms,
		prevIdx:   prevIdx,
		nextIdx:   nextIdx,
		occPrev:   occPrev,
		occNext:   occNext,
		pairIDAt:  pairIDAt,
		pairs:     pairs,
		pairTable: newPairHashTable(min(n, 4096), ws),
		useQueue:  useQueue,
		minCnt:    int32(minCnt),
		lHeap:     lHeap,
	}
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

func (st *pairStreamState) saveToWorkspace(ws *tokenizerWorkspace) {
	if ws == nil {
		return
	}
	ws.syms = st.syms
	ws.prevIdx = st.prevIdx
	ws.nextIdx = st.nextIdx
	ws.occPrev = st.occPrev
	ws.occNext = st.occNext
	ws.pairIDAt = st.pairIDAt
	ws.pairs = st.pairs[:0]
	ws.tableKeys = st.pairTable.keys
	ws.tableVals = st.pairTable.vals
	ws.lHeap = st.lHeap[:0]
}

func (st *pairStreamState) heapLess(i, j int) bool {
	pi := st.pairs[st.lHeap[i]]
	pj := st.pairs[st.lHeap[j]]
	if pi.count != pj.count {
		return pi.count > pj.count
	}
	return st.lHeap[i] < st.lHeap[j]
}

func (st *pairStreamState) pushLargePair(pid int32) {
	st.lHeap = append(st.lHeap, pid)
	i := len(st.lHeap) - 1
	for i > 0 {
		parent := (i - 1) >> 1
		if !st.heapLess(i, parent) {
			break
		}
		st.lHeap[i], st.lHeap[parent] = st.lHeap[parent], st.lHeap[i]
		i = parent
	}
}

func (st *pairStreamState) popLargePair() int32 {
	n := len(st.lHeap)
	top := st.lHeap[0]
	n--
	if n > 0 {
		st.lHeap[0] = st.lHeap[n]
	}
	st.lHeap = st.lHeap[:n]
	i := 0
	for {
		left := (i << 1) + 1
		if left >= n {
			break
		}
		best := left
		if right := left + 1; right < n && st.heapLess(right, left) {
			best = right
		}
		if !st.heapLess(best, i) {
			break
		}
		st.lHeap[i], st.lHeap[best] = st.lHeap[best], st.lHeap[i]
		i = best
	}
	return top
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
		st.pushLargePair(pid)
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
	return tokenizeIntervalsWithWorkspace(intervals, minPairCount, maxMerges, nil)
}

func tokenizeIntervalsWithWorkspace(intervals []int, minPairCount int, maxMerges int, ws *tokenizerWorkspace) (TokenizationResult, error) {
	if minPairCount < 2 {
		return TokenizationResult{}, fmt.Errorf("min_pair_count must be >= 2, got %d", minPairCount)
	}

	var smallCounts [256]int
	var largeCounts map[int]int
	if ws != nil && ws.largeCounts != nil {
		clear(ws.largeCounts)
		largeCounts = ws.largeCounts
	}
	uniqueCount := 0
	for _, val := range intervals {
		if uint(val) < 256 {
			if smallCounts[val] == 0 {
				uniqueCount++
			}
			smallCounts[val]++
		} else {
			if largeCounts == nil {
				largeCounts = make(map[int]int, 16)
			}
			if largeCounts[val] == 0 {
				uniqueCount++
			}
			largeCounts[val]++
		}
	}
	if ws != nil && largeCounts != nil {
		ws.largeCounts = largeCounts
	}

	type valFreq struct {
		val  int
		freq int
	}
	unique := make([]valFreq, 0, uniqueCount)
	for val, freq := range smallCounts {
		if freq > 0 {
			unique = append(unique, valFreq{val: val, freq: freq})
		}
	}
	for val, freq := range largeCounts {
		unique = append(unique, valFreq{val: val, freq: freq})
	}
	slices.SortFunc(unique, func(x, y valFreq) int {
		if x.freq != y.freq {
			return cmp.Compare(y.freq, x.freq)
		}
		return cmp.Compare(x.val, y.val)
	})

	baseIntervals := make([]int, len(unique))
	var smallToID [256]int32
	var largeToID map[int]int32
	if len(largeCounts) > 0 {
		if ws != nil && ws.largeValToID != nil {
			clear(ws.largeValToID)
			largeToID = ws.largeValToID
		} else {
			largeToID = make(map[int]int32, len(largeCounts))
		}
		if ws != nil {
			ws.largeValToID = largeToID
		}
	}
	for idx, item := range unique {
		baseIntervals[idx] = item.val
		if uint(item.val) < 256 {
			smallToID[item.val] = int32(idx)
		} else {
			largeToID[item.val] = int32(idx)
		}
	}

	uSize := len(baseIntervals)
	n := len(intervals)
	if n < 2 || maxMerges == 0 {
		syms := make([]int, n)
		for idx, val := range intervals {
			if uint(val) < 256 {
				syms[idx] = int(smallToID[val])
			} else {
				syms[idx] = int(largeToID[val])
			}
		}
		return TokenizationResult{
			BaseIntervals:  baseIntervals,
			PairDictionary: nil,
			TokenStream:    syms,
		}, nil
	}

	var syms []int32
	if ws != nil {
		syms = ensureInt32Slice(ws.syms, n)
	} else {
		syms = make([]int32, n)
	}
	for i, val := range intervals {
		if uint(val) < 256 {
			syms[i] = smallToID[val]
		} else {
			syms[i] = largeToID[val]
		}
	}
	st := newPairStreamState(syms, minPairCount, true, ws)
	var pairDict []PairEntry

	for maxMerges < 0 || len(pairDict) < maxMerges {
		pid := int32(-1)
		for len(st.lHeap) > 0 {
			cand := st.popLargePair()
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

	tokenStream := st.collectTokens()
	st.saveToWorkspace(ws)
	return TokenizationResult{
		BaseIntervals:  baseIntervals,
		PairDictionary: pairDict,
		TokenStream:    tokenStream,
	}, nil
}

// ApplyPairDictionary replays an existing (baseIntervals, pairDict) grammar on a new interval slice.
// Returns (tokens, true) if every value in intervals exists in baseIntervals, else (nil, false).
func ApplyPairDictionary(intervals []int, baseIntervals []int, pairDict []PairEntry) ([]int, bool) {
	return applyPairDictionaryWithWorkspace(intervals, baseIntervals, pairDict, nil)
}

func applyPairDictionaryWithWorkspace(intervals []int, baseIntervals []int, pairDict []PairEntry, ws *tokenizerWorkspace) ([]int, bool) {
	var smallToID [256]int32
	for i := range smallToID {
		smallToID[i] = -1
	}
	var largeToID map[int]int32
	for idx, v := range baseIntervals {
		if uint(v) < 256 {
			smallToID[v] = int32(idx)
		} else {
			if largeToID == nil {
				largeToID = make(map[int]int32, 16)
			}
			largeToID[v] = int32(idx)
		}
	}
	n := len(intervals)
	var syms []int32
	if ws != nil {
		syms = ensureInt32Slice(ws.syms, n)
	} else {
		syms = make([]int32, n)
	}
	for i, v := range intervals {
		var bID int32 = -1
		if uint(v) < 256 {
			bID = smallToID[v]
		} else if largeToID != nil {
			if id, ok := largeToID[v]; ok {
				bID = id
			}
		}
		if bID < 0 {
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

	st := newPairStreamState(syms, 2, false, ws)
	uSize := len(baseIntervals)
	for idx, entry := range pairDict {
		pid := st.pairTable.lookup(int32(entry.Left), int32(entry.Right))
		if pid == -1 || st.pairs[pid].head == -1 {
			continue
		}
		st.mergeAllOfPair(pid, int32(uSize+idx))
	}
	tokens := st.collectTokens()
	st.saveToWorkspace(ws)
	return tokens, true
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
		if sizes[entry.Left] > math.MaxInt-sizes[entry.Right] {
			return nil, fmt.Errorf("dictionary entry %d expanded size overflows int", idx)
		}
		sizes[limit] = sizes[entry.Left] + sizes[entry.Right]
	}

	totalOut := 0
	for _, sym := range tokenStream {
		if sym < 0 || sym >= vocabSize {
			return nil, fmt.Errorf("token ID %d out of range [0, %d)", sym, vocabSize)
		}
		if totalOut <= math.MaxInt-sizes[sym] {
			totalOut += sizes[sym]
		} else {
			totalOut = math.MaxInt
		}
	}

	const maxCachedLen = 1024
	cache := make([][]int, vocabSize)

	expandSmall := func(sym int) []int {
		if cached := cache[sym]; cached != nil {
			return cached
		}
		stack := make([]int, 1, 32)
		stack[0] = sym
		expanded := make([]int, 0, sizes[sym])
		for len(stack) > 0 {
			cur := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			if cur < uSize {
				expanded = append(expanded, baseIntervals[cur])
			} else if cached := cache[cur]; cached != nil {
				expanded = append(expanded, cached...)
			} else {
				entry := pairDictionary[cur-uSize]
				stack = append(stack, entry.Right, entry.Left)
			}
		}
		cache[sym] = expanded
		return expanded
	}

	initCap := totalOut
	if initCap > 1<<20 {
		initCap = 1 << 20
	}
	out := make([]int, 0, initCap)
	var stack []int
	for _, sym := range tokenStream {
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
				} else if cached := cache[cur]; cached != nil {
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
