package nnc

import (
	"errors"
	"fmt"
	"math/bits"
)

// BitOrder controls how bits are ordered inside each byte.
type BitOrder string

const (
	BitOrderMSB BitOrder = "msb"
	BitOrderLSB BitOrder = "lsb"
)

type byteTableEntry struct {
	lead  int
	inner []int
	trail int
	ones  int
}

var (
	msbTable = buildByteTable(BitOrderMSB)
	lsbTable = buildByteTable(BitOrderLSB)
)

// ValidateBitOrder checks that order is "msb" or "lsb".
func ValidateBitOrder(order BitOrder) (BitOrder, error) {
	switch order {
	case BitOrderMSB, BitOrderLSB:
		return order, nil
	default:
		return "", fmt.Errorf("unsupported bit_order %q; expected \"msb\" or \"lsb\"", order)
	}
}

func buildByteTable(order BitOrder) [256]byteTableEntry {
	var table [256]byteTableEntry
	for byteVal := 0; byteVal < 256; byteVal++ {
		if byteVal == 0 {
			table[byteVal] = byteTableEntry{lead: 8}
			continue
		}
		zeroRun := 0
		leadingZeros := 0
		var inner []int
		ones := 0
		firstOneSeen := false

		for pos := 0; pos < 8; pos++ {
			shift := pos
			if order == BitOrderMSB {
				shift = 7 - pos
			}
			if (byteVal>>shift)&1 == 1 {
				if !firstOneSeen {
					leadingZeros = zeroRun
					firstOneSeen = true
				} else {
					inner = append(inner, zeroRun)
				}
				zeroRun = 0
				ones++
			} else {
				zeroRun++
			}
		}
		table[byteVal] = byteTableEntry{
			lead:  leadingZeros,
			inner: inner,
			trail: zeroRun,
			ones:  ones,
		}
	}
	return table
}

// CountOnes returns the total number of 1-bits in data (Stage 1).
func CountOnes(data []byte) int {
	total := 0
	for _, b := range data {
		total += bits.OnesCount8(b)
	}
	return total
}

// ExtractOnesAndIntervals executes Stage 1 and Stage 2 on raw bytes.
// It returns onesCount and an intervals slice of length onesCount + 1.
func ExtractOnesAndIntervals(data []byte, order BitOrder) (int, []int, error) {
	return extractOnesAndIntervalsWithBuf(data, order, len(data)*2+1, nil)
}

func extractOnesAndIntervalsWithBuf(data []byte, order BitOrder, capHint int, scratch []int) (int, []int, error) {
	validOrder, err := ValidateBitOrder(order)
	if err != nil {
		return 0, nil, err
	}
	table := &msbTable
	if validOrder == BitOrderLSB {
		table = &lsbTable
	}

	onesCount := 0
	var intervals []int
	if cap(scratch) >= capHint {
		intervals = scratch[:0]
	} else {
		if capHint < len(data)*2+1 {
			capHint = len(data)*2 + 1
		}
		intervals = make([]int, 0, capHint)
	}
	zeroRun := 0

	for _, b := range data {
		if b == 0 {
			zeroRun += 8
			continue
		}
		entry := &table[b]
		intervals = append(intervals, zeroRun+entry.lead)
		if len(entry.inner) > 0 {
			intervals = append(intervals, entry.inner...)
		}
		zeroRun = entry.trail
		onesCount += entry.ones
	}

	intervals = append(intervals, zeroRun)
	return onesCount, intervals, nil
}

// ReconstructBytes rebuilds the original byte slice from onesCount and zero-intervals.
func ReconstructBytes(onesCount int, intervals []int, order BitOrder) ([]byte, error) {
	validOrder, err := ValidateBitOrder(order)
	if err != nil {
		return nil, err
	}
	if onesCount < 0 {
		return nil, fmt.Errorf("ones_count must be non-negative, got %d", onesCount)
	}
	if len(intervals) != onesCount+1 {
		return nil, fmt.Errorf("expected %d intervals for ones_count=%d, got %d", onesCount+1, onesCount, len(intervals))
	}

	totalZeros := 0
	for idx, z := range intervals {
		if z < 0 {
			return nil, fmt.Errorf("interval at index %d is negative: %d", idx, z)
		}
		totalZeros += z
	}

	totalBits := onesCount + totalZeros
	if totalBits%8 != 0 {
		return nil, fmt.Errorf("total reconstructed bits (%d) is not byte-aligned", totalBits)
	}
	if totalBits == 0 {
		return []byte{}, nil
	}

	out := make([]byte, 0, totalBits/8)
	var currentByte byte
	bitPos := 0
	isMSB := validOrder == BitOrderMSB

	for idx, z := range intervals {
		if z > 0 {
			space := 8 - bitPos
			if z >= space {
				out = append(out, currentByte)
				z -= space
				currentByte = 0
				fullZeroBytes := z / 8
				bitPos = z % 8
				for i := 0; i < fullZeroBytes; i++ {
					out = append(out, 0)
				}
			} else {
				bitPos += z
			}
		}

		if idx < onesCount {
			if isMSB {
				currentByte |= 1 << (7 - bitPos)
			} else {
				currentByte |= 1 << bitPos
			}
			bitPos++
			if bitPos == 8 {
				out = append(out, currentByte)
				currentByte = 0
				bitPos = 0
			}
		}
	}

	return out, nil
}

// EncodeZeroRLE collapses runs of consecutive 0-intervals into bijective non-negative codes.
func EncodeZeroRLE(intervals []int) ([]int, error) {
	return encodeZeroRLEWithBuf(intervals, nil)
}

func encodeZeroRLEWithBuf(intervals []int, scratch []int) ([]int, error) {
	var out []int
	if cap(scratch) >= len(intervals) {
		out = scratch[:0]
	} else {
		out = make([]int, 0, len(intervals))
	}
	zeroRun := 0
	for _, val := range intervals {
		if val < 0 {
			return nil, fmt.Errorf("interval must be non-negative, got %d", val)
		}
		if val == 0 {
			zeroRun++
			continue
		}
		if zeroRun == 1 {
			out = append(out, 0)
		} else if zeroRun >= 2 {
			out = append(out, 2*(zeroRun-2)+1)
		}
		zeroRun = 0
		out = append(out, 2*val)
	}

	if zeroRun == 1 {
		out = append(out, 0)
	} else if zeroRun >= 2 {
		out = append(out, 2*(zeroRun-2)+1)
	}
	return out, nil
}

// DecodeZeroRLE inverts EncodeZeroRLE back to raw zero-intervals.
func DecodeZeroRLE(encoded []int) ([]int, error) {
	out := make([]int, 0, len(encoded))
	for _, code := range encoded {
		if code < 0 {
			return nil, errors.New("zero-RLE code must be non-negative")
		}
		if code == 0 {
			out = append(out, 0)
		} else if code&1 == 1 {
			runLen := ((code - 1) >> 1) + 2
			for i := 0; i < runLen; i++ {
				out = append(out, 0)
			}
		} else {
			out = append(out, code>>1)
		}
	}
	return out, nil
}
