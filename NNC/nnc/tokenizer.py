"""Stage 3: Iterative sequence pairing (Re-Pair / BPE-style) for zero-intervals."""

from __future__ import annotations

import heapq
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class TokenizationResult:
    """Output of Stage 3 interval tokenization."""

    base_intervals: list[int]
    pair_dictionary: list[tuple[int, int]]
    token_stream: list[int]


def _varint_len(value: int) -> int:
    """Return encoded unsigned LEB128 byte length for a non-negative integer."""
    if value < 0:
        raise ValueError(f"Expected non-negative integer, got {value}.")
    return max(1, (value.bit_length() + 6) // 7)


def _non_overlapping_positions(
    positions: set[int],
    next_idx: list[int],
) -> list[int]:
    """Select maximal non-overlapping left-to-right occurrences for identical pairs (a, a)."""
    ordered = sorted(positions)
    selected: list[int] = []
    skip_pos = -1
    for pos in ordered:
        if pos == skip_pos:
            continue
        selected.append(pos)
        skip_pos = next_idx[pos]
    return selected


def tokenize_intervals(
    intervals: Sequence[int],
    min_pair_count: int = 3,
    max_merges: int | None = None,
) -> TokenizationResult:
    """
    Find repeated adjacent interval patterns and substitute them with dictionary tokens.

    Assigns base symbol IDs `0..U-1` to unique interval values sorted by descending
    frequency, then repeatedly replaces the most frequent non-overlapping adjacent
    pair `(a, b)` with token ID `U + k` while `count >= min_pair_count` and
    replacing the pair pays for its dictionary entry in bits.
    """
    if min_pair_count < 2:
        raise ValueError(f"min_pair_count must be >= 2, got {min_pair_count}.")
    if max_merges is not None and max_merges < 0:
        raise ValueError(f"max_merges must be >= 0 or None, got {max_merges}.")

    counts = Counter(intervals)
    base_intervals = [
        val for val, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    val_to_id = {val: idx for idx, val in enumerate(base_intervals)}
    u_size = len(base_intervals)
    syms = [val_to_id[val] for val in intervals]

    if len(syms) < 2 or max_merges == 0:
        return TokenizationResult(
            base_intervals=base_intervals,
            pair_dictionary=[],
            token_stream=syms,
        )

    n = len(syms)
    prev_idx = [i - 1 for i in range(n)]
    next_idx = [i + 1 for i in range(n)]
    next_idx[-1] = -1

    pair_positions: dict[tuple[int, int], set[int]] = defaultdict(set)
    for i in range(n - 1):
        pair_positions[(syms[i], syms[i + 1])].add(i)

    heap: list[tuple[int, tuple[int, int]]] = []
    for pair, pos_set in pair_positions.items():
        if len(pos_set) >= min_pair_count:
            heapq.heappush(heap, (-len(pos_set), pair))

    pair_dict: list[tuple[int, int]] = []

    while heap and (max_merges is None or len(pair_dict) < max_merges):
        neg_cnt, pair = heapq.heappop(heap)
        recorded_cnt = -neg_cnt
        pos_set = pair_positions.get(pair)
        if not pos_set:
            continue

        a, b = pair
        if a == b:
            selected = _non_overlapping_positions(pos_set, next_idx)
            actual_cnt = len(selected)
        else:
            selected = None
            actual_cnt = len(pos_set)

        if actual_cnt < min_pair_count:
            continue

        if actual_cnt < recorded_cnt:
            heapq.heappush(heap, (-actual_cnt, pair))
            continue

        vocab_size = u_size + len(pair_dict) + 1
        cur_bit_width = max(1, (vocab_size - 1).bit_length())
        dict_entry_bits = 8 * (_varint_len(a) + _varint_len(b))
        if actual_cnt * cur_bit_width <= dict_entry_bits:
            continue

        new_token = u_size + len(pair_dict)
        pair_dict.append((a, b))
        if selected is None:
            selected = sorted(pos_set)

        dirty_pairs: set[tuple[int, int]] = set()
        for i in selected:
            j = next_idx[i]
            if j == -1:
                continue
            left = prev_idx[i]
            right = next_idx[j]

            if left != -1:
                old_left = (syms[left], a)
                pair_positions[old_left].discard(left)
                dirty_pairs.add(old_left)

            pair_positions[pair].discard(i)

            if right != -1:
                old_right = (b, syms[right])
                pair_positions[old_right].discard(j)
                dirty_pairs.add(old_right)

            syms[i] = new_token
            next_idx[i] = right
            if right != -1:
                prev_idx[right] = i

            if left != -1:
                new_left = (syms[left], new_token)
                pair_positions[new_left].add(left)
                dirty_pairs.add(new_left)

            if right != -1:
                new_right = (new_token, syms[right])
                pair_positions[new_right].add(i)
                dirty_pairs.add(new_right)

        if not pair_positions[pair]:
            del pair_positions[pair]

        for dp in dirty_pairs:
            dp_set = pair_positions.get(dp)
            if not dp_set:
                pair_positions.pop(dp, None)
            elif len(dp_set) >= min_pair_count:
                heapq.heappush(heap, (-len(dp_set), dp))

    token_stream: list[int] = []
    cur = 0
    while cur != -1:
        token_stream.append(syms[cur])
        cur = next_idx[cur]

    return TokenizationResult(
        base_intervals=base_intervals,
        pair_dictionary=pair_dict,
        token_stream=token_stream,
    )


def apply_pair_dictionary(
    intervals: Sequence[int],
    base_intervals: Sequence[int],
    pair_dictionary: Sequence[tuple[int, int]],
) -> list[int] | None:
    """
    Replay an existing `(base_intervals, pair_dictionary)` grammar on `intervals`.

    Returns the tokenized stream, or `None` if any value is absent from `base_intervals`.
    """
    val_to_id = {val: idx for idx, val in enumerate(base_intervals)}
    syms: list[int] = []
    for val in intervals:
        sym = val_to_id.get(val)
        if sym is None:
            return None
        syms.append(sym)

    n = len(syms)
    if n < 2 or not pair_dictionary:
        return syms

    prev_idx = [i - 1 for i in range(n)]
    next_idx = [i + 1 for i in range(n)]
    next_idx[-1] = -1

    pair_positions: dict[tuple[int, int], set[int]] = defaultdict(set)
    for i in range(n - 1):
        pair_positions[(syms[i], syms[i + 1])].add(i)

    u_size = len(base_intervals)
    for idx, (a, b) in enumerate(pair_dictionary):
        pair = (a, b)
        pos_set = pair_positions.get(pair)
        if not pos_set:
            continue

        new_token = u_size + idx
        if a == b:
            selected = _non_overlapping_positions(pos_set, next_idx)
        else:
            selected = sorted(pos_set)

        for i in selected:
            j = next_idx[i]
            if j == -1:
                continue
            left = prev_idx[i]
            right = next_idx[j]

            if left != -1:
                old_left = (syms[left], a)
                pair_positions[old_left].discard(left)
            pair_positions[pair].discard(i)
            if right != -1:
                old_right = (b, syms[right])
                pair_positions[old_right].discard(j)

            syms[i] = new_token
            next_idx[i] = right
            if right != -1:
                prev_idx[right] = i

            if left != -1:
                pair_positions[(syms[left], new_token)].add(left)
            if right != -1:
                pair_positions[(new_token, syms[right])].add(i)

        if not pair_positions.get(pair):
            pair_positions.pop(pair, None)

    out: list[int] = []
    cur = 0
    while cur != -1:
        out.append(syms[cur])
        cur = next_idx[cur]
    return out


def expand_tokens(
    token_stream: Sequence[int],
    pair_dictionary: Sequence[tuple[int, int]],
    base_intervals: Sequence[int],
) -> list[int]:
    """
    Expand a tokenized stream back into raw zero-intervals.

    Validates that all symbol references are acyclic (`sym < U + idx`) and in bounds.
    """
    u_size = len(base_intervals)
    vocab_size = u_size + len(pair_dictionary)

    # Validate dictionary references bottom-up and precompute expanded lengths
    # so small repeated tokens can be cached safely without recursion.
    sizes: list[int] = [1] * vocab_size
    for idx, (left, right) in enumerate(pair_dictionary):
        limit = u_size + idx
        if not (0 <= left < limit) or not (0 <= right < limit):
            raise ValueError(
                f"Invalid dictionary entry {idx}: ({left}, {right}) must reference "
                f"symbols in [0, {limit})."
            )
        sizes[limit] = sizes[left] + sizes[right]

    cache: dict[int, tuple[int, ...]] = {}
    max_cached_len = 1024

    def _expand_small(sym: int) -> tuple[int, ...]:
        cached = cache.get(sym)
        if cached is not None:
            return cached
        stack = [sym]
        expanded: list[int] = []
        while stack:
            cur = stack.pop()
            if cur < u_size:
                expanded.append(base_intervals[cur])
            elif cur in cache:
                expanded.extend(cache[cur])
            else:
                left, right = pair_dictionary[cur - u_size]
                stack.append(right)
                stack.append(left)
        result = tuple(expanded)
        cache[sym] = result
        return result

    out: list[int] = []
    for sym in token_stream:
        if not (0 <= sym < vocab_size):
            raise ValueError(f"Token ID {sym} out of range [0, {vocab_size}).")
        if sym < u_size:
            out.append(base_intervals[sym])
        elif sizes[sym] <= max_cached_len:
            out.extend(_expand_small(sym))
        else:
            stack = [sym]
            while stack:
                cur = stack.pop()
                if cur < u_size:
                    out.append(base_intervals[cur])
                elif cur in cache:
                    out.extend(cache[cur])
                else:
                    left, right = pair_dictionary[cur - u_size]
                    stack.append(right)
                    stack.append(left)

    return out
