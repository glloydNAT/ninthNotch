#include "nnc_internal.h"

#define HUFF_MODE_SINGLE 0x00
#define HUFF_MODE_DENSE  0x01
#define HUFF_MODE_SPARSE 0x02
#define HUFF_FAST_BITS   11

typedef struct {
    uint64_t freq;
    uint32_t uid;
    int32_t sym;
    int32_t left;
    int32_t right;
} huff_node_t;

typedef struct {
    uint64_t code;
    int width;
} huff_code_t;

typedef struct {
    uint32_t sym;
    int len;
} sym_len_t;

static int cmp_sym_len(const void *a, const void *b) {
    const sym_len_t *x = (const sym_len_t *)a;
    const sym_len_t *y = (const sym_len_t *)b;
    if (x->len != y->len) {
        return x->len - y->len;
    }
    if (x->sym != y->sym) {
        return (x->sym < y->sym) ? -1 : 1;
    }
    return 0;
}

typedef struct {
    nnc_byte_buf_t *out;
    uint64_t acc;
    int bits;
} bit_writer_t;

static inline bool bw_write(bit_writer_t *w, uint64_t val, int width) {
    if (width == 0) {
        return true;
    }
    w->acc = (w->acc << width) | val;
    w->bits += width;
    while (w->bits >= 8) {
        w->bits -= 8;
        if (!nnc_buf_push(w->out, (uint8_t)((w->acc >> w->bits) & 0xFFU))) {
            return false;
        }
        w->acc &= w->bits ? ((1ULL << w->bits) - 1ULL) : 0ULL;
    }
    return true;
}

static inline bool bw_finish(bit_writer_t *w) {
    if (w->bits > 0) {
        if (!nnc_buf_push(w->out, (uint8_t)((w->acc << (8 - w->bits)) & 0xFFU))) {
            return false;
        }
        w->acc = 0;
        w->bits = 0;
    }
    return true;
}

static inline bool huff_less(const huff_node_t *nodes, int32_t a, int32_t b) {
    if (nodes[a].freq != nodes[b].freq) {
        return nodes[a].freq < nodes[b].freq;
    }
    return nodes[a].uid < nodes[b].uid;
}

static void huff_sift_down(const huff_node_t *nodes, int32_t *heap_idx, size_t i, size_t n) {
    for (;;) {
        size_t left = (i << 1) + 1;
        if (left >= n) {
            break;
        }
        size_t best = left;
        size_t right = left + 1;
        if (right < n && huff_less(nodes, heap_idx[right], heap_idx[left])) {
            best = right;
        }
        if (!huff_less(nodes, heap_idx[best], heap_idx[i])) {
            break;
        }
        int32_t tmp = heap_idx[i];
        heap_idx[i] = heap_idx[best];
        heap_idx[best] = tmp;
        i = best;
    }
}

static void huff_sift_up(const huff_node_t *nodes, int32_t *heap_idx, size_t i) {
    while (i > 0) {
        size_t parent = (i - 1) >> 1;
        if (!huff_less(nodes, heap_idx[i], heap_idx[parent])) {
            break;
        }
        int32_t tmp = heap_idx[i];
        heap_idx[i] = heap_idx[parent];
        heap_idx[parent] = tmp;
        i = parent;
    }
}

nnc_status_t nnc_encode_huffman(
    const uint32_t *tokens,
    size_t token_len,
    size_t vocab_size,
    nnc_byte_buf_t *out,
    char *err,
    size_t err_cap
) {
    if (token_len == 0) {
        return NNC_OK;
    }
    if (vocab_size < 1) {
        nnc_set_err(err, err_cap, "vocab_size must be >= 1");
        return NNC_ERR_ARG;
    }

    uint64_t *counts = (uint64_t *)calloc(vocab_size, sizeof(uint64_t));
    if (!counts) {
        nnc_set_err(err, err_cap, "out of memory allocating huffman counts");
        return NNC_ERR_NOMEM;
    }

    size_t active_count = 0;
    uint32_t only_sym = 0;
    for (size_t i = 0; i < token_len; i++) {
        uint32_t sym = tokens[i];
        if (sym >= vocab_size) {
            free(counts);
            nnc_set_err(err, err_cap, "token symbol %u out of vocab_size %zu", sym, vocab_size);
            return NNC_ERR_ARG;
        }
        if (counts[sym] == 0) {
            active_count++;
            only_sym = sym;
        }
        counts[sym]++;
    }

    if (active_count == 1) {
        free(counts);
        if (!nnc_buf_push(out, HUFF_MODE_SINGLE) || !nnc_buf_append_uvarint(out, only_sym)) {
            return NNC_ERR_NOMEM;
        }
        return NNC_OK;
    }

    huff_node_t *nodes = (huff_node_t *)malloc(active_count * 2 * sizeof(huff_node_t));
    int32_t *heap_idx = (int32_t *)malloc(active_count * sizeof(int32_t));
    int *lengths = (int *)calloc(vocab_size, sizeof(int));
    huff_code_t *codes = (huff_code_t *)calloc(vocab_size, sizeof(huff_code_t));
    sym_len_t *ordered = (sym_len_t *)malloc(active_count * sizeof(sym_len_t));
    if (!nodes || !heap_idx || !lengths || !codes || !ordered) {
        free(counts);
        free(nodes);
        free(heap_idx);
        free(lengths);
        free(codes);
        free(ordered);
        nnc_set_err(err, err_cap, "out of memory building huffman tree");
        return NNC_ERR_NOMEM;
    }

    size_t nodes_len = 0;
    size_t heap_len = 0;
    uint32_t uid = 0;
    for (size_t sym = 0; sym < vocab_size; sym++) {
        if (counts[sym] > 0) {
            int32_t nid = (int32_t)nodes_len++;
            nodes[nid] = (huff_node_t){
                .freq = counts[sym],
                .uid = uid++,
                .sym = (int32_t)sym,
                .left = -1,
                .right = -1,
            };
            heap_idx[heap_len++] = nid;
        }
    }
    free(counts);

    for (size_t i = heap_len / 2; i > 0; i--) {
        huff_sift_down(nodes, heap_idx, i - 1, heap_len);
    }

    while (heap_len > 1) {
        int32_t n1 = heap_idx[0];
        heap_idx[0] = heap_idx[--heap_len];
        if (heap_len > 1) {
            huff_sift_down(nodes, heap_idx, 0, heap_len);
        }
        int32_t n2 = heap_idx[0];
        heap_idx[0] = heap_idx[--heap_len];
        if (heap_len > 1) {
            huff_sift_down(nodes, heap_idx, 0, heap_len);
        }
        int32_t parent_id = (int32_t)nodes_len++;
        nodes[parent_id] = (huff_node_t){
            .freq = nodes[n1].freq + nodes[n2].freq,
            .uid = uid++,
            .sym = -1,
            .left = n1,
            .right = n2,
        };
        heap_idx[heap_len++] = parent_id;
        huff_sift_up(nodes, heap_idx, heap_len - 1);
    }
    int32_t root = heap_idx[0];
    free(heap_idx);

    typedef struct {
        int32_t nid;
        int depth;
    } huff_stack_t;
    size_t stack_cap = 128;
    huff_stack_t *stack = (huff_stack_t *)malloc(stack_cap * sizeof(huff_stack_t));
    if (!stack) {
        free(nodes);
        free(lengths);
        free(codes);
        free(ordered);
        return NNC_ERR_NOMEM;
    }
    size_t sp = 1;
    stack[0] = (huff_stack_t){.nid = root, .depth = 0};
    int max_len = 0;
    while (sp > 0) {
        huff_stack_t cur = stack[--sp];
        huff_node_t nd = nodes[cur.nid];
        if (nd.left == -1 && nd.right == -1) {
            lengths[nd.sym] = cur.depth;
            if (cur.depth > max_len) {
                max_len = cur.depth;
            }
        } else {
            if (sp + 2 > stack_cap) {
                stack_cap *= 2;
                huff_stack_t *ns = (huff_stack_t *)realloc(stack, stack_cap * sizeof(huff_stack_t));
                if (!ns) {
                    free(stack);
                    free(nodes);
                    free(lengths);
                    free(codes);
                    free(ordered);
                    return NNC_ERR_NOMEM;
                }
                stack = ns;
            }
            if (nd.right != -1) {
                stack[sp++] = (huff_stack_t){.nid = nd.right, .depth = cur.depth + 1};
            }
            if (nd.left != -1) {
                stack[sp++] = (huff_stack_t){.nid = nd.left, .depth = cur.depth + 1};
            }
        }
    }
    free(stack);
    free(nodes);

    if (max_len > 62) {
        free(lengths);
        free(codes);
        free(ordered);
        nnc_set_err(err, err_cap, "huffman code length %d exceeds 62-bit limit", max_len);
        return NNC_ERR_ARG;
    }

    size_t oi = 0;
    for (size_t sym = 0; sym < vocab_size; sym++) {
        if (lengths[sym] > 0) {
            ordered[oi++] = (sym_len_t){.sym = (uint32_t)sym, .len = lengths[sym]};
        }
    }
    qsort(ordered, oi, sizeof(sym_len_t), cmp_sym_len);

    uint64_t code = 0;
    int prev_len = 0;
    for (size_t i = 0; i < oi; i++) {
        code <<= (ordered[i].len - prev_len);
        codes[ordered[i].sym] = (huff_code_t){.code = code, .width = ordered[i].len};
        code++;
        prev_len = ordered[i].len;
    }
    free(ordered);

    int len_bits = nnc_bits_len_u64((uint64_t)max_len);
    if (len_bits < 1) {
        len_bits = 1;
    }
    int sym_bits = 1;
    if (vocab_size > 1) {
        sym_bits = nnc_bits_len_u64((uint64_t)(vocab_size - 1));
    }

    uint64_t dense_bits = (uint64_t)vocab_size * (uint64_t)len_bits;
    uint64_t sparse_bits = 8ULL + (uint64_t)active_count * (uint64_t)(sym_bits + len_bits);

    bit_writer_t bw = {.out = out, .acc = 0, .bits = 0};
    if (dense_bits <= sparse_bits) {
        if (!nnc_buf_push(out, HUFF_MODE_DENSE) || !nnc_buf_push(out, (uint8_t)max_len)) {
            free(lengths);
            free(codes);
            return NNC_ERR_NOMEM;
        }
        for (size_t sym = 0; sym < vocab_size; sym++) {
            if (!bw_write(&bw, (uint64_t)lengths[sym], len_bits)) {
                free(lengths);
                free(codes);
                return NNC_ERR_NOMEM;
            }
        }
    } else {
        if (!nnc_buf_push(out, HUFF_MODE_SPARSE) ||
            !nnc_buf_push(out, (uint8_t)max_len) ||
            !nnc_buf_append_uvarint(out, active_count)) {
            free(lengths);
            free(codes);
            return NNC_ERR_NOMEM;
        }
        for (size_t sym = 0; sym < vocab_size; sym++) {
            if (lengths[sym] > 0) {
                if (!bw_write(&bw, sym, sym_bits) || !bw_write(&bw, (uint64_t)lengths[sym], len_bits)) {
                    free(lengths);
                    free(codes);
                    return NNC_ERR_NOMEM;
                }
            }
        }
    }
    if (!bw_finish(&bw)) {
        free(lengths);
        free(codes);
        return NNC_ERR_NOMEM;
    }
    free(lengths);

    for (size_t i = 0; i < token_len; i++) {
        huff_code_t c = codes[tokens[i]];
        if (!bw_write(&bw, c.code, c.width)) {
            free(codes);
            return NNC_ERR_NOMEM;
        }
    }
    free(codes);
    if (!bw_finish(&bw)) {
        return NNC_ERR_NOMEM;
    }
    return NNC_OK;
}

nnc_status_t nnc_decode_huffman(
    const uint8_t *buf,
    size_t buf_len,
    size_t *offset,
    size_t token_count,
    size_t vocab_size,
    uint32_t **out_tokens,
    char *err,
    size_t err_cap
) {
    *out_tokens = NULL;
    if (token_count == 0) {
        return NNC_OK;
    }
    size_t off = *offset;
    if (off >= buf_len) {
        nnc_set_err(err, err_cap, "truncated huffman stream");
        return NNC_ERR_FORMAT;
    }
    uint8_t mode = buf[off++];

    if (mode == HUFF_MODE_SINGLE) {
        uint64_t val = 0;
        nnc_status_t st = nnc_decode_uvarint(buf, buf_len, &off, &val, err, err_cap);
        if (st != NNC_OK) {
            return st;
        }
        if (val >= vocab_size) {
            nnc_set_err(err, err_cap, "huffman single symbol %llu exceeds vocab_size %zu",
                        (unsigned long long)val, vocab_size);
            return NNC_ERR_FORMAT;
        }
        uint32_t *toks = (uint32_t *)malloc(token_count * sizeof(uint32_t));
        if (!toks) {
            return NNC_ERR_NOMEM;
        }
        uint32_t only = (uint32_t)val;
        for (size_t i = 0; i < token_count; i++) {
            toks[i] = only;
        }
        *offset = off;
        *out_tokens = toks;
        return NNC_OK;
    }

    if (mode != HUFF_MODE_DENSE && mode != HUFF_MODE_SPARSE) {
        nnc_set_err(err, err_cap, "unsupported huffman mode 0x%02x", mode);
        return NNC_ERR_FORMAT;
    }
    if (off >= buf_len) {
        nnc_set_err(err, err_cap, "truncated huffman max_len byte");
        return NNC_ERR_FORMAT;
    }
    int max_len = (int)buf[off++];
    if (max_len < 1 || max_len > 62) {
        nnc_set_err(err, err_cap, "invalid huffman max_len %d", max_len);
        return NNC_ERR_FORMAT;
    }

    int len_bits = nnc_bits_len_u64((uint64_t)max_len);
    if (len_bits < 1) {
        len_bits = 1;
    }
    int sym_bits = 1;
    if (vocab_size > 1) {
        sym_bits = nnc_bits_len_u64((uint64_t)(vocab_size - 1));
    }

    int *lengths = (int *)calloc(vocab_size, sizeof(int));
    if (!lengths) {
        return NNC_ERR_NOMEM;
    }
    size_t active_seen = 0;

    if (mode == HUFF_MODE_DENSE) {
        size_t table_bytes = (vocab_size * (size_t)len_bits + 7) / 8;
        if (table_bytes > buf_len - off) {
            free(lengths);
            nnc_set_err(err, err_cap, "truncated dense huffman length table");
            return NNC_ERR_FORMAT;
        }
        uint64_t acc = 0;
        int acc_bits = 0;
        size_t pos = off;
        uint64_t mask = (1ULL << len_bits) - 1ULL;
        for (size_t sym = 0; sym < vocab_size; sym++) {
            while (acc_bits < len_bits) {
                acc = (acc << 8) | buf[pos++];
                acc_bits += 8;
            }
            acc_bits -= len_bits;
            int bit_len = (int)((acc >> acc_bits) & mask);
            acc &= acc_bits ? ((1ULL << acc_bits) - 1ULL) : 0ULL;
            if (bit_len > max_len) {
                free(lengths);
                nnc_set_err(err, err_cap, "huffman length %d exceeds max_len %d", bit_len, max_len);
                return NNC_ERR_FORMAT;
            }
            if (bit_len > 0) {
                lengths[sym] = bit_len;
                active_seen++;
            }
        }
        off += table_bytes;
    } else {
        uint64_t ac_val = 0;
        nnc_status_t st = nnc_decode_uvarint(buf, buf_len, &off, &ac_val, err, err_cap);
        if (st != NNC_OK) {
            free(lengths);
            return st;
        }
        if (ac_val < 2 || ac_val > vocab_size) {
            free(lengths);
            nnc_set_err(err, err_cap, "invalid sparse huffman active_count %llu",
                        (unsigned long long)ac_val);
            return NNC_ERR_FORMAT;
        }
        size_t active_count = (size_t)ac_val;
        size_t entry_bits = (size_t)(sym_bits + len_bits);
        size_t table_bytes = (active_count * entry_bits + 7) / 8;
        if (table_bytes > buf_len - off) {
            free(lengths);
            nnc_set_err(err, err_cap, "truncated sparse huffman length table");
            return NNC_ERR_FORMAT;
        }
        uint64_t acc = 0;
        int acc_bits = 0;
        size_t pos = off;
        uint64_t sym_mask = (1ULL << sym_bits) - 1ULL;
        uint64_t len_mask = (1ULL << len_bits) - 1ULL;
        for (size_t i = 0; i < active_count; i++) {
            while (acc_bits < (int)entry_bits) {
                acc = (acc << 8) | buf[pos++];
                acc_bits += 8;
            }
            acc_bits -= sym_bits;
            size_t sym = (size_t)((acc >> acc_bits) & sym_mask);
            acc &= acc_bits ? ((1ULL << acc_bits) - 1ULL) : 0ULL;
            acc_bits -= len_bits;
            int bit_len = (int)((acc >> acc_bits) & len_mask);
            acc &= acc_bits ? ((1ULL << acc_bits) - 1ULL) : 0ULL;
            if (sym >= vocab_size) {
                free(lengths);
                nnc_set_err(err, err_cap, "invalid huffman symbol %zu", sym);
                return NNC_ERR_FORMAT;
            }
            if (lengths[sym] != 0) {
                free(lengths);
                nnc_set_err(err, err_cap, "duplicate huffman symbol %zu", sym);
                return NNC_ERR_FORMAT;
            }
            if (bit_len == 0 || bit_len > max_len) {
                free(lengths);
                nnc_set_err(err, err_cap, "invalid huffman length %d for symbol %zu", bit_len, sym);
                return NNC_ERR_FORMAT;
            }
            lengths[sym] = bit_len;
            active_seen++;
        }
        off += table_bytes;
    }

    if (active_seen < 2) {
        free(lengths);
        nnc_set_err(err, err_cap, "huffman table must contain at least 2 active symbols");
        return NNC_ERR_FORMAT;
    }

    uint64_t kraft_sum = 0;
    int counts_by_len[64] = {0};
    sym_len_t *ordered = (sym_len_t *)malloc(active_seen * sizeof(sym_len_t));
    uint32_t *sorted_syms = (uint32_t *)malloc(active_seen * sizeof(uint32_t));
    if (!ordered || !sorted_syms) {
        free(lengths);
        free(ordered);
        free(sorted_syms);
        return NNC_ERR_NOMEM;
    }
    size_t oi = 0;
    for (size_t sym = 0; sym < vocab_size; sym++) {
        int bl = lengths[sym];
        if (bl > 0) {
            kraft_sum += 1ULL << (max_len - bl);
            counts_by_len[bl]++;
            ordered[oi++] = (sym_len_t){.sym = (uint32_t)sym, .len = bl};
        }
    }
    free(lengths);

    if (kraft_sum != (1ULL << max_len)) {
        free(ordered);
        free(sorted_syms);
        nnc_set_err(err, err_cap, "invalid huffman code lengths (kraft sum mismatch)");
        return NNC_ERR_FORMAT;
    }

    qsort(ordered, oi, sizeof(sym_len_t), cmp_sym_len);
    uint32_t lut[1 << HUFF_FAST_BITS];
    memset(lut, 0, sizeof(lut));
    uint64_t can_code = 0;
    int prev_len = 0;
    for (size_t i = 0; i < oi; i++) {
        sorted_syms[i] = ordered[i].sym;
        can_code <<= (ordered[i].len - prev_len);
        if (ordered[i].len <= HUFF_FAST_BITS) {
            int shift = HUFF_FAST_BITS - ordered[i].len;
            uint64_t base = can_code << shift;
            uint64_t fill_cnt = 1ULL << shift;
            uint32_t entry = (ordered[i].sym << 8) | (uint32_t)ordered[i].len;
            for (uint64_t j = 0; j < fill_cnt; j++) {
                lut[base + j] = entry;
            }
        }
        can_code++;
        prev_len = ordered[i].len;
    }
    free(ordered);

    uint32_t *tokens = (uint32_t *)malloc(token_count * sizeof(uint32_t));
    if (!tokens) {
        free(sorted_syms);
        return NNC_ERR_NOMEM;
    }

    size_t byte_pos = off;
    uint64_t acc = 0;
    int bits_left = 0;
    const uint64_t fast_mask = (1ULL << HUFF_FAST_BITS) - 1ULL;

    for (size_t t = 0; t < token_count; t++) {
        while (bits_left < HUFF_FAST_BITS && byte_pos < buf_len) {
            acc = (acc << 8) | buf[byte_pos++];
            bits_left += 8;
        }
        if (bits_left == 0) {
            free(sorted_syms);
            free(tokens);
            nnc_set_err(err, err_cap, "truncated huffman bitstream");
            return NNC_ERR_FORMAT;
        }
        uint64_t idx = (bits_left >= HUFF_FAST_BITS)
            ? ((acc >> (bits_left - HUFF_FAST_BITS)) & fast_mask)
            : ((acc << (HUFF_FAST_BITS - bits_left)) & fast_mask);
        uint32_t entry = lut[idx];
        int entry_len = (int)(entry & 0xFFU);
        if (entry_len > 0 && entry_len <= bits_left) {
            tokens[t] = entry >> 8;
            bits_left -= entry_len;
            acc &= bits_left ? ((1ULL << bits_left) - 1ULL) : 0ULL;
            continue;
        }

        int64_t code = 0;
        int64_t first = 0;
        int index = 0;
        int64_t decoded = -1;
        for (int bit_len = 1; bit_len <= max_len; bit_len++) {
            if (bits_left == 0) {
                if (byte_pos >= buf_len) {
                    free(sorted_syms);
                    free(tokens);
                    nnc_set_err(err, err_cap, "truncated huffman bitstream");
                    return NNC_ERR_FORMAT;
                }
                acc = buf[byte_pos++];
                bits_left = 8;
            }
            bits_left--;
            int64_t bit = (int64_t)((acc >> bits_left) & 1ULL);
            acc &= bits_left ? ((1ULL << bits_left) - 1ULL) : 0ULL;
            code = (code << 1) | bit;
            int64_t cnt = counts_by_len[bit_len];
            if (code - cnt < first) {
                decoded = (int64_t)sorted_syms[index + (int)(code - first)];
                break;
            }
            index += (int)cnt;
            first = (first + cnt) << 1;
        }
        if (decoded < 0) {
            free(sorted_syms);
            free(tokens);
            nnc_set_err(err, err_cap, "invalid huffman codeword encountered");
            return NNC_ERR_FORMAT;
        }
        tokens[t] = (uint32_t)decoded;
    }

    free(sorted_syms);
    byte_pos -= (size_t)(bits_left / 8);
    *offset = byte_pos;
    *out_tokens = tokens;
    return NNC_OK;
}
