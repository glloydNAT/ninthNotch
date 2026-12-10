#ifndef NNC_INTERNAL_H
#define NNC_INTERNAL_H

#include "nnc.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline void nnc_set_err(char *err, size_t cap, const char *fmt, ...) {
    if (!err || cap == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, cap, fmt, ap);
    va_end(ap);
}

static inline int nnc_bits_len_u64(uint64_t v) {
    if (v == 0) {
        return 0;
    }
    return 64 - __builtin_clzll(v);
}

/* Dynamic byte buffer */
typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} nnc_byte_buf_t;

static inline bool nnc_buf_reserve(nnc_byte_buf_t *b, size_t extra) {
    if (extra > SIZE_MAX - b->len) {
        return false;
    }
    size_t needed = b->len + extra;
    if (needed <= b->cap) {
        return true;
    }
    size_t new_cap = b->cap ? b->cap : 64;
    while (new_cap < needed) {
        if (new_cap > SIZE_MAX / 2) {
            new_cap = needed;
            break;
        }
        new_cap *= 2;
    }
    uint8_t *p = (uint8_t *)realloc(b->data, new_cap);
    if (!p) {
        return false;
    }
    b->data = p;
    b->cap = new_cap;
    return true;
}

static inline bool nnc_buf_push(nnc_byte_buf_t *b, uint8_t v) {
    if (!nnc_buf_reserve(b, 1)) {
        return false;
    }
    b->data[b->len++] = v;
    return true;
}

static inline bool nnc_buf_append(nnc_byte_buf_t *b, const uint8_t *src, size_t n) {
    if (n == 0) {
        return true;
    }
    if (!nnc_buf_reserve(b, n)) {
        return false;
    }
    memcpy(b->data + b->len, src, n);
    b->len += n;
    return true;
}

static inline bool nnc_buf_append_uvarint(nnc_byte_buf_t *b, uint64_t v) {
    if (!nnc_buf_reserve(b, 10)) {
        return false;
    }
    while (v >= 0x80) {
        b->data[b->len++] = (uint8_t)((v & 0x7FU) | 0x80U);
        v >>= 7;
    }
    b->data[b->len++] = (uint8_t)v;
    return true;
}

static inline nnc_status_t nnc_decode_uvarint(
    const uint8_t *buf,
    size_t len,
    size_t *offset,
    uint64_t *out_val,
    char *err,
    size_t err_cap
) {
    uint64_t val = 0;
    int shift = 0;
    size_t off = *offset;
    for (int i = 0; i < 10; i++) {
        if (off >= len) {
            nnc_set_err(err, err_cap, "unexpected end of NNC1 data reading varint");
            return NNC_ERR_FORMAT;
        }
        uint8_t byte = buf[off++];
        if (i == 9 && byte > 1) {
            nnc_set_err(err, err_cap, "varint overflow reading 64-bit value");
            return NNC_ERR_FORMAT;
        }
        val |= ((uint64_t)(byte & 0x7FU)) << shift;
        if ((byte & 0x80U) == 0) {
            *offset = off;
            *out_val = val;
            return NNC_OK;
        }
        shift += 7;
    }
    nnc_set_err(err, err_cap, "varint exceeds 64-bit range");
    return NNC_ERR_FORMAT;
}

/* Stage 3 structures and reusable workspace */
#define NNC_PAIR_BUCKET_CAP 4096

typedef struct {
    int32_t a;
    int32_t b;
    int32_t head;
    int32_t tail;
    int32_t count;
    int32_t q_prev;
    int32_t q_next;
    int32_t in_bucket;
    bool in_heap;
} nnc_pair_rec_t;

typedef struct {
    uint64_t *keys;
    int32_t *vals;
    size_t cap;
} nnc_pair_table_ws_t;

typedef struct {
    uint64_t *keys;
    uint64_t *vals;
    int32_t *ids;
    size_t cap;
} nnc_large_val_map_t;

typedef struct {
    int32_t *syms;
    size_t syms_cap;
    int32_t *prev_idx;
    int32_t *next_idx;
    int32_t *occ_prev;
    int32_t *occ_next;
    int32_t *pair_id_at;
    size_t n_cap;

    nnc_pair_rec_t *pairs;
    size_t pairs_cap;

    uint64_t *table_keys;
    int32_t *table_vals;
    size_t table_cap;

    int32_t *l_heap;
    size_t l_heap_cap;

    nnc_large_val_map_t large_map;
} nnc_tokenizer_ws_t;

typedef struct {
    uint64_t *base_intervals;
    size_t base_len;
    nnc_pair_entry_t *pair_dict;
    size_t dict_len;
    uint32_t *token_stream;
    size_t token_len;
} nnc_tokenization_result_t;

typedef struct {
    nnc_tokenizer_ws_t tok;
    uint64_t *intervals;
    size_t intervals_cap;
    uint64_t *rle_seq;
    size_t rle_cap;
    uint8_t *invert_buf;
    size_t invert_cap;
} nnc_compress_ws_t;

/* Internal bitstream helpers */
void nnc_invert_bytes_into(const uint8_t *src, uint8_t *dst, size_t len);
void nnc_invert_bytes_inplace(uint8_t *buf, size_t len);
nnc_status_t nnc_extract_ones_and_intervals_ws(
    const uint8_t *data,
    size_t len,
    nnc_bit_order_t order,
    size_t cap_hint,
    uint64_t **scratch_buf,
    size_t *scratch_cap,
    uint64_t *out_ones_count,
    size_t *out_len,
    char *err,
    size_t err_cap
);
nnc_status_t nnc_encode_zero_rle_ws(
    const uint64_t *intervals,
    size_t len,
    uint64_t **scratch_buf,
    size_t *scratch_cap,
    size_t *out_len,
    char *err,
    size_t err_cap
);

/* Internal tokenizer helpers */
void nnc_tokenizer_ws_free(nnc_tokenizer_ws_t *ws);
void nnc_compress_ws_free(nnc_compress_ws_t *ws);
void nnc_free_tokenization_result(nnc_tokenization_result_t *res);

nnc_status_t nnc_tokenize_intervals_ws(
    const uint64_t *intervals,
    size_t len,
    int min_pair_count,
    int max_merges,
    nnc_tokenizer_ws_t *ws,
    nnc_tokenization_result_t *out,
    char *err,
    size_t err_cap
);
nnc_status_t nnc_apply_pair_dictionary_ws(
    const uint64_t *intervals,
    size_t len,
    const uint64_t *base_intervals,
    size_t base_len,
    const nnc_pair_entry_t *pair_dict,
    size_t dict_len,
    nnc_tokenizer_ws_t *ws,
    uint32_t **out_tokens,
    size_t *out_token_len,
    bool *out_ok,
    char *err,
    size_t err_cap
);
nnc_status_t nnc_expand_tokens(
    const uint32_t *token_stream,
    size_t token_len,
    const nnc_pair_entry_t *pair_dict,
    size_t dict_len,
    const uint64_t *base_intervals,
    size_t base_len,
    uint64_t **out_intervals,
    size_t *out_len,
    char *err,
    size_t err_cap
);

/* Internal entropy helpers */
nnc_status_t nnc_encode_huffman(
    const uint32_t *tokens,
    size_t token_len,
    size_t vocab_size,
    nnc_byte_buf_t *out,
    char *err,
    size_t err_cap
);
nnc_status_t nnc_decode_huffman(
    const uint8_t *buf,
    size_t buf_len,
    size_t *offset,
    size_t token_count,
    size_t vocab_size,
    uint32_t **out_tokens,
    char *err,
    size_t err_cap
);

/* Internal anchor selector exposed for C unit tests */
bool nnc_choose_anchor(
    uint64_t ones_count,
    uint64_t total_bits,
    nnc_anchor_mode_t mode,
    bool has_prev_dict,
    bool prev_zero_anchor
);

#endif /* NNC_INTERNAL_H */
