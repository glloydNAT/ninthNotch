#define _POSIX_C_SOURCE 200809L
#include "nnc_internal.h"

#include <errno.h>
#include <math.h>
#include <time.h>

#define SUB_WINDOW_SIZE 2048
#define MIN_ADAPTIVE_CHUNK_SZ 4096

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

nnc_compress_options_t nnc_default_options(void) {
    return (nnc_compress_options_t){
        .bit_order = NNC_BIT_MSB,
        .anchor = NNC_ANCHOR_AUTO,
        .min_pair_count = 3,
        .max_merges = -1,
        .zero_rle = -1,
        .use_huffman = -1,
        .disable_raw_fallback = false,
        .chunk_size = NNC_DEFAULT_CHUNK_SIZE,
    };
}

const char *nnc_anchor_mode_str(nnc_anchor_mode_t mode) {
    switch (mode) {
        case NNC_ANCHOR_ONES:
            return "ones";
        case NNC_ANCHOR_ZEROS:
            return "zeros";
        default:
            return "auto";
    }
}

nnc_status_t nnc_parse_anchor_mode(const char *s, nnc_anchor_mode_t *out) {
    if (!s || !out) {
        return NNC_ERR_ARG;
    }
    if (strcmp(s, "auto") == 0) {
        *out = NNC_ANCHOR_AUTO;
        return NNC_OK;
    }
    if (strcmp(s, "ones") == 0) {
        *out = NNC_ANCHOR_ONES;
        return NNC_OK;
    }
    if (strcmp(s, "zeros") == 0) {
        *out = NNC_ANCHOR_ZEROS;
        return NNC_OK;
    }
    return NNC_ERR_ARG;
}

void nnc_compress_ws_free(nnc_compress_ws_t *ws) {
    if (!ws) {
        return;
    }
    nnc_tokenizer_ws_free(&ws->tok);
    free(ws->intervals);
    free(ws->rle_seq);
    free(ws->invert_buf);
    memset(ws, 0, sizeof(*ws));
}

static uint8_t *ws_invert_bytes(nnc_compress_ws_t *ws, const uint8_t *data, size_t len) {
    if (len == 0) {
        return NULL;
    }
    if (ws->invert_cap < len) {
        uint8_t *p = (uint8_t *)realloc(ws->invert_buf, len);
        if (!p) {
            return NULL;
        }
        ws->invert_buf = p;
        ws->invert_cap = len;
    }
    nnc_invert_bytes_into(data, ws->invert_buf, len);
    return ws->invert_buf;
}

typedef struct {
    bool zero_rle;
    bool zero_anchor;
    uint64_t *base_intervals;
    size_t base_len;
    nnc_pair_entry_t *pair_dict;
    size_t dict_len;
} dict_state_t;

static void free_dict_state(dict_state_t *ds) {
    if (!ds) {
        return;
    }
    free(ds->base_intervals);
    free(ds->pair_dict);
    free(ds);
}

static dict_state_t *make_dict_state(
    bool zero_rle,
    bool zero_anchor,
    const uint64_t *base_intervals,
    size_t base_len,
    const nnc_pair_entry_t *pair_dict,
    size_t dict_len
) {
    dict_state_t *ds = (dict_state_t *)calloc(1, sizeof(dict_state_t));
    if (!ds) {
        return NULL;
    }
    ds->zero_rle = zero_rle;
    ds->zero_anchor = zero_anchor;
    ds->base_len = base_len;
    ds->dict_len = dict_len;
    if (base_len > 0) {
        ds->base_intervals = (uint64_t *)malloc(base_len * sizeof(uint64_t));
        if (!ds->base_intervals) {
            free(ds);
            return NULL;
        }
        memcpy(ds->base_intervals, base_intervals, base_len * sizeof(uint64_t));
    }
    if (dict_len > 0) {
        ds->pair_dict = (nnc_pair_entry_t *)malloc(dict_len * sizeof(nnc_pair_entry_t));
        if (!ds->pair_dict) {
            free(ds->base_intervals);
            free(ds);
            return NULL;
        }
        memcpy(ds->pair_dict, pair_dict, dict_len * sizeof(nnc_pair_entry_t));
    }
    return ds;
}

bool nnc_choose_anchor(
    uint64_t ones_count,
    uint64_t total_bits,
    nnc_anchor_mode_t mode,
    bool has_prev_dict,
    bool prev_zero_anchor
) {
    if (mode == NNC_ANCHOR_ONES) {
        return false;
    }
    if (mode == NNC_ANCHOR_ZEROS) {
        return true;
    }
    if (!has_prev_dict) {
        return ones_count > (total_bits / 2);
    }
    if (prev_zero_anchor) {
        uint64_t zeros_count = total_bits - ones_count;
        return zeros_count * 10ULL <= total_bits * 6ULL;
    }
    return ones_count * 10ULL > total_bits * 6ULL;
}

static bool is_likely_incompressible(const uint8_t *data, size_t n) {
    if (n < 256) {
        return false;
    }
    size_t counts[256] = {0};
    for (size_t i = 0; i < n; i++) {
        counts[data[i]]++;
    }
    double nf = (double)n;
    double entropy = 0.0;
    for (int b = 0; b < 256; b++) {
        if (counts[b] > 0) {
            double p = (double)counts[b] / nf;
            entropy -= p * log2(p);
        }
    }
    if (entropy < 7.75) {
        return false;
    }

    uint8_t sample_buf[4096];
    const uint8_t *sample = data;
    size_t sample_len = n;
    if (n > 4096) {
        memcpy(sample_buf, data, 2048);
        memcpy(sample_buf + 2048, data + (n - 2048), 2048);
        sample = sample_buf;
        sample_len = 4096;
    }

    uint64_t seen[1024] = {0};
    size_t unique = 0;
    size_t total_bigrams = sample_len - 1;
    for (size_t i = 0; i < total_bigrams; i++) {
        uint16_t idx = (uint16_t)(((uint16_t)sample[i] << 8) | sample[i + 1]);
        uint16_t word = idx >> 6;
        uint64_t bit = 1ULL << (idx & 63U);
        if ((seen[word] & bit) == 0) {
            seen[word] |= bit;
            unique++;
        }
    }
    return ((double)unique / (double)total_bigrams) >= 0.94;
}

static bool should_use_zero_rle(const uint64_t *intervals, size_t len) {
    if (len < 2) {
        return false;
    }
    size_t saved = 0;
    size_t run = 0;
    for (size_t i = 0; i < len; i++) {
        if (intervals[i] == 0) {
            run++;
        } else {
            if (run >= 2) {
                saved += run - 1;
            }
            run = 0;
        }
    }
    if (run >= 2) {
        saved += run - 1;
    }
    return saved * 20 >= len;
}

static bool pack_tokens(const uint32_t *tokens, size_t count, int bit_width, nnc_byte_buf_t *out) {
    if (count == 0) {
        return true;
    }
    size_t exp_bytes = (count * (size_t)bit_width + 7) / 8;
    if (!nnc_buf_reserve(out, exp_bytes)) {
        return false;
    }
    uint64_t acc = 0;
    int acc_bits = 0;
    for (size_t i = 0; i < count; i++) {
        acc = (acc << bit_width) | tokens[i];
        acc_bits += bit_width;
        while (acc_bits >= 8) {
            acc_bits -= 8;
            out->data[out->len++] = (uint8_t)((acc >> acc_bits) & 0xFFU);
            acc &= acc_bits ? ((1ULL << acc_bits) - 1ULL) : 0ULL;
        }
    }
    if (acc_bits > 0) {
        out->data[out->len++] = (uint8_t)((acc << (8 - acc_bits)) & 0xFFU);
    }
    return true;
}

static nnc_status_t unpack_tokens(
    const uint8_t *buf,
    size_t buf_len,
    size_t *offset,
    size_t count,
    int bit_width,
    size_t vocab_size,
    uint32_t **out_tokens,
    char *err,
    size_t err_cap
) {
    *out_tokens = NULL;
    if (count > SIZE_MAX / (size_t)bit_width) {
        nnc_set_err(err, err_cap, "token stream size overflow");
        return NNC_ERR_FORMAT;
    }
    size_t exp_bytes = (count * (size_t)bit_width + 7) / 8;
    size_t off = *offset;
    if (exp_bytes > buf_len - off) {
        nnc_set_err(err, err_cap, "truncated token stream: expected %zu bytes, found %zu",
                    exp_bytes, buf_len - off);
        return NNC_ERR_FORMAT;
    }
    if (count == 0) {
        return NNC_OK;
    }

    uint32_t *tokens = (uint32_t *)malloc(count * sizeof(uint32_t));
    if (!tokens) {
        return NNC_ERR_NOMEM;
    }
    uint64_t mask = (1ULL << bit_width) - 1ULL;
    uint64_t acc = 0;
    int acc_bits = 0;
    size_t end_off = off + exp_bytes;
    size_t tok_i = 0;

    for (size_t idx = off; idx < end_off; idx++) {
        acc = (acc << 8) | buf[idx];
        acc_bits += 8;
        while (acc_bits >= bit_width && tok_i < count) {
            acc_bits -= bit_width;
            uint32_t sym = (uint32_t)((acc >> acc_bits) & mask);
            if (sym >= vocab_size) {
                free(tokens);
                nnc_set_err(err, err_cap, "decoded token ID %u exceeds vocabulary size %zu", sym, vocab_size);
                return NNC_ERR_FORMAT;
            }
            tokens[tok_i++] = sym;
            acc &= acc_bits ? ((1ULL << acc_bits) - 1ULL) : 0ULL;
        }
    }
    *offset = end_off;
    *out_tokens = tokens;
    return NNC_OK;
}

static nnc_status_t serialize_token_body(
    nnc_byte_buf_t *prefix,
    const uint32_t *tokens,
    size_t token_len,
    size_t vocab_size,
    int use_huffman,
    int *out_bit_width,
    char *out_entropy_mode,
    char *err,
    size_t err_cap
) {
    int bit_width = 1;
    if (vocab_size > 1) {
        bit_width = nnc_bits_len_u64((uint64_t)(vocab_size - 1));
    }
    if (!nnc_buf_append_uvarint(prefix, token_len)) {
        return NNC_ERR_NOMEM;
    }

    nnc_byte_buf_t fixed_body = {0};
    if (!pack_tokens(tokens, token_len, bit_width, &fixed_body)) {
        free(fixed_body.data);
        return NNC_ERR_NOMEM;
    }

    bool allow_huff = (use_huffman != 0);
    bool force_huff = (use_huffman == 1);
    strcpy(out_entropy_mode, "fixed");

    if (allow_huff && token_len > 0) {
        nnc_byte_buf_t huff_body = {0};
        nnc_status_t st = nnc_encode_huffman(tokens, token_len, vocab_size, &huff_body, err, err_cap);
        if (st != NNC_OK) {
            free(huff_body.data);
            free(fixed_body.data);
            return st;
        }
        if (force_huff || huff_body.len < fixed_body.len) {
            prefix->data[4] |= NNC_FLAG_HUFFMAN;
            bool ok = nnc_buf_append(prefix, huff_body.data, huff_body.len);
            free(huff_body.data);
            free(fixed_body.data);
            if (!ok) {
                return NNC_ERR_NOMEM;
            }
            strcpy(out_entropy_mode, "huffman");
            *out_bit_width = bit_width;
            return NNC_OK;
        }
        free(huff_body.data);
    }

    bool ok = nnc_buf_append(prefix, fixed_body.data, fixed_body.len);
    free(fixed_body.data);
    if (!ok) {
        return NNC_ERR_NOMEM;
    }
    *out_bit_width = bit_width;
    return NNC_OK;
}

static nnc_status_t serialize_nnc_candidate(
    nnc_bit_order_t order,
    uint64_t anchor_ones,
    const nnc_tokenization_result_t *tok,
    bool zero_rle,
    bool zero_anchor,
    int use_huffman,
    nnc_byte_buf_t *out,
    int *out_bw,
    char *out_entropy,
    char *err,
    size_t err_cap
) {
    uint8_t flags = 0;
    if (order == NNC_BIT_LSB) {
        flags |= NNC_FLAG_LSB;
    }
    if (zero_rle) {
        flags |= NNC_FLAG_ZERO_RLE;
    }
    if (zero_anchor) {
        flags |= NNC_FLAG_ZERO_ANCHOR;
    }

    if (!nnc_buf_append(out, (const uint8_t *)NNC_MAGIC, 4) ||
        !nnc_buf_push(out, flags) ||
        !nnc_buf_append_uvarint(out, anchor_ones) ||
        !nnc_buf_append_uvarint(out, tok->base_len)) {
        return NNC_ERR_NOMEM;
    }
    for (size_t i = 0; i < tok->base_len; i++) {
        if (!nnc_buf_append_uvarint(out, tok->base_intervals[i])) {
            return NNC_ERR_NOMEM;
        }
    }
    if (!nnc_buf_append_uvarint(out, tok->dict_len)) {
        return NNC_ERR_NOMEM;
    }
    for (size_t i = 0; i < tok->dict_len; i++) {
        if (!nnc_buf_append_uvarint(out, tok->pair_dict[i].left) ||
            !nnc_buf_append_uvarint(out, tok->pair_dict[i].right)) {
            return NNC_ERR_NOMEM;
        }
    }
    return serialize_token_body(
        out, tok->token_stream, tok->token_len, tok->base_len + tok->dict_len,
        use_huffman, out_bw, out_entropy, err, err_cap
    );
}

static nnc_status_t serialize_reused_dict_block(
    nnc_bit_order_t order,
    uint64_t anchor_ones,
    const uint32_t *tokens,
    size_t token_len,
    size_t vocab_size,
    bool zero_rle,
    bool zero_anchor,
    int use_huffman,
    nnc_byte_buf_t *out,
    int *out_bw,
    char *out_entropy,
    char *err,
    size_t err_cap
) {
    uint8_t flags = NNC_FLAG_REUSE_DICT;
    if (order == NNC_BIT_LSB) {
        flags |= NNC_FLAG_LSB;
    }
    if (zero_rle) {
        flags |= NNC_FLAG_ZERO_RLE;
    }
    if (zero_anchor) {
        flags |= NNC_FLAG_ZERO_ANCHOR;
    }
    if (!nnc_buf_append(out, (const uint8_t *)NNC_MAGIC, 4) ||
        !nnc_buf_push(out, flags) ||
        !nnc_buf_append_uvarint(out, anchor_ones)) {
        return NNC_ERR_NOMEM;
    }
    return serialize_token_body(out, tokens, token_len, vocab_size, use_huffman, out_bw, out_entropy, err, err_cap);
}

static nnc_status_t make_raw_fallback(
    const uint8_t *data,
    size_t len,
    nnc_bit_order_t order,
    uint64_t ones_count,
    size_t interval_count,
    double extract_sec,
    double tokenize_sec,
    nnc_byte_buf_t *out,
    nnc_compression_metrics_t *out_metrics
) {
    double ts0 = now_sec();
    uint8_t flags = NNC_FLAG_RAW | (order == NNC_BIT_LSB ? NNC_FLAG_LSB : 0);
    if (!nnc_buf_reserve(out, 5 + len)) {
        return NNC_ERR_NOMEM;
    }
    nnc_buf_append(out, (const uint8_t *)NNC_MAGIC, 4);
    nnc_buf_push(out, flags);
    nnc_buf_append(out, data, len);
    double serialize_sec = now_sec() - ts0;

    if (out_metrics) {
        memset(out_metrics, 0, sizeof(*out_metrics));
        out_metrics->input_bytes = len;
        out_metrics->compressed_bytes = out->len;
        out_metrics->ratio = len ? (double)out->len / (double)len : 0.0;
        out_metrics->bit_order = order;
        strcpy(out_metrics->anchor, "raw");
        strcpy(out_metrics->mode, "raw");
        out_metrics->zero_rle = false;
        strcpy(out_metrics->entropy_coding, "raw");
        out_metrics->ones_count = ones_count;
        out_metrics->interval_count = interval_count;
        out_metrics->bit_width = 8;
        out_metrics->extract_seconds = extract_sec;
        out_metrics->tokenize_seconds = tokenize_sec;
        out_metrics->serialize_seconds = serialize_sec;
        out_metrics->chunk_count = 1;
    }
    return NNC_OK;
}

static nnc_status_t compress_block_with_optional_dict(
    const uint8_t *data,
    size_t len,
    const nnc_compress_options_t *opts,
    dict_state_t **prev_dict_io,
    nnc_compress_ws_t *ws,
    nnc_byte_buf_t *out_payload,
    nnc_compression_metrics_t *out_metrics,
    char *err,
    size_t err_cap
) {
    memset(out_payload, 0, sizeof(*out_payload));
    if (!opts->disable_raw_fallback && is_likely_incompressible(data, len)) {
        double t0 = now_sec();
        uint64_t ones = nnc_count_ones(data, len);
        double t1 = now_sec();
        return make_raw_fallback(data, len, opts->bit_order, ones, (size_t)ones + 1, t1 - t0, 0.0, out_payload, out_metrics);
    }

    dict_state_t *prev_dict = *prev_dict_io;

    double t0 = now_sec();
    uint64_t orig_ones = 0;
    uint64_t anchor_ones = 0;
    size_t raw_len = 0;
    bool zero_anchor = false;
    uint64_t total_bits = (uint64_t)len * 8ULL;

    if (opts->anchor == NNC_ANCHOR_AUTO) {
        orig_ones = nnc_count_ones(data, len);
        zero_anchor = nnc_choose_anchor(
            orig_ones, total_bits, opts->anchor, prev_dict != NULL,
            prev_dict ? prev_dict->zero_anchor : false
        );
        const uint8_t *working = data;
        uint64_t exp_ones = orig_ones;
        if (zero_anchor && len > 0) {
            working = ws_invert_bytes(ws, data, len);
            if (!working) {
                return NNC_ERR_NOMEM;
            }
            exp_ones = total_bits - orig_ones;
        }
        nnc_status_t st = nnc_extract_ones_and_intervals_ws(
            working, len, opts->bit_order, (size_t)(exp_ones + 1),
            &ws->intervals, &ws->intervals_cap, &anchor_ones, &raw_len, err, err_cap
        );
        if (st != NNC_OK) {
            return st;
        }
    } else {
        zero_anchor = (opts->anchor == NNC_ANCHOR_ZEROS);
        const uint8_t *working = data;
        if (zero_anchor && len > 0) {
            working = ws_invert_bytes(ws, data, len);
            if (!working) {
                return NNC_ERR_NOMEM;
            }
        }
        nnc_status_t st = nnc_extract_ones_and_intervals_ws(
            working, len, opts->bit_order, len * 2 + 1,
            &ws->intervals, &ws->intervals_cap, &anchor_ones, &raw_len, err, err_cap
        );
        if (st != NNC_OK) {
            return st;
        }
        orig_ones = zero_anchor ? (total_bits - anchor_ones) : anchor_ones;
    }
    double t1 = now_sec();
    double extract_sec = t1 - t0;
    const char *anchor_tag = zero_anchor ? "zeros" : "ones";

    bool use_rle = (opts->zero_rle >= 0) ? (opts->zero_rle != 0) : should_use_zero_rle(ws->intervals, raw_len);

    double tt0 = now_sec();
    const uint64_t *seq = ws->intervals;
    size_t seq_len = raw_len;
    if (use_rle) {
        nnc_status_t st = nnc_encode_zero_rle_ws(
            ws->intervals, raw_len, &ws->rle_seq, &ws->rle_cap, &seq_len, err, err_cap
        );
        if (st != NNC_OK) {
            return st;
        }
        seq = ws->rle_seq;
    }

    nnc_byte_buf_t reuse_payload = {0};
    size_t reuse_tok_len = 0;
    int reuse_bw = 1;
    char reuse_entropy[16] = "fixed";
    bool reuse_ok = false;

    if (prev_dict && use_rle == prev_dict->zero_rle && zero_anchor == prev_dict->zero_anchor) {
        uint32_t *reused_tokens = NULL;
        nnc_status_t st = nnc_apply_pair_dictionary_ws(
            seq, seq_len, prev_dict->base_intervals, prev_dict->base_len,
            prev_dict->pair_dict, prev_dict->dict_len, &ws->tok,
            &reused_tokens, &reuse_tok_len, &reuse_ok, err, err_cap
        );
        if (st != NNC_OK) {
            free(reused_tokens);
            return st;
        }
        if (reuse_ok) {
            st = serialize_reused_dict_block(
                opts->bit_order, anchor_ones, reused_tokens, reuse_tok_len,
                prev_dict->base_len + prev_dict->dict_len, use_rle, zero_anchor,
                opts->use_huffman, &reuse_payload, &reuse_bw, reuse_entropy, err, err_cap
            );
            free(reused_tokens);
            if (st != NNC_OK) {
                free(reuse_payload.data);
                return st;
            }
            if (reuse_payload.len <= 128 || reuse_tok_len * 4 <= seq_len) {
                double t_done = now_sec();
                if (!opts->disable_raw_fallback && reuse_payload.len >= 5 + len) {
                    free(reuse_payload.data);
                    return make_raw_fallback(
                        data, len, opts->bit_order, orig_ones, (size_t)orig_ones + 1,
                        extract_sec, t_done - tt0, out_payload, out_metrics
                    );
                }
                *out_payload = reuse_payload;
                if (out_metrics) {
                    memset(out_metrics, 0, sizeof(*out_metrics));
                    out_metrics->input_bytes = len;
                    out_metrics->compressed_bytes = reuse_payload.len;
                    out_metrics->ratio = len ? (double)reuse_payload.len / (double)len : 0.0;
                    out_metrics->bit_order = opts->bit_order;
                    strcpy(out_metrics->anchor, anchor_tag);
                    strcpy(out_metrics->mode, "nnc");
                    out_metrics->zero_rle = use_rle;
                    strcpy(out_metrics->entropy_coding, reuse_entropy);
                    out_metrics->ones_count = orig_ones;
                    out_metrics->interval_count = raw_len;
                    out_metrics->token_stream_length = reuse_tok_len;
                    out_metrics->bit_width = reuse_bw;
                    out_metrics->extract_seconds = extract_sec;
                    out_metrics->tokenize_seconds = t_done - tt0;
                    out_metrics->chunk_count = 1;
                }
                return NNC_OK;
            }
        }
    }

    nnc_tokenization_result_t tok;
    nnc_status_t st = nnc_tokenize_intervals_ws(
        seq, seq_len, opts->min_pair_count, opts->max_merges, &ws->tok, &tok, err, err_cap
    );
    if (st != NNC_OK) {
        free(reuse_payload.data);
        return st;
    }
    double tt1 = now_sec();

    double ts0 = now_sec();
    nnc_byte_buf_t cand = {0};
    int cand_bw = 1;
    char cand_entropy[16] = "fixed";
    st = serialize_nnc_candidate(
        opts->bit_order, anchor_ones, &tok, use_rle, zero_anchor,
        opts->use_huffman, &cand, &cand_bw, cand_entropy, err, err_cap
    );
    double ts1 = now_sec();
    if (st != NNC_OK) {
        nnc_free_tokenization_result(&tok);
        free(cand.data);
        free(reuse_payload.data);
        return st;
    }

    if (reuse_ok && reuse_payload.len <= cand.len) {
        free(cand.data);
        nnc_free_tokenization_result(&tok);
        if (!opts->disable_raw_fallback && reuse_payload.len >= 5 + len) {
            free(reuse_payload.data);
            return make_raw_fallback(
                data, len, opts->bit_order, orig_ones, (size_t)orig_ones + 1,
                extract_sec, tt1 - tt0, out_payload, out_metrics
            );
        }
        *out_payload = reuse_payload;
        if (out_metrics) {
            memset(out_metrics, 0, sizeof(*out_metrics));
            out_metrics->input_bytes = len;
            out_metrics->compressed_bytes = reuse_payload.len;
            out_metrics->ratio = len ? (double)reuse_payload.len / (double)len : 0.0;
            out_metrics->bit_order = opts->bit_order;
            strcpy(out_metrics->anchor, anchor_tag);
            strcpy(out_metrics->mode, "nnc");
            out_metrics->zero_rle = use_rle;
            strcpy(out_metrics->entropy_coding, reuse_entropy);
            out_metrics->ones_count = orig_ones;
            out_metrics->interval_count = raw_len;
            out_metrics->token_stream_length = reuse_tok_len;
            out_metrics->bit_width = reuse_bw;
            out_metrics->extract_seconds = extract_sec;
            out_metrics->tokenize_seconds = tt1 - tt0;
            out_metrics->serialize_seconds = ts1 - ts0;
            out_metrics->chunk_count = 1;
        }
        return NNC_OK;
    }
    free(reuse_payload.data);

    if (!opts->disable_raw_fallback && cand.len >= 5 + len) {
        free(cand.data);
        nnc_free_tokenization_result(&tok);
        return make_raw_fallback(
            data, len, opts->bit_order, orig_ones, (size_t)orig_ones + 1,
            extract_sec, tt1 - tt0, out_payload, out_metrics
        );
    }

    dict_state_t *new_dict = make_dict_state(
        use_rle, zero_anchor, tok.base_intervals, tok.base_len, tok.pair_dict, tok.dict_len
    );
    if (!new_dict) {
        free(cand.data);
        nnc_free_tokenization_result(&tok);
        return NNC_ERR_NOMEM;
    }
    free_dict_state(prev_dict);
    *prev_dict_io = new_dict;

    *out_payload = cand;
    if (out_metrics) {
        memset(out_metrics, 0, sizeof(*out_metrics));
        out_metrics->input_bytes = len;
        out_metrics->compressed_bytes = cand.len;
        out_metrics->ratio = len ? (double)cand.len / (double)len : 0.0;
        out_metrics->bit_order = opts->bit_order;
        strcpy(out_metrics->anchor, anchor_tag);
        strcpy(out_metrics->mode, "nnc");
        out_metrics->zero_rle = use_rle;
        strcpy(out_metrics->entropy_coding, cand_entropy);
        out_metrics->ones_count = orig_ones;
        out_metrics->interval_count = raw_len;
        out_metrics->unique_intervals = tok.base_len;
        out_metrics->dictionary_size = tok.dict_len;
        out_metrics->token_stream_length = tok.token_len;
        out_metrics->bit_width = cand_bw;
        out_metrics->extract_seconds = extract_sec;
        out_metrics->tokenize_seconds = tt1 - tt0;
        out_metrics->serialize_seconds = ts1 - ts0;
        out_metrics->chunk_count = 1;
    }
    nnc_free_tokenization_result(&tok);
    return NNC_OK;
}

typedef enum {
    WIN_NEUTRAL = 0,
    WIN_RAW = 1,
    WIN_ONES = 2,
    WIN_ZEROS = 3
} win_class_t;

static win_class_t classify_sub_window(const uint8_t *win, size_t len, bool allow_raw) {
    if (allow_raw && is_likely_incompressible(win, len)) {
        return WIN_RAW;
    }
    uint64_t total_bits = (uint64_t)len * 8ULL;
    if (total_bits == 0) {
        return WIN_NEUTRAL;
    }
    uint64_t ones = nnc_count_ones(win, len);
    if (ones * 100ULL <= total_bits * 35ULL) {
        return WIN_ONES;
    }
    if (ones * 100ULL >= total_bits * 65ULL) {
        return WIN_ZEROS;
    }
    return WIN_NEUTRAL;
}

static size_t next_adaptive_chunk_end(
    const uint8_t *data,
    size_t data_len,
    size_t offset,
    size_t max_chunk_size,
    bool disable_raw_fallback,
    nnc_anchor_mode_t anchor
) {
    size_t limit = offset + max_chunk_size;
    if (limit > data_len) {
        limit = data_len;
    }
    bool adaptive = (!disable_raw_fallback || anchor == NNC_ANCHOR_AUTO) &&
                    max_chunk_size >= MIN_ADAPTIVE_CHUNK_SZ;
    if (!adaptive || limit - offset <= SUB_WINDOW_SIZE) {
        return limit;
    }

    win_class_t first_cls = classify_sub_window(data + offset, SUB_WINDOW_SIZE, !disable_raw_fallback);
    bool first_is_raw = (first_cls == WIN_RAW);
    win_class_t active_bias = (first_cls == WIN_ONES || first_cls == WIN_ZEROS) ? first_cls : WIN_NEUTRAL;

    for (size_t pos = offset + SUB_WINDOW_SIZE; pos < limit; pos += SUB_WINDOW_SIZE) {
        size_t win_end = pos + SUB_WINDOW_SIZE;
        if (win_end > limit) {
            win_end = limit;
        }
        size_t wlen = win_end - pos;
        if (wlen < 256) {
            continue;
        }
        win_class_t cls = classify_sub_window(data + pos, wlen, !disable_raw_fallback);
        if ((cls == WIN_RAW) != first_is_raw) {
            return pos;
        }
        if (anchor == NNC_ANCHOR_AUTO && (cls == WIN_ONES || cls == WIN_ZEROS)) {
            if (active_bias == WIN_NEUTRAL) {
                active_bias = cls;
            } else if (cls != active_bias) {
                return pos;
            }
        }
    }
    return limit;
}

static void init_agg_metrics(nnc_compression_metrics_t *agg, nnc_bit_order_t order, size_t chunk_size) {
    memset(agg, 0, sizeof(*agg));
    agg->bit_order = order;
    strcpy(agg->mode, "chunked");
    agg->bit_width = 1;
    agg->chunk_size = chunk_size;
}

static void add_chunk_to_agg(
    nnc_compression_metrics_t *agg,
    const nnc_compression_metrics_t *cm,
    bool *saw_entropy_init,
    bool *saw_anchor_init
) {
    if (!*saw_entropy_init) {
        strcpy(agg->entropy_coding, cm->entropy_coding);
        *saw_entropy_init = true;
    } else if (strcmp(agg->entropy_coding, cm->entropy_coding) != 0) {
        strcpy(agg->entropy_coding, "mixed");
    }

    if (!*saw_anchor_init) {
        strcpy(agg->anchor, cm->anchor);
        *saw_anchor_init = true;
    } else if (strcmp(agg->anchor, cm->anchor) != 0) {
        strcpy(agg->anchor, "mixed");
    }

    agg->ones_count += cm->ones_count;
    agg->interval_count += cm->interval_count;
    agg->unique_intervals += cm->unique_intervals;
    agg->dictionary_size += cm->dictionary_size;
    agg->token_stream_length += cm->token_stream_length;
    if (cm->bit_width > agg->bit_width) {
        agg->bit_width = cm->bit_width;
    }
    if (cm->zero_rle) {
        agg->zero_rle = true;
    }
    agg->extract_seconds += cm->extract_seconds;
    agg->tokenize_seconds += cm->tokenize_seconds;
    agg->serialize_seconds += cm->serialize_seconds;
    agg->chunk_count++;
}

static nnc_status_t normalize_opts(const nnc_compress_options_t *in_opts, nnc_compress_options_t *out, char *err, size_t err_cap) {
    *out = in_opts ? *in_opts : nnc_default_options();
    if (out->bit_order != NNC_BIT_MSB && out->bit_order != NNC_BIT_LSB) {
        nnc_set_err(err, err_cap, "invalid bit order");
        return NNC_ERR_ARG;
    }
    if (out->anchor != NNC_ANCHOR_AUTO && out->anchor != NNC_ANCHOR_ONES && out->anchor != NNC_ANCHOR_ZEROS) {
        nnc_set_err(err, err_cap, "invalid anchor mode");
        return NNC_ERR_ARG;
    }
    if (out->min_pair_count == 0) {
        out->min_pair_count = 3;
    }
    if (out->min_pair_count < 2) {
        nnc_set_err(err, err_cap, "min_pair_count must be >= 2");
        return NNC_ERR_ARG;
    }
    return NNC_OK;
}

nnc_status_t nnc_compress_bytes(
    const uint8_t *data,
    size_t len,
    const nnc_compress_options_t *in_opts,
    uint8_t **out_payload,
    size_t *out_len,
    nnc_compression_metrics_t *out_metrics,
    char *err,
    size_t err_cap
) {
    *out_payload = NULL;
    *out_len = 0;

    nnc_compress_options_t opts;
    nnc_status_t st = normalize_opts(in_opts, &opts, err, err_cap);
    if (st != NNC_OK) {
        return st;
    }

    nnc_compress_ws_t ws = {0};
    dict_state_t *prev_dict = NULL;

    if (opts.chunk_size == 0) {
        nnc_byte_buf_t out = {0};
        st = compress_block_with_optional_dict(data, len, &opts, &prev_dict, &ws, &out, out_metrics, err, err_cap);
        free_dict_state(prev_dict);
        nnc_compress_ws_free(&ws);
        if (st != NNC_OK) {
            free(out.data);
            return st;
        }
        *out_payload = out.data;
        *out_len = out.len;
        return NNC_OK;
    }

    size_t first_end = next_adaptive_chunk_end(
        data, len, 0, opts.chunk_size, opts.disable_raw_fallback, opts.anchor
    );
    if (first_end == len) {
        nnc_byte_buf_t out = {0};
        st = compress_block_with_optional_dict(data, len, &opts, &prev_dict, &ws, &out, out_metrics, err, err_cap);
        free_dict_state(prev_dict);
        nnc_compress_ws_free(&ws);
        if (st != NNC_OK) {
            free(out.data);
            return st;
        }
        *out_payload = out.data;
        *out_len = out.len;
        return NNC_OK;
    }

    double t0 = now_sec();
    uint8_t outer_flags = NNC_FLAG_CHUNKED | (opts.bit_order == NNC_BIT_LSB ? NNC_FLAG_LSB : 0);
    nnc_byte_buf_t out = {0};
    if (!nnc_buf_append(&out, (const uint8_t *)NNC_MAGIC, 4) || !nnc_buf_push(&out, outer_flags)) {
        free(out.data);
        nnc_compress_ws_free(&ws);
        return NNC_ERR_NOMEM;
    }
    double ov_sec = now_sec() - t0;

    nnc_compression_metrics_t agg;
    init_agg_metrics(&agg, opts.bit_order, opts.chunk_size);
    bool saw_ent = false;
    bool saw_anc = false;

    for (size_t offset = 0; offset < len;) {
        size_t end = next_adaptive_chunk_end(
            data, len, offset, opts.chunk_size, opts.disable_raw_fallback, opts.anchor
        );
        nnc_byte_buf_t chunk_payload = {0};
        nnc_compression_metrics_t cm;
        st = compress_block_with_optional_dict(
            data + offset, end - offset, &opts, &prev_dict, &ws, &chunk_payload, &cm, err, err_cap
        );
        if (st != NNC_OK) {
            free(chunk_payload.data);
            free(out.data);
            free_dict_state(prev_dict);
            nnc_compress_ws_free(&ws);
            return st;
        }
        double tf = now_sec();
        bool ok = nnc_buf_append_uvarint(&out, chunk_payload.len) &&
                  nnc_buf_append(&out, chunk_payload.data, chunk_payload.len);
        ov_sec += now_sec() - tf;
        free(chunk_payload.data);
        if (!ok) {
            free(out.data);
            free_dict_state(prev_dict);
            nnc_compress_ws_free(&ws);
            return NNC_ERR_NOMEM;
        }
        add_chunk_to_agg(&agg, &cm, &saw_ent, &saw_anc);
        offset = end;
    }

    double te = now_sec();
    if (!nnc_buf_push(&out, 0x00)) {
        free(out.data);
        free_dict_state(prev_dict);
        nnc_compress_ws_free(&ws);
        return NNC_ERR_NOMEM;
    }
    ov_sec += now_sec() - te;

    free_dict_state(prev_dict);
    nnc_compress_ws_free(&ws);

    agg.input_bytes = len;
    agg.compressed_bytes = out.len;
    agg.ratio = len ? (double)out.len / (double)len : 0.0;
    agg.serialize_seconds += ov_sec;
    if (out_metrics) {
        *out_metrics = agg;
    }
    *out_payload = out.data;
    *out_len = out.len;
    return NNC_OK;
}

static nnc_status_t read_adaptive_chunk_from_stream(
    FILE *in_f,
    nnc_byte_buf_t *carry,
    size_t max_chunk_size,
    bool disable_raw_fallback,
    nnc_anchor_mode_t anchor,
    nnc_byte_buf_t *out_chunk,
    char *err,
    size_t err_cap
) {
    out_chunk->len = 0;
    bool adaptive = (!disable_raw_fallback || anchor == NNC_ANCHOR_AUTO) &&
                    max_chunk_size >= MIN_ADAPTIVE_CHUNK_SZ;
    if (!adaptive) {
        if (!nnc_buf_reserve(out_chunk, max_chunk_size ? max_chunk_size : 1)) {
            return NNC_ERR_NOMEM;
        }
        size_t n = fread(out_chunk->data, 1, max_chunk_size, in_f);
        if (n < max_chunk_size && ferror(in_f)) {
            nnc_set_err(err, err_cap, "error reading input file: %s", strerror(errno));
            return NNC_ERR_IO;
        }
        out_chunk->len = n;
        return NNC_OK;
    }

    bool has_first = false;
    bool first_is_raw = false;
    win_class_t active_bias = WIN_NEUTRAL;

    if (carry->len > 0) {
        win_class_t cls = classify_sub_window(carry->data, carry->len, !disable_raw_fallback);
        first_is_raw = (cls == WIN_RAW);
        if (cls == WIN_ONES || cls == WIN_ZEROS) {
            active_bias = cls;
        }
        has_first = true;
        if (!nnc_buf_append(out_chunk, carry->data, carry->len)) {
            return NNC_ERR_NOMEM;
        }
        carry->len = 0;
    }

    uint8_t win_buf[SUB_WINDOW_SIZE];
    while (out_chunk->len < max_chunk_size) {
        size_t to_read = SUB_WINDOW_SIZE;
        if (out_chunk->len + to_read > max_chunk_size) {
            to_read = max_chunk_size - out_chunk->len;
        }
        size_t n = fread(win_buf, 1, to_read, in_f);
        if (n == 0) {
            if (ferror(in_f)) {
                nnc_set_err(err, err_cap, "error reading input file: %s", strerror(errno));
                return NNC_ERR_IO;
            }
            break;
        }
        win_class_t cls = classify_sub_window(win_buf, n, !disable_raw_fallback);
        bool flushed = false;
        if (!has_first) {
            has_first = true;
            first_is_raw = (cls == WIN_RAW);
            if (cls == WIN_ONES || cls == WIN_ZEROS) {
                active_bias = cls;
            }
        } else if (n >= 256) {
            if ((cls == WIN_RAW) != first_is_raw) {
                flushed = true;
            } else if (anchor == NNC_ANCHOR_AUTO && (cls == WIN_ONES || cls == WIN_ZEROS)) {
                if (active_bias == WIN_NEUTRAL) {
                    active_bias = cls;
                } else if (cls != active_bias) {
                    flushed = true;
                }
            }
        }
        if (flushed) {
            if (!nnc_buf_append(carry, win_buf, n)) {
                return NNC_ERR_NOMEM;
            }
            return NNC_OK;
        }
        if (!nnc_buf_append(out_chunk, win_buf, n)) {
            return NNC_ERR_NOMEM;
        }
        if (n < to_read) {
            break;
        }
    }
    return NNC_OK;
}

static nnc_status_t write_all_file(const char *path, const uint8_t *data, size_t len, char *err, size_t err_cap) {
    FILE *f = fopen(path, "wb");
    if (!f) {
        nnc_set_err(err, err_cap, "cannot open %s for writing: %s", path, strerror(errno));
        return NNC_ERR_IO;
    }
    if (len > 0 && fwrite(data, 1, len, f) != len) {
        nnc_set_err(err, err_cap, "error writing %s: %s", path, strerror(errno));
        fclose(f);
        return NNC_ERR_IO;
    }
    if (fclose(f) != 0) {
        nnc_set_err(err, err_cap, "error closing %s: %s", path, strerror(errno));
        return NNC_ERR_IO;
    }
    return NNC_OK;
}

nnc_status_t nnc_compress_file(
    const char *input_path,
    const char *output_path,
    const nnc_compress_options_t *in_opts,
    nnc_compression_metrics_t *out_metrics,
    char *err,
    size_t err_cap
) {
    nnc_compress_options_t opts;
    nnc_status_t st = normalize_opts(in_opts, &opts, err, err_cap);
    if (st != NNC_OK) {
        return st;
    }

    FILE *in_f = fopen(input_path, "rb");
    if (!in_f) {
        nnc_set_err(err, err_cap, "cannot open %s: %s", input_path, strerror(errno));
        return NNC_ERR_IO;
    }

    if (opts.chunk_size == 0) {
        nnc_byte_buf_t raw = {0};
        uint8_t tmp[16384];
        for (;;) {
            size_t n = fread(tmp, 1, sizeof(tmp), in_f);
            if (n > 0 && !nnc_buf_append(&raw, tmp, n)) {
                free(raw.data);
                fclose(in_f);
                return NNC_ERR_NOMEM;
            }
            if (n < sizeof(tmp)) {
                if (ferror(in_f)) {
                    free(raw.data);
                    fclose(in_f);
                    nnc_set_err(err, err_cap, "error reading %s: %s", input_path, strerror(errno));
                    return NNC_ERR_IO;
                }
                break;
            }
        }
        fclose(in_f);
        uint8_t *payload = NULL;
        size_t plen = 0;
        st = nnc_compress_bytes(raw.data, raw.len, &opts, &payload, &plen, out_metrics, err, err_cap);
        free(raw.data);
        if (st != NNC_OK) {
            return st;
        }
        st = write_all_file(output_path, payload, plen, err, err_cap);
        free(payload);
        return st;
    }

    nnc_byte_buf_t first_chunk = {0};
    nnc_byte_buf_t second_chunk = {0};
    nnc_byte_buf_t carry = {0};
    nnc_compress_ws_t ws = {0};
    dict_state_t *prev_dict = NULL;

    st = read_adaptive_chunk_from_stream(
        in_f, &carry, opts.chunk_size, opts.disable_raw_fallback, opts.anchor, &first_chunk, err, err_cap
    );
    if (st != NNC_OK) {
        goto fail_io;
    }
    if (carry.len > 0 || first_chunk.len > 0) {
        st = read_adaptive_chunk_from_stream(
            in_f, &carry, opts.chunk_size, opts.disable_raw_fallback, opts.anchor, &second_chunk, err, err_cap
        );
        if (st != NNC_OK) {
            goto fail_io;
        }
    }

    if (second_chunk.len == 0) {
        fclose(in_f);
        in_f = NULL;
        nnc_byte_buf_t payload = {0};
        st = compress_block_with_optional_dict(
            first_chunk.data, first_chunk.len, &opts, &prev_dict, &ws, &payload, out_metrics, err, err_cap
        );
        free(first_chunk.data);
        free(second_chunk.data);
        free(carry.data);
        free_dict_state(prev_dict);
        nnc_compress_ws_free(&ws);
        if (st != NNC_OK) {
            free(payload.data);
            return st;
        }
        st = write_all_file(output_path, payload.data, payload.len, err, err_cap);
        free(payload.data);
        return st;
    }

    FILE *out_f = fopen(output_path, "wb");
    if (!out_f) {
        nnc_set_err(err, err_cap, "cannot open %s for writing: %s", output_path, strerror(errno));
        st = NNC_ERR_IO;
        goto fail_io;
    }

    double t0 = now_sec();
    uint8_t header[5];
    memcpy(header, NNC_MAGIC, 4);
    header[4] = NNC_FLAG_CHUNKED | (opts.bit_order == NNC_BIT_LSB ? NNC_FLAG_LSB : 0);
    if (fwrite(header, 1, 5, out_f) != 5) {
        fclose(out_f);
        nnc_set_err(err, err_cap, "error writing header to %s", output_path);
        st = NNC_ERR_IO;
        goto fail_io;
    }
    double ov_sec = now_sec() - t0;
    size_t total_compressed = 5;
    size_t total_input = 0;

    nnc_compression_metrics_t agg;
    init_agg_metrics(&agg, opts.bit_order, opts.chunk_size);
    bool saw_ent = false;
    bool saw_anc = false;

    while (first_chunk.len > 0) {
        total_input += first_chunk.len;
        nnc_byte_buf_t chunk_payload = {0};
        nnc_compression_metrics_t cm;
        st = compress_block_with_optional_dict(
            first_chunk.data, first_chunk.len, &opts, &prev_dict, &ws, &chunk_payload, &cm, err, err_cap
        );
        if (st != NNC_OK) {
            free(chunk_payload.data);
            fclose(out_f);
            goto fail_io;
        }
        double tf = now_sec();
        nnc_byte_buf_t len_buf = {0};
        if (!nnc_buf_append_uvarint(&len_buf, chunk_payload.len)) {
            free(len_buf.data);
            free(chunk_payload.data);
            fclose(out_f);
            st = NNC_ERR_NOMEM;
            goto fail_io;
        }
        bool wok = (fwrite(len_buf.data, 1, len_buf.len, out_f) == len_buf.len) &&
                   (fwrite(chunk_payload.data, 1, chunk_payload.len, out_f) == chunk_payload.len);
        total_compressed += len_buf.len + chunk_payload.len;
        ov_sec += now_sec() - tf;
        free(len_buf.data);
        free(chunk_payload.data);
        if (!wok) {
            fclose(out_f);
            nnc_set_err(err, err_cap, "error writing chunk to %s", output_path);
            st = NNC_ERR_IO;
            goto fail_io;
        }
        add_chunk_to_agg(&agg, &cm, &saw_ent, &saw_anc);

        /* Swap second -> first, then refill second */
        nnc_byte_buf_t tmp_b = first_chunk;
        first_chunk = second_chunk;
        second_chunk = tmp_b;
        second_chunk.len = 0;
        if (first_chunk.len > 0) {
            st = read_adaptive_chunk_from_stream(
                in_f, &carry, opts.chunk_size, opts.disable_raw_fallback, opts.anchor, &second_chunk, err, err_cap
            );
            if (st != NNC_OK) {
                fclose(out_f);
                goto fail_io;
            }
        }
    }

    double te = now_sec();
    uint8_t term = 0x00;
    if (fwrite(&term, 1, 1, out_f) != 1 || fclose(out_f) != 0) {
        nnc_set_err(err, err_cap, "error finalizing %s", output_path);
        st = NNC_ERR_IO;
        goto fail_io;
    }
    total_compressed++;
    ov_sec += now_sec() - te;

    fclose(in_f);
    free(first_chunk.data);
    free(second_chunk.data);
    free(carry.data);
    free_dict_state(prev_dict);
    nnc_compress_ws_free(&ws);

    agg.input_bytes = total_input;
    agg.compressed_bytes = total_compressed;
    agg.ratio = total_input ? (double)total_compressed / (double)total_input : 0.0;
    agg.serialize_seconds += ov_sec;
    if (out_metrics) {
        *out_metrics = agg;
    }
    return NNC_OK;

fail_io:
    if (in_f) {
        fclose(in_f);
    }
    free(first_chunk.data);
    free(second_chunk.data);
    free(carry.data);
    free_dict_state(prev_dict);
    nnc_compress_ws_free(&ws);
    return st;
}

typedef struct {
    nnc_bit_order_t order;
    uint8_t flags;
    char mode[16];
    bool zero_rle;
    bool zero_anchor;
    bool reused_dict;
    char entropy_coding[16];
    uint64_t ones_count;
    nnc_tokenization_result_t tok;
    int bit_width;
    const uint8_t *raw_bytes;
    size_t raw_len;
} parsed_block_t;

static void free_parsed_block(parsed_block_t *blk) {
    if (!blk) {
        return;
    }
    nnc_free_tokenization_result(&blk->tok);
}

static nnc_status_t parse_single_block_payload(
    const uint8_t *payload,
    size_t len,
    dict_state_t **prev_dict_io,
    parsed_block_t *out,
    char *err,
    size_t err_cap
) {
    memset(out, 0, sizeof(*out));
    if (len < 5) {
        nnc_set_err(err, err_cap, "payload too short to be a valid NNC1 container");
        return NNC_ERR_FORMAT;
    }
    if (memcmp(payload, NNC_MAGIC, 4) != 0) {
        nnc_set_err(err, err_cap, "invalid magic header; expected NNC1");
        return NNC_ERR_FORMAT;
    }
    uint8_t flags = payload[4];
    if (flags & NNC_FLAG_RESERVED_MASK) {
        nnc_set_err(err, err_cap, "unsupported reserved flag bits in flags=0x%02x", flags);
        return NNC_ERR_FORMAT;
    }
    if (flags & NNC_FLAG_CHUNKED) {
        nnc_set_err(err, err_cap, "nested chunked container is not allowed inside a chunk");
        return NNC_ERR_FORMAT;
    }
    nnc_bit_order_t order = (flags & NNC_FLAG_LSB) ? NNC_BIT_LSB : NNC_BIT_MSB;

    if (flags & NNC_FLAG_RAW) {
        if (flags & (NNC_FLAG_HUFFMAN | NNC_FLAG_ZERO_RLE | NNC_FLAG_REUSE_DICT | NNC_FLAG_ZERO_ANCHOR)) {
            nnc_set_err(err, err_cap, "invalid raw container flags=0x%02x", flags);
            return NNC_ERR_FORMAT;
        }
        out->order = order;
        out->flags = flags;
        strcpy(out->mode, "raw");
        strcpy(out->entropy_coding, "raw");
        out->raw_bytes = payload + 5;
        out->raw_len = len - 5;
        out->ones_count = nnc_count_ones(out->raw_bytes, out->raw_len);
        out->bit_width = 8;
        return NNC_OK;
    }

    bool zero_rle = (flags & NNC_FLAG_ZERO_RLE) != 0;
    bool use_huffman = (flags & NNC_FLAG_HUFFMAN) != 0;
    bool reused_dict = (flags & NNC_FLAG_REUSE_DICT) != 0;
    bool zero_anchor = (flags & NNC_FLAG_ZERO_ANCHOR) != 0;

    size_t off = 5;
    uint64_t ones_count = 0;
    nnc_status_t st = nnc_decode_uvarint(payload, len, &off, &ones_count, err, err_cap);
    if (st != NNC_OK) {
        return st;
    }

    uint64_t *base_intervals = NULL;
    size_t base_len = 0;
    nnc_pair_entry_t *pair_dict = NULL;
    size_t dict_len = 0;
    dict_state_t *prev_dict = *prev_dict_io;

    if (reused_dict) {
        if (!prev_dict) {
            nnc_set_err(err, err_cap, "FLAG_REUSE_DICT set without a preceding chunk dictionary");
            return NNC_ERR_FORMAT;
        }
        base_len = prev_dict->base_len;
        dict_len = prev_dict->dict_len;
        if (base_len > 0) {
            base_intervals = (uint64_t *)malloc(base_len * sizeof(uint64_t));
            if (!base_intervals) {
                return NNC_ERR_NOMEM;
            }
            memcpy(base_intervals, prev_dict->base_intervals, base_len * sizeof(uint64_t));
        }
        if (dict_len > 0) {
            pair_dict = (nnc_pair_entry_t *)malloc(dict_len * sizeof(nnc_pair_entry_t));
            if (!pair_dict) {
                free(base_intervals);
                return NNC_ERR_NOMEM;
            }
            memcpy(pair_dict, prev_dict->pair_dict, dict_len * sizeof(nnc_pair_entry_t));
        }
    } else {
        uint64_t u_size64 = 0;
        st = nnc_decode_uvarint(payload, len, &off, &u_size64, err, err_cap);
        if (st != NNC_OK) {
            return st;
        }
        if (u_size64 < 1 || u_size64 > (uint64_t)(len - off + 1)) {
            nnc_set_err(err, err_cap, "invalid base interval count %llu", (unsigned long long)u_size64);
            return NNC_ERR_FORMAT;
        }
        base_len = (size_t)u_size64;
        base_intervals = (uint64_t *)malloc(base_len * sizeof(uint64_t));
        if (!base_intervals) {
            return NNC_ERR_NOMEM;
        }
        for (size_t i = 0; i < base_len; i++) {
            st = nnc_decode_uvarint(payload, len, &off, &base_intervals[i], err, err_cap);
            if (st != NNC_OK) {
                free(base_intervals);
                return st;
            }
        }

        uint64_t d_size64 = 0;
        st = nnc_decode_uvarint(payload, len, &off, &d_size64, err, err_cap);
        if (st != NNC_OK) {
            free(base_intervals);
            return st;
        }
        if (d_size64 > (uint64_t)(len - off) / 2 + 1) {
            free(base_intervals);
            nnc_set_err(err, err_cap, "invalid pair dictionary count %llu", (unsigned long long)d_size64);
            return NNC_ERR_FORMAT;
        }
        dict_len = (size_t)d_size64;
        if (dict_len > 0) {
            pair_dict = (nnc_pair_entry_t *)malloc(dict_len * sizeof(nnc_pair_entry_t));
            if (!pair_dict) {
                free(base_intervals);
                return NNC_ERR_NOMEM;
            }
            for (size_t idx = 0; idx < dict_len; idx++) {
                uint64_t left = 0, right = 0;
                st = nnc_decode_uvarint(payload, len, &off, &left, err, err_cap);
                if (st != NNC_OK) {
                    free(base_intervals);
                    free(pair_dict);
                    return st;
                }
                st = nnc_decode_uvarint(payload, len, &off, &right, err, err_cap);
                if (st != NNC_OK) {
                    free(base_intervals);
                    free(pair_dict);
                    return st;
                }
                uint64_t limit = (uint64_t)(base_len + idx);
                if (left >= limit || right >= limit) {
                    free(base_intervals);
                    free(pair_dict);
                    nnc_set_err(err, err_cap, "dictionary entry %zu (%llu, %llu) out of acyclic range < %llu",
                                idx, (unsigned long long)left, (unsigned long long)right, (unsigned long long)limit);
                    return NNC_ERR_FORMAT;
                }
                pair_dict[idx] = (nnc_pair_entry_t){.left = left, .right = right};
            }
        }
    }

    uint64_t token_len64 = 0;
    st = nnc_decode_uvarint(payload, len, &off, &token_len64, err, err_cap);
    if (st != NNC_OK) {
        free(base_intervals);
        free(pair_dict);
        return st;
    }
    if (token_len64 > (uint64_t)(len - off + 1) * 8ULL && !use_huffman) {
        free(base_intervals);
        free(pair_dict);
        nnc_set_err(err, err_cap, "token count %llu exceeds truncated payload bounds", (unsigned long long)token_len64);
        return NNC_ERR_FORMAT;
    }
    if (token_len64 > SIZE_MAX / sizeof(uint32_t)) {
        free(base_intervals);
        free(pair_dict);
        return NNC_ERR_FORMAT;
    }
    size_t token_len = (size_t)token_len64;
    size_t vocab_size = base_len + dict_len;
    int bit_width = 1;
    if (vocab_size > 1) {
        bit_width = nnc_bits_len_u64((uint64_t)(vocab_size - 1));
    }

    uint32_t *token_stream = NULL;
    if (use_huffman) {
        st = nnc_decode_huffman(payload, len, &off, token_len, vocab_size, &token_stream, err, err_cap);
    } else {
        st = unpack_tokens(payload, len, &off, token_len, bit_width, vocab_size, &token_stream, err, err_cap);
    }
    if (st != NNC_OK) {
        free(base_intervals);
        free(pair_dict);
        return st;
    }

    if (off != len) {
        free(token_stream);
        free(base_intervals);
        free(pair_dict);
        nnc_set_err(err, err_cap, "unexpected trailing bytes in NNC1 payload: %zu bytes left", len - off);
        return NNC_ERR_FORMAT;
    }

    if (!reused_dict) {
        dict_state_t *nd = make_dict_state(zero_rle, zero_anchor, base_intervals, base_len, pair_dict, dict_len);
        if (!nd) {
            free(token_stream);
            free(base_intervals);
            free(pair_dict);
            return NNC_ERR_NOMEM;
        }
        free_dict_state(*prev_dict_io);
        *prev_dict_io = nd;
    }

    out->order = order;
    out->flags = flags;
    strcpy(out->mode, "nnc");
    out->zero_rle = zero_rle;
    out->zero_anchor = zero_anchor;
    out->reused_dict = reused_dict;
    strcpy(out->entropy_coding, use_huffman ? "huffman" : "fixed");
    out->ones_count = ones_count;
    out->tok.base_intervals = base_intervals;
    out->tok.base_len = base_len;
    out->tok.pair_dict = pair_dict;
    out->tok.dict_len = dict_len;
    out->tok.token_stream = token_stream;
    out->tok.token_len = token_len;
    out->bit_width = bit_width;
    return NNC_OK;
}

static nnc_status_t decompress_single_block(
    const uint8_t *payload,
    size_t len,
    dict_state_t **prev_dict_io,
    uint8_t **out_bytes,
    size_t *out_len,
    char *err,
    size_t err_cap
) {
    parsed_block_t blk;
    nnc_status_t st = parse_single_block_payload(payload, len, prev_dict_io, &blk, err, err_cap);
    if (st != NNC_OK) {
        return st;
    }
    if (strcmp(blk.mode, "raw") == 0) {
        if (blk.raw_len == 0) {
            *out_bytes = NULL;
            *out_len = 0;
            return NNC_OK;
        }
        uint8_t *copy = (uint8_t *)malloc(blk.raw_len);
        if (!copy) {
            return NNC_ERR_NOMEM;
        }
        memcpy(copy, blk.raw_bytes, blk.raw_len);
        *out_bytes = copy;
        *out_len = blk.raw_len;
        return NNC_OK;
    }

    uint64_t *seq = NULL;
    size_t seq_len = 0;
    st = nnc_expand_tokens(
        blk.tok.token_stream, blk.tok.token_len, blk.tok.pair_dict, blk.tok.dict_len,
        blk.tok.base_intervals, blk.tok.base_len, &seq, &seq_len, err, err_cap
    );
    if (st != NNC_OK) {
        free_parsed_block(&blk);
        return st;
    }
    uint64_t *intervals = seq;
    size_t iv_len = seq_len;
    if (blk.zero_rle) {
        st = nnc_decode_zero_rle(seq, seq_len, &intervals, &iv_len, err, err_cap);
        free(seq);
        if (st != NNC_OK) {
            free_parsed_block(&blk);
            return st;
        }
    }

    st = nnc_reconstruct_bytes(blk.ones_count, intervals, iv_len, blk.order, out_bytes, out_len, err, err_cap);
    free(intervals);
    bool za = blk.zero_anchor;
    free_parsed_block(&blk);
    if (st == NNC_OK && za && *out_len > 0) {
        nnc_invert_bytes_inplace(*out_bytes, *out_len);
    }
    return st;
}

static nnc_status_t validate_outer_chunked_header(const uint8_t *hdr, nnc_bit_order_t *out_order, char *err, size_t err_cap) {
    if (memcmp(hdr, NNC_MAGIC, 4) != 0) {
        nnc_set_err(err, err_cap, "invalid magic header; expected NNC1");
        return NNC_ERR_FORMAT;
    }
    uint8_t flags = hdr[4];
    if (flags & NNC_FLAG_RESERVED_MASK) {
        nnc_set_err(err, err_cap, "unsupported reserved flag bits in flags=0x%02x", flags);
        return NNC_ERR_FORMAT;
    }
    if (flags & (NNC_FLAG_RAW | NNC_FLAG_HUFFMAN | NNC_FLAG_ZERO_RLE | NNC_FLAG_REUSE_DICT | NNC_FLAG_ZERO_ANCHOR)) {
        nnc_set_err(err, err_cap, "invalid chunked container flags=0x%02x", flags);
        return NNC_ERR_FORMAT;
    }
    if (out_order) {
        *out_order = (flags & NNC_FLAG_LSB) ? NNC_BIT_LSB : NNC_BIT_MSB;
    }
    return NNC_OK;
}

nnc_status_t nnc_decompress_bytes(
    const uint8_t *payload,
    size_t len,
    uint8_t **out_data,
    size_t *out_len,
    char *err,
    size_t err_cap
) {
    *out_data = NULL;
    *out_len = 0;
    if (len < 5) {
        nnc_set_err(err, err_cap, "payload too short to be a valid NNC1 container");
        return NNC_ERR_FORMAT;
    }
    if (memcmp(payload, NNC_MAGIC, 4) != 0) {
        nnc_set_err(err, err_cap, "invalid magic header; expected NNC1");
        return NNC_ERR_FORMAT;
    }

    if ((payload[4] & NNC_FLAG_CHUNKED) == 0) {
        dict_state_t *prev = NULL;
        nnc_status_t st = decompress_single_block(payload, len, &prev, out_data, out_len, err, err_cap);
        free_dict_state(prev);
        return st;
    }

    if (len < 6) {
        nnc_set_err(err, err_cap, "truncated chunked NNC1 container");
        return NNC_ERR_FORMAT;
    }
    nnc_status_t st = validate_outer_chunked_header(payload, NULL, err, err_cap);
    if (st != NNC_OK) {
        return st;
    }

    size_t off = 5;
    nnc_byte_buf_t out = {0};
    dict_state_t *prev = NULL;
    size_t chunk_count = 0;

    for (;;) {
        uint64_t chunk_len64 = 0;
        st = nnc_decode_uvarint(payload, len, &off, &chunk_len64, err, err_cap);
        if (st != NNC_OK) {
            free(out.data);
            free_dict_state(prev);
            return st;
        }
        if (chunk_len64 == 0) {
            break;
        }
        if (chunk_len64 < 5 || chunk_len64 > (uint64_t)(len - off)) {
            free(out.data);
            free_dict_state(prev);
            nnc_set_err(err, err_cap, "invalid or truncated chunk length %llu at offset %zu",
                        (unsigned long long)chunk_len64, off);
            return NNC_ERR_FORMAT;
        }
        size_t clen = (size_t)chunk_len64;
        uint8_t *part = NULL;
        size_t part_len = 0;
        st = decompress_single_block(payload + off, clen, &prev, &part, &part_len, err, err_cap);
        if (st != NNC_OK) {
            free(out.data);
            free_dict_state(prev);
            return st;
        }
        bool ok = nnc_buf_append(&out, part, part_len);
        free(part);
        if (!ok) {
            free(out.data);
            free_dict_state(prev);
            return NNC_ERR_NOMEM;
        }
        off += clen;
        chunk_count++;
    }

    free_dict_state(prev);
    if (chunk_count == 0) {
        free(out.data);
        nnc_set_err(err, err_cap, "chunked NNC1 container contains zero chunks");
        return NNC_ERR_FORMAT;
    }
    if (off != len) {
        free(out.data);
        nnc_set_err(err, err_cap, "unexpected trailing bytes after chunk terminator: %zu", len - off);
        return NNC_ERR_FORMAT;
    }
    *out_data = out.data;
    *out_len = out.len;
    return NNC_OK;
}

static nnc_status_t read_uvarint_file(FILE *f, uint64_t *out, char *err, size_t err_cap) {
    uint64_t val = 0;
    int shift = 0;
    for (int i = 0; i < 10; i++) {
        int ch = fgetc(f);
        if (ch == EOF) {
            nnc_set_err(err, err_cap, "unexpected EOF reading chunk length");
            return NNC_ERR_FORMAT;
        }
        uint8_t b = (uint8_t)ch;
        if (i == 9 && b > 1) {
            nnc_set_err(err, err_cap, "varint overflow reading chunk length");
            return NNC_ERR_FORMAT;
        }
        val |= ((uint64_t)(b & 0x7FU)) << shift;
        if ((b & 0x80U) == 0) {
            *out = val;
            return NNC_OK;
        }
        shift += 7;
    }
    nnc_set_err(err, err_cap, "varint exceeds 64-bit range");
    return NNC_ERR_FORMAT;
}

nnc_status_t nnc_decompress_file(
    const char *input_path,
    const char *output_path,
    size_t *out_written_bytes,
    char *err,
    size_t err_cap
) {
    if (out_written_bytes) {
        *out_written_bytes = 0;
    }
    FILE *in_f = fopen(input_path, "rb");
    if (!in_f) {
        nnc_set_err(err, err_cap, "cannot open %s: %s", input_path, strerror(errno));
        return NNC_ERR_IO;
    }

    uint8_t header[5];
    if (fread(header, 1, 5, in_f) != 5) {
        fclose(in_f);
        nnc_set_err(err, err_cap, "payload too short to be a valid NNC1 container");
        return NNC_ERR_FORMAT;
    }
    if (memcmp(header, NNC_MAGIC, 4) != 0) {
        fclose(in_f);
        nnc_set_err(err, err_cap, "invalid magic header; expected NNC1");
        return NNC_ERR_FORMAT;
    }

    if ((header[4] & NNC_FLAG_CHUNKED) == 0) {
        nnc_byte_buf_t full = {0};
        if (!nnc_buf_append(&full, header, 5)) {
            fclose(in_f);
            return NNC_ERR_NOMEM;
        }
        uint8_t tmp[16384];
        for (;;) {
            size_t n = fread(tmp, 1, sizeof(tmp), in_f);
            if (n > 0 && !nnc_buf_append(&full, tmp, n)) {
                free(full.data);
                fclose(in_f);
                return NNC_ERR_NOMEM;
            }
            if (n < sizeof(tmp)) {
                if (ferror(in_f)) {
                    free(full.data);
                    fclose(in_f);
                    nnc_set_err(err, err_cap, "error reading %s", input_path);
                    return NNC_ERR_IO;
                }
                break;
            }
        }
        fclose(in_f);
        uint8_t *restored = NULL;
        size_t rlen = 0;
        dict_state_t *prev = NULL;
        nnc_status_t st = decompress_single_block(full.data, full.len, &prev, &restored, &rlen, err, err_cap);
        free_dict_state(prev);
        free(full.data);
        if (st != NNC_OK) {
            return st;
        }
        st = write_all_file(output_path, restored, rlen, err, err_cap);
        free(restored);
        if (st == NNC_OK && out_written_bytes) {
            *out_written_bytes = rlen;
        }
        return st;
    }

    nnc_status_t st = validate_outer_chunked_header(header, NULL, err, err_cap);
    if (st != NNC_OK) {
        fclose(in_f);
        return st;
    }

    FILE *out_f = fopen(output_path, "wb");
    if (!out_f) {
        fclose(in_f);
        nnc_set_err(err, err_cap, "cannot open %s for writing: %s", output_path, strerror(errno));
        return NNC_ERR_IO;
    }

    size_t total_written = 0;
    size_t chunk_count = 0;
    dict_state_t *prev = NULL;
    uint8_t *chunk_buf = NULL;
    size_t chunk_cap = 0;

    for (;;) {
        uint64_t chunk_len64 = 0;
        st = read_uvarint_file(in_f, &chunk_len64, err, err_cap);
        if (st != NNC_OK) {
            goto fail;
        }
        if (chunk_len64 == 0) {
            break;
        }
        if (chunk_len64 < 5 || chunk_len64 > (uint64_t)(1ULL << 30)) {
            nnc_set_err(err, err_cap, "invalid chunk length %llu", (unsigned long long)chunk_len64);
            st = NNC_ERR_FORMAT;
            goto fail;
        }
        size_t clen = (size_t)chunk_len64;
        if (clen > chunk_cap) {
            uint8_t *p = (uint8_t *)realloc(chunk_buf, clen);
            if (!p) {
                st = NNC_ERR_NOMEM;
                goto fail;
            }
            chunk_buf = p;
            chunk_cap = clen;
        }
        if (fread(chunk_buf, 1, clen, in_f) != clen) {
            nnc_set_err(err, err_cap, "truncated chunk payload");
            st = NNC_ERR_FORMAT;
            goto fail;
        }
        uint8_t *part = NULL;
        size_t part_len = 0;
        st = decompress_single_block(chunk_buf, clen, &prev, &part, &part_len, err, err_cap);
        if (st != NNC_OK) {
            goto fail;
        }
        if (part_len > 0 && fwrite(part, 1, part_len, out_f) != part_len) {
            free(part);
            nnc_set_err(err, err_cap, "error writing output file %s", output_path);
            st = NNC_ERR_IO;
            goto fail;
        }
        free(part);
        total_written += part_len;
        chunk_count++;
    }

    if (chunk_count == 0) {
        nnc_set_err(err, err_cap, "chunked NNC1 container contains zero chunks");
        st = NNC_ERR_FORMAT;
        goto fail;
    }
    if (fgetc(in_f) != EOF) {
        nnc_set_err(err, err_cap, "unexpected trailing bytes after chunk terminator");
        st = NNC_ERR_FORMAT;
        goto fail;
    }

    if (fclose(out_f) != 0) {
        fclose(in_f);
        free(chunk_buf);
        free_dict_state(prev);
        nnc_set_err(err, err_cap, "error closing %s", output_path);
        return NNC_ERR_IO;
    }
    fclose(in_f);
    free(chunk_buf);
    free_dict_state(prev);
    if (out_written_bytes) {
        *out_written_bytes = total_written;
    }
    return NNC_OK;

fail:
    fclose(out_f);
    fclose(in_f);
    free(chunk_buf);
    free_dict_state(prev);
    return st;
}

static nnc_status_t inspect_single_block(
    const uint8_t *payload,
    size_t len,
    dict_state_t **prev_dict_io,
    bool include_intervals,
    nnc_inspect_report_t *out,
    char *err,
    size_t err_cap
) {
    memset(out, 0, sizeof(*out));
    parsed_block_t blk;
    nnc_status_t st = parse_single_block_payload(payload, len, prev_dict_io, &blk, err, err_cap);
    if (st != NNC_OK) {
        return st;
    }

    if (strcmp(blk.mode, "raw") == 0) {
        size_t rec = blk.raw_len;
        out->bit_order = blk.order;
        out->flags = blk.flags;
        strcpy(out->anchor, "raw");
        strcpy(out->mode, "raw");
        strcpy(out->entropy_coding, "raw");
        out->ones_count = blk.ones_count;
        out->bit_width = 8;
        out->compressed_bytes = len;
        out->reconstructed_bytes = rec;
        out->ratio = rec ? (double)len / (double)rec : 0.0;
        out->chunk_count = 1;
        if (include_intervals) {
            uint64_t dummy_ones = 0;
            st = nnc_extract_ones_and_intervals(
                blk.raw_bytes, blk.raw_len, blk.order, &dummy_ones,
                &out->intervals, &out->intervals_len, err, err_cap
            );
            if (st != NNC_OK) {
                return st;
            }
        }
        return NNC_OK;
    }

    uint64_t *seq = NULL;
    size_t seq_len = 0;
    st = nnc_expand_tokens(
        blk.tok.token_stream, blk.tok.token_len, blk.tok.pair_dict, blk.tok.dict_len,
        blk.tok.base_intervals, blk.tok.base_len, &seq, &seq_len, err, err_cap
    );
    if (st != NNC_OK) {
        free_parsed_block(&blk);
        return st;
    }
    uint64_t *intervals = seq;
    size_t iv_len = seq_len;
    if (blk.zero_rle) {
        st = nnc_decode_zero_rle(seq, seq_len, &intervals, &iv_len, err, err_cap);
        free(seq);
        if (st != NNC_OK) {
            free_parsed_block(&blk);
            return st;
        }
    }

    if (iv_len == 0 || (uint64_t)(iv_len - 1) != blk.ones_count) {
        free(intervals);
        free_parsed_block(&blk);
        nnc_set_err(err, err_cap, "decoded %zu intervals, expected %llu",
                    iv_len, (unsigned long long)(blk.ones_count + 1));
        return NNC_ERR_FORMAT;
    }

    uint64_t total_bits = blk.ones_count;
    for (size_t i = 0; i < iv_len; i++) {
        if (intervals[i] > UINT64_MAX - total_bits) {
            free(intervals);
            free_parsed_block(&blk);
            nnc_set_err(err, err_cap, "decoded bit length overflow");
            return NNC_ERR_FORMAT;
        }
        total_bits += intervals[i];
    }
    if (total_bits % 8 != 0) {
        free(intervals);
        free_parsed_block(&blk);
        nnc_set_err(err, err_cap, "decoded total bit length %llu is not byte-aligned",
                    (unsigned long long)total_bits);
        return NNC_ERR_FORMAT;
    }

    size_t rec = (size_t)(total_bits / 8);
    uint64_t orig_ones = blk.zero_anchor ? (total_bits - blk.ones_count) : blk.ones_count;

    if (include_intervals) {
        if (blk.zero_anchor) {
            uint8_t *rec_bytes = NULL;
            size_t rec_len = 0;
            st = nnc_reconstruct_bytes(blk.ones_count, intervals, iv_len, blk.order, &rec_bytes, &rec_len, err, err_cap);
            free(intervals);
            if (st != NNC_OK) {
                free_parsed_block(&blk);
                return st;
            }
            nnc_invert_bytes_inplace(rec_bytes, rec_len);
            uint64_t dummy_ones = 0;
            st = nnc_extract_ones_and_intervals(
                rec_bytes, rec_len, blk.order, &dummy_ones,
                &out->intervals, &out->intervals_len, err, err_cap
            );
            free(rec_bytes);
            if (st != NNC_OK) {
                free_parsed_block(&blk);
                return st;
            }
        } else {
            out->intervals = intervals;
            out->intervals_len = iv_len;
        }
    } else {
        free(intervals);
    }

    out->bit_order = blk.order;
    out->flags = blk.flags;
    strcpy(out->anchor, blk.zero_anchor ? "zeros" : "ones");
    strcpy(out->mode, "nnc");
    out->zero_rle = blk.zero_rle;
    out->reused_dict = blk.reused_dict;
    strcpy(out->entropy_coding, blk.entropy_coding);
    out->ones_count = orig_ones;
    out->token_stream_length = blk.tok.token_len;
    out->bit_width = blk.bit_width;
    out->compressed_bytes = len;
    out->reconstructed_bytes = rec;
    out->ratio = rec ? (double)len / (double)rec : 0.0;
    out->chunk_count = 1;

    if (!blk.reused_dict) {
        out->unique_intervals = blk.tok.base_len;
        out->dictionary_size = blk.tok.dict_len;
        out->base_intervals = blk.tok.base_intervals;
        out->base_intervals_len = blk.tok.base_len;
        out->pair_dictionary = blk.tok.pair_dict;
        out->pair_dictionary_len = blk.tok.dict_len;
        blk.tok.base_intervals = NULL;
        blk.tok.pair_dict = NULL;
    }
    free_parsed_block(&blk);
    return NNC_OK;
}

void nnc_free_inspect_report(nnc_inspect_report_t *report) {
    if (!report) {
        return;
    }
    free(report->base_intervals);
    free(report->pair_dictionary);
    free(report->intervals);
    free(report->chunks);
    memset(report, 0, sizeof(*report));
}

nnc_status_t nnc_inspect(
    const uint8_t *payload,
    size_t len,
    bool include_intervals,
    nnc_inspect_report_t *out_report,
    char *err,
    size_t err_cap
) {
    memset(out_report, 0, sizeof(*out_report));
    if (len < 5) {
        nnc_set_err(err, err_cap, "payload too short to be a valid NNC1 container");
        return NNC_ERR_FORMAT;
    }
    if (memcmp(payload, NNC_MAGIC, 4) != 0) {
        nnc_set_err(err, err_cap, "invalid magic header; expected NNC1");
        return NNC_ERR_FORMAT;
    }
    uint8_t flags = payload[4];
    if ((flags & NNC_FLAG_CHUNKED) == 0) {
        dict_state_t *prev = NULL;
        nnc_status_t st = inspect_single_block(payload, len, &prev, include_intervals, out_report, err, err_cap);
        free_dict_state(prev);
        return st;
    }

    if (len < 6) {
        nnc_set_err(err, err_cap, "truncated chunked NNC1 container");
        return NNC_ERR_FORMAT;
    }
    nnc_bit_order_t order = NNC_BIT_MSB;
    nnc_status_t st = validate_outer_chunked_header(payload, &order, err, err_cap);
    if (st != NNC_OK) {
        return st;
    }

    size_t off = 5;
    size_t chunk_cap = 8;
    nnc_chunk_summary_t *chunks = (nnc_chunk_summary_t *)malloc(chunk_cap * sizeof(nnc_chunk_summary_t));
    if (!chunks) {
        return NNC_ERR_NOMEM;
    }
    size_t chunk_count = 0;

    uint64_t *all_iv = NULL;
    size_t all_iv_len = 0;
    size_t all_iv_cap = 0;

    dict_state_t *prev = NULL;
    bool saw_ent = false;
    bool saw_anc = false;
    uint64_t total_ones = 0;
    size_t total_rec = 0;
    size_t total_unique = 0;
    size_t total_dict = 0;
    size_t total_tokens = 0;
    int max_bw = 1;
    bool any_rle = false;
    bool any_reuse = false;
    char entropy_sum[16] = "";
    char anchor_sum[16] = "";

    for (;;) {
        uint64_t clen64 = 0;
        st = nnc_decode_uvarint(payload, len, &off, &clen64, err, err_cap);
        if (st != NNC_OK) {
            goto fail;
        }
        if (clen64 == 0) {
            break;
        }
        if (clen64 < 5 || clen64 > (uint64_t)(len - off)) {
            nnc_set_err(err, err_cap, "invalid or truncated chunk length");
            st = NNC_ERR_FORMAT;
            goto fail;
        }
        size_t clen = (size_t)clen64;
        nnc_inspect_report_t sub;
        st = inspect_single_block(payload + off, clen, &prev, include_intervals, &sub, err, err_cap);
        if (st != NNC_OK) {
            goto fail;
        }
        off += clen;

        if (chunk_count + 1 > chunk_cap) {
            chunk_cap *= 2;
            nnc_chunk_summary_t *nc = (nnc_chunk_summary_t *)realloc(chunks, chunk_cap * sizeof(nnc_chunk_summary_t));
            if (!nc) {
                nnc_free_inspect_report(&sub);
                st = NNC_ERR_NOMEM;
                goto fail;
            }
            chunks = nc;
        }
        chunks[chunk_count] = (nnc_chunk_summary_t){
            .index = chunk_count,
            .bit_order = sub.bit_order,
            .zero_rle = sub.zero_rle,
            .reused_dict = sub.reused_dict,
            .ones_count = sub.ones_count,
            .compressed_bytes = sub.compressed_bytes,
            .reconstructed_bytes = sub.reconstructed_bytes,
            .unique_intervals = sub.unique_intervals,
            .dictionary_size = sub.dictionary_size,
            .token_stream_length = sub.token_stream_length,
            .bit_width = sub.bit_width,
        };
        strcpy(chunks[chunk_count].mode, sub.mode);
        strcpy(chunks[chunk_count].anchor, sub.anchor);
        strcpy(chunks[chunk_count].entropy_coding, sub.entropy_coding);
        chunk_count++;

        total_ones += sub.ones_count;
        total_rec += sub.reconstructed_bytes;
        total_unique += sub.unique_intervals;
        total_dict += sub.dictionary_size;
        total_tokens += sub.token_stream_length;
        if (sub.bit_width > max_bw) {
            max_bw = sub.bit_width;
        }
        if (sub.zero_rle) {
            any_rle = true;
        }
        if (sub.reused_dict) {
            any_reuse = true;
        }
        if (!saw_ent) {
            strcpy(entropy_sum, sub.entropy_coding);
            saw_ent = true;
        } else if (strcmp(entropy_sum, sub.entropy_coding) != 0) {
            strcpy(entropy_sum, "mixed");
        }
        if (!saw_anc) {
            strcpy(anchor_sum, sub.anchor);
            saw_anc = true;
        } else if (strcmp(anchor_sum, sub.anchor) != 0) {
            strcpy(anchor_sum, "mixed");
        }

        if (include_intervals && sub.intervals_len > 0) {
            size_t add_n = all_iv_len == 0 ? sub.intervals_len : (sub.intervals_len - 1);
            if (all_iv_len + add_n > all_iv_cap) {
                size_t nc = all_iv_cap ? all_iv_cap : 256;
                while (nc < all_iv_len + add_n) {
                    nc *= 2;
                }
                uint64_t *ni = (uint64_t *)realloc(all_iv, nc * sizeof(uint64_t));
                if (!ni) {
                    nnc_free_inspect_report(&sub);
                    st = NNC_ERR_NOMEM;
                    goto fail;
                }
                all_iv = ni;
                all_iv_cap = nc;
            }
            if (all_iv_len == 0) {
                memcpy(all_iv, sub.intervals, sub.intervals_len * sizeof(uint64_t));
                all_iv_len = sub.intervals_len;
            } else {
                all_iv[all_iv_len - 1] += sub.intervals[0];
                if (sub.intervals_len > 1) {
                    memcpy(all_iv + all_iv_len, sub.intervals + 1, (sub.intervals_len - 1) * sizeof(uint64_t));
                    all_iv_len += sub.intervals_len - 1;
                }
            }
        }
        nnc_free_inspect_report(&sub);
    }

    free_dict_state(prev);
    if (chunk_count == 0) {
        free(chunks);
        free(all_iv);
        nnc_set_err(err, err_cap, "chunked NNC1 container contains zero chunks");
        return NNC_ERR_FORMAT;
    }
    if (off != len) {
        free(chunks);
        free(all_iv);
        nnc_set_err(err, err_cap, "unexpected trailing bytes after chunk terminator");
        return NNC_ERR_FORMAT;
    }

    out_report->bit_order = order;
    out_report->flags = flags;
    strcpy(out_report->anchor, anchor_sum);
    strcpy(out_report->mode, "chunked");
    out_report->zero_rle = any_rle;
    out_report->reused_dict = any_reuse;
    strcpy(out_report->entropy_coding, entropy_sum);
    out_report->ones_count = total_ones;
    out_report->unique_intervals = total_unique;
    out_report->dictionary_size = total_dict;
    out_report->token_stream_length = total_tokens;
    out_report->bit_width = max_bw;
    out_report->compressed_bytes = len;
    out_report->reconstructed_bytes = total_rec;
    out_report->ratio = total_rec ? (double)len / (double)total_rec : 0.0;
    out_report->intervals = all_iv;
    out_report->intervals_len = all_iv_len;
    out_report->chunk_count = chunk_count;
    out_report->chunks = chunks;
    return NNC_OK;

fail:
    free_dict_state(prev);
    free(chunks);
    free(all_iv);
    return st;
}
