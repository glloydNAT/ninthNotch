#define _POSIX_C_SOURCE 200809L
#include "nnc_internal.h"

#include <time.h>

static double bench_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static char *dup_str(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) {
        memcpy(p, s, n);
    }
    return p;
}

nnc_status_t nnc_generate_synthetic_datasets(
    nnc_benchmark_dataset_t **out_datasets,
    size_t *out_count,
    char *err,
    size_t err_cap
) {
    const size_t count = 7;
    nnc_benchmark_dataset_t *ds = (nnc_benchmark_dataset_t *)calloc(count, sizeof(nnc_benchmark_dataset_t));
    if (!ds) {
        nnc_set_err(err, err_cap, "out of memory allocating synthetic datasets");
        return NNC_ERR_NOMEM;
    }

    /* 0: all_zeros (4096) */
    ds[0].name = dup_str("all_zeros");
    ds[0].len = 4096;
    ds[0].data = (uint8_t *)calloc(4096, 1);

    /* 1: all_ones (4096) */
    ds[1].name = dup_str("all_ones");
    ds[1].len = 4096;
    ds[1].data = (uint8_t *)malloc(4096);
    if (ds[1].data) {
        memset(ds[1].data, 0xFF, 4096);
    }

    /* 2: sparse_ones ((0x00*31 + 0x01)*128) */
    ds[2].name = dup_str("sparse_ones");
    ds[2].len = 4096;
    ds[2].data = (uint8_t *)calloc(4096, 1);
    if (ds[2].data) {
        for (size_t i = 0; i < 128; i++) {
            ds[2].data[i * 32 + 31] = 0x01;
        }
    }

    /* 3: sparse_zeros ((0xFF*31 + 0xFE)*128) */
    ds[3].name = dup_str("sparse_zeros");
    ds[3].len = 4096;
    ds[3].data = (uint8_t *)malloc(4096);
    if (ds[3].data) {
        memset(ds[3].data, 0xFF, 4096);
        for (size_t i = 0; i < 128; i++) {
            ds[3].data[i * 32 + 31] = 0xFE;
        }
    }

    /* 4: repetitive_text (4096) */
    const char *phrase = "Ninth Notch Compression encodes binary streams via zero-intervals and pair tokens. ";
    size_t plen = strlen(phrase);
    ds[4].name = dup_str("repetitive_text");
    ds[4].len = 4096;
    ds[4].data = (uint8_t *)malloc(4096);
    if (ds[4].data) {
        for (size_t i = 0; i < 4096; i++) {
            ds[4].data[i] = (uint8_t)phrase[i % plen];
        }
    }

    /* 5: structured_binary (256 * 16 = 4096) */
    ds[5].name = dup_str("structured_binary");
    ds[5].len = 4096;
    ds[5].data = (uint8_t *)malloc(4096);
    if (ds[5].data) {
        static const uint8_t tail[10] = {0x00, 0x00, 0x00, 0x00, 0x10, 0x20, 0x00, 0x00, 0xFF, 0x00};
        for (size_t i = 0; i < 256; i++) {
            size_t off = i * 16;
            ds[5].data[off + 0] = 0xAA;
            ds[5].data[off + 1] = 0x55;
            ds[5].data[off + 2] = 0x00;
            ds[5].data[off + 3] = 0x01;
            ds[5].data[off + 4] = (uint8_t)((i >> 8) & 0xFF);
            ds[5].data[off + 5] = (uint8_t)(i & 0xFF);
            memcpy(ds[5].data + off + 6, tail, 10);
        }
    }

    /* 6: pseudo_random (2048, deterministic splitmix64) */
    ds[6].name = dup_str("pseudo_random");
    ds[6].len = 2048;
    ds[6].data = (uint8_t *)malloc(2048);
    if (ds[6].data) {
        uint64_t state = 42ULL;
        for (size_t i = 0; i < 2048; i += 8) {
            state += 0x9e3779b97f4a7c15ULL;
            uint64_t z = state;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z = z ^ (z >> 31);
            memcpy(ds[6].data + i, &z, 8);
        }
    }

    for (size_t i = 0; i < count; i++) {
        if (!ds[i].name || !ds[i].data) {
            nnc_free_datasets(ds, count);
            return NNC_ERR_NOMEM;
        }
    }
    *out_datasets = ds;
    *out_count = count;
    return NNC_OK;
}

void nnc_free_datasets(nnc_benchmark_dataset_t *datasets, size_t count) {
    if (!datasets) {
        return;
    }
    for (size_t i = 0; i < count; i++) {
        free(datasets[i].name);
        free(datasets[i].data);
    }
    free(datasets);
}

nnc_status_t nnc_run_benchmarks(
    const nnc_benchmark_dataset_t *datasets,
    size_t dataset_count,
    const nnc_bit_order_t *bit_orders,
    size_t bit_order_count,
    const nnc_anchor_mode_t *anchors,
    size_t anchor_count,
    const int *min_pair_counts,
    size_t min_pair_count_len,
    const nnc_compress_options_t *base_opts,
    nnc_benchmark_result_t **out_results,
    size_t *out_result_count,
    char *err,
    size_t err_cap
) {
    size_t total = dataset_count * bit_order_count * anchor_count * min_pair_count_len;
    nnc_benchmark_result_t *res = (nnc_benchmark_result_t *)calloc(total ? total : 1, sizeof(nnc_benchmark_result_t));
    if (!res) {
        return NNC_ERR_NOMEM;
    }

    size_t idx = 0;
    nnc_compress_options_t bopts = base_opts ? *base_opts : nnc_default_options();
    for (size_t di = 0; di < dataset_count; di++) {
        for (size_t oi = 0; oi < bit_order_count; oi++) {
            for (size_t ai = 0; ai < anchor_count; ai++) {
                for (size_t mi = 0; mi < min_pair_count_len; mi++) {
                    nnc_compress_options_t opts = bopts;
                    opts.bit_order = bit_orders[oi];
                    opts.anchor = anchors[ai];
                    opts.min_pair_count = min_pair_counts[mi];

                    uint8_t *payload = NULL;
                    size_t plen = 0;
                    nnc_compression_metrics_t cm;
                    nnc_status_t st = nnc_compress_bytes(
                        datasets[di].data, datasets[di].len, &opts, &payload, &plen, &cm, err, err_cap
                    );
                    if (st != NNC_OK) {
                        nnc_free_benchmark_results(res, idx);
                        return st;
                    }

                    uint8_t *restored = NULL;
                    size_t rlen = 0;
                    double t0 = bench_now_ms();
                    st = nnc_decompress_bytes(payload, plen, &restored, &rlen, err, err_cap);
                    double t1 = bench_now_ms();
                    free(payload);
                    if (st != NNC_OK) {
                        free(restored);
                        nnc_free_benchmark_results(res, idx);
                        return st;
                    }

                    bool ok = (rlen == datasets[di].len) &&
                              (rlen == 0 || memcmp(restored, datasets[di].data, rlen) == 0);
                    free(restored);

                    double savings = cm.input_bytes ? (1.0 - cm.ratio) * 100.0 : 0.0;
                    res[idx] = (nnc_benchmark_result_t){
                        .dataset = dup_str(datasets[di].name),
                        .bit_order = cm.bit_order,
                        .anchor_mode = opts.anchor,
                        .zero_rle = cm.zero_rle,
                        .chunk_count = cm.chunk_count,
                        .chunk_size = cm.chunk_size,
                        .min_pair_count = opts.min_pair_count,
                        .max_merges = opts.max_merges,
                        .input_bytes = cm.input_bytes,
                        .compressed_bytes = cm.compressed_bytes,
                        .ratio = cm.ratio,
                        .savings_pct = savings,
                        .ones_count = cm.ones_count,
                        .unique_intervals = cm.unique_intervals,
                        .dictionary_size = cm.dictionary_size,
                        .token_stream_length = cm.token_stream_length,
                        .bit_width = cm.bit_width,
                        .extract_ms = cm.extract_seconds * 1000.0,
                        .tokenize_ms = cm.tokenize_seconds * 1000.0,
                        .serialize_ms = cm.serialize_seconds * 1000.0,
                        .decompress_ms = t1 - t0,
                        .roundtrip_ok = ok,
                    };
                    strcpy(res[idx].anchor, cm.anchor);
                    strcpy(res[idx].mode, cm.mode);
                    strcpy(res[idx].entropy_coding, cm.entropy_coding);
                    if (!res[idx].dataset) {
                        nnc_free_benchmark_results(res, idx + 1);
                        return NNC_ERR_NOMEM;
                    }
                    idx++;
                }
            }
        }
    }

    *out_results = res;
    *out_result_count = idx;
    return NNC_OK;
}

void nnc_free_benchmark_results(nnc_benchmark_result_t *results, size_t count) {
    if (!results) {
        return;
    }
    for (size_t i = 0; i < count; i++) {
        free(results[i].dataset);
    }
    free(results);
}

static void sb_appendf(nnc_byte_buf_t *b, const char *fmt, ...) {
    char tmp[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(tmp, sizeof(tmp), fmt, ap);
    va_end(ap);
    if (n > 0) {
        nnc_buf_append(b, (const uint8_t *)tmp, (size_t)n < sizeof(tmp) ? (size_t)n : sizeof(tmp) - 1);
    }
}

char *nnc_format_benchmark_table(const nnc_benchmark_result_t *results, size_t count) {
    static const char *headers[17] = {
        "Dataset", "Order", "Anchor", "Mode", "Chunks", "MinCnt", "InBytes", "OutBytes",
        "Ratio", "Saved", "1s", "U/D/L(W)", "Ext(ms)", "Tok(ms)", "Ser(ms)", "Dec(ms)", "OK"
    };
    size_t nrows = count + 1;
    char (*cells)[17][64] = calloc(nrows, sizeof(*cells));
    if (!cells) {
        return NULL;
    }
    for (int c = 0; c < 17; c++) {
        snprintf(cells[0][c], 64, "%s", headers[c]);
    }
    for (size_t i = 0; i < count; i++) {
        const nnc_benchmark_result_t *r = &results[i];
        size_t row = i + 1;
        char anchor_tag[32];
        if (r->anchor_mode == NNC_ANCHOR_AUTO) {
            snprintf(anchor_tag, sizeof(anchor_tag), "auto:%s", r->anchor);
        } else if (strcmp(nnc_anchor_mode_str(r->anchor_mode), r->anchor) != 0) {
            snprintf(anchor_tag, sizeof(anchor_tag), "%s:%s", nnc_anchor_mode_str(r->anchor_mode), r->anchor);
        } else {
            snprintf(anchor_tag, sizeof(anchor_tag), "%s", r->anchor);
        }
        char mode_tag[32];
        if (strcmp(r->mode, "raw") == 0) {
            snprintf(mode_tag, sizeof(mode_tag), "raw");
        } else if (strcmp(r->mode, "chunked") == 0) {
            snprintf(mode_tag, sizeof(mode_tag), "chunked:%s", r->entropy_coding);
        } else {
            snprintf(mode_tag, sizeof(mode_tag), "%s%s", r->zero_rle ? "rle+" : "", r->entropy_coding);
        }

        snprintf(cells[row][0], 64, "%s", r->dataset);
        snprintf(cells[row][1], 64, "%s", nnc_bit_order_str(r->bit_order));
        snprintf(cells[row][2], 64, "%s", anchor_tag);
        snprintf(cells[row][3], 64, "%s", mode_tag);
        snprintf(cells[row][4], 64, "%zu", r->chunk_count);
        snprintf(cells[row][5], 64, "%d", r->min_pair_count);
        snprintf(cells[row][6], 64, "%zu", r->input_bytes);
        snprintf(cells[row][7], 64, "%zu", r->compressed_bytes);
        snprintf(cells[row][8], 64, "%.3f", r->ratio);
        snprintf(cells[row][9], 64, "%+.1f%%", r->savings_pct);
        snprintf(cells[row][10], 64, "%llu", (unsigned long long)r->ones_count);
        snprintf(cells[row][11], 64, "%zu/%zu/%zu(%db)", r->unique_intervals, r->dictionary_size, r->token_stream_length, r->bit_width);
        snprintf(cells[row][12], 64, "%.2f", r->extract_ms);
        snprintf(cells[row][13], 64, "%.2f", r->tokenize_ms);
        snprintf(cells[row][14], 64, "%.2f", r->serialize_ms);
        snprintf(cells[row][15], 64, "%.2f", r->decompress_ms);
        snprintf(cells[row][16], 64, "%s", r->roundtrip_ok ? "yes" : "NO");
    }

    size_t widths[17] = {0};
    for (size_t r = 0; r < nrows; r++) {
        for (int c = 0; c < 17; c++) {
            size_t l = strlen(cells[r][c]);
            if (l > widths[c]) {
                widths[c] = l;
            }
        }
    }

    nnc_byte_buf_t out = {0};
    for (size_t r = 0; r < nrows; r++) {
        for (int c = 0; c < 17; c++) {
            if (c > 0) {
                nnc_buf_append(&out, (const uint8_t *)"  ", 2);
            }
            if (c <= 3) {
                sb_appendf(&out, "%-*s", (int)widths[c], cells[r][c]);
            } else {
                sb_appendf(&out, "%*s", (int)widths[c], cells[r][c]);
            }
        }
        nnc_buf_push(&out, '\n');
        if (r == 0) {
            for (int c = 0; c < 17; c++) {
                if (c > 0) {
                    nnc_buf_append(&out, (const uint8_t *)"  ", 2);
                }
                for (size_t k = 0; k < widths[c]; k++) {
                    nnc_buf_push(&out, '-');
                }
            }
            nnc_buf_push(&out, '\n');
        }
    }
    free(cells);
    if (out.len > 0 && out.data[out.len - 1] == '\n') {
        out.data[out.len - 1] = '\0';
    } else {
        nnc_buf_push(&out, '\0');
    }
    return (char *)out.data;
}

static void sb_append_json_str(nnc_byte_buf_t *b, const char *s) {
    nnc_buf_push(b, '"');
    for (; *s; s++) {
        unsigned char ch = (unsigned char)*s;
        if (ch == '"' || ch == '\\') {
            nnc_buf_push(b, '\\');
            nnc_buf_push(b, ch);
        } else if (ch < 0x20) {
            sb_appendf(b, "\\u%04x", ch);
        } else {
            nnc_buf_push(b, ch);
        }
    }
    nnc_buf_push(b, '"');
}

char *nnc_format_benchmark_json(const nnc_benchmark_result_t *results, size_t count) {
    nnc_byte_buf_t out = {0};
    nnc_buf_append(&out, (const uint8_t *)"[\n", 2);
    for (size_t i = 0; i < count; i++) {
        const nnc_benchmark_result_t *r = &results[i];
        nnc_buf_append(&out, (const uint8_t *)"  {\n    \"dataset\": ", 19);
        sb_append_json_str(&out, r->dataset);
        sb_appendf(&out, ",\n    \"bit_order\": \"%s\"", nnc_bit_order_str(r->bit_order));
        sb_appendf(&out, ",\n    \"anchor_mode\": \"%s\"", nnc_anchor_mode_str(r->anchor_mode));
        sb_appendf(&out, ",\n    \"anchor\": \"%s\"", r->anchor);
        sb_appendf(&out, ",\n    \"mode\": \"%s\"", r->mode);
        sb_appendf(&out, ",\n    \"zero_rle\": %s", r->zero_rle ? "true" : "false");
        sb_appendf(&out, ",\n    \"entropy_coding\": \"%s\"", r->entropy_coding);
        sb_appendf(&out, ",\n    \"chunk_count\": %zu", r->chunk_count);
        sb_appendf(&out, ",\n    \"chunk_size\": %zu", r->chunk_size);
        sb_appendf(&out, ",\n    \"min_pair_count\": %d", r->min_pair_count);
        sb_appendf(&out, ",\n    \"max_merges\": %d", r->max_merges);
        sb_appendf(&out, ",\n    \"input_bytes\": %zu", r->input_bytes);
        sb_appendf(&out, ",\n    \"compressed_bytes\": %zu", r->compressed_bytes);
        sb_appendf(&out, ",\n    \"ratio\": %.6f", r->ratio);
        sb_appendf(&out, ",\n    \"savings_pct\": %.4f", r->savings_pct);
        sb_appendf(&out, ",\n    \"ones_count\": %llu", (unsigned long long)r->ones_count);
        sb_appendf(&out, ",\n    \"unique_intervals\": %zu", r->unique_intervals);
        sb_appendf(&out, ",\n    \"dictionary_size\": %zu", r->dictionary_size);
        sb_appendf(&out, ",\n    \"token_stream_length\": %zu", r->token_stream_length);
        sb_appendf(&out, ",\n    \"bit_width\": %d", r->bit_width);
        sb_appendf(&out, ",\n    \"extract_ms\": %.4f", r->extract_ms);
        sb_appendf(&out, ",\n    \"tokenize_ms\": %.4f", r->tokenize_ms);
        sb_appendf(&out, ",\n    \"serialize_ms\": %.4f", r->serialize_ms);
        sb_appendf(&out, ",\n    \"decompress_ms\": %.4f", r->decompress_ms);
        sb_appendf(&out, ",\n    \"roundtrip_ok\": %s\n  }%s\n",
                   r->roundtrip_ok ? "true" : "false", (i + 1 < count) ? "," : "");
    }
    nnc_buf_append(&out, (const uint8_t *)"]\n", 2);
    nnc_buf_push(&out, '\0');
    return (char *)out.data;
}
