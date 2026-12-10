#include "nnc_internal.h"

#include <ctype.h>
#include <errno.h>

static void str_tolower(char *s) {
    for (; *s; s++) {
        *s = (char)tolower((unsigned char)*s);
    }
}

static bool read_file_all(const char *path, uint8_t **out_buf, size_t *out_len, char *err, size_t err_cap) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        nnc_set_err(err, err_cap, "cannot open %s: %s", path, strerror(errno));
        return false;
    }
    nnc_byte_buf_t b = {0};
    uint8_t tmp[16384];
    for (;;) {
        size_t n = fread(tmp, 1, sizeof(tmp), f);
        if (n > 0 && !nnc_buf_append(&b, tmp, n)) {
            free(b.data);
            fclose(f);
            nnc_set_err(err, err_cap, "out of memory reading %s", path);
            return false;
        }
        if (n < sizeof(tmp)) {
            if (ferror(f)) {
                free(b.data);
                fclose(f);
                nnc_set_err(err, err_cap, "error reading %s", path);
                return false;
            }
            break;
        }
    }
    fclose(f);
    *out_buf = b.data;
    *out_len = b.len;
    return true;
}

static bool parse_int_arg(const char *s, int *out) {
    char *end = NULL;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno != 0 || !end || *end != '\0' || v < INT32_MIN || v > INT32_MAX) {
        return false;
    }
    *out = (int)v;
    return true;
}

static int cmd_compress(int argc, char **argv) {
    nnc_compress_options_t opts = nnc_default_options();
    const char *in_path = NULL;
    const char *out_path = NULL;
    bool stats = false;

    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "-o") == 0 || strcmp(arg, "--output") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires a value\n", arg);
                return 2;
            }
            out_path = argv[++i];
        } else if (strcmp(arg, "--bit-order") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --bit-order requires a value\n");
                return 2;
            }
            if (nnc_parse_bit_order(argv[++i], &opts.bit_order) != NNC_OK) {
                fprintf(stderr, "Error: invalid bit-order %s\n", argv[i]);
                return 2;
            }
        } else if (strcmp(arg, "--anchor") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --anchor requires a value\n");
                return 2;
            }
            if (nnc_parse_anchor_mode(argv[++i], &opts.anchor) != NNC_OK) {
                fprintf(stderr, "Error: invalid anchor %s\n", argv[i]);
                return 2;
            }
        } else if (strcmp(arg, "--min-pair-count") == 0) {
            if (i + 1 >= argc || !parse_int_arg(argv[++i], &opts.min_pair_count) || opts.min_pair_count < 2) {
                fprintf(stderr, "Error: invalid --min-pair-count\n");
                return 2;
            }
        } else if (strcmp(arg, "--max-merges") == 0) {
            if (i + 1 >= argc || !parse_int_arg(argv[++i], &opts.max_merges)) {
                fprintf(stderr, "Error: invalid --max-merges\n");
                return 2;
            }
        } else if (strcmp(arg, "--chunk-size") == 0) {
            int cs = 0;
            if (i + 1 >= argc || !parse_int_arg(argv[++i], &cs) || cs < 0) {
                fprintf(stderr, "Error: invalid --chunk-size\n");
                return 2;
            }
            opts.chunk_size = (size_t)cs;
        } else if (strcmp(arg, "--no-zero-rle") == 0) {
            opts.zero_rle = 0;
        } else if (strcmp(arg, "--no-huffman") == 0) {
            opts.use_huffman = 0;
        } else if (strcmp(arg, "--no-raw-fallback") == 0) {
            opts.disable_raw_fallback = true;
        } else if (strcmp(arg, "--stats") == 0) {
            stats = true;
        } else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            printf("Usage: nnc-c compress <input> [-o <output.nnc>] [--bit-order msb|lsb] [--anchor auto|ones|zeros]\n"
                   "       [--chunk-size N] [--min-pair-count N] [--max-merges N] [--no-zero-rle] [--no-huffman] [--no-raw-fallback] [--stats]\n");
            return 0;
        } else if (arg[0] == '-' && arg[1] != '\0') {
            fprintf(stderr, "Error: unknown flag %s\n", arg);
            return 2;
        } else if (!in_path) {
            in_path = arg;
        } else {
            fprintf(stderr, "Error: unexpected positional argument %s\n", arg);
            return 2;
        }
    }

    if (!in_path) {
        fprintf(stderr, "Usage: nnc-c compress <input> [-o <output.nnc>] [flags]\n");
        return 2;
    }

    char *default_out = NULL;
    if (!out_path) {
        size_t n = strlen(in_path);
        default_out = (char *)malloc(n + 5);
        if (!default_out) {
            return 1;
        }
        sprintf(default_out, "%s.nnc", in_path);
        out_path = default_out;
    }

    char err[256] = "";
    nnc_compression_metrics_t metrics;
    nnc_status_t st = nnc_compress_file(in_path, out_path, &opts, &metrics, err, sizeof(err));
    if (st != NNC_OK) {
        fprintf(stderr, "Error: %s\n", err[0] ? err : "compression failed");
        free(default_out);
        return 1;
    }

    if (stats) {
        double savings = metrics.input_bytes ? (1.0 - metrics.ratio) * 100.0 : 0.0;
        printf("Input:           %s (%zu bytes)\n", in_path, metrics.input_bytes);
        printf("Output:          %s (%zu bytes)\n", out_path, metrics.compressed_bytes);
        printf("Ratio / Saved:   %.4f (%+.2f%%)\n", metrics.ratio, savings);
        printf("Mode / BitOrder: %s / %s (anchor=%s, chunks=%zu, zero_rle=%s, entropy=%s)\n",
               metrics.mode, nnc_bit_order_str(metrics.bit_order), metrics.anchor,
               metrics.chunk_count, metrics.zero_rle ? "true" : "false", metrics.entropy_coding);
        printf("1s count:        %llu\n", (unsigned long long)metrics.ones_count);
        printf("Intervals:       %zu (unique=%zu)\n", metrics.interval_count, metrics.unique_intervals);
        printf("Dictionary:      %zu pairs\n", metrics.dictionary_size);
        printf("Token stream:    %zu symbols @ %d bits/symbol\n", metrics.token_stream_length, metrics.bit_width);
        printf("Timings (ms):    extract=%.2f, tokenize=%.2f, serialize=%.2f\n",
               metrics.extract_seconds * 1000.0, metrics.tokenize_seconds * 1000.0, metrics.serialize_seconds * 1000.0);
    }

    free(default_out);
    return 0;
}

static int cmd_decompress(int argc, char **argv) {
    const char *in_path = NULL;
    const char *out_path = NULL;

    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "-o") == 0 || strcmp(arg, "--output") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: %s requires a value\n", arg);
                return 2;
            }
            out_path = argv[++i];
        } else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            printf("Usage: nnc-c decompress <input.nnc> [-o <output>]\n");
            return 0;
        } else if (arg[0] == '-' && arg[1] != '\0') {
            fprintf(stderr, "Error: unknown flag %s\n", arg);
            return 2;
        } else if (!in_path) {
            in_path = arg;
        } else {
            fprintf(stderr, "Error: unexpected positional argument %s\n", arg);
            return 2;
        }
    }

    if (!in_path) {
        fprintf(stderr, "Usage: nnc-c decompress <input.nnc> [-o <output>]\n");
        return 2;
    }

    char *default_out = NULL;
    if (!out_path) {
        size_t n = strlen(in_path);
        default_out = (char *)malloc(n + 5);
        if (!default_out) {
            return 1;
        }
        if (n > 4 && strcmp(in_path + n - 4, ".nnc") == 0) {
            memcpy(default_out, in_path, n - 4);
            default_out[n - 4] = '\0';
        } else {
            sprintf(default_out, "%s.out", in_path);
        }
        out_path = default_out;
    }

    char err[256] = "";
    size_t written = 0;
    nnc_status_t st = nnc_decompress_file(in_path, out_path, &written, err, sizeof(err));
    free(default_out);
    if (st != NNC_OK) {
        fprintf(stderr, "Error: %s\n", err[0] ? err : "decompression failed");
        return 1;
    }
    return 0;
}

static int cmd_inspect(int argc, char **argv) {
    const char *in_path = NULL;
    bool dump_dict = false;
    bool dump_intervals = false;
    bool dump_chunks = false;

    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "--dump-dict") == 0) {
            dump_dict = true;
        } else if (strcmp(arg, "--dump-intervals") == 0) {
            dump_intervals = true;
        } else if (strcmp(arg, "--dump-chunks") == 0) {
            dump_chunks = true;
        } else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            printf("Usage: nnc-c inspect <input.nnc> [--dump-dict] [--dump-intervals] [--dump-chunks]\n");
            return 0;
        } else if (arg[0] == '-' && arg[1] != '\0') {
            fprintf(stderr, "Error: unknown flag %s\n", arg);
            return 2;
        } else if (!in_path) {
            in_path = arg;
        } else {
            fprintf(stderr, "Error: unexpected positional argument %s\n", arg);
            return 2;
        }
    }

    if (!in_path) {
        fprintf(stderr, "Usage: nnc-c inspect <input.nnc> [--dump-dict] [--dump-intervals] [--dump-chunks]\n");
        return 2;
    }

    char err[256] = "";
    uint8_t *payload = NULL;
    size_t plen = 0;
    if (!read_file_all(in_path, &payload, &plen, err, sizeof(err))) {
        fprintf(stderr, "Error: %s\n", err);
        return 1;
    }

    nnc_inspect_report_t rep;
    nnc_status_t st = nnc_inspect(payload, plen, dump_intervals, &rep, err, sizeof(err));
    free(payload);
    if (st != NNC_OK) {
        fprintf(stderr, "Error: %s\n", err);
        return 1;
    }

    double savings = rep.reconstructed_bytes ? (1.0 - rep.ratio) * 100.0 : 0.0;
    printf("File:                %s\n", in_path);
    printf("Bit order:           %s (flags=0x%02x)\n", nnc_bit_order_str(rep.bit_order), rep.flags);
    printf("Mode / Entropy:      %s / %s (anchor=%s, chunks=%zu, zero_rle=%s)\n",
           rep.mode, rep.entropy_coding, rep.anchor, rep.chunk_count, rep.zero_rle ? "true" : "false");
    printf("Compressed size:     %zu bytes\n", rep.compressed_bytes);
    printf("Reconstructed size:  %zu bytes\n", rep.reconstructed_bytes);
    printf("Ratio / Saved:       %.4f (%+.2f%%)\n", rep.ratio, savings);
    printf("1s count:            %llu\n", (unsigned long long)rep.ones_count);
    printf("Unique intervals U:  %zu\n", rep.unique_intervals);
    printf("Pair dictionary D:   %zu\n", rep.dictionary_size);
    printf("Token stream len L:  %zu (%d bits/symbol)\n", rep.token_stream_length, rep.bit_width);

    if (dump_dict) {
        printf("\nBase interval table (id -> zero_count):\n");
        for (size_t i = 0; i < rep.base_intervals_len; i++) {
            printf("  [%zu] -> %llu\n", i, (unsigned long long)rep.base_intervals[i]);
        }
        printf("\nPair dictionary (token_id -> (left, right)):\n");
        for (size_t i = 0; i < rep.pair_dictionary_len; i++) {
            printf("  [%zu] -> (%llu, %llu)\n", rep.unique_intervals + i,
                   (unsigned long long)rep.pair_dictionary[i].left,
                   (unsigned long long)rep.pair_dictionary[i].right);
        }
    }

    if (dump_chunks && rep.chunks) {
        printf("\nChunks (%zu):\n", rep.chunk_count);
        for (size_t i = 0; i < rep.chunk_count; i++) {
            const nnc_chunk_summary_t *ch = &rep.chunks[i];
            printf("  chunk[%zu]: %zuB -> %zuB mode=%s anchor=%s rle=%s reuse=%s entropy=%s 1s=%llu U/D/L=%zu/%zu/%zu\n",
                   ch->index, ch->reconstructed_bytes, ch->compressed_bytes, ch->mode, ch->anchor,
                   ch->zero_rle ? "true" : "false", ch->reused_dict ? "true" : "false",
                   ch->entropy_coding, (unsigned long long)ch->ones_count,
                   ch->unique_intervals, ch->dictionary_size, ch->token_stream_length);
        }
    }

    if (dump_intervals && rep.intervals) {
        printf("\nReconstructed intervals (%zu):\n  [", rep.intervals_len);
        for (size_t i = 0; i < rep.intervals_len; i++) {
            printf("%s%llu", i ? " " : "", (unsigned long long)rep.intervals[i]);
        }
        printf("]\n");
    }

    nnc_free_inspect_report(&rep);
    return 0;
}

static int cmd_benchmark(int argc, char **argv) {
    bool synthetic = false;
    bool as_json = false;
    const char *bit_orders_raw = "msb";
    const char *anchors_raw = "auto";
    const char *min_pairs_raw = "3";
    nnc_compress_options_t base_opts = nnc_default_options();

    const char **file_paths = (const char **)malloc((size_t)(argc ? argc : 1) * sizeof(char *));
    size_t file_count = 0;

    for (int i = 0; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "--synthetic") == 0) {
            synthetic = true;
        } else if (strcmp(arg, "--json") == 0) {
            as_json = true;
        } else if (strcmp(arg, "--bit-orders") == 0) {
            if (i + 1 >= argc) {
                free(file_paths);
                return 2;
            }
            bit_orders_raw = argv[++i];
        } else if (strcmp(arg, "--anchors") == 0) {
            if (i + 1 >= argc) {
                free(file_paths);
                return 2;
            }
            anchors_raw = argv[++i];
        } else if (strcmp(arg, "--min-pair-counts") == 0) {
            if (i + 1 >= argc) {
                free(file_paths);
                return 2;
            }
            min_pairs_raw = argv[++i];
        } else if (strcmp(arg, "--max-merges") == 0) {
            if (i + 1 >= argc || !parse_int_arg(argv[++i], &base_opts.max_merges)) {
                free(file_paths);
                return 2;
            }
        } else if (strcmp(arg, "--chunk-size") == 0) {
            int cs = 0;
            if (i + 1 >= argc || !parse_int_arg(argv[++i], &cs) || cs < 0) {
                free(file_paths);
                return 2;
            }
            base_opts.chunk_size = (size_t)cs;
        } else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            printf("Usage: nnc-c benchmark [inputs...] [--synthetic] [--bit-orders msb,lsb] [--anchors auto,ones,zeros]\n"
                   "       [--min-pair-counts 3] [--max-merges N] [--chunk-size N] [--json]\n");
            free(file_paths);
            return 0;
        } else if (arg[0] == '-' && arg[1] != '\0') {
            fprintf(stderr, "Error: unknown flag %s\n", arg);
            free(file_paths);
            return 2;
        } else {
            file_paths[file_count++] = arg;
        }
    }

    /* Parse CSV bit_orders */
    nnc_bit_order_t bit_orders[16];
    size_t bo_count = 0;
    {
        char buf[256];
        snprintf(buf, sizeof(buf), "%s", bit_orders_raw);
        char *p = buf;
        while (*p && bo_count < 16) {
            char *comma = strchr(p, ',');
            if (comma) {
                *comma = '\0';
            }
            while (*p && isspace((unsigned char)*p)) p++;
            str_tolower(p);
            if (*p) {
                if (nnc_parse_bit_order(p, &bit_orders[bo_count]) != NNC_OK) {
                    fprintf(stderr, "Error: invalid bit order %s\n", p);
                    free(file_paths);
                    return 2;
                }
                bo_count++;
            }
            if (!comma) break;
            p = comma + 1;
        }
        if (bo_count == 0) {
            free(file_paths);
            return 2;
        }
    }

    /* Parse CSV anchors */
    nnc_anchor_mode_t anchors[16];
    size_t anc_count = 0;
    {
        char buf[256];
        snprintf(buf, sizeof(buf), "%s", anchors_raw);
        char *p = buf;
        while (*p && anc_count < 16) {
            char *comma = strchr(p, ',');
            if (comma) {
                *comma = '\0';
            }
            while (*p && isspace((unsigned char)*p)) p++;
            str_tolower(p);
            if (*p) {
                if (nnc_parse_anchor_mode(p, &anchors[anc_count]) != NNC_OK) {
                    fprintf(stderr, "Error: invalid anchor %s\n", p);
                    free(file_paths);
                    return 2;
                }
                anc_count++;
            }
            if (!comma) break;
            p = comma + 1;
        }
        if (anc_count == 0) {
            free(file_paths);
            return 2;
        }
    }

    /* Parse CSV min_pair_counts */
    int min_pairs[32];
    size_t mp_count = 0;
    {
        char buf[256];
        snprintf(buf, sizeof(buf), "%s", min_pairs_raw);
        char *p = buf;
        while (*p && mp_count < 32) {
            char *comma = strchr(p, ',');
            if (comma) {
                *comma = '\0';
            }
            while (*p && isspace((unsigned char)*p)) p++;
            if (*p) {
                if (!parse_int_arg(p, &min_pairs[mp_count]) || min_pairs[mp_count] < 2) {
                    fprintf(stderr, "Error: invalid min-pair-count %s\n", p);
                    free(file_paths);
                    return 2;
                }
                mp_count++;
            }
            if (!comma) break;
            p = comma + 1;
        }
        if (mp_count == 0) {
            free(file_paths);
            return 2;
        }
    }

    char err[256] = "";
    nnc_benchmark_dataset_t *datasets = NULL;
    size_t ds_count = 0;

    if (file_count > 0) {
        datasets = (nnc_benchmark_dataset_t *)calloc(file_count + 7, sizeof(nnc_benchmark_dataset_t));
        for (size_t i = 0; i < file_count; i++) {
            size_t n = strlen(file_paths[i]) + 1;
            datasets[i].name = (char *)malloc(n);
            memcpy(datasets[i].name, file_paths[i], n);
            if (!read_file_all(file_paths[i], &datasets[i].data, &datasets[i].len, err, sizeof(err))) {
                fprintf(stderr, "Error: %s\n", err);
                nnc_free_datasets(datasets, i + 1);
                free(file_paths);
                return 1;
            }
            ds_count++;
        }
    }
    free(file_paths);

    if (synthetic || ds_count == 0) {
        nnc_benchmark_dataset_t *synth = NULL;
        size_t scount = 0;
        if (nnc_generate_synthetic_datasets(&synth, &scount, err, sizeof(err)) != NNC_OK) {
            fprintf(stderr, "Error: %s\n", err);
            nnc_free_datasets(datasets, ds_count);
            return 1;
        }
        if (!datasets) {
            datasets = synth;
            ds_count = scount;
        } else {
            for (size_t i = 0; i < scount; i++) {
                datasets[ds_count++] = synth[i];
            }
            free(synth);
        }
    }

    nnc_benchmark_result_t *results = NULL;
    size_t res_count = 0;
    if (nnc_run_benchmarks(
            datasets, ds_count, bit_orders, bo_count, anchors, anc_count,
            min_pairs, mp_count, &base_opts, &results, &res_count, err, sizeof(err)
        ) != NNC_OK) {
        fprintf(stderr, "Error: %s\n", err);
        nnc_free_datasets(datasets, ds_count);
        return 1;
    }
    nnc_free_datasets(datasets, ds_count);

    char *formatted = as_json
        ? nnc_format_benchmark_json(results, res_count)
        : nnc_format_benchmark_table(results, res_count);
    if (formatted) {
        printf("%s\n", formatted);
        free(formatted);
    }

    bool all_ok = true;
    for (size_t i = 0; i < res_count; i++) {
        if (!results[i].roundtrip_ok) {
            all_ok = false;
            break;
        }
    }
    nnc_free_benchmark_results(results, res_count);
    return all_ok ? 0 : 1;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: nnc-c <compress|decompress|inspect|benchmark> [options]\n");
        return 2;
    }
    const char *sub = argv[1];
    if (strcmp(sub, "compress") == 0) {
        return cmd_compress(argc - 2, argv + 2);
    }
    if (strcmp(sub, "decompress") == 0) {
        return cmd_decompress(argc - 2, argv + 2);
    }
    if (strcmp(sub, "inspect") == 0) {
        return cmd_inspect(argc - 2, argv + 2);
    }
    if (strcmp(sub, "benchmark") == 0) {
        return cmd_benchmark(argc - 2, argv + 2);
    }
    if (strcmp(sub, "-h") == 0 || strcmp(sub, "--help") == 0) {
        printf("Usage: nnc-c <compress|decompress|inspect|benchmark> [options]\n");
        return 0;
    }
    fprintf(stderr, "Unknown subcommand %s\n", sub);
    return 2;
}
