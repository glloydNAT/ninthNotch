#ifndef NNC_H
#define NNC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NNC_MAGIC "NNC1"
#define NNC_FLAG_LSB 0x01
#define NNC_FLAG_RAW 0x02
#define NNC_FLAG_HUFFMAN 0x04
#define NNC_FLAG_ZERO_RLE 0x08
#define NNC_FLAG_CHUNKED 0x10
#define NNC_FLAG_REUSE_DICT 0x20
#define NNC_FLAG_ZERO_ANCHOR 0x40
#define NNC_FLAG_RESERVED_MASK 0x80

#define NNC_DEFAULT_CHUNK_SIZE 32768

typedef enum {
    NNC_OK = 0,
    NNC_ERR_ARG = 1,
    NNC_ERR_FORMAT = 2,
    NNC_ERR_IO = 3,
    NNC_ERR_NOMEM = 4
} nnc_status_t;

typedef enum {
    NNC_BIT_MSB = 0,
    NNC_BIT_LSB = 1
} nnc_bit_order_t;

typedef enum {
    NNC_ANCHOR_AUTO = 0,
    NNC_ANCHOR_ONES = 1,
    NNC_ANCHOR_ZEROS = 2
} nnc_anchor_mode_t;

typedef struct {
    uint64_t left;
    uint64_t right;
} nnc_pair_entry_t;

typedef struct {
    nnc_bit_order_t bit_order;
    nnc_anchor_mode_t anchor;
    int min_pair_count;
    int max_merges;          /* < 0 means unlimited */
    int zero_rle;            /* -1 = auto, 0 = off, 1 = on */
    int use_huffman;         /* -1 = auto, 0 = off, 1 = on */
    bool disable_raw_fallback;
    size_t chunk_size;       /* 0 disables chunking */
} nnc_compress_options_t;

typedef struct {
    size_t index;
    char mode[16];           /* "nnc" or "raw" */
    nnc_bit_order_t bit_order;
    char anchor[16];         /* "ones", "zeros", or "raw" */
    bool zero_rle;
    bool reused_dict;
    char entropy_coding[16]; /* "fixed", "huffman", or "raw" */
    uint64_t ones_count;
    size_t compressed_bytes;
    size_t reconstructed_bytes;
    size_t unique_intervals;
    size_t dictionary_size;
    size_t token_stream_length;
    int bit_width;
} nnc_chunk_summary_t;

typedef struct {
    size_t input_bytes;
    size_t compressed_bytes;
    double ratio;
    nnc_bit_order_t bit_order;
    char anchor[16];         /* "ones", "zeros", "raw", or "mixed" */
    char mode[16];           /* "nnc", "raw", or "chunked" */
    bool zero_rle;
    char entropy_coding[16]; /* "fixed", "huffman", "raw", or "mixed" */
    uint64_t ones_count;
    size_t interval_count;
    size_t unique_intervals;
    size_t dictionary_size;
    size_t token_stream_length;
    int bit_width;
    double extract_seconds;
    double tokenize_seconds;
    double serialize_seconds;
    size_t chunk_count;
    size_t chunk_size;
} nnc_compression_metrics_t;

typedef struct {
    nnc_bit_order_t bit_order;
    uint8_t flags;
    char anchor[16];
    char mode[16];
    bool zero_rle;
    bool reused_dict;
    char entropy_coding[16];
    uint64_t ones_count;
    size_t unique_intervals;
    size_t dictionary_size;
    size_t token_stream_length;
    int bit_width;
    size_t compressed_bytes;
    size_t reconstructed_bytes;
    double ratio;
    uint64_t *base_intervals;
    size_t base_intervals_len;
    nnc_pair_entry_t *pair_dictionary;
    size_t pair_dictionary_len;
    uint64_t *intervals;
    size_t intervals_len;
    size_t chunk_count;
    nnc_chunk_summary_t *chunks;
} nnc_inspect_report_t;

typedef struct {
    char *name;
    uint8_t *data;
    size_t len;
} nnc_benchmark_dataset_t;

typedef struct {
    char *dataset;
    nnc_bit_order_t bit_order;
    nnc_anchor_mode_t anchor_mode;
    char anchor[16];
    char mode[16];
    bool zero_rle;
    char entropy_coding[16];
    size_t chunk_count;
    size_t chunk_size;
    int min_pair_count;
    int max_merges;
    size_t input_bytes;
    size_t compressed_bytes;
    double ratio;
    double savings_pct;
    uint64_t ones_count;
    size_t unique_intervals;
    size_t dictionary_size;
    size_t token_stream_length;
    int bit_width;
    double extract_ms;
    double tokenize_ms;
    double serialize_ms;
    double decompress_ms;
    bool roundtrip_ok;
} nnc_benchmark_result_t;

nnc_compress_options_t nnc_default_options(void);
const char *nnc_bit_order_str(nnc_bit_order_t order);
const char *nnc_anchor_mode_str(nnc_anchor_mode_t mode);
nnc_status_t nnc_parse_bit_order(const char *s, nnc_bit_order_t *out);
nnc_status_t nnc_parse_anchor_mode(const char *s, nnc_anchor_mode_t *out);

uint64_t nnc_count_ones(const uint8_t *data, size_t len);
nnc_status_t nnc_extract_ones_and_intervals(
    const uint8_t *data,
    size_t len,
    nnc_bit_order_t order,
    uint64_t *out_ones_count,
    uint64_t **out_intervals,
    size_t *out_intervals_len,
    char *err,
    size_t err_cap
);
nnc_status_t nnc_reconstruct_bytes(
    uint64_t ones_count,
    const uint64_t *intervals,
    size_t intervals_len,
    nnc_bit_order_t order,
    uint8_t **out_bytes,
    size_t *out_len,
    char *err,
    size_t err_cap
);
nnc_status_t nnc_encode_zero_rle(
    const uint64_t *intervals,
    size_t len,
    uint64_t **out_encoded,
    size_t *out_len,
    char *err,
    size_t err_cap
);
nnc_status_t nnc_decode_zero_rle(
    const uint64_t *encoded,
    size_t len,
    uint64_t **out_intervals,
    size_t *out_len,
    char *err,
    size_t err_cap
);

nnc_status_t nnc_compress_bytes(
    const uint8_t *data,
    size_t len,
    const nnc_compress_options_t *opts,
    uint8_t **out_payload,
    size_t *out_len,
    nnc_compression_metrics_t *out_metrics,
    char *err,
    size_t err_cap
);
nnc_status_t nnc_decompress_bytes(
    const uint8_t *payload,
    size_t len,
    uint8_t **out_data,
    size_t *out_len,
    char *err,
    size_t err_cap
);
nnc_status_t nnc_compress_file(
    const char *input_path,
    const char *output_path,
    const nnc_compress_options_t *opts,
    nnc_compression_metrics_t *out_metrics,
    char *err,
    size_t err_cap
);
nnc_status_t nnc_decompress_file(
    const char *input_path,
    const char *output_path,
    size_t *out_written_bytes,
    char *err,
    size_t err_cap
);
nnc_status_t nnc_inspect(
    const uint8_t *payload,
    size_t len,
    bool include_intervals,
    nnc_inspect_report_t *out_report,
    char *err,
    size_t err_cap
);
void nnc_free_inspect_report(nnc_inspect_report_t *report);

nnc_status_t nnc_generate_synthetic_datasets(
    nnc_benchmark_dataset_t **out_datasets,
    size_t *out_count,
    char *err,
    size_t err_cap
);
void nnc_free_datasets(nnc_benchmark_dataset_t *datasets, size_t count);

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
);
void nnc_free_benchmark_results(nnc_benchmark_result_t *results, size_t count);
char *nnc_format_benchmark_table(const nnc_benchmark_result_t *results, size_t count);
char *nnc_format_benchmark_json(const nnc_benchmark_result_t *results, size_t count);

#ifdef __cplusplus
}
#endif

#endif /* NNC_H */
