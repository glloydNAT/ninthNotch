#include "nnc_internal.h"

typedef struct {
    uint8_t lead;
    uint8_t trail;
    uint8_t ones;
    uint8_t inner_len;
    uint8_t inner[8];
} nnc_byte_entry_t;

static nnc_byte_entry_t g_msb_table[256];
static nnc_byte_entry_t g_lsb_table[256];
static bool g_tables_ready = false;

static void build_byte_table(nnc_byte_entry_t *table, nnc_bit_order_t order) {
    for (int bv = 0; bv < 256; bv++) {
        if (bv == 0) {
            table[bv] = (nnc_byte_entry_t){.lead = 8, .trail = 0, .ones = 0, .inner_len = 0};
            continue;
        }
        uint8_t zero_run = 0;
        uint8_t leading = 0;
        uint8_t inner[8] = {0};
        uint8_t inner_len = 0;
        uint8_t ones = 0;
        bool first_one = false;

        for (int pos = 0; pos < 8; pos++) {
            int shift = (order == NNC_BIT_MSB) ? (7 - pos) : pos;
            if ((bv >> shift) & 1) {
                if (!first_one) {
                    leading = zero_run;
                    first_one = true;
                } else {
                    inner[inner_len++] = zero_run;
                }
                zero_run = 0;
                ones++;
            } else {
                zero_run++;
            }
        }
        table[bv].lead = leading;
        table[bv].trail = zero_run;
        table[bv].ones = ones;
        table[bv].inner_len = inner_len;
        memcpy(table[bv].inner, inner, 8);
    }
}

static inline void ensure_tables(void) {
    if (!g_tables_ready) {
        build_byte_table(g_msb_table, NNC_BIT_MSB);
        build_byte_table(g_lsb_table, NNC_BIT_LSB);
        g_tables_ready = true;
    }
}

const char *nnc_bit_order_str(nnc_bit_order_t order) {
    return (order == NNC_BIT_LSB) ? "lsb" : "msb";
}

nnc_status_t nnc_parse_bit_order(const char *s, nnc_bit_order_t *out) {
    if (!s || !out) {
        return NNC_ERR_ARG;
    }
    if (strcmp(s, "msb") == 0) {
        *out = NNC_BIT_MSB;
        return NNC_OK;
    }
    if (strcmp(s, "lsb") == 0) {
        *out = NNC_BIT_LSB;
        return NNC_OK;
    }
    return NNC_ERR_ARG;
}

uint64_t nnc_count_ones(const uint8_t *data, size_t len) {
    if (!data || len == 0) {
        return 0;
    }
    uint64_t total = 0;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        memcpy(&w, data + i, 8);
        total += (uint64_t)__builtin_popcountll(w);
    }
    for (; i < len; i++) {
        total += (uint64_t)__builtin_popcount((unsigned int)data[i]);
    }
    return total;
}

void nnc_invert_bytes_into(const uint8_t *restrict src, uint8_t *restrict dst, size_t len) {
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        memcpy(&w, src + i, 8);
        w ^= 0xFFFFFFFFFFFFFFFFULL;
        memcpy(dst + i, &w, 8);
    }
    for (; i < len; i++) {
        dst[i] = (uint8_t)(src[i] ^ 0xFFU);
    }
}

void nnc_invert_bytes_inplace(uint8_t *buf, size_t len) {
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        memcpy(&w, buf + i, 8);
        w ^= 0xFFFFFFFFFFFFFFFFULL;
        memcpy(buf + i, &w, 8);
    }
    for (; i < len; i++) {
        buf[i] ^= 0xFFU;
    }
}

static bool ensure_u64_cap(uint64_t **buf, size_t *cap, size_t needed) {
    if (needed <= *cap) {
        return true;
    }
    size_t new_cap = *cap ? *cap : 64;
    while (new_cap < needed) {
        if (new_cap > SIZE_MAX / 2) {
            new_cap = needed;
            break;
        }
        new_cap *= 2;
    }
    if (new_cap > SIZE_MAX / sizeof(uint64_t)) {
        return false;
    }
    uint64_t *p = (uint64_t *)realloc(*buf, new_cap * sizeof(uint64_t));
    if (!p) {
        return false;
    }
    *buf = p;
    *cap = new_cap;
    return true;
}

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
) {
    if (order != NNC_BIT_MSB && order != NNC_BIT_LSB) {
        nnc_set_err(err, err_cap, "unsupported bit order");
        return NNC_ERR_ARG;
    }
    ensure_tables();
    const nnc_byte_entry_t *table = (order == NNC_BIT_LSB) ? g_lsb_table : g_msb_table;

    size_t init_cap = cap_hint > 0 ? cap_hint : (len * 2 + 1);
    if (init_cap < 16) {
        init_cap = 16;
    }
    if (!ensure_u64_cap(scratch_buf, scratch_cap, init_cap)) {
        nnc_set_err(err, err_cap, "out of memory allocating intervals");
        return NNC_ERR_NOMEM;
    }

    uint64_t *ivs = *scratch_buf;
    size_t out_n = 0;
    uint64_t ones_count = 0;
    uint64_t zero_run = 0;

    size_t i = 0;
    while (i < len) {
        if (i + 8 <= len) {
            uint64_t w;
            memcpy(&w, data + i, 8);
            if (w == 0) {
                zero_run += 64;
                i += 8;
                continue;
            }
        }
        uint8_t b = data[i++];
        if (b == 0) {
            zero_run += 8;
            continue;
        }
        const nnc_byte_entry_t *e = &table[b];
        if (out_n + 1 + e->inner_len + 1 > *scratch_cap) {
            if (!ensure_u64_cap(scratch_buf, scratch_cap, out_n + 1 + e->inner_len + 1)) {
                nnc_set_err(err, err_cap, "out of memory growing intervals");
                return NNC_ERR_NOMEM;
            }
            ivs = *scratch_buf;
        }
        ivs[out_n++] = zero_run + e->lead;
        for (uint8_t k = 0; k < e->inner_len; k++) {
            ivs[out_n++] = e->inner[k];
        }
        zero_run = e->trail;
        ones_count += e->ones;
    }

    if (out_n + 1 > *scratch_cap) {
        if (!ensure_u64_cap(scratch_buf, scratch_cap, out_n + 1)) {
            nnc_set_err(err, err_cap, "out of memory finalizing intervals");
            return NNC_ERR_NOMEM;
        }
        ivs = *scratch_buf;
    }
    ivs[out_n++] = zero_run;

    *out_ones_count = ones_count;
    *out_len = out_n;
    return NNC_OK;
}

nnc_status_t nnc_extract_ones_and_intervals(
    const uint8_t *data,
    size_t len,
    nnc_bit_order_t order,
    uint64_t *out_ones_count,
    uint64_t **out_intervals,
    size_t *out_intervals_len,
    char *err,
    size_t err_cap
) {
    uint64_t *buf = NULL;
    size_t cap = 0;
    size_t out_len = 0;
    nnc_status_t st = nnc_extract_ones_and_intervals_ws(
        data, len, order, len * 2 + 1, &buf, &cap, out_ones_count, &out_len, err, err_cap
    );
    if (st != NNC_OK) {
        free(buf);
        return st;
    }
    *out_intervals = buf;
    *out_intervals_len = out_len;
    return NNC_OK;
}

nnc_status_t nnc_reconstruct_bytes(
    uint64_t ones_count,
    const uint64_t *intervals,
    size_t intervals_len,
    nnc_bit_order_t order,
    uint8_t **out_bytes,
    size_t *out_len,
    char *err,
    size_t err_cap
) {
    if (order != NNC_BIT_MSB && order != NNC_BIT_LSB) {
        nnc_set_err(err, err_cap, "unsupported bit order");
        return NNC_ERR_ARG;
    }
    if (intervals_len == 0 || (uint64_t)(intervals_len - 1) != ones_count) {
        nnc_set_err(err, err_cap, "expected %llu intervals for ones_count=%llu, got %zu",
                    (unsigned long long)(ones_count + 1), (unsigned long long)ones_count, intervals_len);
        return NNC_ERR_FORMAT;
    }

    uint64_t total_zeros = 0;
    for (size_t i = 0; i < intervals_len; i++) {
        if (intervals[i] > UINT64_MAX - total_zeros) {
            nnc_set_err(err, err_cap, "interval sum overflow");
            return NNC_ERR_FORMAT;
        }
        total_zeros += intervals[i];
    }
    if (ones_count > UINT64_MAX - total_zeros) {
        nnc_set_err(err, err_cap, "total bits overflow");
        return NNC_ERR_FORMAT;
    }
    uint64_t total_bits = ones_count + total_zeros;
    if (total_bits % 8 != 0) {
        nnc_set_err(err, err_cap, "total reconstructed bits (%llu) is not byte-aligned",
                    (unsigned long long)total_bits);
        return NNC_ERR_FORMAT;
    }
    uint64_t byte_len_u64 = total_bits / 8;
    if (byte_len_u64 > SIZE_MAX) {
        nnc_set_err(err, err_cap, "reconstructed size exceeds address space");
        return NNC_ERR_NOMEM;
    }
    size_t byte_len = (size_t)byte_len_u64;
    if (byte_len == 0) {
        *out_bytes = NULL;
        *out_len = 0;
        return NNC_OK;
    }

    uint8_t *out = (uint8_t *)malloc(byte_len);
    if (!out) {
        nnc_set_err(err, err_cap, "out of memory allocating %zu bytes", byte_len);
        return NNC_ERR_NOMEM;
    }

    size_t out_pos = 0;
    uint8_t cur_byte = 0;
    int bit_pos = 0;
    bool is_msb = (order == NNC_BIT_MSB);

    for (size_t idx = 0; idx < intervals_len; idx++) {
        uint64_t z = intervals[idx];
        if (z > 0) {
            uint64_t space = (uint64_t)(8 - bit_pos);
            if (z >= space) {
                out[out_pos++] = cur_byte;
                z -= space;
                cur_byte = 0;
                size_t full_zero_bytes = (size_t)(z / 8);
                bit_pos = (int)(z % 8);
                if (full_zero_bytes > 0) {
                    memset(out + out_pos, 0, full_zero_bytes);
                    out_pos += full_zero_bytes;
                }
            } else {
                bit_pos += (int)z;
            }
        }
        if (idx < ones_count) {
            if (is_msb) {
                cur_byte |= (uint8_t)(1U << (7 - bit_pos));
            } else {
                cur_byte |= (uint8_t)(1U << bit_pos);
            }
            bit_pos++;
            if (bit_pos == 8) {
                out[out_pos++] = cur_byte;
                cur_byte = 0;
                bit_pos = 0;
            }
        }
    }

    *out_bytes = out;
    *out_len = out_pos;
    return NNC_OK;
}

nnc_status_t nnc_encode_zero_rle_ws(
    const uint64_t *intervals,
    size_t len,
    uint64_t **scratch_buf,
    size_t *scratch_cap,
    size_t *out_len,
    char *err,
    size_t err_cap
) {
    size_t need = len > 0 ? len : 1;
    if (!ensure_u64_cap(scratch_buf, scratch_cap, need)) {
        nnc_set_err(err, err_cap, "out of memory encoding zero-RLE");
        return NNC_ERR_NOMEM;
    }
    uint64_t *out = *scratch_buf;
    size_t out_n = 0;
    uint64_t zero_run = 0;

    for (size_t i = 0; i < len; i++) {
        uint64_t val = intervals[i];
        if (val == 0) {
            zero_run++;
            continue;
        }
        if (zero_run == 1) {
            out[out_n++] = 0;
        } else if (zero_run >= 2) {
            out[out_n++] = 2 * (zero_run - 2) + 1;
        }
        zero_run = 0;
        if (val > (UINT64_MAX >> 1)) {
            nnc_set_err(err, err_cap, "interval overflows zero-RLE encoding");
            return NNC_ERR_ARG;
        }
        out[out_n++] = 2 * val;
    }
    if (zero_run == 1) {
        out[out_n++] = 0;
    } else if (zero_run >= 2) {
        out[out_n++] = 2 * (zero_run - 2) + 1;
    }

    *out_len = out_n;
    return NNC_OK;
}

nnc_status_t nnc_encode_zero_rle(
    const uint64_t *intervals,
    size_t len,
    uint64_t **out_encoded,
    size_t *out_len,
    char *err,
    size_t err_cap
) {
    uint64_t *buf = NULL;
    size_t cap = 0;
    size_t n = 0;
    nnc_status_t st = nnc_encode_zero_rle_ws(intervals, len, &buf, &cap, &n, err, err_cap);
    if (st != NNC_OK) {
        free(buf);
        return st;
    }
    *out_encoded = buf;
    *out_len = n;
    return NNC_OK;
}

nnc_status_t nnc_decode_zero_rle(
    const uint64_t *encoded,
    size_t len,
    uint64_t **out_intervals,
    size_t *out_len,
    char *err,
    size_t err_cap
) {
    uint64_t *out = NULL;
    size_t cap = 0;
    size_t init_cap = len > 16 ? len : 16;
    if (!ensure_u64_cap(&out, &cap, init_cap)) {
        nnc_set_err(err, err_cap, "out of memory decoding zero-RLE");
        return NNC_ERR_NOMEM;
    }
    size_t out_n = 0;
    for (size_t i = 0; i < len; i++) {
        uint64_t code = encoded[i];
        if (code == 0) {
            if (!ensure_u64_cap(&out, &cap, out_n + 1)) {
                free(out);
                nnc_set_err(err, err_cap, "out of memory decoding zero-RLE");
                return NNC_ERR_NOMEM;
            }
            out[out_n++] = 0;
        } else if (code & 1ULL) {
            uint64_t run_len = ((code - 1) >> 1) + 2;
            if (run_len > (1ULL << 28) || run_len > SIZE_MAX - out_n) {
                free(out);
                nnc_set_err(err, err_cap, "zero-RLE run length exceeds limits");
                return NNC_ERR_FORMAT;
            }
            if (!ensure_u64_cap(&out, &cap, out_n + (size_t)run_len)) {
                free(out);
                nnc_set_err(err, err_cap, "out of memory decoding zero-RLE run");
                return NNC_ERR_NOMEM;
            }
            memset(out + out_n, 0, (size_t)run_len * sizeof(uint64_t));
            out_n += (size_t)run_len;
        } else {
            if (!ensure_u64_cap(&out, &cap, out_n + 1)) {
                free(out);
                nnc_set_err(err, err_cap, "out of memory decoding zero-RLE");
                return NNC_ERR_NOMEM;
            }
            out[out_n++] = code >> 1;
        }
    }
    *out_intervals = out;
    *out_len = out_n;
    return NNC_OK;
}
