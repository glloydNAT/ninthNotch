#define _POSIX_C_SOURCE 200809L
#include "nnc_internal.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

static void test_bitstream_and_zero_rle(void) {
    char err[256] = "";
    for (int o = 0; o < 2; o++) {
        nnc_bit_order_t order = (o == 0) ? NNC_BIT_MSB : NNC_BIT_LSB;
        uint64_t ones = 99;
        uint64_t *ivs = NULL;
        size_t iv_len = 0;
        CHECK(nnc_extract_ones_and_intervals((const uint8_t *)"", 0, order, &ones, &ivs, &iv_len, err, sizeof(err)) == NNC_OK);
        CHECK(ones == 0 && iv_len == 1 && ivs[0] == 0);
        uint8_t *restored = NULL;
        size_t rlen = 99;
        CHECK(nnc_reconstruct_bytes(ones, ivs, iv_len, order, &restored, &rlen, err, sizeof(err)) == NNC_OK);
        CHECK(rlen == 0 && restored == NULL);
        free(ivs);
    }

    uint8_t b80 = 0x80;
    uint64_t ones = 0, *ivs = NULL;
    size_t iv_len = 0;
    CHECK(nnc_extract_ones_and_intervals(&b80, 1, NNC_BIT_MSB, &ones, &ivs, &iv_len, err, sizeof(err)) == NNC_OK);
    CHECK(ones == 1 && iv_len == 2 && ivs[0] == 0 && ivs[1] == 7);
    free(ivs);
    CHECK(nnc_extract_ones_and_intervals(&b80, 1, NNC_BIT_LSB, &ones, &ivs, &iv_len, err, sizeof(err)) == NNC_OK);
    CHECK(ones == 1 && iv_len == 2 && ivs[0] == 7 && ivs[1] == 0);
    free(ivs);

    const uint64_t seq[] = {0, 5, 0, 0, 3, 0, 0, 0, 1, 0};
    uint64_t *rle = NULL, *dec = NULL;
    size_t rle_len = 0, dec_len = 0;
    CHECK(nnc_encode_zero_rle(seq, 10, &rle, &rle_len, err, sizeof(err)) == NNC_OK);
    CHECK(nnc_decode_zero_rle(rle, rle_len, &dec, &dec_len, err, sizeof(err)) == NNC_OK);
    CHECK(dec_len == 10 && memcmp(dec, seq, sizeof(seq)) == 0);
    free(rle);
    free(dec);
    printf("  [PASS] test_bitstream_and_zero_rle\n");
}

static void test_tokenizer_and_huffman(void) {
    char err[256] = "";
    uint64_t pattern[100];
    for (int i = 0; i < 25; i++) {
        pattern[i * 4 + 0] = 1;
        pattern[i * 4 + 1] = 2;
        pattern[i * 4 + 2] = 3;
        pattern[i * 4 + 3] = 4;
    }
    nnc_tokenization_result_t res;
    CHECK(nnc_tokenize_intervals_ws(pattern, 100, 3, -1, NULL, &res, err, sizeof(err)) == NNC_OK);
    CHECK(res.dict_len >= 2 && res.token_len < 100);
    uint64_t *exp = NULL;
    size_t exp_len = 0;
    CHECK(nnc_expand_tokens(res.token_stream, res.token_len, res.pair_dict, res.dict_len,
                            res.base_intervals, res.base_len, &exp, &exp_len, err, sizeof(err)) == NNC_OK);
    CHECK(exp_len == 100 && memcmp(exp, pattern, sizeof(pattern)) == 0);
    free(exp);
    nnc_free_tokenization_result(&res);

    const uint32_t tokens[] = {5, 5, 5, 200, 200, 400, 5, 5, 200, 400};
    nnc_byte_buf_t hbuf = {0};
    CHECK(nnc_encode_huffman(tokens, 10, 512, &hbuf, err, sizeof(err)) == NNC_OK);
    size_t off = 0;
    uint32_t *htok = NULL;
    CHECK(nnc_decode_huffman(hbuf.data, hbuf.len, &off, 10, 512, &htok, err, sizeof(err)) == NNC_OK);
    CHECK(off == hbuf.len && memcmp(htok, tokens, sizeof(tokens)) == 0);
    free(hbuf.data);
    free(htok);
    printf("  [PASS] test_tokenizer_and_huffman\n");
}

static void fill_random(uint8_t *buf, size_t n, uint64_t seed) {
    uint64_t s = seed;
    for (size_t i = 0; i < n; i += 8) {
        s += 0x9e3779b97f4a7c15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= z >> 31;
        size_t rem = n - i < 8 ? n - i : 8;
        memcpy(buf + i, &z, rem);
    }
}

static void test_codec_chunking_and_streaming(void) {
    char err[256] = "";
    uint8_t rnd[1024];
    fill_random(rnd, sizeof(rnd), 99);

    nnc_compress_options_t opts = nnc_default_options();
    uint8_t *payload = NULL;
    size_t plen = 0;
    nnc_compression_metrics_t cm;
    CHECK(nnc_compress_bytes(rnd, sizeof(rnd), &opts, &payload, &plen, &cm, err, sizeof(err)) == NNC_OK);
    CHECK(strcmp(cm.mode, "raw") == 0 && cm.tokenize_seconds == 0.0);
    uint8_t *restored = NULL;
    size_t rlen = 0;
    CHECK(nnc_decompress_bytes(payload, plen, &restored, &rlen, err, sizeof(err)) == NNC_OK);
    CHECK(rlen == sizeof(rnd) && memcmp(restored, rnd, sizeof(rnd)) == 0);
    free(payload);
    free(restored);

    /* Periodic uniform bytes must still compress via NNC */
    uint8_t periodic[4096];
    for (size_t i = 0; i < sizeof(periodic); i++) {
        periodic[i] = (uint8_t)(i & 0xFF);
    }
    CHECK(nnc_compress_bytes(periodic, sizeof(periodic), &opts, &payload, &plen, &cm, err, sizeof(err)) == NNC_OK);
    CHECK(strcmp(cm.mode, "nnc") == 0 && plen < sizeof(periodic));
    CHECK(nnc_decompress_bytes(payload, plen, &restored, &rlen, err, sizeof(err)) == NNC_OK);
    CHECK(rlen == sizeof(periodic) && memcmp(restored, periodic, sizeof(periodic)) == 0);
    free(payload);
    free(restored);

    /* Heterogeneous 3-chunk container + global interval stitching */
    uint8_t mixed[1536];
    memset(mixed, 0, 512);
    fill_random(mixed + 512, 512, 77);
    const char *phrase = "NNC chunked stream! ";
    size_t ph_len = strlen(phrase);
    for (size_t i = 0; i < 512; i++) {
        mixed[1024 + i] = (uint8_t)phrase[i % ph_len];
    }
    nnc_compress_options_t copts = nnc_default_options();
    copts.chunk_size = 512;
    CHECK(nnc_compress_bytes(mixed, sizeof(mixed), &copts, &payload, &plen, &cm, err, sizeof(err)) == NNC_OK);
    CHECK(strcmp(cm.mode, "chunked") == 0 && cm.chunk_count == 3);
    CHECK(nnc_decompress_bytes(payload, plen, &restored, &rlen, err, sizeof(err)) == NNC_OK);
    CHECK(rlen == sizeof(mixed) && memcmp(restored, mixed, sizeof(mixed)) == 0);
    free(restored);

    nnc_inspect_report_t rep;
    CHECK(nnc_inspect(payload, plen, true, &rep, err, sizeof(err)) == NNC_OK);
    uint64_t exp_ones = 0, *exp_ivs = NULL;
    size_t exp_iv_len = 0;
    CHECK(nnc_extract_ones_and_intervals(mixed, sizeof(mixed), NNC_BIT_MSB, &exp_ones, &exp_ivs, &exp_iv_len, err, sizeof(err)) == NNC_OK);
    CHECK(rep.ones_count == exp_ones && rep.intervals_len == exp_iv_len);
    CHECK(memcmp(rep.intervals, exp_ivs, exp_iv_len * sizeof(uint64_t)) == 0);
    free(exp_ivs);
    nnc_free_inspect_report(&rep);
    free(payload);

    /* Streaming file boundaries */
    char tmp_dir[128];
    snprintf(tmp_dir, sizeof(tmp_dir), "/tmp/nnc_ctest_%ld", (long)getpid());
    CHECK(mkdir(tmp_dir, 0700) == 0);
    const size_t sizes[] = {0, 255, 256, 257, 700};
    for (size_t si = 0; si < 5; si++) {
        size_t sz = sizes[si];
        uint8_t buf[700];
        const char *cb = "ChunkBoundary!";
        size_t cbl = strlen(cb);
        for (size_t k = 0; k < sz; k++) {
            buf[k] = (uint8_t)cb[k % cbl];
        }
        char in_p[256], nnc_p[256], out_p[256];
        snprintf(in_p, sizeof(in_p), "%s/in_%zu.bin", tmp_dir, sz);
        snprintf(nnc_p, sizeof(nnc_p), "%s/in_%zu.nnc", tmp_dir, sz);
        snprintf(out_p, sizeof(out_p), "%s/out_%zu.bin", tmp_dir, sz);
        FILE *f = fopen(in_p, "wb");
        CHECK(f != NULL);
        if (sz > 0) CHECK(fwrite(buf, 1, sz, f) == sz);
        fclose(f);

        nnc_compress_options_t fopts = nnc_default_options();
        fopts.chunk_size = 256;
        CHECK(nnc_compress_file(in_p, nnc_p, &fopts, &cm, err, sizeof(err)) == NNC_OK);
        size_t written = 0;
        CHECK(nnc_decompress_file(nnc_p, out_p, &written, err, sizeof(err)) == NNC_OK);
        CHECK(written == sz);

        FILE *fo = fopen(out_p, "rb");
        CHECK(fo != NULL);
        uint8_t dec[700];
        if (sz > 0) CHECK(fread(dec, 1, sz, fo) == sz);
        fclose(fo);
        if (sz > 0) CHECK(memcmp(dec, buf, sz) == 0);
        unlink(in_p);
        unlink(nnc_p);
        unlink(out_p);
    }
    rmdir(tmp_dir);
    printf("  [PASS] test_codec_chunking_and_streaming\n");
}

static void test_adaptive_anchor_hysteresis_and_splitting(void) {
    char err[256] = "";
    uint8_t sparse_zeros[512];
    memset(sparse_zeros, 0xFF, sizeof(sparse_zeros));
    for (size_t i = 0; i < 16; i++) {
        sparse_zeros[i * 32 + 31] = 0xFE;
    }

    for (int o = 0; o < 2; o++) {
        nnc_bit_order_t order = (o == 0) ? NNC_BIT_MSB : NNC_BIT_LSB;
        nnc_compress_options_t auto_o = nnc_default_options();
        auto_o.bit_order = order;
        auto_o.anchor = NNC_ANCHOR_AUTO;
        nnc_compress_options_t zeros_o = auto_o;
        zeros_o.anchor = NNC_ANCHOR_ZEROS;
        nnc_compress_options_t ones_o = auto_o;
        ones_o.anchor = NNC_ANCHOR_ONES;

        uint8_t *pa = NULL, *pz = NULL, *po = NULL;
        size_t la = 0, lz = 0, lo = 0;
        nnc_compression_metrics_t ma, mz, mo;
        CHECK(nnc_compress_bytes(sparse_zeros, sizeof(sparse_zeros), &auto_o, &pa, &la, &ma, err, sizeof(err)) == NNC_OK);
        CHECK(nnc_compress_bytes(sparse_zeros, sizeof(sparse_zeros), &zeros_o, &pz, &lz, &mz, err, sizeof(err)) == NNC_OK);
        CHECK(nnc_compress_bytes(sparse_zeros, sizeof(sparse_zeros), &ones_o, &po, &lo, &mo, err, sizeof(err)) == NNC_OK);

        CHECK(strcmp(ma.anchor, "zeros") == 0 && strcmp(mz.anchor, "zeros") == 0 && strcmp(mo.anchor, "ones") == 0);
        CHECK(la == lz && memcmp(pa, pz, la) == 0);
        CHECK((pa[4] & NNC_FLAG_ZERO_ANCHOR) != 0 && (po[4] & NNC_FLAG_ZERO_ANCHOR) == 0);

        uint8_t *dec = NULL;
        size_t dlen = 0;
        CHECK(nnc_decompress_bytes(pa, la, &dec, &dlen, err, sizeof(err)) == NNC_OK);
        CHECK(dlen == sizeof(sparse_zeros) && memcmp(dec, sparse_zeros, sizeof(sparse_zeros)) == 0);
        free(dec);

        nnc_inspect_report_t rep;
        CHECK(nnc_inspect(pa, la, true, &rep, err, sizeof(err)) == NNC_OK);
        CHECK(strcmp(rep.anchor, "zeros") == 0 && rep.ones_count == ma.ones_count && rep.intervals_len == rep.ones_count + 1);
        nnc_free_inspect_report(&rep);

        free(pa);
        free(pz);
        free(po);
    }

    /* Hysteresis unit tests */
    CHECK(!nnc_choose_anchor(450, 1000, NNC_ANCHOR_AUTO, false, false));
    CHECK(nnc_choose_anchor(550, 1000, NNC_ANCHOR_AUTO, false, false));
    CHECK(!nnc_choose_anchor(550, 1000, NNC_ANCHOR_AUTO, true, false));
    CHECK(nnc_choose_anchor(601, 1000, NNC_ANCHOR_AUTO, true, false));
    CHECK(nnc_choose_anchor(450, 1000, NNC_ANCHOR_AUTO, true, true));
    CHECK(!nnc_choose_anchor(399, 1000, NNC_ANCHOR_AUTO, true, true));

    /* End-to-end hysteresis preserving FLAG_REUSE_DICT */
    uint8_t unit0[52], unit1[52];
    for (int i = 0; i < 16; i++) { unit0[i * 2] = 0x51; unit0[i * 2 + 1] = 0x5B; }
    for (int i = 0; i < 8; i++) { unit0[32 + i * 2] = 0x51; unit0[32 + i * 2 + 1] = 0x51; }
    for (int i = 0; i < 2; i++) { unit0[48 + i * 2] = 0x5B; unit0[48 + i * 2 + 1] = 0x5B; }

    for (int i = 0; i < 16; i++) { unit1[i * 2] = 0x51; unit1[i * 2 + 1] = 0x5B; }
    for (int i = 0; i < 8; i++) { unit1[32 + i * 2] = 0x5B; unit1[32 + i * 2 + 1] = 0x5B; }
    for (int i = 0; i < 2; i++) { unit1[48 + i * 2] = 0x51; unit1[48 + i * 2 + 1] = 0x51; }

    uint8_t hyst[16384];
    for (size_t i = 0; i < 8192; i++) {
        hyst[i] = unit0[i % sizeof(unit0)];
        hyst[8192 + i] = unit1[i % sizeof(unit1)];
    }
    nnc_compress_options_t hopts = nnc_default_options();
    hopts.chunk_size = 8192;
    hopts.anchor = NNC_ANCHOR_AUTO;
    uint8_t *hp = NULL;
    size_t hlen = 0;
    nnc_compression_metrics_t hm;
    CHECK(nnc_compress_bytes(hyst, sizeof(hyst), &hopts, &hp, &hlen, &hm, err, sizeof(err)) == NNC_OK);
    CHECK(strcmp(hm.mode, "chunked") == 0 && strcmp(hm.anchor, "ones") == 0);
    nnc_inspect_report_t hrep;
    CHECK(nnc_inspect(hp, hlen, false, &hrep, err, sizeof(err)) == NNC_OK);
    CHECK(hrep.reused_dict);
    nnc_free_inspect_report(&hrep);
    uint8_t *hdec = NULL;
    size_t hdlen = 0;
    CHECK(nnc_decompress_bytes(hp, hlen, &hdec, &hdlen, err, sizeof(err)) == NNC_OK);
    CHECK(hdlen == sizeof(hyst) && memcmp(hdec, hyst, sizeof(hyst)) == 0);
    free(hp);
    free(hdec);

    /* Density-flip splitting: 16K 0x00 + 16K 0xFF under 32K chunk */
    uint8_t flip[32768];
    memset(flip, 0x00, 16384);
    memset(flip + 16384, 0xFF, 16384);
    nnc_compress_options_t fopts = nnc_default_options();
    fopts.chunk_size = 32768;
    uint8_t *fp = NULL;
    size_t flen = 0;
    nnc_compression_metrics_t fm;
    CHECK(nnc_compress_bytes(flip, sizeof(flip), &fopts, &fp, &flen, &fm, err, sizeof(err)) == NNC_OK);
    CHECK(strcmp(fm.mode, "chunked") == 0 && fm.chunk_count == 2 && strcmp(fm.anchor, "mixed") == 0 && flen < 64);
    nnc_inspect_report_t frep;
    CHECK(nnc_inspect(fp, flen, true, &frep, err, sizeof(err)) == NNC_OK);
    CHECK(frep.chunk_count == 2 && strcmp(frep.chunks[0].anchor, "ones") == 0 && strcmp(frep.chunks[1].anchor, "zeros") == 0);
    nnc_free_inspect_report(&frep);
    uint8_t *fdec = NULL;
    size_t fdlen = 0;
    CHECK(nnc_decompress_bytes(fp, flen, &fdec, &fdlen, err, sizeof(err)) == NNC_OK);
    CHECK(fdlen == sizeof(flip) && memcmp(fdec, flip, sizeof(flip)) == 0);
    free(fp);
    free(fdec);

    /* Corrupt header rejections */
    const uint8_t bad1[] = {'N', 'N', 'C', '1', NNC_FLAG_RAW | NNC_FLAG_ZERO_ANCHOR, 'a', 'b'};
    const uint8_t bad2[] = {'N', 'N', 'C', '1', NNC_FLAG_CHUNKED | NNC_FLAG_ZERO_ANCHOR, 5, 'N', 'N', 'C', '1', 0, 0};
    const uint8_t bad3[] = {'N', 'N', 'C', '1', NNC_FLAG_RESERVED_MASK, 0};
    uint8_t *tmp_out = NULL;
    size_t tmp_len = 0;
    CHECK(nnc_decompress_bytes(bad1, sizeof(bad1), &tmp_out, &tmp_len, err, sizeof(err)) != NNC_OK);
    CHECK(nnc_decompress_bytes(bad2, sizeof(bad2), &tmp_out, &tmp_len, err, sizeof(err)) != NNC_OK);
    CHECK(nnc_decompress_bytes(bad3, sizeof(bad3), &tmp_out, &tmp_len, err, sizeof(err)) != NNC_OK);

    printf("  [PASS] test_adaptive_anchor_hysteresis_and_splitting\n");
}

static void test_synthetic_benchmarks(void) {
    char err[256] = "";
    nnc_benchmark_dataset_t *ds = NULL;
    size_t ds_cnt = 0;
    CHECK(nnc_generate_synthetic_datasets(&ds, &ds_cnt, err, sizeof(err)) == NNC_OK);
    CHECK(ds_cnt == 7);

    const nnc_bit_order_t bos[] = {NNC_BIT_MSB, NNC_BIT_LSB};
    const nnc_anchor_mode_t ancs[] = {NNC_ANCHOR_AUTO, NNC_ANCHOR_ONES, NNC_ANCHOR_ZEROS};
    const int mps[] = {3};
    nnc_compress_options_t base = nnc_default_options();
    nnc_benchmark_result_t *res = NULL;
    size_t rcnt = 0;
    CHECK(nnc_run_benchmarks(ds, ds_cnt, bos, 2, ancs, 3, mps, 1, &base, &res, &rcnt, err, sizeof(err)) == NNC_OK);
    CHECK(rcnt == ds_cnt * 6);
    for (size_t i = 0; i < rcnt; i++) {
        CHECK(res[i].roundtrip_ok);
    }
    char *tbl = nnc_format_benchmark_table(res, rcnt);
    CHECK(tbl != NULL && strstr(tbl, "sparse_zeros") != NULL);
    free(tbl);
    char *js = nnc_format_benchmark_json(res, rcnt);
    CHECK(js != NULL && strstr(js, "\"roundtrip_ok\": true") != NULL);
    free(js);
    nnc_free_benchmark_results(res, rcnt);
    nnc_free_datasets(ds, ds_cnt);
    printf("  [PASS] test_synthetic_benchmarks\n");
}

int main(void) {
    printf("Running C NNC unit tests...\n");
    test_bitstream_and_zero_rle();
    test_tokenizer_and_huffman();
    test_codec_chunking_and_streaming();
    test_adaptive_anchor_hysteresis_and_splitting();
    test_synthetic_benchmarks();
    printf("All C unit tests PASSED!\n");
    return 0;
}
