#include "nnc_internal.h"

static inline int varint_byte_len_i32(int32_t value) {
    if (value <= 0) {
        return 1;
    }
    int bl = nnc_bits_len_u64((uint64_t)(uint32_t)value);
    return (bl + 6) / 7;
}

static inline uint64_t hash64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

static inline uint64_t pack_pair_key(int32_t a, int32_t b) {
    return (((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)b) + 1ULL;
}

static bool ensure_i32(int32_t **buf, size_t *cap, size_t needed) {
    if (needed <= *cap) {
        return true;
    }
    size_t nc = *cap ? *cap : 64;
    while (nc < needed) {
        nc *= 2;
    }
    int32_t *p = (int32_t *)realloc(*buf, nc * sizeof(int32_t));
    if (!p) {
        return false;
    }
    *buf = p;
    *cap = nc;
    return true;
}

/* Open-addressed map for intervals >= 256 (0 is used as empty sentinel since all keys >= 256). */
static bool large_map_init(nnc_large_val_map_t *m, size_t expected) {
    size_t cap = 32;
    while (cap < expected * 2) {
        cap *= 2;
    }
    if (cap > m->cap) {
        free(m->keys);
        free(m->vals);
        free(m->ids);
        m->keys = (uint64_t *)calloc(cap, sizeof(uint64_t));
        m->vals = (uint64_t *)calloc(cap, sizeof(uint64_t));
        m->ids = (int32_t *)malloc(cap * sizeof(int32_t));
        if (!m->keys || !m->vals || !m->ids) {
            free(m->keys);
            free(m->vals);
            free(m->ids);
            m->keys = NULL;
            m->vals = NULL;
            m->ids = NULL;
            m->cap = 0;
            return false;
        }
        m->cap = cap;
    } else {
        memset(m->keys, 0, m->cap * sizeof(uint64_t));
        memset(m->vals, 0, m->cap * sizeof(uint64_t));
    }
    return true;
}

static bool large_map_rehash(nnc_large_val_map_t *m) {
    size_t old_cap = m->cap;
    uint64_t *ok = m->keys;
    uint64_t *ov = m->vals;
    int32_t *oi = m->ids;

    size_t new_cap = old_cap ? old_cap * 2 : 32;
    uint64_t *nk = (uint64_t *)calloc(new_cap, sizeof(uint64_t));
    uint64_t *nv = (uint64_t *)calloc(new_cap, sizeof(uint64_t));
    int32_t *ni = (int32_t *)malloc(new_cap * sizeof(int32_t));
    if (!nk || !nv || !ni) {
        free(nk);
        free(nv);
        free(ni);
        return false;
    }
    size_t mask = new_cap - 1;
    for (size_t i = 0; i < old_cap; i++) {
        if (ok[i] == 0) {
            continue;
        }
        size_t slot = (size_t)(hash64(ok[i]) & mask);
        while (nk[slot] != 0) {
            slot = (slot + 1) & mask;
        }
        nk[slot] = ok[i];
        nv[slot] = ov[i];
        ni[slot] = oi[i];
    }
    free(ok);
    free(ov);
    free(oi);
    m->keys = nk;
    m->vals = nv;
    m->ids = ni;
    m->cap = new_cap;
    return true;
}

static bool large_map_inc(nnc_large_val_map_t *m, uint64_t key, size_t *used, bool *added_new) {
    if ((*used + 1) * 10 >= m->cap * 7) {
        if (!large_map_rehash(m)) {
            return false;
        }
    }
    size_t mask = m->cap - 1;
    size_t slot = (size_t)(hash64(key) & mask);
    for (;;) {
        if (m->keys[slot] == key) {
            m->vals[slot]++;
            *added_new = false;
            return true;
        }
        if (m->keys[slot] == 0) {
            m->keys[slot] = key;
            m->vals[slot] = 1;
            m->ids[slot] = -1;
            (*used)++;
            *added_new = true;
            return true;
        }
        slot = (slot + 1) & mask;
    }
}

static bool large_map_set_id(nnc_large_val_map_t *m, uint64_t key, int32_t id, size_t *used) {
    if ((*used + 1) * 10 >= m->cap * 7) {
        if (!large_map_rehash(m)) {
            return false;
        }
    }
    size_t mask = m->cap - 1;
    size_t slot = (size_t)(hash64(key) & mask);
    for (;;) {
        if (m->keys[slot] == key) {
            m->ids[slot] = id;
            return true;
        }
        if (m->keys[slot] == 0) {
            m->keys[slot] = key;
            m->vals[slot] = 0;
            m->ids[slot] = id;
            (*used)++;
            return true;
        }
        slot = (slot + 1) & mask;
    }
}

static inline int32_t large_map_get_id(const nnc_large_val_map_t *m, uint64_t key) {
    if (m->cap == 0) {
        return -1;
    }
    size_t mask = m->cap - 1;
    size_t slot = (size_t)(hash64(key) & mask);
    for (;;) {
        uint64_t ek = m->keys[slot];
        if (ek == key) {
            return m->ids[slot];
        }
        if (ek == 0) {
            return -1;
        }
        slot = (slot + 1) & mask;
    }
}

/* Pair hash table */
typedef struct {
    uint64_t *keys;
    int32_t *vals;
    size_t cap;
    size_t mask;
    size_t used;
} pair_table_t;

static bool pair_table_init(pair_table_t *t, size_t expected, nnc_tokenizer_ws_t *ws) {
    size_t cap = 16;
    size_t target = expected * 2;
    if (target < 16) {
        target = 16;
    }
    while (cap < target) {
        cap *= 2;
    }
    if (ws && ws->table_cap >= cap) {
        t->keys = ws->table_keys;
        t->vals = ws->table_vals;
        t->cap = ws->table_cap;
        memset(t->keys, 0, cap * sizeof(uint64_t));
        memset(t->vals, 0xFF, cap * sizeof(int32_t));
        t->cap = cap;
        t->mask = cap - 1;
        t->used = 0;
        return true;
    }
    uint64_t *nk = (uint64_t *)calloc(cap, sizeof(uint64_t));
    int32_t *nv = (int32_t *)malloc(cap * sizeof(int32_t));
    if (!nk || !nv) {
        free(nk);
        free(nv);
        return false;
    }
    memset(nv, 0xFF, cap * sizeof(int32_t));
    if (ws) {
        free(ws->table_keys);
        free(ws->table_vals);
        ws->table_keys = nk;
        ws->table_vals = nv;
        ws->table_cap = cap;
    }
    t->keys = nk;
    t->vals = nv;
    t->cap = cap;
    t->mask = cap - 1;
    t->used = 0;
    return true;
}

static bool pair_table_rehash(pair_table_t *t, nnc_tokenizer_ws_t *ws) {
    size_t new_cap = t->cap * 2;
    uint64_t *nk = (uint64_t *)calloc(new_cap, sizeof(uint64_t));
    int32_t *nv = (int32_t *)malloc(new_cap * sizeof(int32_t));
    if (!nk || !nv) {
        free(nk);
        free(nv);
        return false;
    }
    memset(nv, 0xFF, new_cap * sizeof(int32_t));
    size_t new_mask = new_cap - 1;
    for (size_t i = 0; i < t->cap; i++) {
        uint64_t k = t->keys[i];
        if (k == 0) {
            continue;
        }
        size_t slot = (size_t)(hash64(k) & new_mask);
        while (nk[slot] != 0) {
            slot = (slot + 1) & new_mask;
        }
        nk[slot] = k;
        nv[slot] = t->vals[i];
    }
    free(t->keys);
    free(t->vals);
    if (ws) {
        ws->table_keys = nk;
        ws->table_vals = nv;
        ws->table_cap = new_cap;
    }
    t->keys = nk;
    t->vals = nv;
    t->cap = new_cap;
    t->mask = new_mask;
    return true;
}

static inline int32_t pair_table_lookup(const pair_table_t *t, int32_t a, int32_t b) {
    uint64_t k = pack_pair_key(a, b);
    size_t slot = (size_t)(hash64(k) & t->mask);
    for (;;) {
        uint64_t ek = t->keys[slot];
        if (ek == k) {
            return t->vals[slot];
        }
        if (ek == 0) {
            return -1;
        }
        slot = (slot + 1) & t->mask;
    }
}

typedef struct {
    int32_t *restrict syms;
    int32_t *restrict prev_idx;
    int32_t *restrict next_idx;
    int32_t *restrict occ_prev;
    int32_t *restrict occ_next;
    int32_t *restrict pair_id_at;

    nnc_pair_rec_t *pairs;
    size_t pairs_len;
    size_t pairs_cap;

    pair_table_t pair_table;
    bool use_queue;
    int32_t min_cnt;
    int32_t buckets[NNC_PAIR_BUCKET_CAP];
    int32_t top_bucket;

    int32_t *l_heap;
    size_t l_heap_len;
    size_t l_heap_cap;

    nnc_tokenizer_ws_t *ws;
} pair_stream_t;

static inline bool heap_less(const pair_stream_t *st, int32_t pid_a, int32_t pid_b) {
    int32_t ca = st->pairs[pid_a].count;
    int32_t cb = st->pairs[pid_b].count;
    if (ca != cb) {
        return ca > cb;
    }
    return pid_a < pid_b;
}

static bool push_large_pair(pair_stream_t *st, int32_t pid) {
    if (st->l_heap_len + 1 > st->l_heap_cap) {
        size_t nc = st->l_heap_cap ? st->l_heap_cap * 2 : 64;
        int32_t *p = (int32_t *)realloc(st->l_heap, nc * sizeof(int32_t));
        if (!p) {
            return false;
        }
        st->l_heap = p;
        st->l_heap_cap = nc;
    }
    size_t i = st->l_heap_len++;
    st->l_heap[i] = pid;
    while (i > 0) {
        size_t parent = (i - 1) >> 1;
        if (!heap_less(st, st->l_heap[i], st->l_heap[parent])) {
            break;
        }
        int32_t tmp = st->l_heap[i];
        st->l_heap[i] = st->l_heap[parent];
        st->l_heap[parent] = tmp;
        i = parent;
    }
    return true;
}

static inline int32_t pop_large_pair(pair_stream_t *st) {
    int32_t top = st->l_heap[0];
    size_t n = --st->l_heap_len;
    if (n > 0) {
        st->l_heap[0] = st->l_heap[n];
    }
    size_t i = 0;
    for (;;) {
        size_t left = (i << 1) + 1;
        if (left >= n) {
            break;
        }
        size_t best = left;
        size_t right = left + 1;
        if (right < n && heap_less(st, st->l_heap[right], st->l_heap[left])) {
            best = right;
        }
        if (!heap_less(st, st->l_heap[best], st->l_heap[i])) {
            break;
        }
        int32_t tmp = st->l_heap[i];
        st->l_heap[i] = st->l_heap[best];
        st->l_heap[best] = tmp;
        i = best;
    }
    return top;
}

static int32_t pair_table_get_or_insert(pair_stream_t *st, int32_t a, int32_t b, bool *oom) {
    pair_table_t *t = &st->pair_table;
    if ((t->used + 1) * 10 >= t->cap * 7) {
        if (!pair_table_rehash(t, st->ws)) {
            *oom = true;
            return -1;
        }
    }
    uint64_t k = pack_pair_key(a, b);
    size_t slot = (size_t)(hash64(k) & t->mask);
    for (;;) {
        uint64_t ek = t->keys[slot];
        if (ek == k) {
            return t->vals[slot];
        }
        if (ek == 0) {
            if (st->pairs_len + 1 > st->pairs_cap) {
                size_t nc = st->pairs_cap ? st->pairs_cap * 2 : 256;
                nnc_pair_rec_t *np = (nnc_pair_rec_t *)realloc(st->pairs, nc * sizeof(nnc_pair_rec_t));
                if (!np) {
                    *oom = true;
                    return -1;
                }
                st->pairs = np;
                st->pairs_cap = nc;
            }
            int32_t pid = (int32_t)st->pairs_len++;
            st->pairs[pid] = (nnc_pair_rec_t){
                .a = a,
                .b = b,
                .head = -1,
                .tail = -1,
                .count = 0,
                .q_prev = -1,
                .q_next = -1,
                .in_bucket = 0,
                .in_heap = false,
            };
            t->keys[slot] = k;
            t->vals[slot] = pid;
            t->used++;
            return pid;
        }
        slot = (slot + 1) & t->mask;
    }
}

static inline void detach_queue(pair_stream_t *st, int32_t pid) {
    int32_t c = st->pairs[pid].in_bucket;
    if (c == 0) {
        return;
    }
    int32_t qp = st->pairs[pid].q_prev;
    int32_t qn = st->pairs[pid].q_next;
    if (qp != -1) {
        st->pairs[qp].q_next = qn;
    } else {
        st->buckets[c] = qn;
    }
    if (qn != -1) {
        st->pairs[qn].q_prev = qp;
    }
    st->pairs[pid].q_prev = -1;
    st->pairs[pid].q_next = -1;
    st->pairs[pid].in_bucket = 0;
}

static inline bool attach_queue(pair_stream_t *st, int32_t pid) {
    if (!st->use_queue) {
        return true;
    }
    int32_t c = st->pairs[pid].count;
    if (c < st->min_cnt) {
        return true;
    }
    if (c < NNC_PAIR_BUCKET_CAP) {
        int32_t old_head = st->buckets[c];
        st->pairs[pid].q_prev = -1;
        st->pairs[pid].q_next = old_head;
        if (old_head != -1) {
            st->pairs[old_head].q_prev = pid;
        }
        st->buckets[c] = pid;
        st->pairs[pid].in_bucket = c;
        if (c > st->top_bucket) {
            st->top_bucket = c;
        }
    } else if (!st->pairs[pid].in_heap) {
        st->pairs[pid].in_heap = true;
        if (!push_large_pair(st, pid)) {
            return false;
        }
    }
    return true;
}

static inline bool remove_occ(pair_stream_t *st, int32_t pos) {
    int32_t pid = st->pair_id_at[pos];
    if (pid == -1) {
        return true;
    }
    st->pair_id_at[pos] = -1;
    int32_t op = st->occ_prev[pos];
    int32_t on = st->occ_next[pos];
    if (op != -1) {
        st->occ_next[op] = on;
    } else {
        st->pairs[pid].head = on;
    }
    if (on != -1) {
        st->occ_prev[on] = op;
    } else {
        st->pairs[pid].tail = op;
    }
    st->occ_prev[pos] = -1;
    st->occ_next[pos] = -1;

    if (st->use_queue) {
        detach_queue(st, pid);
    }
    st->pairs[pid].count--;
    return attach_queue(st, pid);
}

static inline bool add_occ(pair_stream_t *st, int32_t pos, int32_t a, int32_t b) {
    bool oom = false;
    int32_t pid = pair_table_get_or_insert(st, a, b, &oom);
    if (oom) {
        return false;
    }
    int32_t old_head = st->pairs[pid].head;
    st->occ_prev[pos] = -1;
    st->occ_next[pos] = old_head;
    if (old_head != -1) {
        st->occ_prev[old_head] = pos;
    } else {
        st->pairs[pid].tail = pos;
    }
    st->pairs[pid].head = pos;
    st->pair_id_at[pos] = pid;

    if (st->use_queue) {
        detach_queue(st, pid);
    }
    st->pairs[pid].count++;
    return attach_queue(st, pid);
}

static inline int32_t merge_single(pair_stream_t *st, int32_t i, int32_t new_token, bool *ok) {
    int32_t j = st->next_idx[i];
    int32_t left = st->prev_idx[i];
    int32_t right = st->next_idx[j];

    if (left != -1 && !remove_occ(st, left)) {
        *ok = false;
        return -1;
    }
    if (!remove_occ(st, i)) {
        *ok = false;
        return -1;
    }
    if (right != -1 && !remove_occ(st, j)) {
        *ok = false;
        return -1;
    }

    st->syms[i] = new_token;
    st->next_idx[i] = right;
    if (right != -1) {
        st->prev_idx[right] = i;
    }

    if (left != -1 && !add_occ(st, left, st->syms[left], new_token)) {
        *ok = false;
        return -1;
    }
    if (right != -1 && !add_occ(st, i, new_token, st->syms[right])) {
        *ok = false;
        return -1;
    }
    *ok = true;
    return right;
}

static bool merge_all_of_pair(pair_stream_t *st, int32_t pid, int32_t new_token) {
    int32_t a = st->pairs[pid].a;
    int32_t b = st->pairs[pid].b;
    bool ok = true;
    if (a != b) {
        while (st->pairs[pid].head != -1) {
            merge_single(st, st->pairs[pid].head, new_token, &ok);
            if (!ok) {
                return false;
            }
        }
        return true;
    }
    while (st->pairs[pid].head != -1) {
        int32_t start = st->pairs[pid].head;
        while (st->prev_idx[start] != -1 && st->syms[st->prev_idx[start]] == a) {
            start = st->prev_idx[start];
        }
        int32_t cur = start;
        while (cur != -1 && st->next_idx[cur] != -1 &&
               st->syms[cur] == a && st->syms[st->next_idx[cur]] == a) {
            cur = merge_single(st, cur, new_token, &ok);
            if (!ok) {
                return false;
            }
        }
    }
    return true;
}

static bool init_pair_stream(pair_stream_t *st, int32_t *syms, size_t n, int min_cnt, bool use_queue, nnc_tokenizer_ws_t *ws) {
    memset(st, 0, sizeof(*st));
    st->syms = syms;
    st->use_queue = use_queue;
    st->min_cnt = (int32_t)min_cnt;
    st->ws = ws;

    if (ws) {
        if (n > ws->n_cap) {
            size_t nc = ws->n_cap ? ws->n_cap : 64;
            while (nc < n) {
                nc *= 2;
            }
            int32_t *p1 = (int32_t *)realloc(ws->prev_idx, nc * sizeof(int32_t));
            if (p1) ws->prev_idx = p1;
            int32_t *p2 = (int32_t *)realloc(ws->next_idx, nc * sizeof(int32_t));
            if (p2) ws->next_idx = p2;
            int32_t *p3 = (int32_t *)realloc(ws->occ_prev, nc * sizeof(int32_t));
            if (p3) ws->occ_prev = p3;
            int32_t *p4 = (int32_t *)realloc(ws->occ_next, nc * sizeof(int32_t));
            if (p4) ws->occ_next = p4;
            int32_t *p5 = (int32_t *)realloc(ws->pair_id_at, nc * sizeof(int32_t));
            if (p5) ws->pair_id_at = p5;
            if (!p1 || !p2 || !p3 || !p4 || !p5) {
                return false;
            }
            ws->n_cap = nc;
        }
        st->prev_idx = ws->prev_idx;
        st->next_idx = ws->next_idx;
        st->occ_prev = ws->occ_prev;
        st->occ_next = ws->occ_next;
        st->pair_id_at = ws->pair_id_at;
        st->pairs = ws->pairs;
        st->pairs_cap = ws->pairs_cap;
        st->l_heap = ws->l_heap;
        st->l_heap_cap = ws->l_heap_cap;
    } else {
        st->prev_idx = (int32_t *)malloc(n * sizeof(int32_t));
        st->next_idx = (int32_t *)malloc(n * sizeof(int32_t));
        st->occ_prev = (int32_t *)malloc(n * sizeof(int32_t));
        st->occ_next = (int32_t *)malloc(n * sizeof(int32_t));
        st->pair_id_at = (int32_t *)malloc(n * sizeof(int32_t));
        st->pairs_cap = n < 4096 ? (n > 256 ? n : 256) : 4096;
        st->pairs = (nnc_pair_rec_t *)malloc(st->pairs_cap * sizeof(nnc_pair_rec_t));
        if (!st->prev_idx || !st->next_idx || !st->occ_prev || !st->occ_next || !st->pair_id_at || !st->pairs) {
            return false;
        }
    }

    if (!pair_table_init(&st->pair_table, n < 4096 ? n : 4096, ws)) {
        return false;
    }
    if (use_queue) {
        for (int i = 0; i < NNC_PAIR_BUCKET_CAP; i++) {
            st->buckets[i] = -1;
        }
    }
    for (size_t i = 0; i < n; i++) {
        st->prev_idx[i] = (int32_t)i - 1;
        st->next_idx[i] = (int32_t)i + 1;
    }
    memset(st->occ_prev, 0xFF, n * sizeof(int32_t));
    memset(st->occ_next, 0xFF, n * sizeof(int32_t));
    memset(st->pair_id_at, 0xFF, n * sizeof(int32_t));
    st->next_idx[n - 1] = -1;

    for (size_t i = 0; i + 1 < n; i++) {
        if (!add_occ(st, (int32_t)i, syms[i], syms[i + 1])) {
            return false;
        }
    }
    return true;
}

static void save_or_free_pair_stream(pair_stream_t *st) {
    if (st->ws) {
        st->ws->pairs = st->pairs;
        st->ws->pairs_cap = st->pairs_cap;
        st->ws->l_heap = st->l_heap;
        st->ws->l_heap_cap = st->l_heap_cap;
    } else {
        free(st->prev_idx);
        free(st->next_idx);
        free(st->occ_prev);
        free(st->occ_next);
        free(st->pair_id_at);
        free(st->pairs);
        free(st->pair_table.keys);
        free(st->pair_table.vals);
        free(st->l_heap);
    }
}

static uint32_t *collect_tokens(const pair_stream_t *st, size_t max_len, size_t *out_len) {
    uint32_t *out = (uint32_t *)malloc((max_len ? max_len : 1) * sizeof(uint32_t));
    if (!out) {
        return NULL;
    }
    size_t k = 0;
    for (int32_t cur = 0; cur != -1; cur = st->next_idx[cur]) {
        out[k++] = (uint32_t)st->syms[cur];
    }
    *out_len = k;
    return out;
}

void nnc_tokenizer_ws_free(nnc_tokenizer_ws_t *ws) {
    if (!ws) {
        return;
    }
    free(ws->syms);
    free(ws->prev_idx);
    free(ws->next_idx);
    free(ws->occ_prev);
    free(ws->occ_next);
    free(ws->pair_id_at);
    free(ws->pairs);
    free(ws->table_keys);
    free(ws->table_vals);
    free(ws->l_heap);
    free(ws->large_map.keys);
    free(ws->large_map.vals);
    free(ws->large_map.ids);
    memset(ws, 0, sizeof(*ws));
}

void nnc_free_tokenization_result(nnc_tokenization_result_t *res) {
    if (!res) {
        return;
    }
    free(res->base_intervals);
    free(res->pair_dict);
    free(res->token_stream);
    memset(res, 0, sizeof(*res));
}

typedef struct {
    uint64_t val;
    uint64_t freq;
} val_freq_t;

static int cmp_val_freq(const void *a, const void *b) {
    const val_freq_t *x = (const val_freq_t *)a;
    const val_freq_t *y = (const val_freq_t *)b;
    if (x->freq != y->freq) {
        return (x->freq < y->freq) ? 1 : -1;
    }
    if (x->val != y->val) {
        return (x->val < y->val) ? -1 : 1;
    }
    return 0;
}

nnc_status_t nnc_tokenize_intervals_ws(
    const uint64_t *intervals,
    size_t len,
    int min_pair_count,
    int max_merges,
    nnc_tokenizer_ws_t *ws,
    nnc_tokenization_result_t *out,
    char *err,
    size_t err_cap
) {
    memset(out, 0, sizeof(*out));
    if (min_pair_count < 2) {
        nnc_set_err(err, err_cap, "min_pair_count must be >= 2, got %d", min_pair_count);
        return NNC_ERR_ARG;
    }
    if (len > (size_t)INT32_MAX - 1) {
        nnc_set_err(err, err_cap, "interval count %zu exceeds int32 Re-Pair limit", len);
        return NNC_ERR_ARG;
    }

    uint64_t small_counts[256] = {0};
    nnc_large_val_map_t local_map = {0};
    nnc_large_val_map_t *lmap = ws ? &ws->large_map : &local_map;
    bool lmap_inited = false;
    size_t lmap_used = 0;
    size_t unique_count = 0;

    for (size_t i = 0; i < len; i++) {
        uint64_t v = intervals[i];
        if (v < 256) {
            if (small_counts[v] == 0) {
                unique_count++;
            }
            small_counts[v]++;
        } else {
            if (!lmap_inited) {
                if (!large_map_init(lmap, 32)) {
                    if (!ws) {
                        free(local_map.keys);
                        free(local_map.vals);
                        free(local_map.ids);
                    }
                    nnc_set_err(err, err_cap, "out of memory initializing large interval map");
                    return NNC_ERR_NOMEM;
                }
                lmap_inited = true;
            }
            bool added = false;
            if (!large_map_inc(lmap, v, &lmap_used, &added)) {
                if (!ws) {
                    free(local_map.keys);
                    free(local_map.vals);
                    free(local_map.ids);
                }
                nnc_set_err(err, err_cap, "out of memory growing large interval map");
                return NNC_ERR_NOMEM;
            }
            if (added) {
                unique_count++;
            }
        }
    }

    val_freq_t *unique = (val_freq_t *)malloc((unique_count ? unique_count : 1) * sizeof(val_freq_t));
    if (!unique) {
        if (!ws) {
            free(local_map.keys);
            free(local_map.vals);
            free(local_map.ids);
        }
        nnc_set_err(err, err_cap, "out of memory ranking intervals");
        return NNC_ERR_NOMEM;
    }

    size_t u_idx = 0;
    for (uint64_t v = 0; v < 256; v++) {
        if (small_counts[v] > 0) {
            unique[u_idx++] = (val_freq_t){.val = v, .freq = small_counts[v]};
        }
    }
    if (lmap_inited) {
        for (size_t i = 0; i < lmap->cap; i++) {
            if (lmap->keys[i] != 0) {
                unique[u_idx++] = (val_freq_t){.val = lmap->keys[i], .freq = lmap->vals[i]};
            }
        }
    }
    qsort(unique, u_idx, sizeof(val_freq_t), cmp_val_freq);

    uint64_t *base_intervals = (uint64_t *)malloc((u_idx ? u_idx : 1) * sizeof(uint64_t));
    if (!base_intervals) {
        free(unique);
        if (!ws) {
            free(local_map.keys);
            free(local_map.vals);
            free(local_map.ids);
        }
        nnc_set_err(err, err_cap, "out of memory allocating base intervals");
        return NNC_ERR_NOMEM;
    }

    int32_t small_to_id[256];
    memset(small_to_id, 0xFF, sizeof(small_to_id));
    for (size_t i = 0; i < u_idx; i++) {
        uint64_t v = unique[i].val;
        base_intervals[i] = v;
        if (v < 256) {
            small_to_id[v] = (int32_t)i;
        } else {
            large_map_set_id(lmap, v, (int32_t)i, &lmap_used);
        }
    }
    free(unique);

    out->base_intervals = base_intervals;
    out->base_len = u_idx;

    if (len < 2 || max_merges == 0) {
        uint32_t *toks = (uint32_t *)malloc((len ? len : 1) * sizeof(uint32_t));
        if (!toks) {
            nnc_free_tokenization_result(out);
            if (!ws) {
                free(local_map.keys);
                free(local_map.vals);
                free(local_map.ids);
            }
            nnc_set_err(err, err_cap, "out of memory allocating token stream");
            return NNC_ERR_NOMEM;
        }
        for (size_t i = 0; i < len; i++) {
            uint64_t v = intervals[i];
            toks[i] = (uint32_t)((v < 256) ? small_to_id[v] : large_map_get_id(lmap, v));
        }
        if (!ws) {
            free(local_map.keys);
            free(local_map.vals);
            free(local_map.ids);
        }
        out->token_stream = toks;
        out->token_len = len;
        return NNC_OK;
    }

    int32_t *syms = NULL;
    if (ws) {
        if (!ensure_i32(&ws->syms, &ws->syms_cap, len)) {
            nnc_free_tokenization_result(out);
            nnc_set_err(err, err_cap, "out of memory allocating syms");
            return NNC_ERR_NOMEM;
        }
        syms = ws->syms;
    } else {
        syms = (int32_t *)malloc(len * sizeof(int32_t));
        if (!syms) {
            free(local_map.keys);
            free(local_map.vals);
            free(local_map.ids);
            nnc_free_tokenization_result(out);
            nnc_set_err(err, err_cap, "out of memory allocating syms");
            return NNC_ERR_NOMEM;
        }
    }
    for (size_t i = 0; i < len; i++) {
        uint64_t v = intervals[i];
        syms[i] = (v < 256) ? small_to_id[v] : large_map_get_id(lmap, v);
    }
    if (!ws) {
        free(local_map.keys);
        free(local_map.vals);
        free(local_map.ids);
    }

    pair_stream_t st;
    if (!init_pair_stream(&st, syms, len, min_pair_count, true, ws)) {
        save_or_free_pair_stream(&st);
        if (!ws) {
            free(syms);
        }
        nnc_free_tokenization_result(out);
        nnc_set_err(err, err_cap, "out of memory initializing pair stream");
        return NNC_ERR_NOMEM;
    }

    nnc_pair_entry_t *pair_dict = NULL;
    size_t dict_len = 0;
    size_t dict_cap = 0;

    while (max_merges < 0 || (int)dict_len < max_merges) {
        int32_t pid = -1;
        while (st.l_heap_len > 0) {
            int32_t cand = pop_large_pair(&st);
            st.pairs[cand].in_heap = false;
            if (st.pairs[cand].count >= NNC_PAIR_BUCKET_CAP) {
                pid = cand;
                break;
            }
        }
        if (pid == -1) {
            while (st.top_bucket >= st.min_cnt && st.buckets[st.top_bucket] == -1) {
                st.top_bucket--;
            }
            if (st.top_bucket < st.min_cnt) {
                break;
            }
            pid = st.buckets[st.top_bucket];
            detach_queue(&st, pid);
        }

        int32_t a = st.pairs[pid].a;
        int32_t b = st.pairs[pid].b;
        int64_t actual_cnt = st.pairs[pid].count;
        if (a == b) {
            actual_cnt = 0;
            for (int32_t p = st.pairs[pid].head; p != -1; p = st.occ_next[p]) {
                if (st.prev_idx[p] == -1 || st.syms[st.prev_idx[p]] != a) {
                    int64_t run_len = 0;
                    for (int32_t cur = p; cur != -1 && st.syms[cur] == a; cur = st.next_idx[cur]) {
                        run_len++;
                    }
                    actual_cnt += run_len / 2;
                }
            }
        }
        if (actual_cnt < min_pair_count) {
            continue;
        }

        size_t vocab_size = u_idx + dict_len + 1;
        int cur_bw = 1;
        if (vocab_size > 1) {
            cur_bw = nnc_bits_len_u64((uint64_t)(vocab_size - 1));
        }
        int64_t dict_entry_bits = 8 * (int64_t)(varint_byte_len_i32(a) + varint_byte_len_i32(b));
        if (actual_cnt * (int64_t)cur_bw <= dict_entry_bits) {
            continue;
        }

        if (dict_len + 1 > dict_cap) {
            size_t nc = dict_cap ? dict_cap * 2 : 64;
            nnc_pair_entry_t *np = (nnc_pair_entry_t *)realloc(pair_dict, nc * sizeof(nnc_pair_entry_t));
            if (!np) {
                free(pair_dict);
                save_or_free_pair_stream(&st);
                if (!ws) {
                    free(syms);
                }
                nnc_free_tokenization_result(out);
                nnc_set_err(err, err_cap, "out of memory growing pair dictionary");
                return NNC_ERR_NOMEM;
            }
            pair_dict = np;
            dict_cap = nc;
        }

        int32_t new_token = (int32_t)(u_idx + dict_len);
        pair_dict[dict_len++] = (nnc_pair_entry_t){.left = (uint64_t)a, .right = (uint64_t)b};
        if (!merge_all_of_pair(&st, pid, new_token)) {
            free(pair_dict);
            save_or_free_pair_stream(&st);
            if (!ws) {
                free(syms);
            }
            nnc_free_tokenization_result(out);
            nnc_set_err(err, err_cap, "out of memory merging pair");
            return NNC_ERR_NOMEM;
        }
    }

    size_t tok_len = 0;
    uint32_t *token_stream = collect_tokens(&st, len, &tok_len);
    save_or_free_pair_stream(&st);
    if (!ws) {
        free(syms);
    }
    if (!token_stream) {
        free(pair_dict);
        nnc_free_tokenization_result(out);
        nnc_set_err(err, err_cap, "out of memory collecting token stream");
        return NNC_ERR_NOMEM;
    }

    out->pair_dict = pair_dict;
    out->dict_len = dict_len;
    out->token_stream = token_stream;
    out->token_len = tok_len;
    return NNC_OK;
}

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
) {
    *out_tokens = NULL;
    *out_token_len = 0;
    *out_ok = false;

    if (len > (size_t)INT32_MAX - 1) {
        return NNC_OK;
    }

    int32_t small_to_id[256];
    memset(small_to_id, 0xFF, sizeof(small_to_id));
    nnc_large_val_map_t local_map = {0};
    nnc_large_val_map_t *lmap = ws ? &ws->large_map : &local_map;
    bool lmap_inited = false;
    size_t lmap_used = 0;

    for (size_t i = 0; i < base_len; i++) {
        uint64_t v = base_intervals[i];
        if (v < 256) {
            small_to_id[v] = (int32_t)i;
        } else {
            if (!lmap_inited) {
                if (!large_map_init(lmap, 32)) {
                    if (!ws) {
                        free(local_map.keys);
                        free(local_map.vals);
                        free(local_map.ids);
                    }
                    nnc_set_err(err, err_cap, "out of memory initializing dict lookup");
                    return NNC_ERR_NOMEM;
                }
                lmap_inited = true;
            }
            if (!large_map_set_id(lmap, v, (int32_t)i, &lmap_used)) {
                if (!ws) {
                    free(local_map.keys);
                    free(local_map.vals);
                    free(local_map.ids);
                }
                nnc_set_err(err, err_cap, "out of memory populating dict lookup");
                return NNC_ERR_NOMEM;
            }
        }
    }

    int32_t *syms = NULL;
    if (ws) {
        if (!ensure_i32(&ws->syms, &ws->syms_cap, len ? len : 1)) {
            nnc_set_err(err, err_cap, "out of memory allocating syms");
            return NNC_ERR_NOMEM;
        }
        syms = ws->syms;
    } else {
        syms = (int32_t *)malloc((len ? len : 1) * sizeof(int32_t));
        if (!syms) {
            if (!ws) {
                free(local_map.keys);
                free(local_map.vals);
                free(local_map.ids);
            }
            nnc_set_err(err, err_cap, "out of memory allocating syms");
            return NNC_ERR_NOMEM;
        }
    }

    for (size_t i = 0; i < len; i++) {
        uint64_t v = intervals[i];
        int32_t id = -1;
        if (v < 256) {
            id = small_to_id[v];
        } else if (lmap_inited) {
            id = large_map_get_id(lmap, v);
        }
        if (id < 0) {
            if (!ws) {
                free(syms);
                free(local_map.keys);
                free(local_map.vals);
                free(local_map.ids);
            }
            *out_ok = false;
            return NNC_OK;
        }
        syms[i] = id;
    }

    if (!ws) {
        free(local_map.keys);
        free(local_map.vals);
        free(local_map.ids);
    }

    if (len < 2 || dict_len == 0) {
        uint32_t *toks = (uint32_t *)malloc((len ? len : 1) * sizeof(uint32_t));
        if (!toks) {
            if (!ws) {
                free(syms);
            }
            nnc_set_err(err, err_cap, "out of memory allocating tokens");
            return NNC_ERR_NOMEM;
        }
        for (size_t i = 0; i < len; i++) {
            toks[i] = (uint32_t)syms[i];
        }
        if (!ws) {
            free(syms);
        }
        *out_tokens = toks;
        *out_token_len = len;
        *out_ok = true;
        return NNC_OK;
    }

    pair_stream_t st;
    if (!init_pair_stream(&st, syms, len, 2, false, ws)) {
        save_or_free_pair_stream(&st);
        if (!ws) {
            free(syms);
        }
        nnc_set_err(err, err_cap, "out of memory initializing pair stream");
        return NNC_ERR_NOMEM;
    }

    for (size_t i = 0; i < dict_len; i++) {
        int32_t pid = pair_table_lookup(&st.pair_table, (int32_t)pair_dict[i].left, (int32_t)pair_dict[i].right);
        if (pid == -1 || st.pairs[pid].head == -1) {
            continue;
        }
        if (!merge_all_of_pair(&st, pid, (int32_t)(base_len + i))) {
            save_or_free_pair_stream(&st);
            if (!ws) {
                free(syms);
            }
            nnc_set_err(err, err_cap, "out of memory applying dictionary");
            return NNC_ERR_NOMEM;
        }
    }

    size_t tok_len = 0;
    uint32_t *toks = collect_tokens(&st, len, &tok_len);
    save_or_free_pair_stream(&st);
    if (!ws) {
        free(syms);
    }
    if (!toks) {
        nnc_set_err(err, err_cap, "out of memory collecting tokens");
        return NNC_ERR_NOMEM;
    }

    *out_tokens = toks;
    *out_token_len = tok_len;
    *out_ok = true;
    return NNC_OK;
}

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
) {
    size_t vocab_size = base_len + dict_len;
    if (vocab_size == 0) {
        nnc_set_err(err, err_cap, "empty vocabulary");
        return NNC_ERR_FORMAT;
    }

    size_t *sizes = (size_t *)malloc(vocab_size * sizeof(size_t));
    uint64_t **cache_ptrs = (uint64_t **)calloc(vocab_size, sizeof(uint64_t *));
    uint32_t *stack = NULL;
    size_t stack_cap = 0;
    uint64_t *out = NULL;
    size_t out_cap = 0;
    size_t out_n = 0;
    nnc_status_t status = NNC_OK;

    if (!sizes || !cache_ptrs) {
        status = NNC_ERR_NOMEM;
        nnc_set_err(err, err_cap, "out of memory expanding tokens");
        goto cleanup;
    }

    for (size_t i = 0; i < base_len; i++) {
        sizes[i] = 1;
    }
    for (size_t idx = 0; idx < dict_len; idx++) {
        size_t limit = base_len + idx;
        uint64_t l = pair_dict[idx].left;
        uint64_t r = pair_dict[idx].right;
        if (l >= limit || r >= limit) {
            status = NNC_ERR_FORMAT;
            nnc_set_err(err, err_cap, "invalid dictionary entry %zu: (%llu, %llu) >= %zu",
                        idx, (unsigned long long)l, (unsigned long long)r, limit);
            goto cleanup;
        }
        if (sizes[l] > SIZE_MAX - sizes[r]) {
            status = NNC_ERR_FORMAT;
            nnc_set_err(err, err_cap, "dictionary entry %zu expanded size overflows", idx);
            goto cleanup;
        }
        sizes[limit] = sizes[l] + sizes[r];
    }

    size_t total_out = 0;
    for (size_t i = 0; i < token_len; i++) {
        uint32_t sym = token_stream[i];
        if (sym >= vocab_size) {
            status = NNC_ERR_FORMAT;
            nnc_set_err(err, err_cap, "token ID %u out of range [0, %zu)", sym, vocab_size);
            goto cleanup;
        }
        if (total_out <= SIZE_MAX - sizes[sym]) {
            total_out += sizes[sym];
        } else {
            total_out = SIZE_MAX;
        }
    }

    out_cap = total_out > (1U << 20) ? (1U << 20) : (total_out > 16 ? total_out : 16);
    out = (uint64_t *)malloc(out_cap * sizeof(uint64_t));
    stack_cap = 64;
    stack = (uint32_t *)malloc(stack_cap * sizeof(uint32_t));
    if (!out || !stack) {
        status = NNC_ERR_NOMEM;
        nnc_set_err(err, err_cap, "out of memory allocating expanded intervals");
        goto cleanup;
    }

    const size_t max_cached_len = 1024;
    for (size_t i = 0; i < token_len; i++) {
        uint32_t sym = token_stream[i];
        if (sym < base_len) {
            if (out_n + 1 > out_cap) {
                size_t nc = out_cap * 2;
                uint64_t *p = (uint64_t *)realloc(out, nc * sizeof(uint64_t));
                if (!p) {
                    status = NNC_ERR_NOMEM;
                    goto cleanup;
                }
                out = p;
                out_cap = nc;
            }
            out[out_n++] = base_intervals[sym];
            continue;
        }

        if (sizes[sym] <= max_cached_len) {
            if (!cache_ptrs[sym]) {
                uint64_t *exp_buf = (uint64_t *)malloc(sizes[sym] * sizeof(uint64_t));
                if (!exp_buf) {
                    status = NNC_ERR_NOMEM;
                    goto cleanup;
                }
                size_t exp_n = 0;
                size_t sp = 1;
                stack[0] = sym;
                while (sp > 0) {
                    uint32_t cur = stack[--sp];
                    if (cur < base_len) {
                        exp_buf[exp_n++] = base_intervals[cur];
                    } else if (cache_ptrs[cur]) {
                        size_t clen = sizes[cur];
                        memcpy(exp_buf + exp_n, cache_ptrs[cur], clen * sizeof(uint64_t));
                        exp_n += clen;
                    } else {
                        if (sp + 2 > stack_cap) {
                            stack_cap *= 2;
                            uint32_t *ns = (uint32_t *)realloc(stack, stack_cap * sizeof(uint32_t));
                            if (!ns) {
                                free(exp_buf);
                                status = NNC_ERR_NOMEM;
                                goto cleanup;
                            }
                            stack = ns;
                        }
                        nnc_pair_entry_t e = pair_dict[cur - base_len];
                        stack[sp++] = (uint32_t)e.right;
                        stack[sp++] = (uint32_t)e.left;
                    }
                }
                cache_ptrs[sym] = exp_buf;
            }
            size_t clen = sizes[sym];
            if (out_n + clen > out_cap) {
                size_t nc = out_cap;
                while (nc < out_n + clen) {
                    nc *= 2;
                }
                uint64_t *p = (uint64_t *)realloc(out, nc * sizeof(uint64_t));
                if (!p) {
                    status = NNC_ERR_NOMEM;
                    goto cleanup;
                }
                out = p;
                out_cap = nc;
            }
            memcpy(out + out_n, cache_ptrs[sym], clen * sizeof(uint64_t));
            out_n += clen;
        } else {
            size_t sp = 1;
            stack[0] = sym;
            while (sp > 0) {
                uint32_t cur = stack[--sp];
                if (cur < base_len) {
                    if (out_n + 1 > out_cap) {
                        size_t nc = out_cap * 2;
                        uint64_t *p = (uint64_t *)realloc(out, nc * sizeof(uint64_t));
                        if (!p) {
                            status = NNC_ERR_NOMEM;
                            goto cleanup;
                        }
                        out = p;
                        out_cap = nc;
                    }
                    out[out_n++] = base_intervals[cur];
                } else if (cache_ptrs[cur]) {
                    size_t clen = sizes[cur];
                    if (out_n + clen > out_cap) {
                        size_t nc = out_cap;
                        while (nc < out_n + clen) {
                            nc *= 2;
                        }
                        uint64_t *p = (uint64_t *)realloc(out, nc * sizeof(uint64_t));
                        if (!p) {
                            status = NNC_ERR_NOMEM;
                            goto cleanup;
                        }
                        out = p;
                        out_cap = nc;
                    }
                    memcpy(out + out_n, cache_ptrs[cur], clen * sizeof(uint64_t));
                    out_n += clen;
                } else {
                    if (sp + 2 > stack_cap) {
                        stack_cap *= 2;
                        uint32_t *ns = (uint32_t *)realloc(stack, stack_cap * sizeof(uint32_t));
                        if (!ns) {
                            status = NNC_ERR_NOMEM;
                            goto cleanup;
                        }
                        stack = ns;
                    }
                    nnc_pair_entry_t e = pair_dict[cur - base_len];
                    stack[sp++] = (uint32_t)e.right;
                    stack[sp++] = (uint32_t)e.left;
                }
            }
        }
    }

    *out_intervals = out;
    *out_len = out_n;
    out = NULL;

cleanup:
    if (cache_ptrs) {
        for (size_t i = 0; i < vocab_size; i++) {
            free(cache_ptrs[i]);
        }
    }
    free(cache_ptrs);
    free(sizes);
    free(stack);
    free(out);
    return status;
}
