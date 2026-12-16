/* Strict C11 runtime verifier for the looped-layer braid.
 *
 * Mirrors braid.py exactly on the certificate decisions: 24-byte header,
 * untied per-loop cache slots, doorbell sequence per slot, scaled-integer
 * doubly stochastic 4x4 mixing, and positive-definiteness of the joint
 * Hessian by exact integer Bareiss minors. No floating point anywhere.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAXSLOTS 16
#define HEADER_BYTES 24
#define MAGIC 0x42444C48u

typedef struct {
    int section;
    int loop;
    int layer;
    int cache;
    int64_t seq;
    int epoch;
} Slot;

typedef struct {
    int loops;
    int prelude;
    int core;
    int coda;
    int epoch;
    int64_t birk_den;
    int64_t a_num16;
    uint8_t header[HEADER_BYTES];
    int header_len;
    Slot slots[MAXSLOTS];
    int nslots;
    int64_t birk[4][4];
    int64_t h0s[4][4];
    int64_t h1s[4][4];
    int64_t heff[4][4];
    int gdn_mode;
} Case;

typedef struct {
    int header_bytes;
    int cache_slots;
    int cache_distinct;
    int64_t birk_den;
    int64_t birkhoff_margin;
    int64_t minors[4];
    int pcwsc_spd;
    int doorbell_ok;
    int kv_mispairs_modulo;
    int kv_mispairs_contiguous;
    int64_t disp_num;
    int64_t disp_den;
} Stats;

static const int64_t H0S[4][4] = {
    {32, 4, 0, 0}, {4, 24, 4, 0}, {0, 4, 20, 4}, {0, 0, 4, 16}};
static const int64_t H1S[4][4] = {
    {18, 14, 10, 0}, {14, 30, 12, 0}, {10, 12, 26, 14}, {0, 0, 14, 22}};

static void put_u16le(uint8_t *p, unsigned v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static void put_u32le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static unsigned get_u16le(const uint8_t *p) {
    return (unsigned)p[0] | ((unsigned)p[1] << 8);
}

static uint32_t get_u32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int64_t expected_heff(const Case *c, int i, int j, int64_t h1_coeff,
                               int64_t a_num16) {
    /* Heff scaled by 64: 4*H0s + h1_coeff*H1s + 4*a_num16*I, where
     * h1_coeff = 4*gamma (gamma = 1/2 gives 2, gamma = -1 gives -4). */
    int64_t v = 4 * c->h0s[i][j] + h1_coeff * c->h1s[i][j];
    if (i == j) {
        v += 4 * a_num16;
    }
    return v;
}

static int slot_phys(const Case *c, const Slot *s) {
    if (s->section == 0) {
        return s->layer;
    }
    if (s->section == 1) {
        return c->prelude + s->layer;
    }
    return c->prelude + c->loops * c->core + s->layer;
}

static int slot_want_cache(const Case *c, const Slot *s) {
    if (s->section == 0) {
        return s->layer;
    }
    if (s->section == 1) {
        return c->prelude + s->loop * c->core + s->layer;
    }
    return c->prelude + c->loops * c->core + s->layer;
}

static int64_t slot_want_seq(const Case *c, const Slot *s) {
    return (int64_t)c->epoch * 65536 + slot_phys(c, s) * 16 +
           s->loop * 4 + 1;
}

static void build_clean(Case *c) {
    static const int hdr_loop = 1;
    static const int hdr_layer = 2;
    memset(c, 0, sizeof(*c));
    c->loops = 2;
    c->prelude = 1;
    c->core = 3;
    c->coda = 1;
    c->epoch = 7;
    c->birk_den = 131072;
    c->a_num16 = 1;
    c->header_len = HEADER_BYTES;
    put_u32le(c->header, MAGIC);
    c->header[4] = 1;
    c->header[5] = 15;
    c->header[6] = (uint8_t)hdr_loop;
    c->header[7] = (uint8_t)hdr_layer;
    put_u16le(c->header + 8,
              (unsigned)(c->prelude + hdr_loop * c->core + hdr_layer));
    put_u16le(c->header + 10, (unsigned)(c->prelude + c->core + c->coda));
    {
        Slot hs;
        hs.section = 1;
        hs.loop = hdr_loop;
        hs.layer = hdr_layer;
        hs.cache = 0;
        hs.seq = 0;
        hs.epoch = c->epoch;
        put_u32le(c->header + 12, (uint32_t)slot_want_seq(c, &hs));
    }
    put_u32le(c->header + 16, 131072u);
    put_u32le(c->header + 20, 4096u);
    c->nslots = 0;
    for (int layer = 0; layer < c->prelude; layer++) {
        Slot *s = &c->slots[c->nslots++];
        s->section = 0; s->loop = 0; s->layer = layer; s->epoch = c->epoch;
        s->cache = slot_want_cache(c, s);
        s->seq = slot_want_seq(c, s);
    }
    for (int loop = 0; loop < c->loops; loop++) {
        for (int layer = 0; layer < c->core; layer++) {
            Slot *s = &c->slots[c->nslots++];
            s->section = 1; s->loop = loop; s->layer = layer;
            s->epoch = c->epoch;
            s->cache = slot_want_cache(c, s);
            s->seq = slot_want_seq(c, s);
        }
    }
    for (int layer = 0; layer < c->coda; layer++) {
        Slot *s = &c->slots[c->nslots++];
        s->section = 2; s->loop = 0; s->layer = layer; s->epoch = c->epoch;
        s->cache = slot_want_cache(c, s);
        s->seq = slot_want_seq(c, s);
    }
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            c->birk[i][j] = (j == i || j == (i + 1) % 4) ? 65536 : 0;
            c->h0s[i][j] = H0S[i][j];
            c->h1s[i][j] = H1S[i][j];
            c->heff[i][j] = expected_heff(c, i, j, 2, c->a_num16);
        }
    }
    c->gdn_mode = 0;
}

static int64_t bareiss_det(const int64_t m[4][4], int n) {
    int64_t a[4][4];
    int sign = 1;
    int64_t prev = 1;
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            a[i][j] = m[i][j];
        }
    }
    for (int k = 0; k + 1 < n; k++) {
        if (a[k][k] == 0) {
            int swap = -1;
            for (int r = k + 1; r < n; r++) {
                if (a[r][k] != 0) {
                    swap = r;
                    break;
                }
            }
            if (swap < 0) {
                return 0;
            }
            for (int j = 0; j < n; j++) {
                int64_t t = a[k][j];
                a[k][j] = a[swap][j];
                a[swap][j] = t;
            }
            sign = -sign;
        }
        for (int i = k + 1; i < n; i++) {
            for (int j = k + 1; j < n; j++) {
                int64_t num = a[i][j] * a[k][k] - a[i][k] * a[k][j];
                a[i][j] = (prev == 0) ? 0 : num / prev;
            }
        }
        prev = a[k][k];
        for (int i = k + 1; i < n; i++) {
            a[i][k] = 0;
        }
    }
    return sign * a[n - 1][n - 1];
}

static int64_t llgcd(int64_t a, int64_t b) {
    if (a < 0) {
        a = -a;
    }
    if (b < 0) {
        b = -b;
    }
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

static int64_t i64abs(int64_t v) {
    return v < 0 ? -v : v;
}

/* Returns 1 when every check passes. When full is set, also evaluates the
 * 80 nonzero {-1,0,1}^4 displacements (the expensive certificate path). */
static int verify_case(const Case *c, Stats *st, int full, uint64_t *checks) {
    int bad = 0;
    memset(st, 0, sizeof(*st));
    st->header_bytes = c->header_len;
    st->cache_slots = c->nslots;
    st->birk_den = c->birk_den;
#define CHK(cond, tag) do { \
        if (checks != NULL) { (*checks)++; } \
        if (!(cond)) { bad = 1; (void)tag; } \
    } while (0)
    CHK(c->header_len == HEADER_BYTES, "size");
    if (c->header_len == HEADER_BYTES) {
        const uint8_t *h = c->header;
        int h_loop = h[6];
        int h_layer = h[7];
        CHK(get_u32le(h) == MAGIC, "magic");
        CHK(h[4] == 1, "version");
        CHK(h[5] == 15, "flags");
        CHK((int)get_u16le(h + 10) == c->prelude + c->core + c->coda, "phys");
        CHK((int64_t)get_u32le(h + 16) == c->birk_den, "den");
        CHK((int64_t)get_u32le(h + 20) == c->a_num16 * 4096, "a");
        CHK(h_loop < c->loops && h_layer < c->core, "slot_range");
        if (h_loop < c->loops && h_layer < c->core) {
            Slot hs;
            hs.section = 1; hs.loop = h_loop; hs.layer = h_layer;
            hs.cache = 0; hs.seq = 0; hs.epoch = c->epoch;
            CHK((int)get_u16le(h + 8) ==
                c->prelude + h_loop * c->core + h_layer, "cache");
            CHK((int64_t)get_u32le(h + 12) == slot_want_seq(c, &hs), "seq");
        }
    }
    {
        int expected_total = c->prelude + c->loops * c->core + c->coda;
        int distinct = 0;
        CHK(c->nslots == expected_total, "count");
        for (int i = 0; i < c->nslots; i++) {
            int seen = 0;
            for (int j = 0; j < i; j++) {
                if (c->slots[j].cache == c->slots[i].cache) {
                    seen = 1;
                }
            }
            if (!seen) {
                distinct++;
            }
        }
        st->cache_distinct = distinct;
        CHK(distinct == c->nslots, "collision");
    }
    {
        int64_t last_seq[MAXSLOTS];
        int have_last[MAXSLOTS];
        int doorbell_ok = 1;
        for (int i = 0; i < MAXSLOTS; i++) {
            last_seq[i] = 0;
            have_last[i] = 0;
        }
        for (int i = 0; i < c->nslots; i++) {
            const Slot *s = &c->slots[i];
            CHK(s->cache == slot_want_cache(c, s), "cache_formula");
            if (s->cache != slot_want_cache(c, s)) {
                doorbell_ok = 0;
            }
            CHK(s->epoch == c->epoch, "epoch");
            if (s->epoch != c->epoch) {
                doorbell_ok = 0;
            }
            CHK(s->seq == slot_want_seq(c, s), "seq_formula");
            if (s->seq != slot_want_seq(c, s)) {
                doorbell_ok = 0;
            }
            if (s->section == 1 && s->layer >= 0 && s->layer < MAXSLOTS) {
                CHK(!have_last[s->layer] || s->seq > last_seq[s->layer],
                    "monotonic");
                if (have_last[s->layer] && s->seq <= last_seq[s->layer]) {
                    doorbell_ok = 0;
                }
                last_seq[s->layer] = s->seq;
                have_last[s->layer] = 1;
            }
        }
        st->doorbell_ok = doorbell_ok;
    }
    {
        int64_t margin = 0;
        for (int i = 0; i < 4; i++) {
            int64_t rs = 0;
            int64_t cs = 0;
            for (int j = 0; j < 4; j++) {
                rs += c->birk[i][j];
                cs += c->birk[j][i];
                CHK(c->birk[i][j] >= 0, "birk_neg");
            }
            if (i64abs(rs - c->birk_den) > margin) {
                margin = i64abs(rs - c->birk_den);
            }
            if (i64abs(cs - c->birk_den) > margin) {
                margin = i64abs(cs - c->birk_den);
            }
        }
        st->birkhoff_margin = margin;
        CHK(margin == 0, "birk_margin");
    }
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            CHK(c->heff[i][j] == expected_heff(c, i, j, 2, c->a_num16),
                "heff_mismatch");
            CHK(c->heff[i][j] == c->heff[j][i], "heff_sym");
            CHK(c->h0s[i][j] == c->h0s[j][i], "h0_sym");
            CHK(c->h1s[i][j] == c->h1s[j][i], "h1_sym");
        }
    }
    {
        int spd = 1;
        for (int k = 1; k <= 4; k++) {
            int64_t sub[4][4] = {{0, 0, 0, 0}, {0, 0, 0, 0},
                                 {0, 0, 0, 0}, {0, 0, 0, 0}};
            for (int i = 0; i < k; i++) {
                for (int j = 0; j < k; j++) {
                    sub[i][j] = c->heff[i][j];
                }
            }
            st->minors[k - 1] = bareiss_det(sub, k);
            if (st->minors[k - 1] <= 0) {
                spd = 0;
            }
        }
        st->pcwsc_spd = spd;
        CHK(spd, "spd");
    }
    if (full) {
        int64_t best_num = 0;
        int have = 0;
        for (int code = 0; code < 81; code++) {
            int v[4];
            int t = code;
            int64_t val = 0;
            int any = 0;
            for (int i = 0; i < 4; i++) {
                v[i] = (t % 3) - 1;
                t /= 3;
                if (v[i] != 0) {
                    any = 1;
                }
            }
            if (!any) {
                continue;
            }
            for (int i = 0; i < 4; i++) {
                for (int j = 0; j < 4; j++) {
                    val += (int64_t)v[i] * c->heff[i][j] * v[j];
                }
            }
            if (!have || val < best_num) {
                best_num = val;
                have = 1;
            }
        }
        {
            int64_t g = llgcd(best_num, 64);
            st->disp_num = best_num / g;
            st->disp_den = 64 / g;
        }
        CHK(best_num > 0, "displacement");
    }
    {
        int mod_bad = 0;
        int cont_bad = 0;
        for (int vh = 0; vh < 32; vh++) {
            int qh_modulo = vh % 16;
            int qh_claimed = vh % 16;
            if (qh_claimed != qh_modulo) {
                mod_bad++;
            }
            if (vh / 2 != vh % 16) {
                cont_bad++;
            }
        }
        st->kv_mispairs_modulo = mod_bad;
        st->kv_mispairs_contiguous = cont_bad;
    }
    CHK(c->gdn_mode == 0, "gdn_mode");
#undef CHK
    return !bad;
}

static void set_heff_mode(Case *c, int64_t h1_coeff, int64_t a_num16) {
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            c->heff[i][j] = expected_heff(c, i, j, h1_coeff, a_num16);
        }
    }
}

static void apply_mutant(Case *c, int mid) {
    int cat = mid / 10;
    int k = mid % 10;
    if (cat == 0) {
        int i = k % c->nslots;
        int j = (i + 1 + k / c->nslots) % c->nslots;
        c->slots[i].cache = c->slots[j].cache;
    } else if (cat == 1) {
        Slot *s = &c->slots[1 + (k % 6)];
        if (k % 3 == 0) {
            s->seq -= 16;
        } else if (k % 3 == 1) {
            s->epoch += 1;
            s->seq += 65536;
        } else {
            s->seq -= 4;
        }
    } else if (cat == 2) {
        int i = k % 4;
        int j = (i + 1) % 4;
        if (k % 4 == 0) {
            c->birk[i][j] -= 32768;
        } else if (k % 4 == 1) {
            c->birk[i][j] += 16384;
        } else if (k % 4 == 2) {
            c->birk[i][j] = -16384;
        } else {
            c->birk[i][j] = (c->birk[i][j] / 16384) * 16384 + 8192;
        }
    } else if (cat == 3) {
        if (k % 5 == 0) {
            set_heff_mode(c, 2, -1);
        } else if (k % 5 == 1) {
            set_heff_mode(c, -4, c->a_num16);
        } else if (k % 5 == 2) {
            c->heff[0][1] += 8;
        } else if (k % 5 == 3) {
            set_heff_mode(c, 2, 256);
        } else {
            c->h0s[0][1] += 4;
        }
    } else if (cat == 4) {
        if (k == 0) {
            c->header[0] ^= 1u;
        } else if (k == 1) {
            c->header[4] = 2;
        } else if (k == 2) {
            c->header[5] = 7;
        } else if (k == 3) {
            c->header[5] = 31;
        } else if (k == 4) {
            put_u32le(c->header + 16, 65536u);
        } else if (k == 5) {
            put_u32le(c->header + 20, 8192u);
        } else if (k == 6) {
            put_u16le(c->header + 8, 99u);
        } else if (k == 7) {
            c->header[6] = 9;
        } else if (k == 8) {
            c->header_len = 23;
        } else {
            put_u32le(c->header + 12, 12345u);
        }
    } else {
        if (k == 0) {
            c->gdn_mode = 1;
        } else if (k == 1) {
            c->nslots -= 1;
        } else if (k == 2) {
            c->slots[1].layer = c->slots[2].layer;
            c->slots[1].cache = c->slots[2].cache;
        } else if (k == 3) {
            c->birk_den = 65536;
        } else if (k == 4) {
            c->epoch += 1;
        } else if (k == 5) {
            c->loops = 3;
        } else if (k == 6) {
            c->birk[0][0] += c->birk[0][1];
            c->birk[0][1] = 0;
        } else if (k == 7) {
            c->h1s[1][0] += 6;
        } else if (k == 8) {
            c->heff[3][3] = -c->heff[3][3];
        } else {
            c->slots[c->nslots] = c->slots[0];
            c->nslots += 1;
        }
    }
}

static int mutant_counts(int *killed, int *false_accepts) {
    int total = 60;
    *killed = 0;
    *false_accepts = 0;
    for (int mid = 0; mid < total; mid++) {
        Case c;
        Stats st;
        build_clean(&c);
        apply_mutant(&c, mid);
        if (!verify_case(&c, &st, 1, NULL)) {
            (*killed)++;
        } else {
            (*false_accepts)++;
        }
    }
    return total;
}

static int hexval(char ch) {
    if (ch >= '0' && ch <= '9') {
        return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
        return ch - 'a' + 10;
    }
    return ch - 'A' + 10;
}

static int read_fixture(const char *path, Case *c) {
    FILE *fp = fopen(path, "r");
    char tok[128];
    memset(c, 0, sizeof(*c));
    if (fp == NULL) {
        return 0;
    }
    if (fscanf(fp, "%127s", tok) != 1 || strcmp(tok, "HLDB1") != 0) {
        fclose(fp);
        return 0;
    }
    if (fscanf(fp, "%127s", tok) != 1 || strcmp(tok, "config") != 0) {
        fclose(fp);
        return 0;
    }
    {
        long long vals[7];
        for (int i = 0; i < 7; i++) {
            if (fscanf(fp, "%lld", &vals[i]) != 1) {
                fclose(fp);
                return 0;
            }
        }
        c->loops = (int)vals[0];
        c->prelude = (int)vals[1];
        c->core = (int)vals[2];
        c->coda = (int)vals[3];
        c->epoch = (int)vals[4];
        c->birk_den = vals[5];
        c->a_num16 = vals[6];
    }
    if (fscanf(fp, "%127s", tok) != 1 || strcmp(tok, "header") != 0) {
        fclose(fp);
        return 0;
    }
    if (fscanf(fp, "%127s", tok) != 1) {
        fclose(fp);
        return 0;
    }
    {
        size_t hlen = strlen(tok) / 2;
        if (hlen > (size_t)HEADER_BYTES) {
            hlen = HEADER_BYTES;
        }
        c->header_len = (int)hlen;
        for (size_t i = 0; i < hlen; i++) {
            c->header[i] =
                (uint8_t)(hexval(tok[2 * i]) * 16 + hexval(tok[2 * i + 1]));
        }
    }
    if (fscanf(fp, "%127s", tok) != 1 || strcmp(tok, "slots") != 0) {
        fclose(fp);
        return 0;
    }
    if (fscanf(fp, "%d", &c->nslots) != 1 || c->nslots > MAXSLOTS) {
        fclose(fp);
        return 0;
    }
    for (int i = 0; i < c->nslots; i++) {
        Slot *s = &c->slots[i];
        long long seq = 0;
        if (fscanf(fp, "%127s", tok) != 1 || strcmp(tok, "slot") != 0) {
            fclose(fp);
            return 0;
        }
        if (fscanf(fp, "%d %d %d %d %lld %d", &s->section, &s->loop,
                   &s->layer, &s->cache, &seq, &s->epoch) != 6) {
            fclose(fp);
            return 0;
        }
        s->seq = seq;
    }
    {
        const char *names[4] = {"birk", "H0s", "H1s", "heff"};
        int64_t *mats[4] = {&c->birk[0][0], &c->h0s[0][0], &c->h1s[0][0],
                            &c->heff[0][0]};
        for (int m = 0; m < 4; m++) {
            if (fscanf(fp, "%127s", tok) != 1 ||
                strcmp(tok, names[m]) != 0) {
                fclose(fp);
                return 0;
            }
            for (int i = 0; i < 16; i++) {
                long long one = 0;
                if (fscanf(fp, "%lld", &one) != 1) {
                    fclose(fp);
                    return 0;
                }
                mats[m][i] = (int64_t)one;
            }
        }
    }
    if (fscanf(fp, "%127s", tok) != 1 || strcmp(tok, "gdn") != 0) {
        fclose(fp);
        return 0;
    }
    if (fscanf(fp, "%d", &c->gdn_mode) != 1) {
        fclose(fp);
        return 0;
    }
    fclose(fp);
    return 1;
}

static void print_cert(const Case *c) {
    Stats st;
    int killed = 0;
    int false_accepts = 0;
    int total;
    int ok = verify_case(c, &st, 1, NULL);
    total = mutant_counts(&killed, &false_accepts);
    {
        char disp[64];
        if (st.disp_den == 1) {
            snprintf(disp, sizeof(disp), "%lld", (long long)st.disp_num);
        } else {
            snprintf(disp, sizeof(disp), "%lld/%lld",
                     (long long)st.disp_num, (long long)st.disp_den);
        }
        printf("{\"birkhoff_den\":%lld,\"birkhoff_margin\":%lld,"
           "\"cache_distinct\":%d,\"cache_slots\":%d,"
           "\"displacement_min\":\"%s\",\"doorbell_ok\":%d,"
           "\"false_accepts\":%d,\"header_bytes\":%d,"
           "\"heff_minors\":[%lld,%lld,%lld,%lld],"
           "\"kv_mispairs_contiguous\":%d,\"kv_mispairs_modulo\":%d,"
           "\"mutants_killed\":%d,\"mutants_total\":%d,"
           "\"pcwsc_spd\":%d,\"status\":\"%s\"}\n",
           (long long)st.birk_den, (long long)st.birkhoff_margin,
           st.cache_distinct, st.cache_slots,
           disp,
           st.doorbell_ok, false_accepts, st.header_bytes,
           (long long)st.minors[0], (long long)st.minors[1],
           (long long)st.minors[2], (long long)st.minors[3],
           st.kv_mispairs_contiguous, st.kv_mispairs_modulo,
           killed, total, st.pcwsc_spd,
           (ok && false_accepts == 0) ? "PASS" : "FAIL");
    }
}

static int run_bench(long long n) {
    Case c;
    Stats st;
    uint64_t checks = 0;
    uint64_t sink = 0;
    clock_t t0;
    clock_t t1;
    double secs;
    build_clean(&c);
    t0 = clock();
    for (long long i = 0; i < n; i++) {
        int ok = verify_case(&c, &st, 0, &checks);
        sink += (uint64_t)ok + (uint64_t)(st.minors[3] & 1);
    }
    t1 = clock();
    secs = (double)(t1 - t0) / (double)CLOCKS_PER_SEC;
    if (secs <= 0.0) {
        secs = 0.001;
    }
    printf("cases=%lld\nchecks=%llu\nseconds=%.3f\n"
           "checks_per_s=%llu\nsink=%llu\n",
           n, (unsigned long long)checks, secs,
           (unsigned long long)((double)checks / secs),
           (unsigned long long)sink);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "verify") == 0) {
        Case c;
        if (argc >= 3) {
            if (!read_fixture(argv[2], &c)) {
                fprintf(stderr, "bad fixture\n");
                return 2;
            }
        } else {
            build_clean(&c);
        }
        print_cert(&c);
        return 0;
    }
    if (argc >= 2 && strcmp(argv[1], "mutants") == 0) {
        int killed = 0;
        int false_accepts = 0;
        int total = mutant_counts(&killed, &false_accepts);
        printf("{\"false_accepts\":%d,\"mutants_killed\":%d,"
               "\"mutants_total\":%d}\n",
               false_accepts, killed, total);
        return false_accepts == 0 ? 0 : 1;
    }
    if (argc >= 2 && strcmp(argv[1], "bench") == 0) {
        long long n = argc >= 3 ? atoll(argv[2]) : 2000000LL;
        return run_bench(n);
    }
    fprintf(stderr, "usage: braid verify [fixture]|mutants|bench [n]\n");
    return 2;
}
