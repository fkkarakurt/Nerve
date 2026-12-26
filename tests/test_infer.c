/*
 * Copyright 2022-2026 Fatih Kucukkarakurt <fatihkucukkarakurt@gmail.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 * test_infer.c - the Transformer engine, checked without downloading a model.
 *
 * The suite writes small random models in the .nrv format and holds the engine
 * to the properties that must be true of any weights at all:
 *
 *   - the integer kernel equals a naive integer loop, exactly;
 *   - a batch of tokens gives bit-for-bit the logits of separate calls;
 *   - drafting never changes the output, whatever the draft and its length;
 *   - int8 weights stay close to the float weights they came from;
 *   - damaged files and out-of-range arguments are refused, not trusted.
 *
 * Build: cc -O2 -std=c99 tests/test_infer.c -o test_infer -lm
 */
#define NERVE_INFER_IMPLEMENTATION
#include "../nerve_infer.h"

static int checks = 0, failed = 0;
static void check(int ok, const char *what)
{
    checks++;
    if (!ok) { failed++; printf("  FAIL  %s\n", what); }
}

static unsigned int rs = 1;
static unsigned int rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float unit(void) { return (float)(rnd() >> 8) / 8388608.0f - 1.0f; }

/* ---- writing models ----------------------------------------------------- */
typedef struct { int dim, hidden, layers, heads, kv, vocab, len, shared; } shape;

static void put_header(FILE *f, const shape *s, int quantised)
{
    int v[10], i; float theta = 10000.0f;
    v[0] = 1; v[1] = s->dim; v[2] = s->hidden; v[3] = s->layers; v[4] = s->heads;
    v[5] = s->kv; v[6] = s->vocab; v[7] = s->len; v[8] = s->shared | (quantised << 1);
    fwrite("NRV1", 1, 4, f);
    fwrite(v, sizeof(int), 9, f);
    fwrite(&theta, sizeof theta, 1, f);
    for (i = (int)ftell(f); i < NERVE_NRV_HEADER; i++) fputc(0, f);
}

/* rows x cols weights, as float32 or as per-row scales followed by int8 */
static void put_tensor(FILE *f, int layers, int rows, int cols, int quantised, float amp)
{
    int n = layers * rows, i, j;
    float *w = (float *)malloc((size_t)n * cols * sizeof(float));
    if (!w) exit(2);
    for (i = 0; i < n * cols; i++) w[i] = amp * unit();
    if (!quantised) fwrite(w, sizeof(float), (size_t)n * cols, f);
    else {
        float *sc = (float *)calloc((size_t)n + 1, sizeof(float));
        if (!sc) exit(2);
        for (i = 0; i < n; i++) {
            float m = 1e-12f;
            for (j = 0; j < cols; j++) { float a = (float)fabs(w[i*cols+j]); if (a > m) m = a; }
            sc[i] = m / 127.0f;
        }
        fwrite(sc, sizeof(float), (size_t)n, f);
        for (i = 0; i < n; i++) for (j = 0; j < cols; j++)
            fputc((int)floor(w[i*cols+j] / sc[i] + 0.5) & 0xFF, f);
        free(sc);
    }
    free(w);
}

static void write_model(const char *path, const shape *s, int q, unsigned int seed)
{
    FILE *f = fopen(path, "wb");
    int kvd = s->dim / s->heads * s->kv, i;
    float one = 1.0f, a = 1.5f / (float)sqrt((double)s->dim);
    if (!f) exit(2);
    rs = seed;
    put_header(f, s, q);
    put_tensor(f, 1, s->vocab, s->dim, q, 1.0f);
    for (i = 0; i < s->layers * s->dim; i++) fwrite(&one, 4, 1, f);
    put_tensor(f, s->layers, s->dim, s->dim, q, a);
    put_tensor(f, s->layers, kvd, s->dim, q, a);
    put_tensor(f, s->layers, kvd, s->dim, q, a);
    put_tensor(f, s->layers, s->dim, s->dim, q, a);
    for (i = 0; i < s->layers * s->dim; i++) fwrite(&one, 4, 1, f);
    put_tensor(f, s->layers, s->hidden, s->dim, q, a);
    put_tensor(f, s->layers, s->dim, s->hidden, q, a);
    put_tensor(f, s->layers, s->hidden, s->dim, q, a);
    for (i = 0; i < s->dim; i++) fwrite(&one, 4, 1, f);
    if (!s->shared) put_tensor(f, 1, s->vocab, s->dim, q, a);
    fclose(f);
}

/* ---- the kernel --------------------------------------------------------- */
static void test_kernel(void)
{
    static signed char w[4 * 320], q[320];
    static unsigned char a[320];
    int n, r, j, t[4], ok = 1;
    for (n = 1; n <= 301; n++) {
        for (j = 0; j < 4 * n; j++) w[j] = (signed char)((int)(rnd() % 255) - 127);
        for (j = 0; j < n; j++) {
            /* the last lengths use the extremes, where a 16-bit step could saturate */
            q[j] = (signed char)(n > 290 ? (j & 1 ? 127 : -127) : (int)(rnd() % 255) - 127);
            if (n > 290) for (r = 0; r < 4; r++) w[r*n+j] = (signed char)(r & 1 ? 127 : -127);
            a[j] = (unsigned char)(q[j] < 0 ? -q[j] : q[j]);
        }
        nerve_i__dot4(w, q, a, n, t);
        for (r = 0; r < 4; r++) {
            int v = 0;
            for (j = 0; j < n; j++) v += (int)w[r*n+j] * (int)q[j];
            if (v != t[r]) ok = 0;
        }
    }
    check(ok, "integer kernel equals the naive loop at every length 1..301");
    {
        double worst = 0.0; float x;
        for (x = -86.0f; x < 86.0f; x += 0.0137f) {
            double e = fabs((double)nerve_i__exp(x) / exp((double)x) - 1.0);
            if (e > worst) worst = e;
        }
        check(worst < 1e-6, "fast exp is within 1e-6 of libm");
    }
}

/* ---- batches ------------------------------------------------------------ */
static void test_batch(const char *path, const shape *s, const char *what)
{
    nerve_transformer a, b;
    int tok[40], i, n, pos, same = 1, hidden = 1;
    size_t row = (size_t)s->vocab * sizeof(float);
    float *ref = (float *)malloc(40 * row);
    if (!ref || nerve_infer_load(&a, path) || nerve_infer_load(&b, path)) { check(0, what); free(ref); return; }
    for (i = 0; i < 40; i++) tok[i] = (int)(rnd() % (unsigned)s->vocab);
    for (i = 0; i < 40; i++) memcpy((char *)ref + i * row, nerve_infer_forward(&a, tok[i], i), row);
    for (pos = 0, n = 1; pos < 40; pos += n, n = n % NERVE_INFER_MAX_BATCH + 1) {
        float *lo;
        if (pos + n > 40) n = 40 - pos;
        lo = nerve_infer_forward_batch(&b, tok + pos, n, pos);
        if (!lo || memcmp(lo, (char *)ref + pos * row, n * row)) same = 0;
    }
    if (memcmp(nerve_infer_hidden(&a), nerve_infer_hidden(&b), (size_t)s->dim * sizeof(float))) hidden = 0;
    check(same, what);
    check(hidden, "a batch leaves the hidden state of its last token");

    check(nerve_infer_prefill(&b, tok, 39, 0) == 0 &&
          !memcmp(nerve_infer_forward(&b, tok[39], 39), (char *)ref + 39 * row, row),
          "prefill leaves the same cache as separate steps");
    nerve_infer_free(&a); nerve_infer_free(&b); free(ref);
}

/* ---- drafting ----------------------------------------------------------- */
static int stop_after;
static int stopper(int prev, int tok, void *u) { (void)prev; (void)tok; (void)u; return --stop_after <= 0; }

static void test_draft(const char *big, const char *small, const shape *s)
{
    nerve_transformer m, twin, d;
    nerve_draft_stats st;
    int ref[130], out[130], trial, k, mode, same = 1, honest = 1, longest = 0, nref, n;
    if (nerve_infer_load(&m, big) || nerve_infer_load(&twin, big) || nerve_infer_load(&d, small)) {
        check(0, "load draft models"); return;
    }
    for (trial = 0; trial < 12; trial++) {
        int p = 1 + trial % 5, i;
        for (i = 0; i < p; i++) ref[i] = 3 + (int)(rnd() % (unsigned)(s->vocab - 3));
        nref = nerve_infer_greedy(&m, NULL, memcpy(out, ref, sizeof ref), p, 100, 0, NULL, NULL, &st);
        if (st.passes != nref - p) honest = 0;
        if (nref > longest) longest = nref;
        for (mode = 0; mode < 3; mode++) for (k = 1; k <= 7; k += 2) {
            int got[130];
            memcpy(got, ref, sizeof ref);
            n = nerve_infer_greedy(&m, mode == 0 ? NULL : mode == 1 ? &d : &twin,
                                   got, p, 100, k, NULL, NULL, &st);
            if (n != nref || memcmp(got, out, (size_t)n * sizeof(int))) same = 0;
            if (st.tokens != n - p || st.accepted > st.drafted) honest = 0;
            /* a perfect draft must be accepted in full, bar the final stop token */
            if (mode == 2 && st.accepted < st.drafted - k) honest = 0;
        }
    }
    check(same, "drafted output is identical for every draft and every length");
    check(honest, "draft statistics add up, and a perfect draft is accepted");
    check(longest > 40, "the drafting test exercised long sequences");

    ref[0] = 5;
    n = nerve_infer_greedy(&m, &twin, ref, 1, 1000, 7, NULL, NULL, &st);
    check(n >= 1 && n <= s->len + 1, "decoding stops at the end of the context");
    ref[0] = 5; stop_after = 3;
    n = nerve_infer_greedy(&m, &twin, ref, 1, 100, 7, stopper, NULL, &st);
    check(n <= 4, "the callback can stop decoding mid-draft");

    check(!nerve_infer_forward(&m, s->vocab, 0) && !nerve_infer_forward(&m, -1, 0),
          "tokens outside the vocabulary are refused");
    check(!nerve_infer_forward(&m, 1, s->len) && !nerve_infer_forward(&m, 1, -1),
          "positions outside the context are refused");
    check(!nerve_infer_forward_batch(&m, ref, NERVE_INFER_MAX_BATCH + 1, 0), "oversized batches are refused");
    nerve_infer_free(&m); nerve_infer_free(&twin); nerve_infer_free(&d);
}

/* ---- int8 against float ------------------------------------------------- */
static void test_quantised(const char *ff, const char *fq, const shape *s)
{
    nerve_transformer a, b; int i, j; double xy = 0, xx = 0, yy = 0;
    if (nerve_infer_load(&a, ff) || nerve_infer_load(&b, fq)) { check(0, "load pair"); return; }
    for (i = 0; i < 20; i++) {
        int t = (int)(rnd() % (unsigned)s->vocab);
        float *x = nerve_infer_forward(&a, t, i), *y = nerve_infer_forward(&b, t, i);
        for (j = 0; j < s->vocab; j++) { xy += x[j]*y[j]; xx += x[j]*x[j]; yy += y[j]*y[j]; }
    }
    check(xy / sqrt(xx * yy) > 0.995, "int8 logits track the float model (cosine > 0.995)");
    nerve_infer_free(&a); nerve_infer_free(&b);
}

/* ---- damaged files ------------------------------------------------------ */
static void test_damage(const char *path)
{
    static const int cuts[] = { 0, 3, 20, 63, 64, 500 };
    nerve_transformer t; FILE *f = fopen(path, "rb"); char *buf; long n; int i, ok = 1;
    if (!f) { check(0, "open model"); return; }
    fseek(f, 0, SEEK_END); n = ftell(f); rewind(f);
    buf = (char *)malloc((size_t)n);
    if (!buf || fread(buf, 1, (size_t)n, f) != (size_t)n) exit(2);
    fclose(f);
    for (i = 0; i < 7; i++) {
        long keep = i < 6 ? cuts[i] : n - 1;
        f = fopen("t_bad.nrv", "wb"); fwrite(buf, 1, (size_t)keep, f); fclose(f);
        if (nerve_infer_load(&t, "t_bad.nrv") == 0) { ok = 0; nerve_infer_free(&t); }
    }
    check(ok, "truncated models are refused");
    ok = 1;
    for (i = 8; i < 36; i += 4) {                       /* each header field, zero then huge */
        int bad, j;
        for (j = 0; j < 2; j++) {
            char save[4]; bad = j ? 0x7FFFFFFF : 0;
            memcpy(save, buf + i, 4); memcpy(buf + i, &bad, 4);
            f = fopen("t_bad.nrv", "wb"); fwrite(buf, 1, (size_t)n, f); fclose(f);
            if (nerve_infer_load(&t, "t_bad.nrv") == 0) { ok = 0; nerve_infer_free(&t); }
            memcpy(buf + i, save, 4);
        }
    }
    check(ok, "nonsense headers are refused");
    check(nerve_infer_load(&t, "no-such-file.nrv") != 0, "a missing file is an error");
    free(buf); remove("t_bad.nrv");
}

/* ---- tokenizer ---------------------------------------------------------- */
static void test_tokenizer(void)
{
    static const char *extra[] = { " ", "a", "b", "c", "ab", "abc", " a", " ab", "a", "\xC3\xBC" };
    nerve_tokenizer tk; FILE *f = fopen("t_tok.tok", "wb");
    int i, n, ids[64], v = 1, voc = 259 + 10, maxlen = 8; char out[128];
    if (!f) { check(0, "write vocab"); return; }
    fwrite("NTK1", 1, 4, f); fwrite(&v, 4, 1, f); fwrite(&voc, 4, 1, f); fwrite(&maxlen, 4, 1, f);
    for (i = 0; i < voc; i++) {
        char s[16]; int len; float score = i < 259 ? 0.0f : (float)(i == 264 ? 9 : i == 263 ? 8 : -i);
        if (i == 0) strcpy(s, "<unk>"); else if (i == 1) strcpy(s, "<s>"); else if (i == 2) strcpy(s, "</s>");
        else if (i < 259) sprintf(s, "<0x%02X>", i - 3); else strcpy(s, extra[i - 259]);
        len = (int)strlen(s);
        fwrite(&score, 4, 1, f); fwrite(&len, 4, 1, f); fwrite(s, 1, (size_t)len, f);
    }
    fclose(f);
    check(nerve_tokenizer_load(&tk, "t_tok.tok") == 0, "vocabulary loads");
    v = 1;
    for (i = 0; i < voc; i++) {
        int j = 0; while (strcmp(tk.vocab[j], tk.vocab[i])) j++;
        if (nerve_i__lookup(&tk, tk.vocab[i]) != j) v = 0;
    }
    check(v && nerve_i__lookup(&tk, "zzz") == -1, "binary search agrees with a linear scan, duplicates included");
    n = nerve_tokenizer_encode(&tk, "abc \xC3\xBC?b", 1, 0, ids);
    out[0] = 0;
    for (i = 1; i < n; i++) strcat(out, nerve_tokenizer_decode(&tk, ids[i-1], ids[i]));
    check(!strcmp(out, "abc \xC3\xBC?b"), "encode then decode returns the text, unknown bytes included");
    check(n > 2 && n < 9, "merges happen");
    check(nerve_tokenizer_decode(&tk, 0, voc)[0] == 0, "decoding an unknown id is harmless");
    nerve_tokenizer_free(&tk);
    f = fopen("t_tok.tok", "wb"); fwrite("NTK1\1\0\0\0\5\0\0\0", 1, 12, f); fclose(f);
    check(nerve_tokenizer_load(&tk, "t_tok.tok") != 0, "a truncated vocabulary is refused");
    remove("t_tok.tok");
}

int main(void)
{
    static const shape A = { 48, 100, 3, 6, 2, 97, 64, 1 };    /* grouped-query, tied   */
    static const shape B = { 32, 70, 2, 4, 4, 97, 128, 0 };    /* separate classifier   */
    printf("Nerve - inference test suite\n");
    write_model("t_af.nrv", &A, 0, 7); write_model("t_aq.nrv", &A, 1, 7);
    write_model("t_bf.nrv", &B, 0, 9); write_model("t_bq.nrv", &B, 1, 9);
    test_kernel();
    test_batch("t_af.nrv", &A, "batched logits are bit-identical (float, grouped-query)");
    test_batch("t_aq.nrv", &A, "batched logits are bit-identical (int8, grouped-query)");
    test_batch("t_bf.nrv", &B, "batched logits are bit-identical (float, untied)");
    test_batch("t_bq.nrv", &B, "batched logits are bit-identical (int8, untied)");
    test_draft("t_bq.nrv", "t_aq.nrv", &B);
    test_draft("t_bf.nrv", "t_af.nrv", &B);
    test_quantised("t_af.nrv", "t_aq.nrv", &A);
    test_quantised("t_bf.nrv", "t_bq.nrv", &B);
    test_damage("t_aq.nrv"); test_damage("t_bf.nrv");
    test_tokenizer();
    remove("t_af.nrv"); remove("t_aq.nrv"); remove("t_bf.nrv"); remove("t_bq.nrv");
    printf("\n  %d checks, %d failed\n\n", checks, failed);
    return failed != 0;
}
