/*
 * Copyright 2022-2026 Fatih Kucukkarakurt <fatihkucukkarakurt@gmail.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * nerve_infer.h — single-header Transformer INFERENCE for Nerve
 * ===========================================================================
 * Run a decoder-only Transformer and generate text from a single, dependency
 * -free C header you drop into any project. No build system, no Python, no
 * cloud, no per-token bill — the model runs where you run, and the weights are
 * yours.
 *
 * Architecture (all standard, published building blocks):
 *   - token embedding lookup
 *   - pre-norm blocks with RMSNorm           (Zhang & Sennrich, 2019)
 *   - rotary position embeddings (RoPE)       (Su et al., 2021)
 *   - causal multi-head self-attention        (Vaswani et al., 2017)
 *     with grouped/multi-query support and a KV cache
 *   - SwiGLU feed-forward                      (Shazeer, 2020)
 *   - tied or separate output classifier
 *   - temperature / top-p (nucleus) sampling
 *   - a SentencePiece-style BPE tokenizer
 *
 * Everything reads Nerve's OWN self-describing formats:
 *   model.nrv  — magic "NRV1", a 64-byte versioned header then float32 weights
 *   nerve.tok  — magic "NTK1", the BPE vocabulary
 * (Use the separate `convert` tool to import externally trained weights.)
 *
 *   #define NERVE_INFER_IMPLEMENTATION
 *   #include "nerve_infer.h"
 *
 * Speed comes from doing less, not from a bigger machine:
 *   - int8 products run as pure integer arithmetic, and give the same bits on
 *     every instruction set;
 *   - several tokens can share one pass over the weights (forward_batch);
 *   - greedy decoding can check a whole draft per pass (nerve_infer_greedy),
 *     producing exactly the tokens it would have produced one at a time.
 *
 * Build: cc -O3 -march=native app.c -lm      (add -fopenmp for threads)
 */
#ifndef NERVE_INFER_H
#define NERVE_INFER_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NERVE_NRV_MAGIC  "NRV1"
#define NERVE_NTK_MAGIC  "NTK1"
#define NERVE_NRV_HEADER 64        /* bytes before the weight blob */

/* Most tokens one forward pass can take. */
#ifndef NERVE_INFER_MAX_BATCH
#define NERVE_INFER_MAX_BATCH 8
#endif

/* ── Model configuration (read straight from the .nrv header) ────────────── */
typedef struct {
    int   dim;         /* transformer hidden width                            */
    int   hidden_dim;  /* FFN inner width                                     */
    int   n_layers;    /* number of transformer blocks                        */
    int   n_heads;     /* number of query heads                               */
    int   n_kv_heads;  /* number of key/value heads (< n_heads => grouped)    */
    int   vocab_size;  /* token vocabulary size                               */
    int   seq_len;     /* maximum context length                              */
    int   shared_cls;  /* 1 => output classifier reuses the embedding matrix  */
    int   quantized;   /* 1 => weights are int8 (per-row symmetric)           */
    float rope_theta;  /* RoPE base frequency (self-describing in the format) */
} nerve_config;

/* ── Pointers into the loaded weight blob ────────────────────────────────── */
typedef struct {
    float *token_embedding;  /* (vocab, dim)                                  */
    float *rms_att;          /* (layer, dim)                                  */
    float *rms_ffn;          /* (layer, dim)                                  */
    float *wq;               /* (layer, dim, n_heads    * head_size)          */
    float *wk;               /* (layer, dim, n_kv_heads * head_size)          */
    float *wv;               /* (layer, dim, n_kv_heads * head_size)          */
    float *wo;               /* (layer, n_heads * head_size, dim)             */
    float *w1, *w2, *w3;     /* SwiGLU feed-forward weights                   */
    float *rms_final;        /* (dim)                                         */
    float *wcls;             /* classifier (vocab, dim); may alias embedding  */

    /* int8 path — non-NULL only when config.quantized. Per-row symmetric:
     * each output row has one float scale, weights are signed 8-bit. The float
     * pointers above are NULL in this mode (and vice-versa). RMSNorm weights
     * stay float either way (tiny and precision-sensitive). */
    signed char *q_tok, *q_wq, *q_wk, *q_wv, *q_wo, *q_w1, *q_w2, *q_w3, *q_wcls;
    float       *s_tok, *s_wq, *s_wk, *s_wv, *s_wo, *s_w1, *s_w2, *s_w3, *s_wcls;
} nerve_weights;

/* ── Scratch buffers reused every forward step (B = NERVE_INFER_MAX_BATCH) ── */
typedef struct {
    float *x, *xb, *xb2;     /* residual stream + norm scratch (B, dim)       */
    float *hb, *hb2;         /* FFN scratch (B, hidden_dim)                   */
    float *q;                /* queries (B, dim)                              */
    float *att;              /* attention scores (B, n_heads, seq_len)        */
    float *logits;           /* output logits (B, vocab)                      */
    float *key_cache;        /* (layer, seq_len, kv_dim)                      */
    float *value_cache;      /* (layer, seq_len, kv_dim)                      */
    float *rope_cos, *rope_sin;  /* rotation table (seq_len, head_size / 2)   */
    signed char   *xq;       /* int8 copy of a product's inputs               */
    unsigned char *xa;       /* its magnitudes                                */
    int    last;             /* row of x holding the newest hidden state      */
} nerve_runstate;

typedef struct {
    nerve_config   config;
    nerve_weights  weights;
    nerve_runstate state;
    float         *data;       /* the weight blob, owned                      */
    size_t         data_size;
} nerve_transformer;

/* ── Tokenizer (BPE) ─────────────────────────────────────────────────────── */
typedef struct {
    char         **vocab;
    float         *scores;
    int           *sorted;             /* token ids ordered by their text     */
    int            vocab_size;
    unsigned int   max_token_length;
    unsigned char  byte_pieces[512];   /* raw single-byte fallbacks           */
} nerve_tokenizer;

/* ── Sampler ─────────────────────────────────────────────────────────────── */
typedef struct {
    int                vocab_size;
    float              temperature;   /* 0 => greedy argmax                    */
    float              topp;          /* nucleus threshold (>=1 => off)        */
    unsigned long long rng_state;     /* xorshift state                        */
    void              *probindex;     /* scratch for top-p                     */
} nerve_sampler;

/* Returns 0 on success, non-zero on failure. */
int  nerve_infer_load(nerve_transformer *t, const char *model_path);
void nerve_infer_free(nerve_transformer *t);

int  nerve_tokenizer_load(nerve_tokenizer *tk, const char *path);
void nerve_tokenizer_free(nerve_tokenizer *tk);

void nerve_sampler_init(nerve_sampler *s, int vocab_size,
                        float temperature, float topp, unsigned long long seed);
void nerve_sampler_free(nerve_sampler *s);

/* Run one forward step for `token` at position `pos`; returns logits (vocab),
 * or NULL if the token or the position is out of range. */
float *nerve_infer_forward(nerve_transformer *t, int token, int pos);

/* The same for n <= NERVE_INFER_MAX_BATCH consecutive tokens starting at `pos`,
 * in one pass over the weights. Returns n rows of logits (n, vocab), identical
 * to those of n separate calls. */
float *nerve_infer_forward_batch(nerve_transformer *t, const int *tokens, int n, int pos);

/* Feed any number of tokens without computing logits. 0 on success. */
int nerve_infer_prefill(nerve_transformer *t, const int *tokens, int n, int pos);

/* What drafting saved. passes < tokens is the whole point. */
typedef struct {
    int tokens;     /* tokens produced                                       */
    int passes;     /* passes of the full model                              */
    int drafted;    /* tokens proposed by the draft                          */
    int accepted;   /* proposals the full model agreed with                  */
} nerve_draft_stats;

/* Greedy decoding. tokens[0..n) holds the prompt; tokens are appended until
 * max_len are present or the model emits BOS/EOS (which is stored, but not
 * passed to on_token). Returns the new length, or -1 on error.
 *
 * With k > 0, up to k tokens are guessed first and the model verifies them all
 * in a single pass, keeping the prefix it agrees with (Leviathan et al., 2023).
 * The output is the same for every k and every draft: a bad draft can only cost
 * time. `draft` is a smaller model with the same vocabulary; pass NULL to draft
 * by copying from earlier text, which needs no second model.
 * on_token may be NULL; return non-zero from it to stop. stats may be NULL. */
int nerve_infer_greedy(nerve_transformer *t, nerve_transformer *draft,
                       int *tokens, int n, int max_len, int k,
                       int (*on_token)(int prev, int token, void *user), void *user,
                       nerve_draft_stats *stats);

/* The final hidden state (dim floats) from the most recent forward step — the
 * model's learned representation, used as a frozen feature for on-device
 * learning (train a small head on top without touching the base). */
float *nerve_infer_hidden(nerve_transformer *t);

/* Text of `token` given the token before it. Valid until the tokenizer is freed. */
const char *nerve_tokenizer_decode(nerve_tokenizer *tk, int prev, int token);

/* Public tokenizer access: encode `text` into `tokens`, returns token count. */
int nerve_tokenizer_encode(nerve_tokenizer *tk, const char *text,
                           int bos, int eos, int *tokens);
/* (`tokens` needs room for strlen(text) + 3 entries; -1 if out of memory) */

/* High level: tokenize `prompt`, then autoregressively generate up to `steps`
 * tokens, calling `on_piece(piece, user)` for each decoded text fragment. If
 * `on_piece` is NULL the pieces are written to stdout. */
void nerve_generate(nerve_transformer *t, nerve_tokenizer *tk, nerve_sampler *s,
                    const char *prompt, int steps,
                    void (*on_piece)(const char *piece, void *user), void *user);

#ifdef __cplusplus
}
#endif
#endif /* NERVE_INFER_H */

/* ========================================================================= */
#ifdef NERVE_INFER_IMPLEMENTATION
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

/* `restrict` is C99+; fall back cleanly so the core still builds as ANSI C89.
 * (gcc/clang also accept __restrict__ in C89 mode.) */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
#  define NERVE_RESTRICT restrict
#elif defined(__GNUC__)
#  define NERVE_RESTRICT __restrict__
#else
#  define NERVE_RESTRICT
#endif

/* Optional multithreading: enabled only when the program is compiled with
 * -fopenmp. Without it these pragmas are ignored and the core stays pure,
 * single-threaded ANSI C with zero mandatory dependencies. */
#if defined(__AVX2__)
#  include <immintrin.h>
#endif

/* ── Math kernels ────────────────────────────────────────────────────────── */

/* Dot product in 8-lane blocks. Float addition is not associative, so a plain
 * reduction loop only vectorises under -ffast-math, and relying on the compiler
 * to spot hand-unrolled accumulators does not work either (GCC 16 leaves them
 * scalar). GCC/Clang vector extensions say what is meant on any target, with or
 * without SIMD hardware; other compilers take the scalar path. */
#if defined(__GNUC__)
typedef float nerve_i__v8 __attribute__((vector_size(32), aligned(4), may_alias));
#endif

static float nerve_i__dot(const float *a, const float *b, int n)
{
    float s = 0.0f;
    int   j = 0;
#if defined(__GNUC__)
    nerve_i__v8 u = {0}, v = {0};
    for (; j + 16 <= n; j += 16) {
        u += *(const nerve_i__v8 *)(a + j)     * *(const nerve_i__v8 *)(b + j);
        v += *(const nerve_i__v8 *)(a + j + 8) * *(const nerve_i__v8 *)(b + j + 8);
    }
    u += v;
    s = ((u[0] + u[1]) + (u[2] + u[3])) + ((u[4] + u[5]) + (u[6] + u[7]));
#endif
    for (; j < n; j++) s += a[j] * b[j];
    return s;
}

/* exp() for the inner loops: range reduction plus a degree-6 polynomial, about
 * 1e-7 relative error, branch-free so it vectorises. */
static float nerve_i__exp(float x)
{
    union { int i; float f; } u;
    float n, r, p;
    int   k;
    x = x < -87.0f ? -87.0f : x;
    x = x >  87.0f ?  87.0f : x;
    n = x * 1.44269504f;
    k = (int)(n + (n < 0.0f ? -0.5f : 0.5f));
    n = (float)k;
    r = (x - n * 0.693359375f) + n * 2.12194440e-4f;
    p = 1.0f + r * (1.0f + r * (0.5f + r * (0.166666667f + r * (0.0416666667f +
        r * (0.00833333333f + r * 0.00138888889f)))));
    u.i = (k + 127) << 23;
    return p * u.f;
}

/* RMSNorm: scale each element by the inverse root-mean-square of the row,
 * then by a learned per-element weight. */
static void nerve_i__rmsnorm(float *o, const float *x, const float *w, int n)
{
    int   j;
    float ss = nerve_i__dot(x, x, n);
    ss = 1.0f / (float)sqrt((double)(ss / (float)n) + 1e-5);
    for (j = 0; j < n; j++) o[j] = w[j] * (ss * x[j]);
}

/* Numerically stable softmax over the first n elements, in place. */
static void nerve_i__softmax(float *x, int n)
{
    int   i;
    float maxv = x[0], sum = 0.0f;
    for (i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
    for (i = 0; i < n; i++) x[i] = nerve_i__exp(x[i] - maxv);
    for (i = 0; i < n; i++) sum += x[i];
    sum = 1.0f / sum;
    for (i = 0; i < n; i++) x[i] *= sum;
}

/* `restrict` is C99+; fall back cleanly elsewhere. */
#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 199901L
#  define NERVE_RESTRICT restrict
#elif defined(__GNUC__)
#  define NERVE_RESTRICT __restrict__
#else
#  define NERVE_RESTRICT
#endif

/* Threads are worth waking only for products of at least this many MACs. */
#define NERVE_I__PAR_MIN 60000L

/* Every matrix product below takes a block of B input vectors and visits each
 * weight row once for all of them. On a CPU the weights, not the arithmetic,
 * are what has to travel, so B vectors cost much less than B separate calls.
 * Vector b starts at x + b*xs; its result starts at out + b*os. */
static void nerve_i__matmul(float *NERVE_RESTRICT out, int os,
                            const float *NERVE_RESTRICT x, int xs,
                            const float *NERVE_RESTRICT w, int n, int d, int B)
{
    int i;
#if defined(_OPENMP)
#   pragma omp parallel for schedule(static) if ((long)n * d * B > NERVE_I__PAR_MIN)
#endif
    for (i = 0; i < d; i++) {
        int b;
        for (b = 0; b < B; b++)
            out[(size_t)b * os + i] =
                nerve_i__dot(w + (size_t)i * n, x + (size_t)b * xs, n);
    }
}

/* Integer dot products of four consecutive weight rows with one vector. Both
 * versions compute exactly the same integers: integer addition is associative,
 * so instruction set and vector width cannot change the result. `a` is |q|,
 * needed because the x86 instruction multiplies unsigned by signed bytes; with
 * both factors in [-127,127] its 16-bit intermediate cannot saturate. */
static void nerve_i__dot4(const signed char *w, const signed char *q,
                          const unsigned char *a, int n, int t[4])
{
    int r, j0 = 0;
#if defined(__AVX2__)
    __m256i s[4];
    for (r = 0; r < 4; r++) s[r] = _mm256_setzero_si256();
    for (; j0 + 32 <= n; j0 += 32) {
        __m256i A = _mm256_loadu_si256((const __m256i *)(const void *)(a + j0));
        __m256i Q = _mm256_loadu_si256((const __m256i *)(const void *)(q + j0));
        for (r = 0; r < 4; r++) {
            __m256i W = _mm256_loadu_si256(
                (const __m256i *)(const void *)(w + (size_t)r * n + j0));
            W = _mm256_sign_epi8(W, Q);
#  if defined(__AVXVNNI__)
            s[r] = _mm256_dpbusd_avx_epi32(s[r], A, W);
#  else
            s[r] = _mm256_add_epi32(s[r], _mm256_madd_epi16(
                       _mm256_maddubs_epi16(A, W), _mm256_set1_epi16(1)));
#  endif
        }
    }
    for (r = 0; r < 4; r++) {
        __m128i h = _mm_add_epi32(_mm256_castsi256_si128(s[r]),
                                  _mm256_extracti128_si256(s[r], 1));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4E));
        h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xB1));
        t[r] = _mm_cvtsi128_si32(h);
    }
#else
    (void)a;
    for (r = 0; r < 4; r++) t[r] = 0;
#endif
    for (r = 0; r < 4; r++) {
        const signed char *row = w + (size_t)r * n;
        int j, v = 0;
        for (j = j0; j < n; j++) v += (int)row[j] * (int)q[j];
        t[r] += v;
    }
}

/* Quantised product. Weights are int8 with one scale per output row; each input
 * vector is quantised to int8 on entry with one scale of its own, so the inner
 * loop is pure integer arithmetic. xq/xa are caller scratch of B*n bytes. */
static void nerve_i__qmatmul(float *NERVE_RESTRICT out, int os,
                             const float *NERVE_RESTRICT x, int xs,
                             const signed char *NERVE_RESTRICT q,
                             const float *NERVE_RESTRICT scale,
                             int n, int d, int B,
                             signed char *xq, unsigned char *xa)
{
    float sc[NERVE_INFER_MAX_BATCH];
    int   b, i, j;
    for (b = 0; b < B; b++) {
        const float *v = x + (size_t)b * xs;
        signed char *vq = xq + (size_t)b * n;
        unsigned char *va = xa + (size_t)b * n;
        float m = 1e-9f, inv;
        for (j = 0; j < n; j++) {
            float t = v[j] < 0.0f ? -v[j] : v[j];
            m = t > m ? t : m;
        }
        sc[b] = m / 127.0f;
        inv   = 127.0f / m;
        for (j = 0; j < n; j++) {
            float t = v[j] * inv;
            int   k = (int)(t + (t < 0.0f ? -0.5f : 0.5f));
            vq[j] = (signed char)k;
            va[j] = (unsigned char)(k < 0 ? -k : k);
        }
    }
#if defined(_OPENMP)
#   pragma omp parallel for schedule(static) private(b, j) if ((long)n * d * B > NERVE_I__PAR_MIN)
#endif
    for (i = 0; i < d; i += 4) {
        const signed char *w = q + (size_t)i * n;
        int t[4], r;
        for (b = 0; b < B; b++) {
            const signed char *vq = xq + (size_t)b * n;
            float *o = out + (size_t)b * os + i;
            if (i + 4 <= d) {
                nerve_i__dot4(w, vq, xa + (size_t)b * n, n, t);
                for (r = 0; r < 4; r++) o[r] = (float)t[r] * sc[b] * scale[i + r];
            } else {
                for (r = 0; r < d - i; r++) {
                    int v = 0;
                    for (j = 0; j < n; j++) v += (int)w[(size_t)r * n + j] * (int)vq[j];
                    o[r] = (float)v * sc[b] * scale[i + r];
                }
            }
        }
    }
}

/* Pick the right kernel: int8 when a quantised weight is supplied, float
 * otherwise. Lets the forward pass stay written once for both models. */
static void nerve_i__mm(nerve_runstate *s, float *out, int os,
                        const float *x, int xs,
                        const float *wf, const signed char *wq, const float *ws,
                        size_t layer, int n, int d, int B)
{
    size_t off = layer * (size_t)n * (size_t)d;
    if (wq) nerve_i__qmatmul(out, os, x, xs, wq + off, ws + layer * (size_t)d,
                             n, d, B, s->xq, s->xa);
    else    nerve_i__matmul(out, os, x, xs, wf + off, n, d, B);
}

/* ── Loading the native .nrv model ───────────────────────────────────────── */
static int nerve_i__read_i32(FILE *f, int *v) { return fread(v, sizeof(int), 1, f) == 1; }

/* Both mappers lay pointers over the blob and return the number of bytes the
 * configuration requires, so the loader can reject a file that is too short. */
static size_t nerve_i__map_weights(nerve_weights *w, const nerve_config *p, float *base)
{
    size_t L = p->n_layers, dim = p->dim, hid = p->hidden_dim, voc = p->vocab_size;
    size_t kvd = (size_t)p->n_kv_heads * (dim / p->n_heads);
    float *ptr = base;
    memset(w, 0, sizeof *w);
    w->token_embedding = ptr; ptr += voc * dim;
    w->rms_att = ptr;         ptr += L * dim;
    w->wq = ptr;              ptr += L * dim * dim;
    w->wk = ptr;              ptr += L * dim * kvd;
    w->wv = ptr;              ptr += L * dim * kvd;
    w->wo = ptr;              ptr += L * dim * dim;
    w->rms_ffn = ptr;         ptr += L * dim;
    w->w1 = ptr;              ptr += L * dim * hid;
    w->w2 = ptr;              ptr += L * hid * dim;
    w->w3 = ptr;              ptr += L * dim * hid;
    w->rms_final = ptr;       ptr += dim;
    if (p->shared_cls) w->wcls = w->token_embedding;
    else             { w->wcls = ptr; ptr += voc * dim; }
    return (size_t)(ptr - base) * sizeof(float);
}

/* int8 model layout. Each quantized tensor is stored as R float scales (one
 * per output row) followed by R*C signed bytes. RMSNorm vectors stay float. */
static size_t nerve_i__map_weights_q(nerve_weights *w, const nerve_config *p, void *base)
{
    int  hs  = p->dim / p->n_heads;
    size_t L   = p->n_layers, dim = p->dim, hid = p->hidden_dim, voc = p->vocab_size;
    size_t kvd = (size_t)p->n_kv_heads * hs;
    char *c    = (char *)base;
    memset(w, 0, sizeof *w);

    w->s_tok = (float *)c; c += voc * sizeof(float);
    w->q_tok = (signed char *)c; c += voc * dim;
    w->rms_att = (float *)c; c += L * dim * sizeof(float);
    w->s_wq = (float *)c; c += L * dim * sizeof(float);  w->q_wq = (signed char *)c; c += L * dim * dim;
    w->s_wk = (float *)c; c += L * kvd * sizeof(float);  w->q_wk = (signed char *)c; c += L * kvd * dim;
    w->s_wv = (float *)c; c += L * kvd * sizeof(float);  w->q_wv = (signed char *)c; c += L * kvd * dim;
    w->s_wo = (float *)c; c += L * dim * sizeof(float);  w->q_wo = (signed char *)c; c += L * dim * dim;
    w->rms_ffn = (float *)c; c += L * dim * sizeof(float);
    w->s_w1 = (float *)c; c += L * hid * sizeof(float);  w->q_w1 = (signed char *)c; c += L * hid * dim;
    w->s_w2 = (float *)c; c += L * dim * sizeof(float);  w->q_w2 = (signed char *)c; c += L * dim * hid;
    w->s_w3 = (float *)c; c += L * hid * sizeof(float);  w->q_w3 = (signed char *)c; c += L * hid * dim;
    w->rms_final = (float *)c; c += dim * sizeof(float);
    if (p->shared_cls) { w->q_wcls = w->q_tok; w->s_wcls = w->s_tok; }
    else { w->s_wcls = (float *)c; c += voc * sizeof(float); w->q_wcls = (signed char *)c; c += voc * dim; }
    return (size_t)(c - (char *)base);
}

static void nerve_i__free_state(nerve_runstate *s)
{
    free(s->x); free(s->xb); free(s->xb2); free(s->hb); free(s->hb2);
    free(s->q); free(s->att); free(s->logits);
    free(s->key_cache); free(s->value_cache);
    free(s->rope_cos); free(s->rope_sin); free(s->xq); free(s->xa);
    memset(s, 0, sizeof *s);
}

static int nerve_i__alloc_state(nerve_runstate *s, const nerve_config *p)
{
    size_t B = NERVE_INFER_MAX_BATCH, dim = p->dim, hid = p->hidden_dim;
    size_t hs = dim / p->n_heads, half = hs / 2, len = p->seq_len;
    size_t cache = (size_t)p->n_layers * len * hs * p->n_kv_heads;
    size_t widest = dim > hid ? dim : hid, i, j;
    memset(s, 0, sizeof *s);
    s->x      = (float *)calloc(B * dim, sizeof(float));
    s->xb     = (float *)calloc(B * dim, sizeof(float));
    s->xb2    = (float *)calloc(B * dim, sizeof(float));
    s->hb     = (float *)calloc(B * hid, sizeof(float));
    s->hb2    = (float *)calloc(B * hid, sizeof(float));
    s->q      = (float *)calloc(B * dim, sizeof(float));
    s->att    = (float *)calloc(B * p->n_heads * len, sizeof(float));
    s->logits = (float *)calloc(B * p->vocab_size, sizeof(float));
    s->key_cache   = (float *)calloc(cache, sizeof(float));
    s->value_cache = (float *)calloc(cache, sizeof(float));
    s->rope_cos    = (float *)calloc(len * half, sizeof(float));
    s->rope_sin    = (float *)calloc(len * half, sizeof(float));
    s->xq     = (signed char *)calloc(B, widest);
    s->xa     = (unsigned char *)calloc(B, widest);
    if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q || !s->att ||
        !s->logits || !s->key_cache || !s->value_cache || !s->rope_cos ||
        !s->rope_sin || !s->xq || !s->xa) {
        nerve_i__free_state(s);
        return -8;
    }
    /* the rotation angles depend only on position, so compute them once */
    for (j = 0; j < half; j++) {
        float freq = 1.0f / (float)pow((double)p->rope_theta, (double)(2 * j) / (double)hs);
        for (i = 0; i < len; i++) {
            float ang = (float)i * freq;
            s->rope_cos[i * half + j] = (float)cos((double)ang);
            s->rope_sin[i * half + j] = (float)sin((double)ang);
        }
    }
    return 0;
}

/* A header is only trusted once its shape makes sense. */
static int nerve_i__config_ok(const nerve_config *p)
{
    const int big = 1 << 20;
    return p->dim > 0 && p->dim < big && p->hidden_dim > 0 && p->hidden_dim < big &&
           p->n_layers > 0 && p->n_layers < 4096 && p->n_heads > 0 &&
           p->n_kv_heads > 0 && p->n_kv_heads <= p->n_heads &&
           p->n_heads % p->n_kv_heads == 0 && p->dim % p->n_heads == 0 &&
           (p->dim / p->n_heads) % 2 == 0 && p->vocab_size > 0 &&
           p->vocab_size < 16 * big && p->seq_len > 0 && p->seq_len < 16 * big &&
           p->rope_theta > 0.0f;
}

int nerve_infer_load(nerve_transformer *t, const char *path)
{
    FILE *f = fopen(path, "rb");
    char  magic[4];
    int   version, flags;
    long  blob_bytes;
    size_t need;
    nerve_config *p = &t->config;
    memset(t, 0, sizeof *t);
    if (!f) return -1;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, NERVE_NRV_MAGIC, 4) != 0) { fclose(f); return -2; }
    if (!nerve_i__read_i32(f, &version)) { fclose(f); return -3; }
    if (!nerve_i__read_i32(f, &p->dim)        || !nerve_i__read_i32(f, &p->hidden_dim) ||
        !nerve_i__read_i32(f, &p->n_layers)   || !nerve_i__read_i32(f, &p->n_heads)    ||
        !nerve_i__read_i32(f, &p->n_kv_heads) || !nerve_i__read_i32(f, &p->vocab_size) ||
        !nerve_i__read_i32(f, &p->seq_len)    || !nerve_i__read_i32(f, &flags)) { fclose(f); return -4; }
    if (fread(&p->rope_theta, sizeof(float), 1, f) != 1) { fclose(f); return -5; }
    p->shared_cls = flags & 1;
    p->quantized  = (flags >> 1) & 1;
    if (!nerve_i__config_ok(p)) { fclose(f); return -9; }

    /* the weight blob starts at a fixed 64-byte offset */
    fseek(f, 0, SEEK_END);
    blob_bytes = ftell(f) - NERVE_NRV_HEADER;
    fseek(f, NERVE_NRV_HEADER, SEEK_SET);
    if (blob_bytes <= 0) { fclose(f); return -7; }
    t->data_size = (size_t)blob_bytes;
    t->data = (float *)malloc((size_t)blob_bytes);
    if (!t->data) { fclose(f); return -6; }
    if (fread(t->data, 1, (size_t)blob_bytes, f) != (size_t)blob_bytes) { fclose(f); free(t->data); t->data = NULL; return -7; }
    fclose(f);

    need = p->quantized ? nerve_i__map_weights_q(&t->weights, p, t->data)
                        : nerve_i__map_weights(&t->weights, p, t->data);
    if (need > t->data_size || nerve_i__alloc_state(&t->state, p) != 0) {
        int rc = need > t->data_size ? -7 : -8;
        free(t->data); t->data = NULL;
        return rc;
    }
    return 0;
}

void nerve_infer_free(nerve_transformer *t)
{
    nerve_i__free_state(&t->state);
    free(t->data);
    memset(t, 0, sizeof *t);
}

/* ── The forward pass: n consecutive tokens at positions pos..pos+n-1 ─────── */
static int nerve_i__forward(nerve_transformer *t, const int *tokens, int n,
                            int pos, int want_logits)
{
    nerve_config   *p = &t->config;
    nerve_weights  *w = &t->weights;
    nerve_runstate *s = &t->state;
    int   dim    = p->dim, hidden = p->hidden_dim, heads = p->n_heads;
    int   hs     = dim / heads, half = hs / 2;
    int   kv_dim = hs * p->n_kv_heads;
    int   kv_mul = heads / p->n_kv_heads;       /* query heads per kv head */
    float scale  = 1.0f / (float)sqrt((double)hs);
    int   b, i, l, h;

    if (n < 1 || n > NERVE_INFER_MAX_BATCH || pos < 0 || pos + n > p->seq_len) return -1;
    for (b = 0; b < n; b++)
        if (tokens[b] < 0 || tokens[b] >= p->vocab_size) return -1;

    /* start the residual stream from each token's embedding row */
    for (b = 0; b < n; b++) {
        float *x = s->x + (size_t)b * dim;
        if (p->quantized) {
            const signed char *row = w->q_tok + (size_t)tokens[b] * dim;
            float sc = w->s_tok[tokens[b]];
            for (i = 0; i < dim; i++) x[i] = sc * (float)row[i];
        } else {
            memcpy(x, w->token_embedding + (size_t)tokens[b] * dim, (size_t)dim * sizeof(float));
        }
    }

    for (l = 0; l < p->n_layers; l++) {
        size_t L = (size_t)l;
        float *K = s->key_cache   + L * p->seq_len * kv_dim;
        float *V = s->value_cache + L * p->seq_len * kv_dim;

        /* --- attention --- */
        for (b = 0; b < n; b++)
            nerve_i__rmsnorm(s->xb + (size_t)b * dim, s->x + (size_t)b * dim,
                             w->rms_att + L * dim, dim);
        nerve_i__mm(s, s->q, dim, s->xb, dim, w->wq, w->q_wq, w->s_wq, L, dim, dim, n);
        nerve_i__mm(s, K + (size_t)pos * kv_dim, kv_dim, s->xb, dim,
                    w->wk, w->q_wk, w->s_wk, L, dim, kv_dim, n);
        nerve_i__mm(s, V + (size_t)pos * kv_dim, kv_dim, s->xb, dim,
                    w->wv, w->q_wv, w->s_wv, L, dim, kv_dim, n);

        /* RoPE: rotate each adjacent pair of every query and key head by an
         * angle that grows with position and shrinks with depth in the head. */
        for (b = 0; b < n; b++) {
            const float *c  = s->rope_cos + (size_t)(pos + b) * half;
            const float *sn = s->rope_sin + (size_t)(pos + b) * half;
            for (h = 0; h < heads + p->n_kv_heads; h++) {
                float *v = h < heads
                    ? s->q + (size_t)b * dim + h * hs
                    : K + (size_t)(pos + b) * kv_dim + (h - heads) * hs;
                for (i = 0; i < half; i++) {
                    float a = v[2*i], e = v[2*i + 1];
                    v[2*i]     = a * c[i] - e * sn[i];
                    v[2*i + 1] = a * sn[i] + e * c[i];
                }
            }
        }

        /* causal self-attention: token b sees positions 0..pos+b. The keys and
         * values of the whole block are already cached, so heads and tokens are
         * independent of one another. */
#if defined(_OPENMP)
#       pragma omp parallel for schedule(static) private(i) if ((long)n * dim * (pos + n) > NERVE_I__PAR_MIN)
#endif
        for (h = 0; h < n * heads; h++) {
            int    tb = h / heads, hh = h % heads, len = pos + tb + 1, tt;
            size_t kh = (size_t)(hh / kv_mul) * hs;
            const float *q = s->q + (size_t)tb * dim + (size_t)hh * hs;
            float *att = s->att + (size_t)h * p->seq_len;
            float *out = s->xb + (size_t)tb * dim + (size_t)hh * hs;
            for (tt = 0; tt < len; tt++)
                att[tt] = nerve_i__dot(q, K + (size_t)tt * kv_dim + kh, hs) * scale;
            nerve_i__softmax(att, len);
            for (i = 0; i < hs; i++) out[i] = 0.0f;
            for (tt = 0; tt < len; tt++) {
                const float *v = V + (size_t)tt * kv_dim + kh;
                float a = att[tt];
                for (i = 0; i < hs; i++) out[i] += a * v[i];
            }
        }
        nerve_i__mm(s, s->xb2, dim, s->xb, dim, w->wo, w->q_wo, w->s_wo, L, dim, dim, n);
        for (i = 0; i < n * dim; i++) s->x[i] += s->xb2[i];          /* residual */

        /* --- SwiGLU feed-forward:  w2( silu(w1 x) (*) w3 x ) --- */
        for (b = 0; b < n; b++)
            nerve_i__rmsnorm(s->xb + (size_t)b * dim, s->x + (size_t)b * dim,
                             w->rms_ffn + L * dim, dim);
        nerve_i__mm(s, s->hb,  hidden, s->xb, dim, w->w1, w->q_w1, w->s_w1, L, dim, hidden, n);
        nerve_i__mm(s, s->hb2, hidden, s->xb, dim, w->w3, w->q_w3, w->s_w3, L, dim, hidden, n);
        for (i = 0; i < n * hidden; i++) {
            float v = s->hb[i];
            s->hb[i] = v / (1.0f + nerve_i__exp(-v)) * s->hb2[i];
        }
        nerve_i__mm(s, s->xb, dim, s->hb, hidden, w->w2, w->q_w2, w->s_w2, L, hidden, dim, n);
        for (i = 0; i < n * dim; i++) s->x[i] += s->xb[i];           /* residual */
    }

    for (b = 0; b < n; b++)
        nerve_i__rmsnorm(s->x + (size_t)b * dim, s->x + (size_t)b * dim, w->rms_final, dim);
    s->last = n - 1;
    if (want_logits)
        nerve_i__mm(s, s->logits, p->vocab_size, s->x, dim,
                    w->wcls, w->q_wcls, w->s_wcls, 0, dim, p->vocab_size, n);
    return 0;
}

float *nerve_infer_forward(nerve_transformer *t, int token, int pos)
{
    return nerve_i__forward(t, &token, 1, pos, 1) == 0 ? t->state.logits : NULL;
}

float *nerve_infer_forward_batch(nerve_transformer *t, const int *tokens, int n, int pos)
{
    return nerve_i__forward(t, tokens, n, pos, 1) == 0 ? t->state.logits : NULL;
}

int nerve_infer_prefill(nerve_transformer *t, const int *tokens, int n, int pos)
{
    while (n > 0) {
        int m = n < NERVE_INFER_MAX_BATCH ? n : NERVE_INFER_MAX_BATCH;
        if (nerve_i__forward(t, tokens, m, pos, 0) != 0) return -1;
        tokens += m; pos += m; n -= m;
    }
    return 0;
}

float *nerve_infer_hidden(nerve_transformer *t)
{ return t->state.x + (size_t)t->state.last * t->config.dim; }

/* ── Greedy decoding, optionally with drafts ─────────────────────────────── */
static int nerve_i__argmax(const float *p, int n)
{ int i, mi = 0; for (i = 1; i < n; i++) if (p[i] > p[mi]) mi = i; return mi; }

/* Model-free draft: find the most recent earlier occurrence of the last three
 * (then two) tokens and propose whatever followed it. */
static int nerve_i__lookup_draft(const int *tok, int n, int k, int *out)
{
    int g, i, m;
    for (g = 3; g >= 2; g--)
        for (i = n - g - 1; i >= 0; i--)
            if (memcmp(tok + i, tok + n - g, (size_t)g * sizeof(int)) == 0) {
                for (m = 0; m < k && i + g + m < n; m++) out[m] = tok[i + g + m];
                return m;
            }
    return 0;
}

int nerve_infer_greedy(nerve_transformer *t, nerve_transformer *draft,
                       int *tokens, int n, int max_len, int k,
                       int (*on_token)(int prev, int token, void *user), void *user,
                       nerve_draft_stats *stats)
{
    nerve_draft_stats st;
    int V = t->config.vocab_size;
    int pos, dpos = 0, n0 = n;                  /* pos: tokens already in the cache */
    memset(&st, 0, sizeof st);
    if (stats) *stats = st;
    if (n < 1) return -1;
    if (draft && draft->config.vocab_size != V) return -1;
    if (max_len > t->config.seq_len + 1) max_len = t->config.seq_len + 1;
    if (k > NERVE_INFER_MAX_BATCH - 1) k = NERVE_INFER_MAX_BATCH - 1;
    if (k < 0) k = 0;
    if (n >= max_len) return n;
    if (nerve_infer_prefill(t, tokens, n - 1, 0) != 0) return -1;
    pos = n - 1;

    while (n < max_len) {
        int block[NERVE_INFER_MAX_BATCH], m = 0, want = k, j;
        float *lo;
        if (want > max_len - n - 1) want = max_len - n - 1;
        block[0] = tokens[n - 1];

        if (want > 0 && draft && n + want <= draft->config.seq_len) {
            /* catch the draft model up on what was accepted, then let it run */
            if (nerve_infer_prefill(draft, tokens + dpos, n - 1 - dpos, dpos) != 0) return -1;
            dpos = n - 1;
            for (; m < want; m++) {
                lo = nerve_infer_forward(draft, block[m], dpos++);
                if (!lo) return -1;
                block[m + 1] = nerve_i__argmax(lo, V);
            }
        } else if (want > 0) {
            m = nerve_i__lookup_draft(tokens, n, want, block + 1);
        }

        /* one pass of the real model scores the last token and every guess */
        lo = nerve_infer_forward_batch(t, block, m + 1, pos);
        if (!lo) return -1;
        st.passes++; st.drafted += m;
        for (j = 0; j <= m; j++) {
            int next = nerve_i__argmax(lo + (size_t)j * V, V);
            int hit  = j < m && next == block[j + 1];
            int stop = next == 1 || next == 2;          /* BOS / EOS end the text */
            tokens[n++] = next;
            st.accepted += hit;
            if (on_token && !stop && on_token(tokens[n - 2], next, user)) stop = 1;
            if (stop) goto done;
            if (!hit) break;                    /* first miss: `next` corrects it */
        }
        pos = n - 1;                            /* later cache rows get overwritten */
        if (dpos > pos) dpos = pos;
    }
done:
    st.tokens = n - n0;
    if (stats) *stats = st;
    return n;
}

/* ── Tokenizer (native .tok) ─────────────────────────────────────────────── */
/* Order ids by text, ties by id, so a search returns the lowest matching id. */
static void nerve_i__sort_vocab(int *a, int *tmp, int n, char **vocab)
{
    int m = n / 2, i = 0, j = m, k = 0;
    if (n < 2) return;
    nerve_i__sort_vocab(a, tmp, m, vocab);
    nerve_i__sort_vocab(a + m, tmp, n - m, vocab);
    while (i < m && j < n)
        tmp[k++] = strcmp(vocab[a[i]], vocab[a[j]]) <= 0 ? a[i++] : a[j++];
    while (i < m) tmp[k++] = a[i++];
    while (j < n) tmp[k++] = a[j++];
    memcpy(a, tmp, (size_t)n * sizeof(int));
}

int nerve_tokenizer_load(nerve_tokenizer *tk, const char *path)
{
    FILE *f = fopen(path, "rb");
    char  magic[4];
    int   version, i, len, rc = 0, *tmp;
    memset(tk, 0, sizeof *tk);
    if (!f) return -1;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, NERVE_NTK_MAGIC, 4) != 0) { fclose(f); return -2; }
    if (fread(&version, sizeof(int), 1, f) != 1) { fclose(f); return -3; }
    if (fread(&tk->vocab_size, sizeof(int), 1, f) != 1 ||
        tk->vocab_size < 1 || tk->vocab_size > (1 << 24)) { tk->vocab_size = 0; fclose(f); return -4; }
    if (fread(&tk->max_token_length, sizeof(int), 1, f) != 1 ||
        tk->max_token_length > (1u << 20)) { tk->vocab_size = 0; fclose(f); return -5; }
    tk->vocab  = (char **)calloc((size_t)tk->vocab_size, sizeof(char *));
    tk->scores = (float *)malloc((size_t)tk->vocab_size * sizeof(float));
    tk->sorted = (int *)malloc((size_t)tk->vocab_size * sizeof(int));
    tmp        = (int *)malloc((size_t)tk->vocab_size * sizeof(int));
    if (!tk->vocab || !tk->scores || !tk->sorted || !tmp) rc = -9;
    for (i = 0; i < 256; i++) { tk->byte_pieces[i*2] = (unsigned char)i; tk->byte_pieces[i*2+1] = 0; }
    for (i = 0; rc == 0 && i < tk->vocab_size; i++) {
        if (fread(tk->scores + i, sizeof(float), 1, f) != 1) { rc = -6; break; }
        if (fread(&len, sizeof(int), 1, f) != 1 || len < 0 ||
            (unsigned int)len > tk->max_token_length) { rc = -7; break; }
        tk->vocab[i] = (char *)malloc((size_t)len + 1);
        if (!tk->vocab[i]) { rc = -9; break; }
        if (fread(tk->vocab[i], 1, (size_t)len, f) != (size_t)len) { rc = -8; break; }
        tk->vocab[i][len] = '\0';
        tk->sorted[i] = i;
    }
    fclose(f);
    if (rc == 0) nerve_i__sort_vocab(tk->sorted, tmp, tk->vocab_size, tk->vocab);
    free(tmp);
    if (rc != 0) nerve_tokenizer_free(tk);
    return rc;
}

void nerve_tokenizer_free(nerve_tokenizer *tk)
{
    int i;
    if (tk->vocab) for (i = 0; i < tk->vocab_size; i++) free(tk->vocab[i]);
    free(tk->vocab); free(tk->scores); free(tk->sorted);
    memset(tk, 0, sizeof *tk);
}

/* Lowest id whose text is exactly `str`, or -1. */
static int nerve_i__lookup(const nerve_tokenizer *tk, const char *str)
{
    int lo = 0, hi = tk->vocab_size;
    while (lo < hi) {
        int mid = lo + (hi - lo) / 2;
        if (strcmp(tk->vocab[tk->sorted[mid]], str) < 0) lo = mid + 1; else hi = mid;
    }
    return lo < tk->vocab_size && strcmp(tk->vocab[tk->sorted[lo]], str) == 0
           ? tk->sorted[lo] : -1;
}

/* BPE encode: split into UTF-8 pieces (byte fallback when unknown), then keep
 * merging the highest-scoring adjacent pair until none can merge. Token 1 is
 * BOS, token 2 is EOS; the leading space is the usual word-boundary marker. */
static void nerve_i__encode(nerve_tokenizer *tk, const char *text,
                            int bos, int eos, int *tokens, int *n_tokens)
{
    char  *buf = (char *)malloc((size_t)tk->max_token_length * 2 + 8);
    size_t blen = 0;
    const char *c;
    *n_tokens = 0;
    if (!buf) { *n_tokens = -1; return; }
    if (bos) tokens[(*n_tokens)++] = 1;
    if (text[0] != '\0') {
        int sp = nerve_i__lookup(tk, " ");
        if (sp != -1) tokens[(*n_tokens)++] = sp;
    }
    for (c = text; *c != '\0'; c++) {
        int id;
        if (((unsigned char)*c & 0xC0) != 0x80) blen = 0;   /* new codepoint */
        buf[blen++] = *c; buf[blen] = '\0';
        if (((unsigned char)*(c + 1) & 0xC0) == 0x80 && blen < 4) continue;
        id = nerve_i__lookup(tk, buf);
        if (id != -1) tokens[(*n_tokens)++] = id;
        else { size_t k; for (k = 0; k < blen; k++) tokens[(*n_tokens)++] = (unsigned char)buf[k] + 3; }
        blen = 0;
    }
    for (;;) {
        float best = -1e10f; int best_id = -1, best_idx = -1, i;
        for (i = 0; i < (*n_tokens) - 1; i++) {
            int id;
            if (tokens[i] >= tk->vocab_size || tokens[i + 1] >= tk->vocab_size) continue;
            strcpy(buf, tk->vocab[tokens[i]]);
            strcat(buf, tk->vocab[tokens[i + 1]]);
            id = nerve_i__lookup(tk, buf);
            if (id != -1 && tk->scores[id] > best) { best = tk->scores[id]; best_id = id; best_idx = i; }
        }
        if (best_idx == -1) break;
        tokens[best_idx] = best_id;
        for (i = best_idx + 1; i < (*n_tokens) - 1; i++) tokens[i] = tokens[i + 1];
        (*n_tokens)--;
    }
    if (eos) tokens[(*n_tokens)++] = 2;
    free(buf);
}

static const char *nerve_i__decode(nerve_tokenizer *tk, int prev, int token)
{
    char *piece;
    unsigned int byte_val;
    if (token < 0 || token >= tk->vocab_size) return "";
    piece = tk->vocab[token];
    if (prev == 1 && piece[0] == ' ') piece++;   /* drop the BOS-leading space */
    if (sscanf(piece, "<0x%02X>", &byte_val) == 1)
        piece = (char *)tk->byte_pieces + byte_val * 2;
    return piece;
}

const char *nerve_tokenizer_decode(nerve_tokenizer *tk, int prev, int token)
{ return nerve_i__decode(tk, prev, token); }

int nerve_tokenizer_encode(nerve_tokenizer *tk, const char *text,
                           int bos, int eos, int *tokens)
{
    int n = 0;
    nerve_i__encode(tk, text, bos, eos, tokens, &n);
    return n;
}

/* ── Sampler ─────────────────────────────────────────────────────────────── */
typedef struct { float prob; int index; } nerve_i__pi;

void nerve_sampler_init(nerve_sampler *s, int vocab_size,
                        float temperature, float topp, unsigned long long seed)
{
    s->vocab_size  = vocab_size;
    s->temperature = temperature;
    s->topp        = topp;
    s->rng_state   = seed ? seed : 1ULL;
    s->probindex   = malloc((size_t)vocab_size * sizeof(nerve_i__pi));
}

void nerve_sampler_free(nerve_sampler *s) { free(s->probindex); }

static unsigned int nerve_i__rand_u32(unsigned long long *st)
{
    *st ^= *st >> 12; *st ^= *st << 25; *st ^= *st >> 27;
    return (unsigned int)((*st * 0x2545F4914F6CDD1DULL) >> 32);
}
static float nerve_i__rand_f32(unsigned long long *st)
{ return (nerve_i__rand_u32(st) >> 8) / 16777216.0f; }

static int nerve_i__sample_mult(const float *p, int n, float coin)
{
    int   i; float cdf = 0.0f;
    for (i = 0; i < n; i++) { cdf += p[i]; if (coin < cdf) return i; }
    return n - 1;
}

static int nerve_i__cmp_pi(const void *a, const void *b)
{
    float pa = ((const nerve_i__pi *)a)->prob, pb = ((const nerve_i__pi *)b)->prob;
    return (pa < pb) - (pa > pb);   /* descending */
}

static int nerve_i__sample_topp(const float *p, int n, float topp,
                                nerve_i__pi *order, float coin)
{
    int   i, n0 = 0, last;
    float cutoff = (1.0f - topp) / (float)(n - 1);
    float cum = 0.0f, r, cdf = 0.0f;
    for (i = 0; i < n; i++)
        if (p[i] >= cutoff) { order[n0].index = i; order[n0].prob = p[i]; n0++; }
    qsort(order, (size_t)n0, sizeof(nerve_i__pi), nerve_i__cmp_pi);
    last = n0 - 1;
    for (i = 0; i < n0; i++) { cum += order[i].prob; if (cum > topp) { last = i; break; } }
    r = coin * cum;
    for (i = 0; i <= last; i++) { cdf += order[i].prob; if (r < cdf) return order[i].index; }
    return order[last].index;
}

static int nerve_i__sample(nerve_sampler *s, float *logits)
{
    int i;
    if (s->temperature == 0.0f) return nerve_i__argmax(logits, s->vocab_size);
    for (i = 0; i < s->vocab_size; i++) logits[i] /= s->temperature;
    nerve_i__softmax(logits, s->vocab_size);
    {
        float coin = nerve_i__rand_f32(&s->rng_state);
        if (s->topp <= 0.0f || s->topp >= 1.0f)
            return nerve_i__sample_mult(logits, s->vocab_size, coin);
        return nerve_i__sample_topp(logits, s->vocab_size, s->topp,
                                    (nerve_i__pi *)s->probindex, coin);
    }
}

/* ── Generation loop ─────────────────────────────────────────────────────── */
void nerve_generate(nerve_transformer *t, nerve_tokenizer *tk, nerve_sampler *s,
                    const char *prompt, int steps,
                    void (*on_piece)(const char *piece, void *user), void *user)
{
    int *ptoks;
    int  n_prompt = 0, pos = 0, token, next;
    if (prompt == NULL) prompt = "";
    ptoks = (int *)malloc((strlen(prompt) + 3) * sizeof(int));
    if (!ptoks) return;
    nerve_i__encode(tk, prompt, 1 /*bos*/, 0 /*eos*/, ptoks, &n_prompt);
    if (n_prompt < 1) { free(ptoks); return; }

    if (steps > t->config.seq_len) steps = t->config.seq_len;
    token = ptoks[0];
    while (pos < steps) {
        float *logits = nerve_infer_forward(t, token, pos);
        if (!logits) break;
        if (pos < n_prompt - 1) next = ptoks[pos + 1];     /* still reading prompt */
        else                    next = nerve_i__sample(s, logits);
        pos++;
        if (next == 1 || next == 2) break;                 /* BOS / EOS end the text */
        {
            const char *piece = nerve_i__decode(tk, token, next);
            if (piece && piece[0] != '\0') {
                if (on_piece) on_piece(piece, user);
                else { fputs(piece, stdout); fflush(stdout); }
            }
        }
        token = next;
    }
    free(ptoks);
}

#endif /* NERVE_INFER_IMPLEMENTATION */
