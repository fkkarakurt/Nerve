/*
 * Copyright 2022-2026 Fatih Kucukkarakurt <fatihkucukkarakurt@gmail.com>
 * SPDX-License-Identifier: Apache-2.0
 *
 * infer_bench.c - how fast nerve_infer.h decodes, and whether it still says
 * the same thing.
 *
 *   infer_bench MODEL TOKENIZER [--draft MODEL] [--tokens N] [--k N] [--text FILE]
 *
 * Decodes greedily from fixed prompts, one token per pass and then with drafts,
 * and fails if any drafted output differs from the plain one. With --text it
 * also reports the mean next-token loss on that file, which is how a change to
 * the arithmetic shows up as a change in quality.
 *
 * Build: cc -O3 -march=native infer_bench.c -o infer_bench -lm   (-fopenmp)
 */
#define _POSIX_C_SOURCE 199309L
#define NERVE_INFER_IMPLEMENTATION
#include "../../nerve_infer.h"
#include <time.h>
#if defined(_OPENMP)
#  include <omp.h>
#endif

static double now(void)
{
#if defined(_OPENMP)
    return omp_get_wtime();
#elif defined(_WIN32)
    return (double)clock() / CLOCKS_PER_SEC;        /* wall time on Windows */
#else
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
#endif
}

static const char *const PROMPTS[] = {
    "Once upon a time",
    "Tom and his dog went to the park.",
    "The three most important things about water are"
};
#define NP 3

static double text_loss(nerve_transformer *m, nerve_tokenizer *tk, const char *path, int *count)
{
    char *s = (char *)calloc(1, 8001); int *t = (int *)malloc(8004 * sizeof(int));
    FILE *f = fopen(path, "rb"); double sum = 0; int n, i, j, V = m->config.vocab_size; size_t got;
    *count = 0;
    if (!f || !s || !t) { if (f) fclose(f); free(s); free(t); return -1; }
    while ((got = fread(s, 1, 2000, f)) > 200 && *count < 1200) {
        s[got] = '\0';
        n = nerve_tokenizer_encode(tk, s, 1, 0, t);
        if (n > m->config.seq_len) n = m->config.seq_len;
        if (n > 301) n = 301;
        for (i = 0; i + 1 < n; i++) {
            float *lo = nerve_infer_forward(m, t[i], i), top = lo[0]; double z = 0;
            for (j = 1; j < V; j++) if (lo[j] > top) top = lo[j];
            for (j = 0; j < V; j++) z += exp((double)(lo[j] - top));
            sum += log(z) - (double)(lo[t[i + 1]] - top); (*count)++;
        }
    }
    fclose(f); free(s); free(t);
    return *count ? sum / *count : -1;
}

int main(int argc, char **argv)
{
    nerve_transformer m, d; nerve_tokenizer tk;
    const char *draft = NULL, *text = NULL;
    int N = 200, k = 4, i, mode, *ref[NP], len[NP], bad = 0; double base = 0;
    if (argc < 3) { fprintf(stderr, "usage: %s MODEL TOKENIZER [--draft MODEL] [--tokens N] [--k N] [--text FILE]\n", argv[0]); return 2; }
    for (i = 3; i + 1 < argc; i += 2) {
        if      (!strcmp(argv[i], "--draft"))  draft = argv[i + 1];
        else if (!strcmp(argv[i], "--text"))   text  = argv[i + 1];
        else if (!strcmp(argv[i], "--tokens")) N = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--k"))      k = atoi(argv[i + 1]);
    }
    if (nerve_infer_load(&m, argv[1]) || nerve_tokenizer_load(&tk, argv[2]) ||
        (draft && nerve_infer_load(&d, draft))) { fprintf(stderr, "cannot load the model files\n"); return 1; }
    if (N < 1) N = 1;
    printf("model: dim %d, %d layers, vocab %d, %s\n", m.config.dim, m.config.n_layers,
           m.config.vocab_size, m.config.quantized ? "int8" : "float32");
    if (text) { int c; double l = text_loss(&m, &tk, text, &c); printf("loss %.4f over %d tokens of %s\n", l, c, text); }

    printf("%-22s %10s %10s %8s %10s\n", "greedy decoding", "tokens/s", "ms/token", "passes", "speed-up");
    for (mode = 0; mode < (draft ? 3 : 2); mode++) {
        double t = 0; int tokens = 0, passes = 0;
        for (i = 0; i < NP; i++) {
            nerve_draft_stats st; double t0;
            int cap = N + (int)strlen(PROMPTS[i]) + 8;
            int *tok = (int *)malloc((size_t)cap * sizeof(int)), n, p;
            if (!tok) return 1;
            p = nerve_tokenizer_encode(&tk, PROMPTS[i], 1, 0, tok);
            t0 = now();
            n = nerve_infer_greedy(&m, mode == 2 ? &d : NULL, tok, p, p + N, mode ? k : 0, NULL, NULL, &st);
            t += now() - t0; tokens += st.tokens; passes += st.passes;
            if (mode == 0) { ref[i] = tok; len[i] = n; }
            else { if (n != len[i] || memcmp(tok, ref[i], (size_t)n * sizeof(int))) bad = 1; free(tok); }
        }
        if (mode == 0) base = t;
        printf("%-22s %10.1f %10.2f %8d %9.2fx\n", mode == 0 ? "one token per pass" : mode == 1 ? "draft: earlier text" : "draft: small model",
               tokens / t, 1000 * t / tokens, passes, base / t);
    }
    printf("drafted output %s the plain output\n", bad ? "DIFFERS FROM" : "is identical to");
    for (i = 0; i < NP; i++) free(ref[i]);
    if (draft) nerve_infer_free(&d);
    nerve_tokenizer_free(&tk); nerve_infer_free(&m);
    return bad;
}
