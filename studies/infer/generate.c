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
 * generate.c - text generation with nerve_infer.h.
 *
 * Reads Nerve's own formats: model.nrv + nerve.tok (produce them with `convert`).
 *
 * Build:  gcc -O3 -march=native generate.c -o generate -lm
 * Run:    ./generate "Once upon a time"
 *         ./generate "Once upon a time" 256 0.9 0.9 42
 *           args: [prompt] [steps] [temperature] [top-p] [seed]
 *
 * NERVE_MODEL names the model file. At temperature 0 decoding is greedy, and
 * NERVE_DRAFT may name a smaller model that drafts for it: the text is the
 * same, only the time changes.
 */
#define _POSIX_C_SOURCE 199309L
#define NERVE_INFER_IMPLEMENTATION
#include "../../nerve_infer.h"

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#if defined(_OPENMP)
#  include <omp.h>
#endif

/* Wall time. clock() counts the CPU time of every thread, except on Windows. */
static double seconds(void)
{
#if defined(_OPENMP)
    return omp_get_wtime();
#elif defined(_WIN32)
    return (double)clock() / CLOCKS_PER_SEC;
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
#endif
}

static int print_token(int prev, int token, void *tk)
{
    fputs(nerve_tokenizer_decode((nerve_tokenizer *)tk, prev, token), stdout);
    fflush(stdout);
    return 0;
}

/* Greedy decoding with drafts. Returns the number of tokens written. */
static int greedy(nerve_transformer *m, nerve_transformer *draft, nerve_tokenizer *tk,
                  const char *prompt, int steps)
{
    nerve_draft_stats st = { 0, 0, 0, 0 };
    int *tok = (int *)malloc((strlen(prompt) + 4 + (size_t)steps) * sizeof(int));
    int n;
    if (!tok) return 0;
    n = nerve_tokenizer_encode(tk, prompt, 1, 0, tok);
    fputs(prompt, stdout);
    if (n > 0 && n < steps)
        nerve_infer_greedy(m, draft, tok, n, steps, draft ? 4 : 0, print_token, tk, &st);
    free(tok);
    return st.tokens;
}

int main(int argc, char **argv)
{
    const char *prompt = (argc > 1) ? argv[1] : "Once upon a time";
    int    steps = (argc > 2) ? atoi(argv[2]) : 256;
    float  temp  = (argc > 3) ? (float)atof(argv[3]) : 0.9f;
    float  topp  = (argc > 4) ? (float)atof(argv[4]) : 0.9f;
    unsigned long long seed = (argc > 5) ? strtoull(argv[5], NULL, 10) : 42ULL;

    nerve_transformer model;
    nerve_tokenizer   tok;
    nerve_sampler     sampler;
    nerve_transformer draft;
    const char *dp = getenv("NERVE_DRAFT");
    double t0;
    int rc;

    {
        const char *mp = getenv("NERVE_MODEL");
        if (!mp) mp = "model.nrv";
        if ((rc = nerve_infer_load(&model, mp)) != 0) {
            fprintf(stderr, "failed to load %s (%d)\n", mp, rc); return 1;
        }
    }
    if (dp && (rc = nerve_infer_load(&draft, dp)) != 0) {
        fprintf(stderr, "failed to load %s (%d)\n", dp, rc); return 1;
    }
    if (steps < 1) steps = 1;
    if (steps > model.config.seq_len) steps = model.config.seq_len;
    if ((rc = nerve_tokenizer_load(&tok, "nerve.tok")) != 0) {
        fprintf(stderr, "failed to load nerve.tok (%d)\n", rc); return 1;
    }
    nerve_sampler_init(&sampler, model.config.vocab_size, temp, topp, seed);

    printf("Nerve inference  |  dim=%d layers=%d heads=%d vocab=%d ctx=%d\n",
           model.config.dim, model.config.n_layers, model.config.n_heads,
           model.config.vocab_size, model.config.seq_len);
    printf("prompt: \"%s\"   (temp=%.2f top-p=%.2f seed=%llu)\n\n", prompt, temp, topp, seed);

    t0 = seconds();
    if (temp <= 0.0f) {
        int n = greedy(&model, dp ? &draft : NULL, &tok, prompt, steps);
        double secs = seconds() - t0;
        printf("\n\n[%d tokens in %.2f s, prompt included: %.1f tokens/s]\n",
               n, secs, secs > 0 ? n / secs : 0.0);
    } else {
        nerve_generate(&model, &tok, &sampler, prompt, steps, NULL, NULL);
        printf("\n\n[%.2f s]\n", seconds() - t0);
    }
    if (dp) nerve_infer_free(&draft);

    nerve_sampler_free(&sampler);
    nerve_tokenizer_free(&tok);
    nerve_infer_free(&model);
    return 0;
}
