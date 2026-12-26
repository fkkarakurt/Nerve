# Nerve

[![CI](https://github.com/fkkarakurt/nerve/actions/workflows/ci.yml/badge.svg)](https://github.com/fkkarakurt/nerve/actions/workflows/ci.yml)
[![npm](https://img.shields.io/npm/v/@fkkarakurt/nerve?label=npm)](https://www.npmjs.com/package/@fkkarakurt/nerve)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20432307.svg)](https://doi.org/10.5281/zenodo.20432307)

Machine learning in single C headers. Nerve trains networks, runs Llama-style
language models, and finds equations in data. Each part is one file that needs a
C compiler and `libm`, and nothing else.

**[Website and live experiment](https://fkkarakurt.github.io/Nerve/)** ·
[Documentation](https://fkkarakurt.github.io/Nerve/docs/) ·
[Equation discovery in the browser](https://fkkarakurt.github.io/Nerve/discover/) ·
[Benchmarks](docs/BENCHMARKS.md) ·
[References](docs/REFERENCES.md)

| Header | Purpose | Standard | Tests |
|---|---|---|---|
| [`nerve.h`](nerve.h) | Train and run multilayer networks | C89 | `tests/test_nerve.c` |
| [`nerve_discover.h`](nerve_discover.h) | Symbolic regression: data in, formula out | C99 | `tests/test_discover.c`, `bench/feynman` |
| [`nerve_infer.h`](nerve_infer.h) | Llama-style Transformer inference, int8 or float | C99 | `tests/test_infer.c`, `bench/infer` |
| [`nerve_embed.h`](nerve_embed.h) | MiniLM sentence embeddings, int8 | C99 | `studies/embed/embed_test.c` |
| [`nerve_grad.h`](nerve_grad.h) | Reverse-mode automatic differentiation (prototype) | C89 | `studies/autograd/gradcheck.c` |

The headers do not depend on each other. To use one, copy it into your project
and define its implementation macro in exactly one source file.

## Results

Measured on an Intel Core Ultra 7 255HX with GCC 16.2. Commands, conditions and
negative results are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Experiment | Before | Now |
|---|---:|---:|
| 110M-parameter language model, int8, one core | 23.5 tokens/s | 143 tokens/s |
| The same, with a 15M model drafting | – | 211 tokens/s |
| TinyLlama 1.1B chat model, int8, one core | 2.5 tokens/s | 20.8 tokens/s |
| MNIST, one training epoch, `-O2` | 295 s | 35 s |
| 100 Feynman equations, CPU time | 315 s | 161 s |

"Before" is the previous version of Nerve on the same machine, not another
library. Drafted decoding produces exactly the tokens that plain greedy decoding
produces; the benchmark fails if one differs.

On the 100 Feynman equations, `nerve_discover.h` reaches held-out R² ≥ 0.999 on
82 or 83, depending on the platform's maths library. That criterion measures
accuracy, not whether the textbook form was recovered.

## Train a network

```c
#define NERVE_IMPLEMENTATION
#include "nerve.h"
#include <stdio.h>

int main(void) {
    float X[] = {0,0, 0,1, 1,0, 1,1};
    float y[] = {0, 1, 1, 0};
    nerve_t *net = nerve_new("2->4->1");   /* Adam, tanh, Xavier */
    int i;
    nerve_fit(net, X, y, 4, 5000);
    for (i = 0; i < 4; i++) {
        float out;
        nerve_predict(net, X + 2*i, &out);
        printf("%.2f\n", out);
    }
    nerve_free(net);
    return 0;
}
```

```sh
cc -O2 main.c -lm
```

A lower-level API gives control over the optimiser, activation, initialisation,
L2 penalty, dropout, and persistence. See the
[documentation](https://fkkarakurt.github.io/Nerve/docs/#train).
The mathematics is derived in the [manual](nerve_manual.pdf), which describes
version 1.0; the licence it names has since changed to Apache-2.0.

`nerve.h` carries its own random generator, so a seed gives the same stream on
every platform. Trained weights can still differ in the last digits, because
`exp` and `tanh` come from the platform's maths library.

## Find an equation

```c
#define NERVE_DISCOVER_IMPLEMENTATION
#include "nerve_discover.h"

nd_model *m = nd_fit(X, y, n, nvars, nd_defaults());
nd_print(nd_knee(m, 0.05), names, stdout);
nd_free(m);
```

Given the distances and periods of nine bodies in the solar system, the search
returns the best formula at each size. The third row is Kepler's third law:

```
 1 nodes   R2  0.977612    y = 6.10996*a - 12.5517
 2 nodes   R2  0.987879    y = 0.161655*a^2 + 7.13717
 4 nodes   R2  0.99999951  y = 0.999498*a*sqrt(a) - 0.0274583
 6 nodes   R2  0.99999965  y = -1.00051*sqrt(a)*(0.0451932 - a) + 0.0384066
```

[PySR](https://github.com/MilesCranmer/PySR) is the more capable research tool.
This one is for places where a Python and Julia runtime cannot go.

## Run a language model

```c
#define NERVE_INFER_IMPLEMENTATION
#include "nerve_infer.h"

nerve_transformer model, draft;
nerve_infer_load(&model, "model_q8.nrv");
nerve_infer_load(&draft, "small_q8.nrv");      /* optional */
nerve_infer_greedy(&model, &draft, tokens, n_prompt, max_len, 4,
                   on_token, user, &stats);
```

[`studies/infer`](studies/infer/) explains how to convert a checkpoint, and
includes sampling, classification and search programs. Build with
`-O3 -march=native`, and add `-fopenmp` for several cores.

## JavaScript

The same C, compiled to WebAssembly, for browsers and Node:

```sh
npm install @fkkarakurt/nerve
```

```js
import { load, Ops } from "@fkkarakurt/nerve/discover";

const d = await load();
const { knee } = d.fromTable(csv, { ops: Ops.ALGEBRA });
console.log(knee.equation);
```

See the [package guide](npm/README.md) for text generation, embeddings,
classification and search.

## Build and test

```sh
make test                                   # the three test suites
make bench-quick                            # 12 Feynman equations
make -C examples                            # every example
cmake -B build && cmake --build build && ctest --test-dir build
```

CI runs the suites with GCC and Clang on Linux, Clang on macOS and GCC on
Windows, repeats them under the address and undefined-behaviour sanitizers, and
checks that `nerve.h` compiles as strict C89.

[`examples`](examples/) holds eleven small programs, from XOR to games learned by
neuroevolution. [`studies`](studies/) holds longer ones, including MNIST.

## Limits

- No GPU support. PyTorch and llama.cpp are the right tools for large models.
- `nerve.h` trains fully connected networks only, one sample at a time.
- `nerve_infer.h` reads Llama-style models with a SentencePiece vocabulary.
- `nerve_embed.h` has no formal retrieval benchmark yet.

The algorithms are established results and are [cited](docs/REFERENCES.md). The
contribution is a small, tested and portable implementation.

## Citation

See [CITATION.cff](CITATION.cff), or:

```bib
@software{nerve,
  author = {Fatih K{\"u}{\c{c}}{\"u}kkarakurt},
  title  = {Nerve: single-header machine learning in C},
  year   = {2026},
  doi    = {10.5281/zenodo.20432307},
  url    = {https://github.com/fkkarakurt/nerve}
}
```

## License

[Apache License 2.0](LICENSE). Copyright 2022-2026 Fatih Küçükkarakurt.
