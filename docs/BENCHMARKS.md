# Benchmarks

Machine: Intel Core Ultra 7 255HX, 31 GB RAM, Windows 11, balanced power plan.
Compiler: GCC 16.2 (MinGW-w64). Measured in December 2026.

"Before" means the previous version of Nerve, built with the flags its
documentation recommended. No other library was timed.

## Language model inference

```sh
cc -O3 -march=native bench/infer/infer_bench.c -o infer_bench -lm
./infer_bench stories110M_q8.nrv nerve.tok --draft stories15M_q8.nrv --text valid.txt
```

Models: the 110M and 15M [TinyStories checkpoints](https://huggingface.co/karpathy/tinyllamas),
converted with `studies/infer/convert.c` and `quantize.c`. The text is the
opening of the TinyStories validation set. Three fixed prompts, 200 new tokens
each, greedy decoding.

| One core | Run 1 | Run 2 | Run 3 | Passes |
|---|---:|---:|---:|---:|
| One token per pass | 144.8 | 140.4 | 143.4 | 591 |
| Draft copied from earlier text | 129.9 | 137.5 | 136.1 | 528 |
| Draft from the 15M model | 213.2 | 217.1 | 204.4 | 156 |

All values are tokens per second. The previous engine reached 23.5 and 23.3
tokens/s on 200 greedy tokens with its own `generate` program, a slightly
different harness. Most of the difference is vectorisation: the old loops could
not be vectorised without `-ffast-math`, which its documentation did not say.
With that flag the old engine reached about 102 tokens/s.

[TinyLlama-1.1B-Chat](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0),
a general chat model, converted with `convert_hf.py`; three prompts, up to 60
new tokens each, one run:

| | One core | Eight threads |
|---|---:|---:|
| Previous engine | 2.5 | not measured |
| One token per pass | 20.8 | 43.4 |
| Draft copied from earlier text | 21.0 | 46.5 |

What the change costs in quality, as mean next-token loss over 1,200 tokens:

| Weights | Loss |
|---|---:|
| float32 | 1.5792 |
| int8, integer kernel | 1.5733 |

The int8 value being lower is chance, not an improvement.

**What did not help**

- Copying drafts from earlier text was slower on one core, because stories
  rarely repeat themselves. It should suit text that does, such as code edits or
  summaries, but that was not measured.
- Eight threads gave 154.5 tokens/s without a draft and 199.5 with one. For a
  model of this size, threads add little.

**Limits.** The story models are small and their text is very predictable, which
favours drafting. Expect a smaller gain on general text. Energy use was not
measured. Within one build the output does not depend on threads, batching or
drafting. Between builds it can: compiler flags change how floating-point
operations are fused, and a near-tie between two tokens may fall the other way.

## Training

`studies/mnist`, one epoch over 60,000 images, `-O2`:

| | Time | Loss | Test accuracy |
|---|---:|---:|---:|
| Before | 295.0 s | 0.20924 | 95.94% |
| Now | 34.7 s | 0.21098 | 95.77% |

Adam's running averages decay towards zero for inputs that are always blank.
They pass through denormal numbers, which this processor handles very slowly.
Nerve now sets them to zero first. The path of training changes in the last
digits, hence the small difference in accuracy. Over four seeds on 16,000 images,
three gave the same accuracy and one lost 0.09 points. Data without
constantly blank inputs will see less or no gain.

## Equation discovery

`make bench`, 100 Feynman equations, one run each. The protocol is in
[`bench/feynman`](../bench/feynman/README.md).

| | Before | Now |
|---|---:|---:|
| Held-out R² ≥ 0.999 | 83 | 83 |
| Held-out R² ≥ 0.99 | 92 | 92 |
| Mean R² | 0.995475 | 0.995475 |
| CPU time | 315.3 s | 161.2 s |

All 100 reported equations are identical before and after. An earlier run on an
Intel i7-7700HQ solved 82; the search follows the platform's maths library, so
the count can move by one between machines.

R² ≥ 0.999 is the SRBench accuracy criterion. It does not mean the exact textbook
formula was found, and the data has no noise.
