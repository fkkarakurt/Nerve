# Transformer inference

Programs that use [`nerve_infer.h`](../../nerve_infer.h): text generation, a
classifier trained on a frozen model's features, and search by meaning. The
header's tests are in `tests/test_infer.c` and its benchmark in `bench/infer`.

> Model weights and tokenizers are **not** committed (they are large, and they
> are *your* data). Download or convert them locally — see below. The engine
> reads Nerve's own formats: `*.nrv` (model) and `*.tok` (tokenizer).

## Files

| File | What it is |
|------|------------|
| `generate.c` | Text generation demo. |
| `learn.c` | **On-device learning**: uses a frozen base model as a feature extractor and trains a tiny head (with `nerve_grad.h`) on your own labelled sentences. |
| `search.c` | **Local semantic search**: turns notes into embeddings and matches a query by *meaning* (cosine similarity, mean-centered), fully on-device. |
| `convert.c` | Import a flat float32 checkpoint + SentencePiece vocab into Nerve's native `.nrv` / `.tok`. |
| `convert_hf.py` | Build-time tool: import a Hugging Face Llama-architecture model (safetensors) into int8 `.nrv`. Pure numpy + stdlib (no torch). Handles bf16, GQA, and the HF→interleaved RoPE un-permutation. |
| `quantize.c` | Convert a float32 `.nrv` to a 4×-smaller int8 `.nrv` (per-row symmetric). |

## Quick start — a tiny model that writes stories

```sh
# 1. get a small checkpoint + tokenizer in the classic flat format
curl -L -o stories15M.bin   https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
curl -L -o tokenizer.bin    https://github.com/karpathy/llama2.c/raw/master/tokenizer.bin
# 2. convert into Nerve's native formats, then (optionally) shrink to int8
gcc -O2 convert.c  -o convert  -lm && ./convert  stories15M.bin tokenizer.bin   # -> model.nrv, nerve.tok
gcc -O2 quantize.c -o quantize -lm && ./quantize                                 # -> model_q8.nrv (4x smaller)
# 3. generate
gcc -O3 -march=native generate.c -o generate -lm
NERVE_MODEL=model_q8.nrv ./generate "Once upon a time" 200 0.8 0.9 42
```

At temperature 0, set `NERVE_DRAFT` to a smaller model with the same vocabulary
to have it draft for the larger one. The text does not change; the time does.

## Run a real 1.1B LLM (TinyLlama)

```sh
python convert_hf.py tinyllama.safetensors tinyllama_config.json tinyllama_q8.nrv
NERVE_MODEL=tinyllama_q8.nrv ./generate "The meaning of life is" 80 0.7 0.9 42
```
The Llama tokenizer matches `nerve.tok`, so it is reused as-is.

## Nerve learns on-device

```sh
gcc -O3 -march=native learn.c -o learn -lm
NERVE_MODEL=tinyllama_q8.nrv ./learn
```
The frozen base model turns each sentence into a feature vector; a tiny linear
head, trained with Nerve's own autodiff on a handful of *your* examples, learns
*your* categories.

## Local semantic search

```sh
gcc -O3 -march=native search.c -o search -lm
NERVE_MODEL=tinyllama_q8.nrv ./search            # built-in demo queries
echo "how do plants make food?" | NERVE_MODEL=tinyllama_q8.nrv ./search -i
```
Matches a query to the closest notes by *meaning*, not keywords — queries
worded completely differently from the notes still find the right one.

## Native formats

- **`.nrv`** — `"NRV1"` magic, a self-describing 64-byte header (dims, flags,
  `rope_theta`), then weights. float32, or int8 (per-row symmetric) when the
  quantized flag is set. RoPE is computed on the fly (no wasted frequency
  tables).
- **`.tok`** — `"NTK1"` magic, then the BPE vocabulary (scores + pieces).
