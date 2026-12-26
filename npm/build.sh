#!/bin/sh
# Build the WebAssembly modules that the npm package ships.
#
#   nerve.mjs, nerve.wasm         text and embeddings, models embedded
#   discover.mjs, discover.wasm   equation discovery, no models
#
# Prereq: emcc on PATH, and the models in web/ (see .github/workflows/npm.yml).
set -eu
cd "$(dirname "$0")"
EMCC=${EMCC:-emcc}

for f in model_q8.nrv nerve.tok minilm_q8.nre vocab.txt; do
    [ -f "../web/$f" ] || { echo "error: missing web/$f" >&2; exit 1; }
done

"$EMCC" nerve_discover.c -O3 -Wall -Wextra -o discover.mjs \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createDiscover \
  -sENVIRONMENT=web,worker,node \
  -sEXPORTED_FUNCTIONS=_main,_malloc,_free,_nd_json_fit,_nd_json_version \
  -sEXPORTED_RUNTIME_METHODS=ccall,cwrap,HEAPF64,lengthBytesUTF8,stringToUTF8 \
  -sALLOW_MEMORY_GROWTH=1 -lm

# --embed-file puts the models inside the .wasm, so the package works from any
# directory after npm install.
cd ../web
"$EMCC" nerve_web.c -O3 -msimd128 -o ../npm/nerve.mjs \
  -sMODULARIZE=1 -sEXPORT_ES6=1 -sEXPORT_NAME=createNerve \
  -sENVIRONMENT=web,worker,node \
  -sEXPORTED_FUNCTIONS=_nerve_web_init,_nerve_web_dim,_nerve_web_embed,_nerve_web_gen_start,_nerve_web_gen_step,_nerve_web_gen_done \
  -sEXPORTED_RUNTIME_METHODS=ccall,cwrap,HEAPF32 -sALLOW_MEMORY_GROWTH=1 \
  --embed-file model_q8.nrv --embed-file nerve.tok \
  --embed-file minilm_q8.nre --embed-file vocab.txt -lm
