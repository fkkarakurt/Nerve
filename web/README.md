# Website

What is published at https://fkkarakurt.github.io/Nerve/. The Pages workflow
builds it whenever `main` changes.

| Source | Published at |
|---|---|
| `site/index.html` | `/` |
| `site/docs.html` | `/docs/` |
| `index.html`, `nerve_web.c` | `/demo/`, the language demo |
| [`discover/`](discover/) | `/discover/`, equation discovery |

## Build

Requires the [Emscripten SDK](https://emscripten.org/) installed and activated.

```powershell
# from web/
./build.ps1            # set $env:EMSDK_ROOT if emsdk isn't the repo's sibling
```

This produces `nerve.js`, `nerve.wasm`, and `nerve.data` (the preloaded ~15 MB
int8 model + tokenizer). They are generated artifacts and are gitignored.

## Run

A browser can't `fetch` the `.data` file over `file://`, so serve over HTTP:

```sh
python -m http.server 8000
# open http://localhost:8000/
```

The demo uses the 15M-parameter story model so that the page loads quickly.
`build.sh` does the same as `build.ps1` on Linux and macOS.
