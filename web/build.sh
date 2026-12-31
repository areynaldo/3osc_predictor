#!/bin/sh
# Build the demo into a folder of the website:   sh web/build.sh ../areynaldo/static/3osc
# Needs emscripten, and the Python package "onnx" (set PYTHON to pick an interpreter).
set -e
here=$(dirname "$0")
mkdir -p "$1"
emcc -O3 -ffast-math "$here/dsp.c" -o "$1/dsp.js" \
  -sMODULARIZE -sEXPORT_ES6 -sENVIRONMENT=web,node -sALLOW_MEMORY_GROWTH \
  -sEXPORTED_FUNCTIONS=_malloc,_free -sEXPORTED_RUNTIME_METHODS=HEAPF32,HEAPF64
"${PYTHON:-python}" "$here/export.py" "$1/model.onnx"
cp "$here/app.js" "$here/synth.js" "$1/"   # the page itself is part of the website
