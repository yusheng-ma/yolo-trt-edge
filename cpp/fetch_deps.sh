#!/usr/bin/env bash
# Fetch header-only build dependencies into cpp/third_party/ (git-ignored).
#   - TensorRT C++ headers: the pip wheel (tensorrt-cu12 10.16.1.11) ships the .so libraries but no
#     headers; take include/ from the NVIDIA/TensorRT OSS repo at the matching release tag.
#   - stb_image.h (JPEG decode, public domain / MIT), pinned commit.
set -euo pipefail
cd "$(dirname "$0")"
TP=third_party
TRT_TAG=v10.16                                     # 52399f555c2f80cb690a4a558b604e1a5f227e7c
STB_COMMIT=6b5799bae8a1fe3792691ef4b72ae26434c3e799
mkdir -p "$TP"
if [ ! -f "$TP/tensorrt/include/NvInfer.h" ]; then
  tmp=$(mktemp -d)
  git -C "$tmp" init -q
  git -C "$tmp" remote add origin https://github.com/NVIDIA/TensorRT.git
  git -C "$tmp" sparse-checkout set --no-cone /include/
  git -C "$tmp" fetch -q --depth 1 --filter=blob:none origin "refs/tags/$TRT_TAG"
  git -C "$tmp" checkout -q FETCH_HEAD
  mkdir -p "$TP/tensorrt" && cp -r "$tmp/include" "$TP/tensorrt/" && rm -rf "$tmp"
fi
if [ ! -f "$TP/stb/stb_image.h" ]; then
  mkdir -p "$TP/stb"
  curl -fsSL "https://raw.githubusercontent.com/nothings/stb/$STB_COMMIT/stb_image.h" -o "$TP/stb/stb_image.h"
fi
grep -E "define TRT_(MAJOR|MINOR|PATCH)_ENTERPRISE|define NV_TENSORRT_(MAJOR|MINOR|PATCH) " "$TP/tensorrt/include/NvInferVersion.h" | head -3
ls "$TP/tensorrt/include" "$TP/stb"
