#!/bin/sh
# Compiles the kernels to SPIR-V, which is checked in because no compiler in Rust knows
# matrices. Needs glslang 16 or newer: ./build.sh [path of glslang]
set -e
cd "$(dirname "$0")"
glslang=${1:-glslang}
make() {
    out=$1
    source=$2
    shift 2
    "$glslang" --quiet -g0 -V --target-env vulkan1.2 "$@" -o "spv/$out.spv" "$source"
}
mkdir -p spv
for kind in iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_xs q2_0 q2k q3k q4k q5k q6k q8_0; do
    for blocks in 1 2; do
        make "${kind}_$blocks" product.comp -DKIND_$kind -DBLOCKS=$blocks
    done
done
for input in NORM SIGMOID SILU COPY; do
    make "$(echo "$input" | tr A-Z a-z)" halve.comp -D$input
done
make places places.comp
# The test `kernels_belong_to_their_sources` compares this.
cat product.comp decode.glsl halve.comp places.comp | tr -d '\r' | cksum | cut -d' ' -f1 >spv/sources.cksum
