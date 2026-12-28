#!/bin/sh
# Builds the shaders of AMD FSR 3.1 beside this script, from the MIT-licensed
# FidelityFX SDK (see LICENSE.txt):
#
#   git clone --branch v1.1.4 https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git
#   build.sh FidelityFX-SDK
#
# Needs glslang and SPIRV-Tools.
set -e
here=$(cd "$(dirname "$0")" && pwd)
sdk=$(cd "$1/sdk" && pwd)
test "$(git -C "$sdk" rev-parse HEAD)" = c6efa6bf7f2027b3ec94f28578bb5965eabb9e55
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp -r "$sdk/include/FidelityFX/gpu" "$work/gpu"
cp "$here/group.h" "$work/gpu/opticalflow/"

# The history is made with 16-bit floats, as the SDK's own is; only this
# declaration of it says otherwise.
sed -i '/BIND_UAV_LUMA_HISTORY, rgba8)/s/rgba8/rgba16f/' \
    "$work/gpu/fsr3upscaler/ffx_fsr3upscaler_callbacks_glsl.h"
# Not every device reads images without being told their format.
sed -i 's|BIND_UAV_OUTPUT /\* app controlled format \*/|BIND_UAV_OUTPUT, rgba16f|' \
    "$work/gpu/frameinterpolation/ffx_frameinterpolation_callbacks_glsl.h"
# The alpha is what is left to paint until this pass, and must not be shown.
sed -i 's/if (bWriteColor)$/if (true)/' \
    "$work/gpu/frameinterpolation/ffx_frameinterpolation_inpainting.h"
sed -i 's/ffxWave/group/g; s/^#define MaxWaves 2$/#include "group.h"\n&/' \
    "$work/gpu/opticalflow/ffx_opticalflow_compute_optical_flow_v5.h"

# build NAME SOURCE OPTIONS...: without wave operations, which not every
# device has in compute.
build() {
    name=$1 source=$2
    shift 2
    glslang -V --quiet --target-env vulkan1.1 -S comp \
        -DFFX_GPU=1 -DFFX_GLSL=1 -DFFX_HALF=0 -DFFX_SPD_NO_WAVE_OPERATIONS=1 \
        "$@" -I"$work/gpu" "$sdk/src/backends/vk/shaders/$source.glsl" -o "$work/$name.spv"
    spirv-opt -Os --strip-debug "$work/$name.spv" -o "$here/$name.spv"
    spirv-val --target-env vulkan1.1 "$here/$name.spv"
}

option=-DFFX_FSR3UPSCALER_OPTION_
for pass in prepare_inputs luma_pyramid shading_change_pyramid shading_change \
    prepare_reactivity luma_instability accumulate; do
    build $pass fsr3upscaler/ffx_fsr3upscaler_${pass}_pass \
        ${option}UPSAMPLE_SAMPLERS_USE_DATA_HALF=0 \
        ${option}ACCUMULATE_SAMPLERS_USE_DATA_HALF=0 \
        ${option}REPROJECT_SAMPLERS_USE_DATA_HALF=1 \
        ${option}POSTPROCESSLOCKSTATUS_SAMPLERS_USE_DATA_HALF=0 \
        ${option}UPSAMPLE_USE_LANCZOS_TYPE=2 \
        ${option}REPROJECT_USE_LANCZOS_TYPE=0 \
        ${option}HDR_COLOR_INPUT=0 \
        ${option}LOW_RESOLUTION_MOTION_VECTORS=1 \
        ${option}JITTERED_MOTION_VECTORS=0 \
        ${option}INVERTED_DEPTH=1 \
        ${option}APPLY_SHARPENING=0 \
        -I"$work/gpu/fsr3upscaler"
done

flow() {
    build "flow_$1" "opticalflow/ffx_opticalflow_$2" \
        -DFFX_OPTICALFLOW_OPTION_HDR_COLOR_INPUT=0 -I"$work/gpu/opticalflow"
}
flow luma prepare_luma_pass
flow luma_pyramid compute_luminance_pyramid_pass
flow histogram generate_scd_histogram_pass
flow scene_change compute_scd_divergence_pass
flow search compute_optical_flow_advanced_pass_v5
flow filter filter_optical_flow_pass_v5
flow scale scale_optical_flow_advanced_pass_v5

option=-DFFX_FRAMEINTERPOLATION_OPTION_
between() {
    build "between_$1" "frameinterpolation/ffx_frameinterpolation_$2pass" \
        ${option}UPSAMPLE_SAMPLERS_USE_DATA_HALF=0 \
        ${option}ACCUMULATE_SAMPLERS_USE_DATA_HALF=0 \
        ${option}REPROJECT_SAMPLERS_USE_DATA_HALF=1 \
        ${option}POSTPROCESSLOCKSTATUS_SAMPLERS_USE_DATA_HALF=0 \
        ${option}UPSAMPLE_USE_LANCZOS_TYPE=2 \
        ${option}LOW_RES_MOTION_VECTORS=1 \
        ${option}JITTER_MOTION_VECTORS=0 \
        ${option}INVERTED_DEPTH=1 \
        -I"$work/gpu/frameinterpolation"
}
between dilate reconstruct_and_dilate_
between setup setup_
between depth reconstruct_previous_depth_
between motion game_motion_vector_field_
between motion_pyramid compute_game_vector_field_inpainting_pyramid_
between flow optical_flow_vector_field_
between uncovered disocclusion_mask_
between blend ''
between color_pyramid compute_inpainting_pyramid_
between paint inpainting_
