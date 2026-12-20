#pragma once

#include <cuda_runtime_api.h>

namespace arm_d {

/// Per RGB channel, output = pixel * scale + offset with pixel in 0..255.
struct Normalisation {
    float scale[3];
    float offset[3];
};

/// NV12 BT.601 limited range in, bilinear stretch with half-pixel centres as cv2.resize, planar float RGB out.
cudaError_t nv12_to_planar_rgb(unsigned char const* nv12, int width, int height, float* out, int out_width, int out_height,
                               Normalisation normalisation, cudaStream_t stream);

}
