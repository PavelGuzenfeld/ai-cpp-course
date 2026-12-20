#include "kernels.hpp"

namespace arm_d {
namespace {

__device__ float bilinear(unsigned char const* plane, int pitch, int width, int height, int step, int channel, float x, float y)
{
    x = fminf(fmaxf(x, 0.0f), width - 1.0f);
    y = fminf(fmaxf(y, 0.0f), height - 1.0f);
    int const x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    int const x1 = min(x0 + 1, width - 1), y1 = min(y0 + 1, height - 1);
    float const fx = x - x0, fy = y - y0;
    auto const at = [&](int column, int row) { return static_cast<float>(plane[row * pitch + column * step + channel]); };
    float const top = at(x0, y0) + (at(x1, y0) - at(x0, y0)) * fx;
    float const bottom = at(x0, y1) + (at(x1, y1) - at(x0, y1)) * fx;
    return top + (bottom - top) * fy;
}

__global__ void nv12_to_planar_rgb_kernel(unsigned char const* nv12, int width, int height, float* out, int out_width, int out_height,
                                          Normalisation normalisation)
{
    int const x = blockIdx.x * blockDim.x + threadIdx.x;
    int const y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= out_width || y >= out_height) {
        return;
    }
    float const sx = (x + 0.5f) * width / out_width - 0.5f;
    float const sy = (y + 0.5f) * height / out_height - 0.5f;
    unsigned char const* chroma = nv12 + width * height;
    float const luma = bilinear(nv12, width, width, height, 1, 0, sx, sy) - 16.0f;
    float const cx = (sx + 0.5f) / 2 - 0.5f, cy = (sy + 0.5f) / 2 - 0.5f;
    float const u = bilinear(chroma, width, width / 2, height / 2, 2, 0, cx, cy) - 128.0f;
    float const v = bilinear(chroma, width, width / 2, height / 2, 2, 1, cx, cy) - 128.0f;
    float const rgb[3] = {
        1.164f * luma + 1.596f * v,
        1.164f * luma - 0.392f * u - 0.813f * v,
        1.164f * luma + 2.017f * u,
    };
    int const plane = out_width * out_height;
    for (int channel = 0; channel < 3; ++channel) {
        float const pixel = fminf(fmaxf(rgb[channel], 0.0f), 255.0f);
        out[channel * plane + y * out_width + x] = pixel * normalisation.scale[channel] + normalisation.offset[channel];
    }
}

}

cudaError_t nv12_to_planar_rgb(unsigned char const* nv12, int width, int height, float* out, int out_width, int out_height,
                               Normalisation normalisation, cudaStream_t stream)
{
    dim3 const block(16, 16);
    dim3 const grid((out_width + block.x - 1) / block.x, (out_height + block.y - 1) / block.y);
    nv12_to_planar_rgb_kernel<<<grid, block, 0, stream>>>(nv12, width, height, out, out_width, out_height, normalisation);
    return cudaGetLastError();
}

}
