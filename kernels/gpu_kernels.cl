// Aurora Engine v2.0 - GPU Kernels
// Optimized for Adreno/Mali GPUs

__kernel void rms_norm_kernel(__global float* out, __global float* in, __global float* weight, int dim, float eps) {
    int i = get_global_id(0);
    float sum = 0.0f;
    for (int j = 0; j < dim; ++j) {
        float val = in[i * dim + j];
        sum += val * val;
    }
    float scale = rsqrt(sum / (float)dim + eps);
    for (int j = 0; j < dim; ++j) {
        out[i * dim + j] = in[i * dim + j] * scale * weight[j];
    }
}

__kernel void matmul_fp32_kernel(__global float* y, __global float* x, __global float* w, int K, int N) {
    int n = get_global_id(0);
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) {
        sum += x[k] * w[n * K + k];
    }
    y[n] = sum;
}
