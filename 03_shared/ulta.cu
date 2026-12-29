#include <cstdio>

__global__ void ulta(const float* a, float* c) {
    __shared__ float table[8];
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;

    table[t] = a[i];         // apna number table pe rakho
    __syncthreads();         // sabka intezaar
    c[i] = table[7 - t];     // saamne wale ka number uthao
}

int main() {
    int n = 8, B = 8;
    size_t bytes = n * sizeof(float);
    float a[8] = {0,1,2,3,4,5,6,7}, c[8];
    float *da, *dc;
    cudaMalloc(&da, bytes);
    cudaMalloc(&dc, bytes);
    cudaMemcpy(da, a, bytes, cudaMemcpyHostToDevice);

    ulta<<<n / B, B>>>(da, dc);

    cudaMemcpy(c, dc, bytes, cudaMemcpyDeviceToHost);
    for (int i = 0; i < n; i++) printf("%.0f ", c[i]);
    printf("\n");
    cudaFree(da); cudaFree(dc);
}
