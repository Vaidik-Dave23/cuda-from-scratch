#include <cstdio>

__global__ void ulta(const float* a, float* c){
int t= threadIdx.x;
__shared__ float table[4];
int i= blockIdx.x * blockDim.x + threadIdx.x;
table[t]=a[i];
__syncthreads();
c[i]=table[3-t];
}

int main() {
    int n = 8, B = 4;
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




