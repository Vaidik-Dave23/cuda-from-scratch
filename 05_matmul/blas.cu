#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#define N 1024
int main() {
    size_t size = N * N * sizeof(float);
    float *A = (float*)malloc(size), *B = (float*)malloc(size), *G = (float*)malloc(size);
    for (int i = 0; i < N * N; i++) { A[i] = rand() % 10; B[i] = rand() % 10; }
    float *dA, *dB, *dC;
    cudaMalloc(&dA, size); cudaMalloc(&dB, size); cudaMalloc(&dC, size);
    cudaMemcpy(dA, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, size, cudaMemcpyHostToDevice);
    cublasHandle_t h;
    cublasCreate(&h);
    float ek = 1, zero = 0;
    for (int r = 0; r < 2; r++)
        cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &ek, dB, N, dA, N, &zero, dC, N);
    cudaDeviceSynchronize();
    cudaMemcpy(G, dC, size, cudaMemcpyDeviceToHost);
    int galat = 0;
    for (int i = 0; i < N; i += 16)
        for (int j = 0; j < N; j++) {
            float sum = 0;
            for (int k = 0; k < N; k++) sum += A[i*N + k] * B[k*N + j];
            if (sum != G[i*N + j]) galat++;
        }
    printf("cuBLAS galat = %d\n", galat);
}
