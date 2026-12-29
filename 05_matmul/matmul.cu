#include <cstdio>
#include <cstdlib>
#include <chrono>
#define N 1024

__global__ void matmul(const float* A, const float* B, float* C, int n) {
    // TODO 1: j nikaalo (.x se, wahi block wala formula)
int j= blockIdx.x *blockDim.x + threadIdx.x;
    // TODO 2: i nikaalo (.y se)
int i=blockIdx.y * blockDim.y + threadIdx.y;
    // TODO 3: sum = 0, k ka loop, C mein rakho
float sum=0;
for(int k=0;k<n;k++){
sum+=A[i*n +k]*B[k*n +j];
}
C[i*n +j]=sum;
}

double ab() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

int main() {
    size_t size = N * N * sizeof(float);
    float *A = (float*)malloc(size), *B = (float*)malloc(size);
    float *C = (float*)malloc(size), *G = (float*)malloc(size);
    for (int i = 0; i < N * N; i++) { A[i] = rand() % 10; B[i] = rand() % 10; }

    double t0 = ab();
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            float sum = 0;
            for (int k = 0; k < N; k++) sum += A[i*N + k] * B[k*N + j];
            C[i*N + j] = sum;
        }
    double cpu = ab() - t0;

    float *dA, *dB, *dC;
    cudaMalloc(&dA, size); cudaMalloc(&dB, size); cudaMalloc(&dC, size);
    cudaMemcpy(dA, A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, B, size, cudaMemcpyHostToDevice);

    dim3 team(16, 16), teams(N / 16, N / 16);
    matmul<<<teams, team>>>(dA, dB, dC, N);   // warm-up
    cudaDeviceSynchronize();
    t0 = ab();
    matmul<<<teams, team>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();
    double gpu = ab() - t0;

    cudaMemcpy(G, dC, size, cudaMemcpyDeviceToHost);
    int galat = 0;
    for (int i = 0; i < N * N; i++) if (C[i] != G[i]) galat++;
    printf("galat = %d\nCPU %.1f ms\nGPU %.1f ms\n%.0fx tez\n", galat, cpu, gpu, cpu / gpu);
}
