#include <cstdio>
#include <cstdlib>
#include <chrono>
#define N 1024
#define TILE 16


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


__global__ void tiled(const float* A, const float* B, float* C, int n) {
    // TODO 1: do shared table, tA aur tB, float, TILE*TILE khaane
__shared__ float tA[TILE*TILE];
__shared__ float tB[TILE*TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    // TODO 2: j aur i, matmul jaisa hi
int j= blockIdx.x *blockDim.x + threadIdx.x;
int i=blockIdx.y * blockDim.y + threadIdx.y;
    float sum = 0;
    for (int s = 0; s < n; s += TILE) {
        // TODO 3: tA[ty*TILE + tx] mein A ka number (upar wali table dekh)
tA[ty*TILE + tx]= A[i*n+s+tx];
        // TODO 4: tB[ty*TILE + tx] mein B ka number
tB[ty*TILE + tx]=B[(s+ty)*n+j];
        // TODO 5: ruko
__syncthreads();
        // TODO 6: k = 0 se TILE tak, sum mein jodo
for(int k=0;k<TILE;k++){
sum+=tA[ty*TILE+k]*tB[k*TILE +tx];
}
__syncthreads();
        //         tA se: row ty, column k.  tB se: row k, column tx
        // TODO 7: ruko
    }
    // TODO 8: C mein rakho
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

    dim3 team(TILE, TILE), teams(N / TILE, N / TILE);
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

    cudaMemset(dC, 0, size);   // purana sahi jawab mitao
    tiled<<<teams, team>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();
    t0 = ab();
    tiled<<<teams, team>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();
    double tl = ab() - t0;
    cudaMemcpy(G, dC, size, cudaMemcpyDeviceToHost);
    int galat2 = 0;
    for (int i = 0; i < N * N; i++) if (C[i] != G[i]) galat2++;
    printf("TILED galat = %d\nTILED %.1f ms\nmatmul se %.1fx tez\n", galat2, tl, gpu / tl);
}
