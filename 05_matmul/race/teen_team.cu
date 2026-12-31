// Teen team size vs cuBLAS, wall-clock
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

// Double buffering, jeb 8x16, team 128x256, K=16
__global__ __maxnreg__(208) void badi(const float* A, const float* B, float* C, int n) {
    int tx = threadIdx.x, ty = threadIdx.y;
    int i  = (blockIdx.y*16 + ty)*8;
    int j  = (blockIdx.x*16 + tx)*16;
    int ar = i + tx/2;                        // A ki row jo main bharunga
    int ac = (tx%2)*8;
    float a[8], b[16], c[8][16] = {};
    __shared__ float4 tA[2][16][2][16];   // [table][k][r/4][ty], palti hui
    __shared__ float4 tB[2][16][4][16];        // [table][k][hissa][tx]

    int kn = 0;                               // pehli table haath se
    { float4 f = *(const float4*)&A[ar*n + kn + ac+0]; ((float*)&tA[0][ac+0][tx/8][ty])[(tx/2)%4] = f.x; ((float*)&tA[0][ac+1][tx/8][ty])[(tx/2)%4] = f.y; ((float*)&tA[0][ac+2][tx/8][ty])[(tx/2)%4] = f.z; ((float*)&tA[0][ac+3][tx/8][ty])[(tx/2)%4] = f.w; }
    { float4 f = *(const float4*)&A[ar*n + kn + ac+4]; ((float*)&tA[0][ac+4][tx/8][ty])[(tx/2)%4] = f.x; ((float*)&tA[0][ac+5][tx/8][ty])[(tx/2)%4] = f.y; ((float*)&tA[0][ac+6][tx/8][ty])[(tx/2)%4] = f.z; ((float*)&tA[0][ac+7][tx/8][ty])[(tx/2)%4] = f.w; }
    { float4 f = *(const float4*)&B[(kn+ty)*n + j+0]; tB[0][ty][0][tx] = f; }
    { float4 f = *(const float4*)&B[(kn+ty)*n + j+4]; tB[0][ty][1][tx] = f; }
    { float4 f = *(const float4*)&B[(kn+ty)*n + j+8]; tB[0][ty][2][tx] = f; }
    { float4 f = *(const float4*)&B[(kn+ty)*n + j+12]; tB[0][ty][3][tx] = f; }
    __syncthreads();

    #pragma unroll 1
    for (int k0 = 0; k0 < n; k0 += 32) {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            kn = k0 + (p+1)*16;
            if (kn >= n) kn = 0;              // aakhri baar faltu, par safe
            { const int k = 0;
            float4 n0 = *(const float4*)&A[ar*n + kn + ac+0];
            float4 n1 = *(const float4*)&B[(kn+ty)*n + j+0];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                float4 v2 = tB[p][k+q][2][tx];  b[8] = v2.x; b[9] = v2.y; b[10] = v2.z; b[11] = v2.w;
                float4 v3 = tB[p][k+q][3][tx];  b[12] = v3.x; b[13] = v3.y; b[14] = v3.z; b[15] = v3.w;
                #pragma unroll
                for (int l = 0; l < 8; l++)
                    #pragma unroll
                    for (int m = 0; m < 16; m++)
                        c[l][m] += a[l] * b[m];
            }
            ((float*)&tA[1-p][ac+0][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+1][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+2][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+3][tx/8][ty])[(tx/2)%4] = n0.w;
            tB[1-p][ty][0][tx] = n1;
            }
            { const int k = 4;
            float4 n0 = *(const float4*)&A[ar*n + kn + ac+4];
            float4 n1 = *(const float4*)&B[(kn+ty)*n + j+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                float4 v2 = tB[p][k+q][2][tx];  b[8] = v2.x; b[9] = v2.y; b[10] = v2.z; b[11] = v2.w;
                float4 v3 = tB[p][k+q][3][tx];  b[12] = v3.x; b[13] = v3.y; b[14] = v3.z; b[15] = v3.w;
                #pragma unroll
                for (int l = 0; l < 8; l++)
                    #pragma unroll
                    for (int m = 0; m < 16; m++)
                        c[l][m] += a[l] * b[m];
            }
            ((float*)&tA[1-p][ac+4][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+5][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+6][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+7][tx/8][ty])[(tx/2)%4] = n0.w;
            tB[1-p][ty][1][tx] = n1;
            }
            { const int k = 8;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+8];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                float4 v2 = tB[p][k+q][2][tx];  b[8] = v2.x; b[9] = v2.y; b[10] = v2.z; b[11] = v2.w;
                float4 v3 = tB[p][k+q][3][tx];  b[12] = v3.x; b[13] = v3.y; b[14] = v3.z; b[15] = v3.w;
                #pragma unroll
                for (int l = 0; l < 8; l++)
                    #pragma unroll
                    for (int m = 0; m < 16; m++)
                        c[l][m] += a[l] * b[m];
            }
            tB[1-p][ty][2][tx] = n0;
            }
            { const int k = 12;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+12];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                float4 v2 = tB[p][k+q][2][tx];  b[8] = v2.x; b[9] = v2.y; b[10] = v2.z; b[11] = v2.w;
                float4 v3 = tB[p][k+q][3][tx];  b[12] = v3.x; b[13] = v3.y; b[14] = v3.z; b[15] = v3.w;
                #pragma unroll
                for (int l = 0; l < 8; l++)
                    #pragma unroll
                    for (int m = 0; m < 16; m++)
                        c[l][m] += a[l] * b[m];
            }
            tB[1-p][ty][3][tx] = n0;
            }
            __syncthreads();
        }
    }

    for (int l = 0; l < 8; l++) {
        *(float4*)&C[(i+l)*n + j + 0] = make_float4(c[l][0], c[l][1], c[l][2], c[l][3]);
        *(float4*)&C[(i+l)*n + j + 4] = make_float4(c[l][4], c[l][5], c[l][6], c[l][7]);
        *(float4*)&C[(i+l)*n + j + 8] = make_float4(c[l][8], c[l][9], c[l][10], c[l][11]);
        *(float4*)&C[(i+l)*n + j + 12] = make_float4(c[l][12], c[l][13], c[l][14], c[l][15]);
    }
}

// Double buffering, jeb 8x8, team 128x128, K=16
__global__ __maxnreg__(128) void chhoti(const float* A, const float* B, float* C, int n) {
    int tx = threadIdx.x, ty = threadIdx.y;
    int i  = (blockIdx.y*16 + ty)*8;
    int j  = (blockIdx.x*16 + tx)*8;
    int ar = i + tx/2;                        // A ki row jo main bharunga
    int ac = (tx%2)*8;
    float a[8], b[8], c[8][8] = {};
    __shared__ float4 tA[2][16][2][16];   // [table][k][r/4][ty], palti hui
    __shared__ float4 tB[2][16][2][16];        // [table][k][hissa][tx]

    int kn = 0;                               // pehli table haath se
    { float4 f = *(const float4*)&A[ar*n + kn + ac+0]; ((float*)&tA[0][ac+0][tx/8][ty])[(tx/2)%4] = f.x; ((float*)&tA[0][ac+1][tx/8][ty])[(tx/2)%4] = f.y; ((float*)&tA[0][ac+2][tx/8][ty])[(tx/2)%4] = f.z; ((float*)&tA[0][ac+3][tx/8][ty])[(tx/2)%4] = f.w; }
    { float4 f = *(const float4*)&A[ar*n + kn + ac+4]; ((float*)&tA[0][ac+4][tx/8][ty])[(tx/2)%4] = f.x; ((float*)&tA[0][ac+5][tx/8][ty])[(tx/2)%4] = f.y; ((float*)&tA[0][ac+6][tx/8][ty])[(tx/2)%4] = f.z; ((float*)&tA[0][ac+7][tx/8][ty])[(tx/2)%4] = f.w; }
    { float4 f = *(const float4*)&B[(kn+ty)*n + j+0]; tB[0][ty][0][tx] = f; }
    { float4 f = *(const float4*)&B[(kn+ty)*n + j+4]; tB[0][ty][1][tx] = f; }
    __syncthreads();

    #pragma unroll 1
    for (int k0 = 0; k0 < n; k0 += 32) {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            kn = k0 + (p+1)*16;
            if (kn >= n) kn = 0;              // aakhri baar faltu, par safe
            { const int k = 0;
            float4 n0 = *(const float4*)&A[ar*n + kn + ac+0];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int l = 0; l < 8; l++)
                    #pragma unroll
                    for (int m = 0; m < 8; m++)
                        c[l][m] += a[l] * b[m];
            }
            ((float*)&tA[1-p][ac+0][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+1][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+2][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+3][tx/8][ty])[(tx/2)%4] = n0.w;
            }
            { const int k = 4;
            float4 n0 = *(const float4*)&A[ar*n + kn + ac+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int l = 0; l < 8; l++)
                    #pragma unroll
                    for (int m = 0; m < 8; m++)
                        c[l][m] += a[l] * b[m];
            }
            ((float*)&tA[1-p][ac+4][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+5][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+6][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+7][tx/8][ty])[(tx/2)%4] = n0.w;
            }
            { const int k = 8;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+0];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int l = 0; l < 8; l++)
                    #pragma unroll
                    for (int m = 0; m < 8; m++)
                        c[l][m] += a[l] * b[m];
            }
            tB[1-p][ty][0][tx] = n0;
            }
            { const int k = 12;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int l = 0; l < 8; l++)
                    #pragma unroll
                    for (int m = 0; m < 8; m++)
                        c[l][m] += a[l] * b[m];
            }
            tB[1-p][ty][1][tx] = n0;
            }
            __syncthreads();
        }
    }

    for (int l = 0; l < 8; l++) {
        *(float4*)&C[(i+l)*n + j + 0] = make_float4(c[l][0], c[l][1], c[l][2], c[l][3]);
        *(float4*)&C[(i+l)*n + j + 4] = make_float4(c[l][4], c[l][5], c[l][6], c[l][7]);
    }
}

// Double buffering, jeb 8x8, team 160x160 (20x20 bande), K=16. 1280 ko 64 barabar team mein baantta hai.
// Table ke 1280 float4 ko 400 bande baari-baari se bharte hain: number t, t+400, t+800, t+1200.
__global__ __maxnreg__(128) void barabar(const float* A, const float* B, float* C, int n) {
    int tx = threadIdx.x, ty = threadIdx.y, id = ty*20 + tx;
    int bi = blockIdx.y*160, bj = blockIdx.x*160;
    int i = bi + ty*8, j = bj + tx*8;
    float a[8], b[8], c[8][8] = {};
    __shared__ float4 tA[2][16][2][20];       // [table][k][r/4][ty], palti hui
    __shared__ float4 tB[2][16][2][20];       // [table][k][aadha][tx]

    auto lao = [&](int s, int kn) -> float4 {
        int f = id + s*400;
        if (f < 640)  return *(const float4*)&A[(bi + f/4)*n + kn + (f%4)*4];
        f -= 640;
        if (f < 640)  return *(const float4*)&B[(kn + f/40)*n + bj + (f%40)*4];
        return make_float4(0, 0, 0, 0);
    };
    auto rakho = [&](int s, int p, float4 v) {
        int f = id + s*400;
        if (f < 640) {
            int r = f/4, k = (f%4)*4;
            ((float*)&tA[p][k  ][(r%8)/4][r/8])[r%4] = v.x;
            ((float*)&tA[p][k+1][(r%8)/4][r/8])[r%4] = v.y;
            ((float*)&tA[p][k+2][(r%8)/4][r/8])[r%4] = v.z;
            ((float*)&tA[p][k+3][(r%8)/4][r/8])[r%4] = v.w;
            return;
        }
        f -= 640;
        if (f < 640) tB[p][f/40][(f%40)%2][(f%40)/2] = v;
    };

    #pragma unroll
    for (int s = 0; s < 4; s++) rakho(s, 0, lao(s, 0));
    __syncthreads();

    #pragma unroll 1
    for (int k0 = 0; k0 < n; k0 += 32) {
        #pragma unroll
        for (int p = 0; p < 2; p++) {
            int kn = k0 + (p+1)*16;
            if (kn >= n) kn = 0;              // aakhri baar faltu, par safe
            #pragma unroll
            for (int s = 0; s < 4; s++) {
                int k = 4*s;
                float4 nx = lao(s, kn);
                #pragma unroll
                for (int q = 0; q < 4; q++) {
                float4 u0 = tA[p][k+q][0][ty]; a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty]; a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx]; b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx]; b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int l = 0; l < 8; l++)
                    #pragma unroll
                    for (int m = 0; m < 8; m++)
                        c[l][m] += a[l] * b[m];
                }
                rakho(s, 1-p, nx);
            }
            __syncthreads();
        }
    }
    for (int l = 0; l < 8; l++) {
        *(float4*)&C[(i+l)*n + j]     = make_float4(c[l][0], c[l][1], c[l][2], c[l][3]);
        *(float4*)&C[(i+l)*n + j + 4] = make_float4(c[l][4], c[l][5], c[l][6], c[l][7]);
    }
}

#define CK(x) do { auto e = (x); if ((int)e != 0) { printf("GPU error %d, line %d\n", (int)e, __LINE__); exit(1); } } while (0)
using clk = std::chrono::steady_clock;
double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; }

int main() {
    cublasHandle_t h; CK(cublasCreate(&h));
    int ver = 0; cublasGetVersion(h, &ver);
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    printf("%s, %d SM, cuBLAS %d\n", pr.name, pr.multiProcessorCount, ver);
    printf("ms mein, bracket mein cuBLAS se kitna guna tez (1 se upar = jeet)\n");
    printf("%6s %9s %16s %16s %16s %10s\n", "size", "cuBLAS", "badi 128x256", "chhoti 128x128", "barabar 160x160", "max farq");
    for (int n : {1024, 1280, 1536, 2048, 3072, 4096}) {
        size_t cnt = (size_t)n*n, sz = cnt*sizeof(float);
        std::vector<float> A(cnt), B(cnt), R(cnt), G(cnt);
        std::mt19937 g(7); std::uniform_real_distribution<float> d(-1, 1);
        for (auto& x : A) x = d(g);
        for (auto& x : B) x = d(g);
        float *dA, *dB, *dC, *dG;
        CK(cudaMalloc(&dA, sz)); CK(cudaMalloc(&dB, sz)); CK(cudaMalloc(&dC, sz)); CK(cudaMalloc(&dG, sz));
        CK(cudaMemcpy(dA, A.data(), sz, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dB, B.data(), sz, cudaMemcpyHostToDevice));
        float one = 1, zero = 0;
        std::vector<std::function<void()>> f = {
            [&] { CK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dB, n, dA, n, &zero, dG, n)); },
            [&] { badi<<<dim3(n/256, n/128), dim3(16, 16)>>>(dA, dB, dC, n); },
            [&] { chhoti<<<dim3(n/128, n/128), dim3(16, 16)>>>(dA, dB, dC, n); } };
        if (n % 160 == 0) f.push_back([&] { barabar<<<dim3(n/160, n/160), dim3(20, 20)>>>(dA, dB, dC, n); });
        // pehle jawab check
        f[0](); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(G.data(), dG, sz, cudaMemcpyDeviceToHost));
        double mx = 0;
        for (size_t v = 1; v < f.size(); v++) {
            CK(cudaMemset(dC, 0, sz)); f[v](); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(R.data(), dC, sz, cudaMemcpyDeviceToHost));
            for (size_t t = 0; t < cnt; t++) { double e = std::fabs(R[t] - G[t]); if (!(e <= mx)) mx = e; }
        }
        int batch = n <= 1536 ? 30 : n == 2048 ? 8 : 2, rounds = 40;
        std::vector<std::vector<double>> T(f.size());
        for (int r = -4; r < rounds; r++)
            for (size_t q = 0; q < f.size(); q++) {
                size_t v = (q + r + 4) % f.size();            // har round mein order ghumao
                CK(cudaDeviceSynchronize()); auto a = clk::now();
                for (int t = 0; t < batch; t++) f[v]();
                CK(cudaDeviceSynchronize());
                double ms = std::chrono::duration<double, std::milli>(clk::now() - a).count()/batch;
                if (r >= 0) T[v].push_back(ms);
            }
        double nv = med(T[0]);
        printf("%6d %9.4f", n, nv);
        for (size_t v = 1; v < 4; v++)
            if (v < f.size()) printf(" %8.4f (%.2fx)", med(T[v]), nv/med(T[v])); else printf(" %16s", "-");
        printf(" %10.1e\n", mx);
        cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dG);
    }
}
