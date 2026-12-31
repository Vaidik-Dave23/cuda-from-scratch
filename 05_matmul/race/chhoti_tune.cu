// chhoti (128x128) ke 12 version, 1280 pe tune, phir top 3 sab sizes pe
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

// Double buffering, jeb 8x8, team 128x128, K=16
__global__ __maxnreg__(112) void c_lm_end_112(const float* A, const float* B, float* C, int n) {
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

// Double buffering, jeb 8x8, team 128x128, K=16
__global__ __maxnreg__(120) void c_lm_end_120(const float* A, const float* B, float* C, int n) {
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

// Double buffering, jeb 8x8, team 128x128, K=16
__global__ __maxnreg__(128) void c_lm_end_128(const float* A, const float* B, float* C, int n) {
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

// Double buffering, jeb 8x8, team 128x128, K=16
__global__ __maxnreg__(112) void c_lm_mid_112(const float* A, const float* B, float* C, int n) {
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
                if (q == 2) { ((float*)&tA[1-p][ac+0][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+1][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+2][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+3][tx/8][ty])[(tx/2)%4] = n0.w; }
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
            }
            { const int k = 4;
            float4 n0 = *(const float4*)&A[ar*n + kn + ac+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { ((float*)&tA[1-p][ac+4][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+5][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+6][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+7][tx/8][ty])[(tx/2)%4] = n0.w; }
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
            }
            { const int k = 8;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+0];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { tB[1-p][ty][0][tx] = n0; }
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
            }
            { const int k = 12;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { tB[1-p][ty][1][tx] = n0; }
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
            }
            __syncthreads();
        }
    }

    for (int l = 0; l < 8; l++) {
        *(float4*)&C[(i+l)*n + j + 0] = make_float4(c[l][0], c[l][1], c[l][2], c[l][3]);
        *(float4*)&C[(i+l)*n + j + 4] = make_float4(c[l][4], c[l][5], c[l][6], c[l][7]);
    }
}

// Double buffering, jeb 8x8, team 128x128, K=16
__global__ __maxnreg__(120) void c_lm_mid_120(const float* A, const float* B, float* C, int n) {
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
                if (q == 2) { ((float*)&tA[1-p][ac+0][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+1][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+2][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+3][tx/8][ty])[(tx/2)%4] = n0.w; }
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
            }
            { const int k = 4;
            float4 n0 = *(const float4*)&A[ar*n + kn + ac+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { ((float*)&tA[1-p][ac+4][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+5][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+6][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+7][tx/8][ty])[(tx/2)%4] = n0.w; }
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
            }
            { const int k = 8;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+0];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { tB[1-p][ty][0][tx] = n0; }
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
            }
            { const int k = 12;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { tB[1-p][ty][1][tx] = n0; }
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
            }
            __syncthreads();
        }
    }

    for (int l = 0; l < 8; l++) {
        *(float4*)&C[(i+l)*n + j + 0] = make_float4(c[l][0], c[l][1], c[l][2], c[l][3]);
        *(float4*)&C[(i+l)*n + j + 4] = make_float4(c[l][4], c[l][5], c[l][6], c[l][7]);
    }
}

// Double buffering, jeb 8x8, team 128x128, K=16
__global__ __maxnreg__(128) void c_lm_mid_128(const float* A, const float* B, float* C, int n) {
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
                if (q == 2) { ((float*)&tA[1-p][ac+0][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+1][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+2][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+3][tx/8][ty])[(tx/2)%4] = n0.w; }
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
            }
            { const int k = 4;
            float4 n0 = *(const float4*)&A[ar*n + kn + ac+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { ((float*)&tA[1-p][ac+4][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+5][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+6][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+7][tx/8][ty])[(tx/2)%4] = n0.w; }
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
            }
            { const int k = 8;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+0];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { tB[1-p][ty][0][tx] = n0; }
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
            }
            { const int k = 12;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { tB[1-p][ty][1][tx] = n0; }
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
            }
            __syncthreads();
        }
    }

    for (int l = 0; l < 8; l++) {
        *(float4*)&C[(i+l)*n + j + 0] = make_float4(c[l][0], c[l][1], c[l][2], c[l][3]);
        *(float4*)&C[(i+l)*n + j + 4] = make_float4(c[l][4], c[l][5], c[l][6], c[l][7]);
    }
}

// Double buffering, jeb 8x8, team 128x128, K=16
__global__ __maxnreg__(112) void c_ml_end_112(const float* A, const float* B, float* C, int n) {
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
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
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
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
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
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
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
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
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

// Double buffering, jeb 8x8, team 128x128, K=16
__global__ __maxnreg__(120) void c_ml_end_120(const float* A, const float* B, float* C, int n) {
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
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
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
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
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
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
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
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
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

// Double buffering, jeb 8x8, team 128x128, K=16
__global__ __maxnreg__(128) void c_ml_end_128(const float* A, const float* B, float* C, int n) {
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
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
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
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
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
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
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
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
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

// Double buffering, jeb 8x8, team 128x128, K=16
__global__ __maxnreg__(112) void c_ml_mid_112(const float* A, const float* B, float* C, int n) {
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
                if (q == 2) { ((float*)&tA[1-p][ac+0][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+1][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+2][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+3][tx/8][ty])[(tx/2)%4] = n0.w; }
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
                        c[l][m] += a[l] * b[m];
            }
            }
            { const int k = 4;
            float4 n0 = *(const float4*)&A[ar*n + kn + ac+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { ((float*)&tA[1-p][ac+4][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+5][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+6][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+7][tx/8][ty])[(tx/2)%4] = n0.w; }
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
                        c[l][m] += a[l] * b[m];
            }
            }
            { const int k = 8;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+0];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { tB[1-p][ty][0][tx] = n0; }
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
                        c[l][m] += a[l] * b[m];
            }
            }
            { const int k = 12;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { tB[1-p][ty][1][tx] = n0; }
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
                        c[l][m] += a[l] * b[m];
            }
            }
            __syncthreads();
        }
    }

    for (int l = 0; l < 8; l++) {
        *(float4*)&C[(i+l)*n + j + 0] = make_float4(c[l][0], c[l][1], c[l][2], c[l][3]);
        *(float4*)&C[(i+l)*n + j + 4] = make_float4(c[l][4], c[l][5], c[l][6], c[l][7]);
    }
}

// Double buffering, jeb 8x8, team 128x128, K=16
__global__ __maxnreg__(120) void c_ml_mid_120(const float* A, const float* B, float* C, int n) {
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
                if (q == 2) { ((float*)&tA[1-p][ac+0][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+1][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+2][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+3][tx/8][ty])[(tx/2)%4] = n0.w; }
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
                        c[l][m] += a[l] * b[m];
            }
            }
            { const int k = 4;
            float4 n0 = *(const float4*)&A[ar*n + kn + ac+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { ((float*)&tA[1-p][ac+4][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+5][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+6][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+7][tx/8][ty])[(tx/2)%4] = n0.w; }
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
                        c[l][m] += a[l] * b[m];
            }
            }
            { const int k = 8;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+0];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { tB[1-p][ty][0][tx] = n0; }
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
                        c[l][m] += a[l] * b[m];
            }
            }
            { const int k = 12;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { tB[1-p][ty][1][tx] = n0; }
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
                        c[l][m] += a[l] * b[m];
            }
            }
            __syncthreads();
        }
    }

    for (int l = 0; l < 8; l++) {
        *(float4*)&C[(i+l)*n + j + 0] = make_float4(c[l][0], c[l][1], c[l][2], c[l][3]);
        *(float4*)&C[(i+l)*n + j + 4] = make_float4(c[l][4], c[l][5], c[l][6], c[l][7]);
    }
}

// Double buffering, jeb 8x8, team 128x128, K=16
__global__ __maxnreg__(128) void c_ml_mid_128(const float* A, const float* B, float* C, int n) {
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
                if (q == 2) { ((float*)&tA[1-p][ac+0][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+1][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+2][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+3][tx/8][ty])[(tx/2)%4] = n0.w; }
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
                        c[l][m] += a[l] * b[m];
            }
            }
            { const int k = 4;
            float4 n0 = *(const float4*)&A[ar*n + kn + ac+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { ((float*)&tA[1-p][ac+4][tx/8][ty])[(tx/2)%4] = n0.x; ((float*)&tA[1-p][ac+5][tx/8][ty])[(tx/2)%4] = n0.y; ((float*)&tA[1-p][ac+6][tx/8][ty])[(tx/2)%4] = n0.z; ((float*)&tA[1-p][ac+7][tx/8][ty])[(tx/2)%4] = n0.w; }
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
                        c[l][m] += a[l] * b[m];
            }
            }
            { const int k = 8;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+0];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { tB[1-p][ty][0][tx] = n0; }
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
                        c[l][m] += a[l] * b[m];
            }
            }
            { const int k = 12;
            float4 n0 = *(const float4*)&B[(kn+ty)*n + j+4];
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                if (q == 2) { tB[1-p][ty][1][tx] = n0; }
                float4 u0 = tA[p][k+q][0][ty];  a[0] = u0.x; a[1] = u0.y; a[2] = u0.z; a[3] = u0.w;
                float4 u1 = tA[p][k+q][1][ty];  a[4] = u1.x; a[5] = u1.y; a[6] = u1.z; a[7] = u1.w;
                float4 v0 = tB[p][k+q][0][tx];  b[0] = v0.x; b[1] = v0.y; b[2] = v0.z; b[3] = v0.w;
                float4 v1 = tB[p][k+q][1][tx];  b[4] = v1.x; b[5] = v1.y; b[6] = v1.z; b[7] = v1.w;
                #pragma unroll
                for (int m = 0; m < 8; m++)
                    #pragma unroll
                    for (int l = 0; l < 8; l++)
                        c[l][m] += a[l] * b[m];
            }
            }
            __syncthreads();
        }
    }

    for (int l = 0; l < 8; l++) {
        *(float4*)&C[(i+l)*n + j + 0] = make_float4(c[l][0], c[l][1], c[l][2], c[l][3]);
        *(float4*)&C[(i+l)*n + j + 4] = make_float4(c[l][4], c[l][5], c[l][6], c[l][7]);
    }
}

#define CK(x) do { auto e = (x); if ((int)e != 0) { printf("GPU error %d, line %d\n", (int)e, __LINE__); exit(1); } } while (0)
using clk = std::chrono::steady_clock;
double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; }


int main() {
    cublasHandle_t h; CK(cublasCreate(&h));
    const char* naam[] = {"cuBLAS", "c_lm_end_112", "c_lm_end_120", "c_lm_end_128", "c_lm_mid_112", "c_lm_mid_120", "c_lm_mid_128", "c_ml_end_112", "c_ml_end_120", "c_ml_end_128", "c_ml_mid_112", "c_ml_mid_120", "c_ml_mid_128"};
    float one = 1, zero = 0;
    std::vector<int> keep;                                  // 1280 ke top 3
    for (int n : {1280, 1024, 1280, 1536, 2048, 3072, 4096}) {
        bool tune = keep.empty();
        size_t cnt = (size_t)n*n, sz = cnt*sizeof(float);
        std::vector<float> A(cnt), B(cnt), R(cnt), G(cnt);
        std::mt19937 g(7); std::uniform_real_distribution<float> d(-1, 1);
        for (auto& x : A) x = d(g);
        for (auto& x : B) x = d(g);
        float *dA, *dB, *dC, *dG;
        CK(cudaMalloc(&dA, sz)); CK(cudaMalloc(&dB, sz)); CK(cudaMalloc(&dC, sz)); CK(cudaMalloc(&dG, sz));
        CK(cudaMemcpy(dA, A.data(), sz, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dB, B.data(), sz, cudaMemcpyHostToDevice));
        dim3 grid(n/128, n/128), team(16, 16);
        std::vector<std::function<void()>> f = {
            [&] { CK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dB, n, dA, n, &zero, dG, n)); },
            [&] { c_lm_end_112<<<grid, team>>>(dA, dB, dC, n); },
            [&] { c_lm_end_120<<<grid, team>>>(dA, dB, dC, n); },
            [&] { c_lm_end_128<<<grid, team>>>(dA, dB, dC, n); },
            [&] { c_lm_mid_112<<<grid, team>>>(dA, dB, dC, n); },
            [&] { c_lm_mid_120<<<grid, team>>>(dA, dB, dC, n); },
            [&] { c_lm_mid_128<<<grid, team>>>(dA, dB, dC, n); },
            [&] { c_ml_end_112<<<grid, team>>>(dA, dB, dC, n); },
            [&] { c_ml_end_120<<<grid, team>>>(dA, dB, dC, n); },
            [&] { c_ml_end_128<<<grid, team>>>(dA, dB, dC, n); },
            [&] { c_ml_mid_112<<<grid, team>>>(dA, dB, dC, n); },
            [&] { c_ml_mid_120<<<grid, team>>>(dA, dB, dC, n); },
            [&] { c_ml_mid_128<<<grid, team>>>(dA, dB, dC, n); } };
        std::vector<int> run = {0};
        if (tune) for (size_t v = 1; v < f.size(); v++) run.push_back(v); else for (int v : keep) run.push_back(v);
        f[0](); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(G.data(), dG, sz, cudaMemcpyDeviceToHost));
        double mx = 0;
        for (int v : run) if (v) {
            CK(cudaMemset(dC, 0, sz)); f[v](); CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(R.data(), dC, sz, cudaMemcpyDeviceToHost));
            for (size_t t = 0; t < cnt; t++) { double e = std::fabs(R[t] - G[t]); if (!(e <= mx)) mx = e; }
        }
        int batch = n <= 1536 ? 20 : n == 2048 ? 8 : 2, rounds = tune ? 52 : 80, m = run.size();
        std::vector<std::vector<double>> T(f.size());
        for (int r = -4; r < rounds; r++)
            for (int q = 0; q < m; q++) {
                int v = run[(q + r + 4) % m];
                CK(cudaDeviceSynchronize()); auto a = clk::now();
                for (int t = 0; t < batch; t++) f[v]();
                CK(cudaDeviceSynchronize());
                double ms = std::chrono::duration<double, std::milli>(clk::now() - a).count()/batch;
                if (r >= 0) T[v].push_back(ms);
            }
        double nv = med(T[0]);
        std::vector<int> o(run.begin() + 1, run.end());
        if (tune) std::sort(o.begin(), o.end(), [&](int a, int b) { return med(T[a]) < med(T[b]); });
        printf("\n%s size %d   cuBLAS %.4f ms   max farq %.1e\n", tune ? "TUNING" : "FINAL ", n, nv, mx);
        for (int v : o) { int w = 0; for (int r = 0; r < rounds; r++) w += T[v][r] < T[0][r];
            printf("   %-14s %9.4f ms  %.3fx  jeeta %d/%d\n", naam[v], med(T[v]), nv/med(T[v]), w, rounds); }
        if (tune) keep.assign(o.begin(), o.begin() + 3);
        cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dG);
    }
}
