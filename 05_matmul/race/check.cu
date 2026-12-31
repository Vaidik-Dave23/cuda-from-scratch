#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
// Double buffering, jeb 8x16, team 128x256, K=16
__global__ void j16rowlmend(const float* A, const float* B, float* C, int n) {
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

#define CK(x) do { auto e = (x); if ((int)e != 0) { printf("GPU error %d, line %d\n", (int)e, __LINE__); exit(1); } } while (0)
using clk = std::chrono::steady_clock;
double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }
double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; }

int main() {
    cublasHandle_t h; CK(cublasCreate(&h));
    printf("%6s %12s %12s %10s %16s %12s\n", "size", "tera ms", "cuBLAS ms", "tera/NV", "tera jeeta", "max farq");
    for (int n : {1024, 1280, 1536, 2048, 3072, 4096}) {
        size_t cnt = (size_t)n*n, sz = cnt*sizeof(float);
        std::vector<float> A(cnt), B(cnt), C1(cnt), C2(cnt);
        std::mt19937 g(7); std::uniform_real_distribution<float> d(-1, 1);
        for (auto& x : A) x = d(g);
        for (auto& x : B) x = d(g);
        float *dA, *dB, *d1, *d2;
        CK(cudaMalloc(&dA, sz)); CK(cudaMalloc(&dB, sz)); CK(cudaMalloc(&d1, sz)); CK(cudaMalloc(&d2, sz));
        CK(cudaMemcpy(dA, A.data(), sz, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dB, B.data(), sz, cudaMemcpyHostToDevice));
        CK(cudaMemset(d1, 0, sz)); CK(cudaMemset(d2, 0, sz));
        float one = 1, zero = 0;
        auto mera = [&] { j16rowlmend<<<dim3(n/256, n/128), dim3(16, 16)>>>(dA, dB, d1, n); };
        // row-major C = A*B  <=>  column-major mein B, A ulte
        auto nv = [&] { CK(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dB, n, dA, n, &zero, d2, n)); };
        int batch = n <= 1536 ? 30 : n == 2048 ? 8 : 2, rounds = 41;
        auto naapo = [&](auto f) { CK(cudaDeviceSynchronize()); auto a = clk::now();
            for (int i = 0; i < batch; i++) f(); CK(cudaDeviceSynchronize()); return ms(a, clk::now())/batch; };
        for (int i = 0; i < 5; i++) { naapo(mera); naapo(nv); }          // garam karo
        std::vector<double> t1, t2; int wins = 0;
        for (int r = 0; r < rounds; r++) {
            double x, y;
            if (r & 1) { x = naapo(mera); y = naapo(nv); } else { y = naapo(nv); x = naapo(mera); }
            t1.push_back(x); t2.push_back(y); wins += x < y;
        }
        CK(cudaGetLastError());
        CK(cudaMemcpy(C1.data(), d1, sz, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(C2.data(), d2, sz, cudaMemcpyDeviceToHost));
        double mx = 0; for (size_t i = 0; i < cnt; i++) mx = std::max(mx, (double)std::fabs(C1[i] - C2[i]));
        { size_t z = 0, nn = 0, r = n-3, q = n-5; double cpu = 0;
          for (size_t t = 0; t < cnt; t++) { z += C1[t] == 0; nn += std::isnan(C1[t]) || std::isnan(C2[t]); }
          for (size_t k = 0; k < (size_t)n; k++) cpu += (double)A[r*n+k] * B[k*n+q];
          printf("  check: tera %.5f  cuBLAS %.5f  CPU %.5f  zero %zu  nan %zu\n", C1[r*n+q], C2[r*n+q], cpu, z, nn); }
        printf("%6d %12.4f %12.4f %10.3f %13d/%d %12.2e\n", n, med(t1), med(t2), med(t1)/med(t2), wins, rounds, mx);
        cudaFree(dA); cudaFree(dB); cudaFree(d1); cudaFree(d2);
    }
}
