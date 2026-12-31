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

__global__ void jeb2(const float* A, const float* B, float* C, int n) {
    // TODO 1: i aur j, purana formula x 2
int i = (blockIdx.y*blockDim.y+threadIdx.y)*2;
int j = (blockIdx.x*blockDim.x+threadIdx.x)*2;
    // TODO 2: c00, c01, c10, c11 = 0
float c00=0,c01=0,c10=0,c11=0;
    // TODO 3: k loop: a0, a1, b0, b1 lao, phir teri 4 lines
for(int k=0;k<n;k++){
float a0=A[i*n+k];
float a1=A[(i+1)*n+k];
float b0=B[k*n+j];
float b1=B[k*n+(j+1)];
c00+=a0*b0;
c01+=a0*b1;
c10+=a1*b0;
c11+=a1*b1;
}


    // TODO 4: chaaron ko C mein rakho
    //         c00 -> row i, col j        c01 -> row i, col j+1
    //         c10 -> row i+1, col j      c11 -> row i+1, col j+1

C[i*n+j]=c00;
C[i*n+j+1]=c01;
C[(i+1)*n+j]=c10;
C[(i+1)*n+j+1]=c11;



}

__global__ void jeb4(const float* A, const float* B, float* C, int n) {
    // TODO 1: i, j   (x 4)
int i = (blockIdx.y*blockDim.y+threadIdx.y)*4;
int j = (blockIdx.x*blockDim.x+threadIdx.x)*4;
    // TODO 2: float a[4], b[4], c[4][4] = {};
float a[4],b[4],c[4][4]={};
    // TODO 3: k loop {
for(int k=0;k<n;k++){


    //            r loop: a[r] lao
    //            s loop: b[s] lao
    //            r, s loop: c[r][s] += ?
for(int r=0;r<4;r++){
a[r]=A[(i+r)*n+k];
}
for(int s=0;s<4;s++){
b[s]=B[k*n+j+s];
}
for(int l=0;l<4;l++){
for(int m=0;m<4;m++){
c[l][m]+=a[l]*b[m];
}
}
         }
    // TODO 4: r, s loop: c[r][s] ko C mein rakho
for(int l=0;l<4;l++){
for(int m=0;m<4;m++){
C[(i+l)*n+(j+m)]=c[l][m];
}
}


}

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



    cudaMemset(dC, 0, size);
    dim3 team2(16, 16), teams2(N / 32, N / 32);   // aadhe bande dono taraf
    jeb2<<<teams2, team2>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();
    t0 = ab();
    jeb2<<<teams2, team2>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();
    double jb = ab() - t0;
    cudaMemcpy(G, dC, size, cudaMemcpyDeviceToHost);
    int galat3 = 0;
    for (int i = 0; i < N * N; i++) if (C[i] != G[i]) galat3++;
    printf("JEB galat = %d\nJEB %.1f ms\nmatmul se %.1fx tez\n", galat3, jb, gpu / jb);


    cudaMemset(dC, 0, size);
    dim3 teams4(N / 64, N / 64);
    jeb4<<<teams4, team2>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();
    t0 = ab();
    jeb4<<<teams4, team2>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();
    double jb4 = ab() - t0;
    cudaMemcpy(G, dC, size, cudaMemcpyDeviceToHost);
    int galat4 = 0;
    for (int i = 0; i < N * N; i++) if (C[i] != G[i]) galat4++;
    printf("JEB4 galat = %d\nJEB4 %.1f ms\nmatmul se %.1fx tez\n", galat4, jb4, gpu / jb4);


    cudaMemset(dC, 0, size);
    j16rowlmend<<<dim3(N/256, N/128), team2>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();
    t0 = ab();
    j16rowlmend<<<dim3(N/256, N/128), team2>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();
    double jb5 = ab() - t0;
    cudaMemcpy(G, dC, size, cudaMemcpyDeviceToHost);
    int galat5 = 0;
    for (int i = 0; i < N * N; i++) if (C[i] != G[i]) galat5++;
    printf("J16ROWLMEND galat = %d\nJ16ROWLMEND %.1f ms\nmatmul se %.1fx tez\n", galat5, jb5, gpu / jb5);
}
