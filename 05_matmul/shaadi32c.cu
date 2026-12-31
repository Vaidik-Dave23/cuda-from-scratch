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

__global__ void shaadi32c(const float* A, const float* B, float* C, int n) {
    // TODO 1: i, j   (x 4)
int i = (blockIdx.y*blockDim.y+threadIdx.y)*8;
int j = (blockIdx.x*blockDim.x+threadIdx.x)*8;
    // TODO 2: float a[4], b[4], c[4][4] = {};
float a[8][4]={};
float b[8],c[8][8]={};

__shared__ __align__(16) float tA[128][32];
__shared__ __align__(16) float tB[32][128];
int tx = threadIdx.x, ty = threadIdx.y;
int bi = blockIdx.y*128, bj = blockIdx.x*128;   // team ka kona
int ar = ty*8 + tx/2;      // A ki row jo main bharunga
int ac = (tx%2)*16; 
#pragma unroll 1
for(int k0=0;k0<n;k0+=32){
    // BHARO: har banda 2 float4 A ke, 2 float4 B ke
    for(int s=0;s<16;s+=4)
    *(float4*)&tA[ar][ac+s] = *(const float4*)&A[(bi+ar)*n + k0+ac+s];
for(int s=0;s<8;s+=4){
    *(float4*)&tB[ty][tx*8+s]    = *(const float4*)&B[(k0+ty)*n + bj+tx*8+s];
    *(float4*)&tB[ty+16][tx*8+s] = *(const float4*)&B[(k0+ty+16)*n + bj+tx*8+s];
}
    __syncthreads();

    #pragma unroll
    for(int k=0;k<32;k+=4){
        // TODO: jeb88k ka andar wala code (r loop + q loop)
for(int r=0;r<8;r++){
            float4 t=*(const float4*)&tA[ty*8+r][k];
            a[r][0]=t.x;  a[r][1]=t.y;  a[r][2]=t.z;  a[r][3]=t.w;
        }
#pragma unroll
        for(int q=0;q<4;q++){
            float4 v =*(const float4*)&tB[k+q][tx*8];
            float4 v2=*(const float4*)&tB[k+q][tx*8+4];
            b[0]=v.x;  b[1]=v.y;  b[2]=v.z;  b[3]=v.w;
            b[4]=v2.x; b[5]=v2.y; b[6]=v2.z; b[7]=v2.w;
	    for(int l=0;l<8;l++){
                for(int m=0;m<8;m++){
                    c[l][m]+=a[l][q]*b[m];
                }
            }
}
}
    __syncthreads();
}
        // TODO 4: r, s loop: c[r][s] ko C mein rakho
for(int l=0;l<8;l++){
*(float4*)&C[(i+l)*n + j]     = make_float4(c[l][0], c[l][1], c[l][2], c[l][3]);
*(float4*)&C[(i+l)*n + j + 4] = make_float4( c[l][4] , c[l][5] , c[l][6] , c[l][7] );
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
    shaadi32c<<<dim3(N/128, N/128), team2>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();
    t0 = ab();
    shaadi32c<<<dim3(N/128, N/128), team2>>>(dA, dB, dC, N);
    cudaDeviceSynchronize();
    double jb5 = ab() - t0;
    cudaMemcpy(G, dC, size, cudaMemcpyDeviceToHost);
    int galat5 = 0;
    for (int i = 0; i < N * N; i++) if (C[i] != G[i]) galat5++;
    printf("SHAADI32C galat = %d\nSHAADI32C %.1f ms\nmatmul se %.1fx tez\n", galat5, jb5, gpu / jb5);
}
