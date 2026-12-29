#include <cstdio>
#include <cstdlib>
#define STEPS 10000
#define N 1024

__global__ void almari(const int* a, int* out, long long* time) {
    int p = 0;
    long long start = clock64();
    for (int k = 0; k < STEPS; k++) p = a[p];
    *out = p;
    *time = clock64() - start;
}

__global__ void table_wala(const int* a, int* out, long long* time) {

    // TODO 1: shared table banao, N khaane, int
__shared__ int table[N];

    // TODO 2: loop se a ke N numbers table pe rakho
for(int i=0;i<N;i++) table[i]=a[i];
    // TODO 3: almari jaisa hi, par chain table pe chalao
int p = 0;
    long long start = clock64();
    for (int k = 0; k < STEPS; k++) p = table[p];
    *out = p;
    *time = clock64() - start;
}

int* banao(int n, int kadam) {
    int* h = (int*)malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) h[i] = (i + kadam) % n;
    int* d;
    cudaMalloc(&d, n * sizeof(int));
    cudaMemcpy(d, h, n * sizeof(int), cudaMemcpyHostToDevice);
    free(h);
    return d;
}

void dikhao(const char* naam, long long* time) {
    long long t;
    cudaMemcpy(&t, time, sizeof(t), cudaMemcpyDeviceToHost);
    printf("%-14s %.1f cycles/read\n", naam, (double)t / STEPS);
}

int main() {
    int* chhoti = banao(N, 17);
    int* badi = banao(64 * 1024 * 1024, 4099);
    int* out; long long* time;
    cudaMalloc(&out, sizeof(int));
    cudaMalloc(&time, sizeof(long long));

    table_wala<<<1, 1>>>(chhoti, out, time);
    dikhao("table", time);
    almari<<<1, 1>>>(chhoti, out, time);
    dikhao("almari chhoti", time);
    almari<<<1, 1>>>(badi, out, time);
    dikhao("almari badi", time);
}
