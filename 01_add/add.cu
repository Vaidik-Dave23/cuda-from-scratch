#include <cstdio>
#include <cstdlib>

__global__ void add(const float* a, const float* b, float* c, int n) {
    // TODO 1: apna i nikaal, check laga, jod kar (2 line)
int i = blockIdx.x * blockDim.x + threadIdx.x;
if(i<n) c[i] =a[i] + b[i];
}

int main() {
    int n = 1000, B = 256;
    size_t bytes = n * sizeof(float);

    float *a = (float*)malloc(bytes), *b = (float*)malloc(bytes), *c = (float*)malloc(bytes);
    for (int i = 0; i < n; i++) { a[i] = i; b[i] = 2 * i; }

    float *da, *db, *dc;               // d = device, yaani GPU wale
    cudaMalloc(&da, bytes);
    cudaMalloc(&db, bytes);
    cudaMalloc(&dc, bytes);

    cudaMemcpy(da, a, bytes, cudaMemcpyHostToDevice);   // (kahan, kahan se, kitna, direction)
    cudaMemcpy(db, b, bytes, cudaMemcpyHostToDevice);

    int blocks = (n+B -1)/B;  // TODO 2: n aur B se nikaal, upar round karke
	
    add<<<blocks, B>>>(da, db, dc, n);

    // TODO 3: dc ko wapas c me la
cudaMemcpy(c, dc, bytes, cudaMemcpyDeviceToHost);
    int galat = 0;
    for (int i = 0; i < n; i++) if (c[i] != 3 * i) galat++;
    printf("blocks=%d  c[999]=%.0f  galat=%d\n", blocks, c[999], galat);

    cudaFree(da); cudaFree(db); cudaFree(dc);
    free(a); free(b); free(c);
}

