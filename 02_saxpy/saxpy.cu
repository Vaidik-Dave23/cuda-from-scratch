#include <cstdio>
#include <cstdlib>

__global__ void saxpy(float k, const float* a, const float* b, float* c, int n) {
    // i nikaal
int i = blockIdx.x * blockDim.x + threadIdx.x;
    // check laga ke k * a + b
if(i<n) c[i]= k*a[i] + b[i];
}


int main(){
int n= 5000 , B=256;
float k=3;
size_t bytes = n * sizeof(float);
float *a= (float*)malloc(bytes);
float *b=(float*)malloc(bytes);
float *c=(float*)malloc(bytes);
for(int i=0;i<n;i++){
a[i]=i;
b[i]=3*i;
}

float *da,*db,*dc;
cudaMalloc(&da,bytes);
cudaMalloc(&db,bytes);
cudaMalloc(&dc,bytes);

cudaMemcpy(da,a,bytes,cudaMemcpyHostToDevice);
cudaMemcpy(db,b,bytes,cudaMemcpyHostToDevice);

int blocks= (n+B-1)/B;

saxpy<<<blocks,B>>>(k,da,db,dc,n);
cudaMemcpy(c,dc,bytes,cudaMemcpyDeviceToHost);

int galat=0;
for(int i=0;i<n;i++){
if (c[i] !=k*a[i] + b[i]) galat++;
}
printf("blocks = %d , last = %.0f , galat = %d",blocks,c[4999],galat);

cudaFree(da) ;
cudaFree(db);
cudaFree(dc);
free(a);
free(b);
free(c);

}
