#include<iostream>
#include<cuda_runtime.h>

__global__ void vec_add(float* a,float* b,float* c,int n){
    float *A_d,*B_d,*C_d;
    int size=n*sizeof(float);

    cudaMalloc((void**)&A_d,size);
    cudaMalloc((void**)&B_d,size);
    cudaMalloc((void**)&C_d,size);

    cudaMemcpy(A_d,a,size,cudaMemcpyHostToDevice);
    cudaMemcpy(B_d,b,size,cudaMemcpyHostToDevice);
    cudaMemcpy(C_d,c,size,cudaMemcpyHostToDevice);

    vec
}

int main(){

}