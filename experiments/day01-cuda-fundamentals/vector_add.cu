#include<iostream>
#include<cuda_runtime.h>
#include<cmath>

__global__ void vecaddkernel(float* a,float* b,float* c,int n){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<n){
        c[idx]=a[idx]+b[idx];
    }
}

void vec_add(float* a,float* b,float* c,int n,const int blockSize){
    float *A_d,*B_d,*C_d;
    size_t size=n*sizeof(float);

    cudaMalloc((void**)&A_d,size);
    cudaMalloc((void**)&B_d,size);
    cudaMalloc((void**)&C_d,size);

    cudaMemcpy(A_d,a,size,cudaMemcpyHostToDevice);
    cudaMemcpy(B_d,b,size,cudaMemcpyHostToDevice);

    // Set the block size and calculate the number of blocks
    const int numBlocks=(n+blockSize-1)/blockSize;

    vecaddkernel<<<numBlocks,blockSize>>>(A_d,B_d,C_d,n);

    cudaMemcpy(c,C_d,size,cudaMemcpyDeviceToHost);

    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
}

bool run_case(int n,int blockSize){
    float *a=new float[n];
    float *b=new float[n];
    float *c=new float[n];

    for(int i=0;i<n;i++){
        a[i]=i;
        b[i]=i;
    }

    vec_add(a,b,c,n,blockSize);

    for(int i=0;i<n;i++){
        if(std::fabs(c[i]-(a[i]+b[i]))>1e-5){
            std::cout<<"Error at index "<<i<<std::endl;
            delete[] a;
            delete[] b;
            delete[] c;
            return false;
        }
    }
    std::cout<<"n="<<n<<" blockSize="<<blockSize<<" passed."<<std::endl;
    delete[] a;
    delete[] b;
    delete[] c;
    return true;
}

int main(){
    bool ok=true;
    ok&=run_case(1024,256);
    ok&=run_case(1000,256);
    return ok?0:1;
}