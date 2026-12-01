#include<iostream>
#include<iomanip>
#include<array>
#include<vector>
#include<cmath>
#include<cuda_runtime.h>

constexpr int N=1<<24;
constexpr int WARMUP=10;
constexpr int REPEATS=100;

__global__ void vecaddkernel(float* a,float* b,float* c,int n){
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx<n){
        c[idx]=a[idx]+b[idx];
    }
}

int main(){
    const size_t bytes=N*sizeof(float);
    std::vector<float> a(N,1.0f),b(N,2.0f),c(N);

    float *A_d,*B_d,*C_d;
    cudaMalloc((void**)&A_d,bytes);
    cudaMalloc((void**)&B_d,bytes);
    cudaMalloc((void**)&C_d,bytes);
    cudaMemcpy(A_d,a.data(),bytes,cudaMemcpyHostToDevice);
    cudaMemcpy(B_d,b.data(),bytes,cudaMemcpyHostToDevice);

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop,0);
    std::cout<<"GPU: "<<prop.name<<std::endl;
    std::cout<<"N="<<N<<" warmup="<<WARMUP<<" repeats="<<REPEATS<<std::endl;

    const int checkBlock=256;
    vecaddkernel<<<(N+checkBlock-1)/checkBlock,checkBlock>>>(A_d,B_d,C_d,N);
    cudaMemcpy(c.data(),C_d,bytes,cudaMemcpyDeviceToHost);

    bool ok=true;
    for(int i=0;i<N;i++){
        if(std::fabs(c[i]-(a[i]+b[i]))>1e-5f){
            ok=false;
            break;
        }
    }
    std::cout<<"correctness: "<<(ok?"passed":"failed")<<std::endl;
    if(!ok){
        return 1;
    }

    cudaEvent_t start,stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    const std::array<int,5> blockSizes{32,64,128,256,512};
    std::cout<<"\n"<<std::setw(10)<<"Block Size"
             <<std::setw(18)<<"Avg latency (ms)"
             <<std::setw(24)<<"Effective BW (GB/s)"<<std::endl;

    for(int blockSize:blockSizes){
        int numBlocks=(N+blockSize-1)/blockSize;

        for(int i=0;i<WARMUP;i++){
            vecaddkernel<<<numBlocks,blockSize>>>(A_d,B_d,C_d,N);
        }

        cudaEventRecord(start);
        for(int i=0;i<REPEATS;i++){
            vecaddkernel<<<numBlocks,blockSize>>>(A_d,B_d,C_d,N);
        }
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);

        float elapsedMs=0.0f;
        cudaEventElapsedTime(&elapsedMs,start,stop);

        double avgMs=elapsedMs/REPEATS;
        double bandwidth=12.0*N/(avgMs*1e6);

        std::cout<<std::setw(10)<<blockSize
                 <<std::setw(18)<<std::fixed<<std::setprecision(4)<<avgMs
                 <<std::setw(24)<<std::setprecision(1)<<bandwidth<<std::endl;
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(A_d);
    cudaFree(B_d);
    cudaFree(C_d);
    return 0;
}
