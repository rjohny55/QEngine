// Adapted from weicj/vLLM-2080Ti-Definitive w4a8.cu, Apache-2.0.
// SM75 128x128 grouped CTA, 2 weight fragments and 4 activation fragments per warp.
// Modified for QEngine row-major tiles, exact integer accumulation and fused outputs.
#include "../../common/kernels/cuda_compat.cuh"
#include <cstdio>
#include <stdexcept>
#include "kernels/format.cuh"
namespace gl {
template<int E> __global__ __launch_bounds__(512,1) void direct(Mat m,Act x,bf16* y,int ld,float* am){
 const int rows=m.N/128, cols=(x.T+127)/128;
 const int group=blockIdx.x/(rows*4), rem=blockIdx.x%(rows*4), size=min(cols-group*4,4);
 const int row0=rem/size*128, token0=(group*4+rem%size)*128;
 const int lane=threadIdx.x&31,g=lane/4,t=lane%4,warp=threadIdx.x/32;
 const int rt=row0/16+(warp%4)*2, tb=token0+warp/4*32;
 const int chunks=m.K/64,G=m.K/256;
 uint32_t dot[2][4][4],res[2][4][4];
 #pragma unroll
 for(int r=0;r<2;r++)
 #pragma unroll
 for(int i=0;i<4;i++)
 #pragma unroll
 for(int j=0;j<4;j++)res[r][i][j]=sum_start(G);
 uint4 w[2],next[2];uint2 p[2];
 #pragma unroll
 for(int r=0;r<2;r++)w[r]=m.w[(rt+r)*chunks*32+lane];
 const uint4 magic=make_uint4(MAGIC_BITS,MAGIC_BITS,MAGIC_BITS,MAGIC_BITS);
 for(int c=0;c<chunks;c++){
  int q=c&3,grp=c/4;
  #pragma unroll
  for(int r=0;r<2;r++){
    if(!q)p[r]=m.sc[((rt+r)*G+grp)*8+g];
    if(c+1<chunks)next[r]=m.w[((rt+r)*chunks+c+1)*32+lane];
  }
  uint4 v[4];
  #pragma unroll
  for(int i=0;i<4;i++){
    int u=tb+i*8+g;
    v[i]=u<x.T?reinterpret_cast<const uint4*>(x.q+u*m.K+c*64)[t]:make_uint4(0,0,0,0);
  }
  #pragma unroll
  for(int r=0;r<2;r++){
    uint32_t a[4],b[4];frag(a,w[r].x,w[r].y);frag(b,w[r].z,w[r].w);
    #pragma unroll
    for(int i=0;i<4;i++){
      if(!q)mma0(dot[r][i],a,v[i].x,v[i].y,magic);else mma(dot[r][i],a,v[i].x,v[i].y);
      mma(dot[r][i],b,v[i].z,v[i].w);
    }
    if(c+1<chunks)w[r]=next[r];
  }
  if(q==3){
    #pragma unroll
    for(int i=0;i<4;i++){
      int at=tb+i*8+2*t;
      float u0=at<x.T?x.xs[grp*x.ldt+at]:0,u1=at+1<x.T?x.xs[grp*x.ldt+at+1]:0;
      #pragma unroll
      for(int r=0;r<2;r++){
        Sc a=sc_lo(p[r].x),b=sc_hi(p[r].y);
        res[r][i][0]+=term(dot[r][i][0],u0,a);res[r][i][1]+=term(dot[r][i][1],u1,a);
        res[r][i][2]+=term(dot[r][i][2],u0,b);res[r][i][3]+=term(dot[r][i][3],u1,b);
      }
    }
  }
 }
 #pragma unroll
 for(int i=0;i<4;i++)
 #pragma unroll
 for(int j=0;j<2;j++){
   int u=tb+i*8+2*t+j;float top=0;
   if(u<x.T){
     float z=a8_scale(x.amax[u]);
     #pragma unroll
     for(int r=0;r<2;r++){
       int off=(rt+r)*16+g;
       float a=sum_out(res[r][i][j],m.grid[off],z),b=sum_out(res[r][i][2+j],m.grid[off+8],z);
       if(E==E_BF){y[u*ld+off]=__float2bfloat16(a);y[u*ld+off+8]=__float2bfloat16(b);}
       else {bf16 val=__float2bfloat16(E==E_SUM?a+b:silu(a)*b);y[u*ld+(rt+r)*8+g]=val;top=fmaxf(top,fabsf(__bfloat162float(val)));}
     }
   }
   if(E==E_GLU){
     for(int k=4;k<32;k*=2)top=fmaxf(top,__shfl_xor_sync(0xffffffff,top,k));
     if(!g&&u<x.T)atomicMax((unsigned*)am+u,__float_as_uint(top));
   }
 }
}
void weicj_gemm(Mat w,Act x,void*y,int ld,float* am,int epi,cudaStream_t s,int dev,int){
 int grid=(w.N/128)*((x.T+127)/128);
 #define CALL(E) direct<E><<<grid,512,0,s>>>(w,x,(bf16*)y,ld,am)
 if(epi==E_BF)CALL(E_BF);else if(epi==E_GLU)CALL(E_GLU);else CALL(E_SUM);
 auto err=cudaGetLastError();if(err!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(err));
 static thread_local int count[8]={};
 if(count[epi]++<2)fprintf(stderr,"[direct] GPU=%d epi=%d M=%d N=%d K=%d\n",dev,epi,x.T,w.N,w.K);
}
}
