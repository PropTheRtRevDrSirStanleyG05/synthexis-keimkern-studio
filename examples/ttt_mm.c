#include <stddef.h>
void mm_f32(const float*A,const float*B,float*C,int M,int K,int N){
 #pragma omp parallel for schedule(static)
 for(int i=0;i<M;i++){
  for(int j=0;j<N;j++) C[i*N+j]=0;
  for(int k=0;k<K;k++){ float a=A[i*K+k]; const float*b=B+k*N; float*c=C+i*N;
   #pragma omp simd
   for(int j=0;j<N;j++) c[j]+=a*b[j]; }
 }
}
