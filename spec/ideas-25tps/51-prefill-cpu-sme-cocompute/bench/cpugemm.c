#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <pthread.h>
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
int main(int c,char**v){int M=atoi(v[1]),N=atoi(v[2]),K=atoi(v[3]),reps=atoi(v[4]);
 float*A=malloc(sizeof(float)*M*K),*B=malloc(sizeof(float)*K*N),*C=malloc(sizeof(float)*M*N);
 for(long i=0;i<(long)M*K;i++)A[i]=(i%7)*0.01f; for(long i=0;i<(long)K*N;i++)B[i]=(i%5)*0.01f;
 cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,A,K,B,K,0,C,N);
 double t=now(); for(int r=0;r<reps;r++) cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,M,N,K,1,A,K,B,K,0,C,N);
 double dt=now()-t; printf("sgemm %dx%dx%d: %.3f ms/iter  %.2f TFLOPS\n",M,N,K,dt/reps*1e3,2.0*M*N*K*reps/dt/1e12); return 0;}
