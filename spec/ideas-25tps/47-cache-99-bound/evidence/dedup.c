// Sample experts.bin: hash fixed-size blocks over N evenly spaced 64 MB windows, count duplicate blocks.
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
static uint64_t h64(const uint8_t*p,size_t n){uint64_t h=1469598103934665603ULL;for(size_t i=0;i<n;i++){h^=p[i];h*=1099511628211ULL;}return h;}
static int cmp(const void*a,const void*b){uint64_t x=*(uint64_t*)a,y=*(uint64_t*)b;return x<y?-1:x>y;}
int main(int c,char**v){const char*f=v[1];size_t bs=atol(v[2]);int win=atoi(v[3]);size_t W=64ull<<20;
 int fd=open(f,O_RDONLY);off_t sz=lseek(fd,0,SEEK_END);uint8_t*buf=malloc(W);
 size_t nb=W/bs*win;uint64_t*hs=malloc(nb*8);size_t k=0,zero=0;
 for(int w=0;w<win;w++){off_t off=(off_t)((sz-W)/(win-1))*w;off&=~((off_t)4095);pread(fd,buf,W,off);
  for(size_t i=0;i+bs<=W;i+=bs){int z=1;for(size_t j=0;j<bs;j++)if(buf[i+j]){z=0;break;}zero+=z;hs[k++]=h64(buf+i,bs);}}
 qsort(hs,k,8,cmp);size_t dup=0;for(size_t i=1;i<k;i++)if(hs[i]==hs[i-1])dup++;
 printf("block=%zu sampled=%zu blocks (%.1f GB) dup=%zu (%.4f%%) allzero=%zu\n",bs,k,k*bs/1e9,dup,100.0*dup/k,zero);return 0;}
