// extent_walk <file> : full F_LOG2PHYS_EXT walk (metadata only, no data reads). Prints extent count, avg/median/min/max MiB, and extents < 1 MiB share.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
static int cmp(const void*a,const void*b){long long x=*(long long*)a,y=*(long long*)b;return x<y?-1:x>y;}
int main(int c,char**v){
  int fd=open(v[1],O_RDONLY); if(fd<0){perror("open");return 1;}
  struct stat st; fstat(fd,&st); long long sz=st.st_size,p=0,n=0,cap=1<<20; long long*len=malloc(cap*8);
  while(p<sz){struct log2phys l;memset(&l,0,sizeof l);l.l2p_devoffset=p;l.l2p_contigbytes=sz-p;
    if(fcntl(fd,F_LOG2PHYS_EXT,&l)){perror("l2p");break;} if(l.l2p_contigbytes<=0)break;
    if(n==cap){cap*=2;len=realloc(len,cap*8);} len[n++]=l.l2p_contigbytes; p+=l.l2p_contigbytes;}
  long long small=0,sum=0,mn=len[0],mx=0; for(long long i=0;i<n;i++){sum+=len[i];if(len[i]<(1<<20))small++;if(len[i]<mn)mn=len[i];if(len[i]>mx)mx=len[i];}
  qsort(len,n,8,cmp);
  printf("%s: size %lld walked %lld extents %lld avg %.2f MiB median %.2f min %.3f max %.1f; <1MiB extents %.1f%%\n",v[1],sz,sum,n,(double)sum/n/1048576,len[n/2]/1048576.0,mn/1048576.0,mx/1048576.0,100.0*small/n);
  return 0;}
