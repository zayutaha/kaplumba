// evict <files...>: print resident fraction, msync(MS_INVALIDATE) on MAP_SHARED mmap, print residency after.
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
static double res(void*m,size_t sz){size_t ps=16384,n=(sz+ps-1)/ps,r=0;char*v=malloc(n);if(mincore(m,sz,v)){perror("mincore");return -1;}for(size_t i=0;i<n;i++)r+=v[i]&1;free(v);return 100.0*r/n;}
int main(int c,char**v){for(int i=1;i<c;i++){int fd=open(v[i],O_RDONLY);struct stat st;fstat(fd,&st);void*m=mmap(0,st.st_size,PROT_READ,MAP_SHARED,fd,0);if(m==MAP_FAILED){perror("mmap");return 1;}
 double a=res(m,st.st_size);int rc=msync(m,st.st_size,MS_INVALIDATE);double b=res(m,st.st_size);printf("%s before=%.2f%% after=%.2f%% rc=%d\n",v[i],a,b,rc);munmap(m,st.st_size);close(fd);}return 0;}
