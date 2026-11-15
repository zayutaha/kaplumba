// usage: b file req_bytes qd seconds mode(r=random,s=sequential per-thread stripe)
#include <stdio.h>
#include <stdlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <sys/stat.h>
#include <time.h>
static int fd; static size_t req; static double secs; static off_t fsz; static int qd; static char mode;
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static double t0; static long long tot[64];
static void* w(void*a){long id=(long)a; char*buf; posix_memalign((void**)&buf,16384,req);
 unsigned s=id*7919+12345; off_t region=fsz/qd; off_t pos=(off_t)id*region + ((off_t)(rand_r(&s))%1000)*(64<<20)%region;
 pos&=~(off_t)16383;
 while(now()-t0<secs){ off_t o;
  if(mode=='r'){ o=(((off_t)rand_r(&s)<<20)^rand_r(&s))%(fsz-req); o&=~(off_t)16383; }
  else { if(pos+req>(off_t)(id+1)*region) pos=(off_t)id*region; o=pos; pos+=req; }
  ssize_t n=pread(fd,buf,req,o); if(n<=0){perror("pread");break;} tot[id]+=n; }
 return 0;}
int main(int c,char**v){ fd=open(v[1],O_RDONLY); fcntl(fd,F_NOCACHE,1); fcntl(fd,F_RDAHEAD,0);
 struct stat st; fstat(fd,&st); fsz=st.st_size; req=strtoull(v[2],0,10); qd=atoi(v[3]); secs=atof(v[4]); mode=v[5][0];
 pthread_t th[64]; t0=now(); for(long i=0;i<qd;i++)pthread_create(&th[i],0,w,(void*)i);
 for(int i=0;i<qd;i++)pthread_join(th[i],0); double el=now()-t0; long long s=0; for(int i=0;i<qd;i++)s+=tot[i];
 printf("%c %8zu KB qd%-2d %.2f GB/s\n",mode,req/1024,qd,s/el/1e9); }
