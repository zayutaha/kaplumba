// ssd_probe: read-path knob explorer. Usage:
//  ssd_probe <file> <csvout> pat=seq|rand size=BYTES thr=N [gb=8] [nocache=0|1] [rdahead=0|1] [qos=ui|def|bg|none]
//            [fdper=0|1] [align=16384|65536|1048576] [api=pread|mmap|aio] [region_gb=24] [tag=str]
//  ssd_probe <file> frag      -> F_LOG2PHYS_EXT extent contiguity sample
// Region [8 GiB .. 8+region) is evicted (msync MS_INVALIDATE on MAP_SHARED) before each run. seq = each thread owns an adjacent
// stripe of the region and reads it front-to-back; rand = random aligned offsets in region.
#define _DARWIN_C_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <time.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <aio.h>
#include <errno.h>
static uint64_t now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1000000000ull+t.tv_nsec;}
static const char*path;static uint64_t fsize;
static char pat[8]="seq",api[8]="pread",qos[8]="ui";static uint64_t size=2<<20,gb=8,align=16384,region=24ull<<30;static int thr=4,nocache=1,rdahead=0,fdper=0;
static int sfd;static volatile uint64_t total;static uint64_t base,per_thread,budget_per;static int err;
typedef struct{int id;int fd;uint64_t bytes;}W;
static void setqos(void){ if(!strcmp(qos,"ui"))pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0);else if(!strcmp(qos,"def"))pthread_set_qos_class_self_np(QOS_CLASS_DEFAULT,0);else if(!strcmp(qos,"bg"))pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND,0);}
static int openf(void){int fd=open(path,O_RDONLY);if(nocache)fcntl(fd,F_NOCACHE,1);fcntl(fd,F_RDAHEAD,rdahead);return fd;}
static uint64_t rs=88172645463325252ull;static uint64_t rnd(void){static __thread uint64_t s;if(!s)s=(uint64_t)pthread_self()*2654435761ull+1;s^=s<<13;s^=s>>7;s^=s<<17;return s;}
static void*worker(void*a){W*w=a;setqos();char*buf;posix_memalign((void**)&buf,align,size);uint64_t pos=0,done=0;uint64_t slots=region/size;
 while(done<budget_per){uint64_t off;if(!strcmp(pat,"seq")){off=base+(uint64_t)w->id*per_thread+pos;pos+=size;if(pos+size>per_thread)pos=0;}else off=base+(rnd()%slots)*size;
  if(!strcmp(api,"mmap")){char*m=mmap(0,size,PROT_READ,MAP_PRIVATE,w->fd,off);madvise(m,size,MADV_WILLNEED);volatile char s=0;for(uint64_t i=0;i<size;i+=16384)s+=m[i];(void)s;munmap(m,size);}
  else if(!strcmp(api,"aio")){struct aiocb cb;memset(&cb,0,sizeof cb);cb.aio_fildes=w->fd;cb.aio_buf=buf;cb.aio_nbytes=size;cb.aio_offset=off;aio_read(&cb);const struct aiocb*l[1]={&cb};while(aio_error(&cb)==EINPROGRESS)aio_suspend(l,1,0);if(aio_return(&cb)!=(ssize_t)size)err++;}
  else{ssize_t r=pread(w->fd,buf,size,off);if(r!=(ssize_t)size)err++;}
  done+=size;}
 w->bytes=done;return 0;}
int main(int c,char**v){path=v[1];int fd0=open(path,O_RDONLY);struct stat st;fstat(fd0,&st);fsize=st.st_size;
 if(!strcmp(v[2],"frag")){uint64_t offs[]={1ull<<30,10ull<<30,20ull<<30,30ull<<30,40ull<<30,50ull<<30};for(int i=0;i<6;i++){if(offs[i]+(1ull<<30)>fsize)break;uint64_t o=offs[i],end=o+(1ull<<30),n=0,minl=~0ull;uint64_t p=o;
   while(p<end){struct log2phys l;memset(&l,0,sizeof l);l.l2p_devoffset=p;l.l2p_contigbytes=end-p;if(fcntl(fd0,F_LOG2PHYS_EXT,&l)){perror("l2p");break;}if(l.l2p_contigbytes<=0)break;n++;if((uint64_t)l.l2p_contigbytes<minl)minl=l.l2p_contigbytes;p+=l.l2p_contigbytes;}
   printf("1GiB at %2llu GiB: %llu extents (avg %.1f MiB, min %.2f MiB)\n",(unsigned long long)(o>>30),(unsigned long long)n,n?1024.0/n:0,minl/1048576.0);}return 0;}
 const char*csv=v[2];char tag[64]="";
 for(int i=3;i<c;i++){char*k=v[i],*e=strchr(k,'=');if(!e)continue;*e=0;char*val=e+1;
  if(!strcmp(k,"pat"))strcpy(pat,val);else if(!strcmp(k,"api"))strcpy(api,val);else if(!strcmp(k,"qos"))strcpy(qos,val);else if(!strcmp(k,"size"))size=strtoull(val,0,0);else if(!strcmp(k,"thr"))thr=atoi(val);
  else if(!strcmp(k,"gb"))gb=atoi(val);else if(!strcmp(k,"nocache"))nocache=atoi(val);else if(!strcmp(k,"rdahead"))rdahead=atoi(val);else if(!strcmp(k,"fdper"))fdper=atoi(val);
  else if(!strcmp(k,"align"))align=strtoull(val,0,0);else if(!strcmp(k,"region_gb"))region=strtoull(val,0,0)<<30;else if(!strcmp(k,"tag"))strcpy(tag,val);}
 base=(getenv("PROBE_BASE_GB")?strtoull(getenv("PROBE_BASE_GB"),0,0):8ull)<<30; if(base+region>fsize)region=fsize-base-size; region=region/size/thr*size*thr; per_thread=region/thr; budget_per=(gb<<30)/thr/size*size; if(!budget_per)budget_per=size;
 // evict whole file
 char*sm=mmap(0,fsize,PROT_READ,MAP_SHARED,fd0,0);msync(sm,fsize,MS_INVALIDATE);munmap(sm,fsize);
 // verify region cold
 char*pm=mmap(0,fsize,PROT_READ,MAP_PRIVATE,fd0,0);unsigned long res=0,tot=0;for(int i=0;i<256;i++){uint64_t o=(base+(rnd()%(region/16384))*16384);char vec[1];mincore(pm+o,16384,vec);tot++;res+=vec[0]&1;}munmap(pm,fsize);
 int shared=-1;if(!fdper)shared=openf();pthread_t t[256];W w[256];uint64_t t0=now();
 for(int i=0;i<thr;i++){w[i].id=i;w[i].fd=fdper?openf():shared;pthread_create(&t[i],0,worker,&w[i]);}
 uint64_t by=0;for(int i=0;i<thr;i++){pthread_join(t[i],0);by+=w[i].bytes;}double s=(now()-t0)/1e9;
 FILE*o=fopen(csv,"a");if(ftell(o)==0)fprintf(o,"tag,pat,api,size,thr,nocache,rdahead,qos,fdper,align,bytes,secs,gbps,cold_resident_pct,err\n");
 fprintf(o,"%s,%s,%s,%llu,%d,%d,%d,%s,%d,%llu,%llu,%.3f,%.4f,%.1f,%d\n",tag,pat,api,(unsigned long long)size,thr,nocache,rdahead,qos,fdper,(unsigned long long)align,(unsigned long long)by,s,by/s/1e9,100.0*res/tot,err);fclose(o);
 printf("%-10s pat=%s api=%s size=%llu thr=%d nc=%d ra=%d qos=%s fdper=%d align=%llu : %.3f GB/s (%.1fs, cold-resident %.1f%%, err=%d)\n",tag,pat,api,(unsigned long long)size,thr,nocache,rdahead,qos,fdper,(unsigned long long)align,by/s/1e9,s,100.0*res/tot,err);return 0;}
