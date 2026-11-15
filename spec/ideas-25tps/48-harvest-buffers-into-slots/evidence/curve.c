// Per-layer LRFU (H=16 cycles, batch protection) hit counts vs capacity, split tune (1st half) / test (2nd half).
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define L 48
#define E 512
typedef struct{int c,l,r,e;} A; A*a;int n;
int main(int argc,char**v){FILE*f=fopen(v[1],"r");a=malloc(800000*sizeof(A));
 while(fscanf(f,"%d %d %d %d",&a[n].c,&a[n].l,&a[n].r,&a[n].e)==4)n++;
 int half=a[n-1].c/2; double H=atof(v[2]); double lam=log(2)/H;
 static double sc[L][E];static int lt[L][E],st[L][E];static char in[L][E];int cnt[L];
 printf("cap");for(int l=0;l<L;l++)printf(" t%d s%d",l,l);printf("\n");
 for(int cap=30;cap<=220;cap+=2){memset(in,0,sizeof in);memset(cnt,0,sizeof cnt);memset(sc,0,sizeof sc);memset(lt,0,sizeof lt);memset(st,-1,sizeof st);
  long ht[L]={0},hs[L]={0};
  for(int i=0;i<n;i++){A x=a[i];int key=x.c*64+x.l,l=x.l,e=x.e;
   if(in[l][e]){ if(x.c<half)ht[l]++; else hs[l]++; }
   else{ if(cnt[l]>=cap){int b=-1;double bs=1e300;for(int g=0;g<E;g++){if(!in[l][g]||st[l][g]==key)continue;double s=sc[l][g]*exp(-lam*(x.c-lt[l][g]));if(s<bs){bs=s;b=g;}} if(b>=0){in[l][b]=0;cnt[l]--;}}
    if(cnt[l]<cap){in[l][e]=1;cnt[l]++;}}
   st[l][e]=key; sc[l][e]=sc[l][e]*exp(-lam*(x.c-lt[l][e]))+1; lt[l][e]=x.c;}
  printf("%d",cap);for(int l=0;l<L;l++)printf(" %ld %ld",ht[l],hs[l]);printf("\n");fflush(stdout);}
 long tt=0,ts=0;for(int i=0;i<n;i++){if(a[i].c<half)tt++;else ts++;} fprintf(stderr,"tune_acc=%ld test_acc=%ld\n",tt,ts);
}
