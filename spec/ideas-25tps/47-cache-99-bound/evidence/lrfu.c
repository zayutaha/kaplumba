// Per-layer cache sim on verified rows. Policies: lrfu (decayed freq, half-life H cycles, draft-row weight W),
// belady. Batch protection: experts used in the current (cycle,layer) record are not evictable. Held-out = 2nd half.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#define L 48
#define E 512
typedef struct{int c,l,r,e;} A;
A*a;int n;
int cap;
double run_lrfu(double H,double W,int pol){ // pol 0 lrfu, 1 belady
 static double sc[L][E];static int lt[L][E];static char in[L][E];static int stamp[L][E];int cnt[L];
 memset(in,0,sizeof in);memset(cnt,0,sizeof cnt);
 for(int l=0;l<L;l++)for(int e=0;e<E;e++){sc[l][e]=0;lt[l][e]=0;stamp[l][e]=-1;}
 int*nx=NULL; if(pol==1){nx=malloc(n*sizeof(int));int last[L][E];for(int l=0;l<L;l++)for(int e=0;e<E;e++)last[l][e]=n; for(int i=n-1;i>=0;i--){nx[i]=last[a[i].l][a[i].e];last[a[i].l][a[i].e]=i;}}
 static int nextuse[L][E];
 int half=a[n-1].c/2; long hit=0,tot=0; double lam=log(2)/H;
 for(int i=0;i<n;i++){A x=a[i];int key=x.c*64+x.l; // record id
  int l=x.l,e=x.e; double w=(x.r==0)?1.0:W;
  if(pol==1) nextuse[l][e]=nx[i];
  if(x.c>=half)tot++;
  if(in[l][e]){ if(x.c>=half)hit++; }
  else{
   if(cnt[l]>=cap){ // evict
    int best=-1;double bs=1e300;int bn=-1;
    for(int f=0;f<E;f++){ if(!in[l][f]||stamp[l][f]==key)continue;
     if(pol==0){double s=sc[l][f]*exp(-lam*(x.c-lt[l][f])); if(s<bs){bs=s;best=f;}}
     else {if(nextuse[l][f]>bn){bn=nextuse[l][f];best=f;}}}
    if(best>=0){in[l][best]=0;cnt[l]--;}
   }
   if(cnt[l]<cap){in[l][e]=1;cnt[l]++;}
  }
  stamp[l][e]=key;
  sc[l][e]=sc[l][e]*exp(-lam*(x.c-lt[l][e]))+w; lt[l][e]=x.c;
 }
 free(nx); return (double)hit/tot;
}
int main(int c,char**v){cap=atoi(v[2]);FILE*f=fopen(v[1],"r");a=malloc(800000*sizeof(A));
 while(fscanf(f,"%d %d %d %d",&a[n].c,&a[n].l,&a[n].r,&a[n].e)==4)n++;
 printf("cap=%d accesses=%d belady=%.4f\n",cap,n,run_lrfu(1,1,1));
 double Hs[]={4,8,16,32,64,128};double Ws[]={1,0.5,0.25,0.1,0};
 for(int i=0;i<6;i++){printf("H=%5.0f",Hs[i]);for(int j=0;j<5;j++)printf("  W%.2f=%.4f",Ws[j],run_lrfu(Hs[i],Ws[j],0));printf("\n");}
}
