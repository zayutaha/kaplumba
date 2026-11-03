#include <Accelerate/Accelerate.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
constexpr int D=512,K=10;
struct Sample { uint32_t id,cycle; std::array<float,D> x; std::array<uint16_t,K> y; };
std::vector<Sample> read(const std::string &p) {
 std::ifstream in(p,std::ios::binary); if(!in) return {};
 std::vector<Sample> v;Sample s;
 while(in.read((char*)&s.id,4)) {
  if(!in.read((char*)&s.cycle,4)||!in.read((char*)s.x.data(),D*4)||!in.read((char*)s.y.data(),K*2)) throw std::runtime_error("truncated "+p);
  for(float x:s.x) if(!std::isfinite(x)) throw std::runtime_error("nonfinite");
  for(auto y:s.y) if(y>=D) throw std::runtime_error("bad label");
  v.push_back(s);
 }
 return v;
}
struct Stats { uint64_t rows=0;std::array<uint64_t,6> hits{};};
void add(Stats &s,const float* z,const std::array<uint16_t,K>& y) {
 std::array<int,D> idx;std::iota(idx.begin(),idx.end(),0);
 std::partial_sort(idx.begin(),idx.begin()+20,idx.end(),[&](int a,int b){return z[a]==z[b]?a<b:z[a]>z[b];});
 static const int cut[6]={1,2,4,8,10,20};s.rows++;
 for(int k=0;k<6;k++) for(int i=0;i<cut[k];i++) for(int j=0;j<K;j++) if(idx[i]==y[j])s.hits[k]++;
}
void print(const char* name,const Stats&s){std::cout<<name<<" rows="<<s.rows;for(int j=0;j<6;j++)std::cout<<" recall"<<std::array<int,6>{1,2,4,8,10,20}[j]<<"="<<(s.rows?double(s.hits[j])/(s.rows*K):0);std::cout<<"\n";}
std::vector<float> mat(const std::vector<Sample>&s,const std::array<float,D>&mean,const std::array<float,D>&inv){std::vector<float>x(s.size()*D);for(size_t i=0;i<s.size();i++)for(int f=0;f<D;f++)x[i*D+f]=(s[i].x[f]-mean[f])*inv[f];return x;}
std::vector<float> predict(const std::vector<float>&x,size_t n,const std::vector<float>&b,const std::array<float,D>&ym){std::vector<float>o(n*D);if(n)cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,(int)n,D,D,1,x.data(),D,b.data(),D,0,o.data(),D);for(size_t i=0;i<n;i++)for(int j=0;j<D;j++)o[i*D+j]+=ym[j];return o;}
int main(int argc,char**argv){
 if(argc!=2){std::cerr<<"usage: router-ridge DIR\n";return 2;}
 try {Stats rawDev,fitDev,rawTest,fitTest;std::string dir=argv[1];std::ofstream predfile(dir+"/heldout-predictions.bin",std::ios::binary|std::ios::trunc);if(!predfile)throw std::runtime_error("no prediction output");
 for(int block=1;block<=47;block++){
  char buf[30];std::snprintf(buf,sizeof(buf),"-%02d.bin",block);auto trainAll=read(dir+"/1"+buf);auto test=read(dir+"/2"+buf);if(trainAll.empty()&&test.empty())continue;if(trainAll.empty()||test.empty())throw std::runtime_error("missing split");
  std::vector<Sample> train,dev;for(auto &s:trainAll)(s.cycle<400?train:dev).push_back(s);
  if(train.size()<64||dev.empty())throw std::runtime_error("too little train/dev");
  std::array<float,D>mean{},inv{},ym{};for(auto &s:train){for(int f=0;f<D;f++)mean[f]+=s.x[f];for(auto y:s.y)ym[y]++;}
  for(int f=0;f<D;f++){mean[f]/=train.size();ym[f]/=train.size();}
  for(auto&s:train)for(int f=0;f<D;f++){float z=s.x[f]-mean[f];inv[f]+=z*z;}
  for(auto &v:inv)v=1.0f/std::sqrt(std::max(v/train.size(),1e-6f));
  auto X=mat(train,mean,inv),devX=mat(dev,mean,inv),testX=mat(test,mean,inv);
  std::vector<float>Y(train.size()*D);for(size_t i=0;i<train.size();i++){for(int e=0;e<D;e++)Y[i*D+e]=-ym[e];for(auto e:train[i].y)Y[i*D+e]+=1;}
  std::vector<float>G(D*D),cross(D*D);cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,(int)train.size(),1,X.data(),D,X.data(),D,0,G.data(),D);cblas_sgemm(CblasRowMajor,CblasTrans,CblasNoTrans,D,D,(int)train.size(),1,X.data(),D,Y.data(),D,0,cross.data(),D);
  double best=-1;float bestLambda=0;std::vector<float>bestB;
  for(float factor:{0.1f,1.0f,10.0f}){
   auto A=G;float lambda=factor*train.size();for(int f=0;f<D;f++)A[f*D+f]+=lambda;
   std::vector<float>B(D*D);for(int f=0;f<D;f++)for(int e=0;e<D;e++)B[f+e*D]=cross[f*D+e];
   char upper='U';int n=D,nrhs=D,lda=D,info=0;sposv_(&upper,&n,&nrhs,A.data(),&lda,B.data(),&lda,&info);if(info!=0)throw std::runtime_error("sposv failed "+std::to_string(info));
   auto guess=predict(devX,dev.size(),B,ym);Stats q;for(size_t i=0;i<dev.size();i++)add(q,guess.data()+i*D,dev[i].y);double metric=double(q.hits[4])/q.rows;
   if(metric>best){best=metric;bestB=std::move(B);bestLambda=lambda;}
  }
  auto devGuess=predict(devX,dev.size(),bestB,ym);auto testGuess=predict(testX,test.size(),bestB,ym);
  for(size_t i=0;i<dev.size();i++){add(rawDev,dev[i].x.data(),dev[i].y);add(fitDev,devGuess.data()+i*D,dev[i].y);}
  for(size_t i=0;i<test.size();i++){add(rawTest,test[i].x.data(),test[i].y);add(fitTest,testGuess.data()+i*D,test[i].y);predfile.seekp((std::streamoff)test[i].id*D*4);predfile.write((char*)(testGuess.data()+i*D),D*4);}
  if(!predfile)throw std::runtime_error("prediction write failed");
  std::cout<<"block="<<block<<" train="<<train.size()<<" dev="<<dev.size()<<" test="<<test.size()<<" lambda="<<bestLambda<<" dev_recall10="<<best/10<<"\n"<<std::flush;
 }
 print("early-router-dev",rawDev);print("ridge-dev",fitDev);print("early-router-heldout",rawTest);print("ridge-heldout",fitTest);
 }catch(const std::exception&e){std::cerr<<"error: "<<e.what()<<"\n";return 1;}return 0;
}
