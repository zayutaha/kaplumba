#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
constexpr int D=512,K=10;
struct Sample {uint32_t id,cycle;std::array<float,D>x;std::array<uint16_t,K>y;};
std::vector<Sample>read(const std::string&p){std::ifstream in(p,std::ios::binary);if(!in)return{};std::vector<Sample> v;Sample s;while(in.read((char*)&s.id,4)){if(!in.read((char*)&s.cycle,4)||!in.read((char*)s.x.data(),D*4)||!in.read((char*)s.y.data(),K*2))throw std::runtime_error("truncated "+p);v.push_back(s);}return v;}
struct Stats{uint64_t rows=0;std::array<uint64_t,6>hits{};};
void add(Stats&s,const std::array<float,D>&z,const std::array<uint16_t,K>&y){std::array<int,D>ix;std::iota(ix.begin(),ix.end(),0);std::partial_sort(ix.begin(),ix.begin()+20,ix.end(),[&](int a,int b){return z[a]==z[b]?a<b:z[a]>z[b];});int ks[]={1,2,4,8,10,20};s.rows++;for(int j=0;j<6;j++)for(int i=0;i<ks[j];i++)for(auto label:y)if(ix[i]==label)s.hits[j]++;}
void print(const char*n,Stats s){std::cout<<n<<" rows="<<s.rows;int ks[]={1,2,4,8,10,20};for(int i=0;i<6;i++)std::cout<<" recall"<<ks[i]<<"="<<(s.rows?double(s.hits[i])/(s.rows*K):0);std::cout<<"\n";}
int main(int argc,char**argv){if(argc!=2)return 2;try{std::string d=argv[1];std::ofstream output(d+"/prior-heldout-predictions.bin",std::ios::binary|std::ios::trunc);Stats dev0,dev1,test0,test1;
for(int b=1;b<=47;b++){char name[25];snprintf(name,sizeof(name),"-%02d.bin",b);auto all=read(d+"/1"+name),test=read(d+"/2"+name);if(all.empty()&&test.empty())continue;if(all.empty()||test.empty())throw std::runtime_error("missing split");std::vector<Sample>train,dev;for(auto&s:all)(s.cycle<400?train:dev).push_back(s);std::array<float,D>bias{};for(auto&s:train)for(auto label:s.y)bias[label]++;for(auto&v:bias){float p=(v+0.5f)/(train.size()+1.0f);v=std::log(p/(1-p));}
auto score=[&](const Sample&s,float lambda){auto z=s.x;for(int e=0;e<D;e++)z[e]+=lambda*bias[e];return z;};float best=0;double metric=-1;for(float lambda:{0.f,0.1f,0.25f,0.5f,1.f,2.f}){Stats q;for(auto&s:dev)add(q,score(s,lambda),s.y);double value=double(q.hits[4])/q.rows;if(value>metric){metric=value;best=lambda;}}
for(auto&s:dev){add(dev0,s.x,s.y);add(dev1,score(s,best),s.y);}for(auto&s:test){auto z=score(s,best);add(test0,s.x,s.y);add(test1,z,s.y);output.seekp((std::streamoff)s.id*D*4);output.write((char*)z.data(),D*4);}std::cout<<"block="<<b<<" lambda="<<best<<" dev_recall10="<<metric/10<<"\n";}
print("baseline-dev",dev0);print("prior-dev",dev1);print("baseline-heldout",test0);print("prior-heldout",test1);if(!output)throw std::runtime_error("output failed");}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}return 0;}
