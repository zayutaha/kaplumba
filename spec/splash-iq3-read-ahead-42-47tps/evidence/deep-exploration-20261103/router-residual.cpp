#include "tools/ExpertPredictorTrainer.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
using namespace splash::predictor;
constexpr int D=512,K=10;
struct Row{uint32_t id,cycle;std::array<float,D>x;std::array<uint16_t,K>y;};
std::vector<Row>read(const std::string&p){std::ifstream f(p,std::ios::binary);if(!f)return{};std::vector<Row>a;Row r;while(f.read((char*)&r.id,4)){if(!f.read((char*)&r.cycle,4)||!f.read((char*)r.x.data(),D*4)||!f.read((char*)r.y.data(),K*2))throw std::runtime_error("truncated");a.push_back(r);}return a;}
struct Stats{uint64_t rows=0;std::array<uint64_t,6>hits{};};
void add(Stats&s,const float*z,const std::array<uint16_t,K>&y){std::array<int,D>ix;std::iota(ix.begin(),ix.end(),0);std::partial_sort(ix.begin(),ix.begin()+20,ix.end(),[&](int a,int b){return z[a]==z[b]?a<b:z[a]>z[b];});int ks[]={1,2,4,8,10,20};s.rows++;for(int j=0;j<6;j++)for(int i=0;i<ks[j];i++)for(auto label:y)if(ix[i]==label)s.hits[j]++;}
void print(const char*n,const Stats&s){std::cout<<n<<" rows="<<s.rows;int ks[]={1,2,4,8,10,20};for(int i=0;i<6;i++)std::cout<<" recall"<<ks[i]<<"="<<(s.rows?double(s.hits[i])/(s.rows*K):0);std::cout<<"\n";}
Sample convert(const Row&r){return {{r.x.begin(),r.x.end()},{r.y.begin(),r.y.end()}};}
int main(int argc,char**argv){if(argc!=2)return 2;try{std::string d=argv[1];std::ofstream out(d+"/residual-heldout-predictions.bin",std::ios::binary|std::ios::trunc);if(!out)throw std::runtime_error("output");Stats rawDev,fitDev,rawTest,fitTest;
for(int b=1;b<=47;b++){char name[24];snprintf(name,sizeof(name),"-%02d.bin",b);auto all=read(d+"/1"+name),test=read(d+"/2"+name);if(all.empty()&&test.empty())continue;if(all.empty()||test.empty())throw std::runtime_error("missing split");std::vector<Sample>train,dev;std::vector<Row>devRows;for(auto&r:all)if(r.cycle<400)train.push_back(convert(r));else{dev.push_back(convert(r));devRows.push_back(r);}
TrainOptions o;o.seed=0x5eed+b;o.epochs=5;o.patience=2;o.rankingWeight=0.1;auto result=splash::predictor::train(train,dev,D,K,8,o);for(size_t i=0;i<dev.size();i++){auto p=predict(result.model,dev[i].scores);add(rawDev,devRows[i].x.data(),devRows[i].y);add(fitDev,p.data(),devRows[i].y);}for(auto&r:test){auto s=convert(r);auto p=predict(result.model,s.scores);add(rawTest,r.x.data(),r.y);add(fitTest,p.data(),r.y);out.seekp((std::streamoff)r.id*D*4);out.write((char*)p.data(),D*4);}std::cout<<"block="<<b<<" train="<<train.size()<<" dev="<<dev.size()<<" test="<<test.size()<<" epochs="<<result.epochsRun<<" dev_recall="<<result.validation.recallAtK<<"\n"<<std::flush;}
print("baseline-dev",rawDev);print("residual-dev",fitDev);print("baseline-heldout",rawTest);print("residual-heldout",fitTest);if(!out)throw std::runtime_error("write");}catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}return 0;}
