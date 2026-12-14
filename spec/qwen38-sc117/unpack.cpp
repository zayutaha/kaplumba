// One-off conversion for verified local DFlash2 files. Read by destination offset.
#include <gguf.h>
#include <ggml.h>
#include <cmath>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
using namespace std;
int main(int argc,char** argv){
 if(argc!=4)return 2;
 auto g=gguf_init_from_file(argv[1],{true,nullptr});
 if(!g)return 3;
 ifstream src(argv[1],ios::binary),ref(argv[2],ios::binary);
 ofstream dst(argv[3],ios::binary);
 uint64_t len=0;
 if(!ref.read((char*)&len,8)||len>1000000)return 4;
 vector<char> header(len);
 ref.read(header.data(),len);
 dst.write((char*)&len,8).write(header.data(),len);
 int count=0;
 string name;
 size_t lo,hi;
 while(cin>>name>>lo>>hi){
  auto i=gguf_find_tensor(g,name.c_str());
  if(i<0||hi<=lo||hi-lo>300000000){cerr<<"invalid tensor "<<name;return 5;}
  auto type=gguf_get_tensor_type(g,i);
  auto ne=gguf_get_tensor_ne(g,i);
  size_t n=(hi-lo)/2;
  if(n!=ne[0]*ne[1]*ne[2]*ne[3]){cerr<<"bad shape "<<name;return 6;}
  vector<char> bytes(gguf_get_tensor_size(g,i));
  src.seekg(gguf_get_data_offset(g)+gguf_get_tensor_offset(g,i));
  if(!src.read(bytes.data(),bytes.size()))return 7;
  vector<float> x(n);
  auto decode=ggml_get_type_traits(type)->to_float;
  if(type==GGML_TYPE_F32)memcpy(x.data(),bytes.data(),n*4);
  else if(decode)decode(bytes.data(),x.data(),n);
  else {cerr<<"unsupported "<<type;return 8;}
  vector<ggml_bf16_t> y(n);
  ref.seekg(8+len+lo);
  if(!ref.read((char*)y.data(),hi-lo))return 9;
  double dot=0,a=0,b=0;
  for(size_t j=0;j<n;j+=17){
   double u=x[j],v=ggml_bf16_to_fp32(y[j]);
   dot+=u*v;a+=u*u;b+=v*v;
  }
  if(!(dot>=0.94*sqrt(a*b))){cerr<<"reference mismatch "<<name<<" "<<dot/sqrt(a*b)<<"\n";return 10;}
  ggml_fp32_to_bf16_row(x.data(),y.data(),n);
  dst.seekp(8+len+lo);
  if(!dst.write((char*)y.data(),hi-lo))return 11;
  count++;
 }
 if(count!=gguf_get_n_tensors(g))return 12;
 gguf_free(g);
 dst.close();
 return dst?0:13;
}
