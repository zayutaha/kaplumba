#include <gguf.h>
#include <ggml.h>
#include <cstdio>
#include <cstring>
int main(int argc,char**argv){for(int a=1;a<argc;a++){
auto g=gguf_init_from_file(argv[a],{true,nullptr});if(!g)return 1;
for(int i=0;i<gguf_get_n_tensors(g);i++){
auto n=gguf_get_tensor_name(g,i);if(strstr(n,"ffn"))printf("%s %s\n",ggml_type_name(gguf_get_tensor_type(g,i)),n);
}gguf_free(g);}}
