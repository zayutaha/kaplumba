// T5 diagnostic: compile Metal compute pipelines from a metallib, one function per invocation (or list).
// Usage: mtlprobe LIB.metallib --list | mtlprobe LIB.metallib NAME   -> prints "NAME ms status"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
int main(int argc, char **argv) {
  @autoreleasepool {
    if (argc < 3) return 2;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&err];
    if (!lib) { fprintf(stderr, "library: %s\n", err.description.UTF8String); return 3; }
    if (!strcmp(argv[2], "--list")) { for (NSString *n in lib.functionNames) printf("%s\n", n.UTF8String); return 0; }
    if (!strcmp(argv[2], "--stdin")) {
      char buf[512];
      while (fgets(buf, sizeof buf, stdin)) {
        buf[strcspn(buf, "\n")] = 0;
        if (!buf[0]) continue;
        printf("START %s\n", buf); fflush(stdout);
        id<MTLFunction> f = [lib newFunctionWithName:@(buf)];
        if (!f || f.functionType != MTLFunctionTypeKernel) { printf("%s 0 SKIP\n", buf); fflush(stdout); continue; }
        NSError *e = nil; NSDate *t = [NSDate date];
        id<MTLComputePipelineState> ps = [dev newComputePipelineStateWithFunction:f error:&e];
        printf("%s %.1f %s\n", buf, -[t timeIntervalSinceNow]*1000.0, ps ? "OK" : "ERR"); fflush(stdout);
      }
      return 0;
    }
    NSString *name = @(argv[2]);
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) { printf("%s 0 NOFUNC\n", argv[2]); return 0; }
    if (fn.functionType != MTLFunctionTypeKernel) { printf("%s 0 NOTKERNEL\n", argv[2]); return 0; }
    NSDate *t0 = [NSDate date];
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    double ms = -[t0 timeIntervalSinceNow] * 1000.0;
    printf("%s %.1f %s\n", argv[2], ms, p ? "OK" : [[@"ERR:" stringByAppendingString:[err.localizedDescription stringByReplacingOccurrencesOfString:@" " withString:@"_"]] UTF8String]);
    return 0;
  }
}
