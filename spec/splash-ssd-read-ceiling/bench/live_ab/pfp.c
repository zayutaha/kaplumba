// pfp <pid>: lifetime-max and current phys_footprint via proc_pid_rusage (the same source as /usr/bin/time -l "peak memory footprint")
#include <stdio.h>
#include <stdlib.h>
#include <libproc.h>
#include <sys/resource.h>
int main(int c,char**v){rusage_info_current r;if(proc_pid_rusage(atoi(v[1]),RUSAGE_INFO_CURRENT,(rusage_info_t*)&r)){perror("rusage");return 1;}
printf("%llu %llu\n",(unsigned long long)r.ri_lifetime_max_phys_footprint,(unsigned long long)r.ri_phys_footprint);return 0;}
