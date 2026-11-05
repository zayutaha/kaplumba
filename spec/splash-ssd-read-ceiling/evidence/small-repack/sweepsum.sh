#!/bin/bash
# usage: sweepsum.sh csv phase(aged|fresh): median [min-max] GB/s per arm,k,qd
awk -F, -v ph="$2" 'NR>1{split($1,a,"_"); if(a[1]!=ph)next; key=$2","$3","$4; v[key]=v[key]" "$10; if($11>1||$13>1)bad++} 
END{ for(arm=1;arm<=2;arm++){A=(arm==1)?"B":"A"; print "\n" (A=="B"?"repacked.bin (1 read per unit)":"orig_layout.bin (3 reads per unit)") " [" ph "] median (min-max) GB/s";
 printf "| unit \\ in-flight |"; for(q=1;q<=16;q*=2)printf " %d |",q; print ""; print "|---|---|---|---|---|---|";
 for(k=1;k<=8;k*=2){ printf "| %d expert(s) |",k; for(q=1;q<=16;q*=2){ n=split(v[A","k","q],x," "); for(i=1;i<=n;i++)for(j=i+1;j<=n;j++)if(x[j]<x[i]){t=x[i];x[i]=x[j];x[j]=t}; printf " %.2f (%.2f-%.2f) |",x[2],x[1],x[n]} print ""}} print "\ncontaminated rows (resident>1%): " bad+0}' $1
