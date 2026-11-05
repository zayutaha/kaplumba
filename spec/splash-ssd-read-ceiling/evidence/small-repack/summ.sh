#!/bin/bash
# usage: summ.sh csv  -> markdown: arm | fresh | aged median [min,max] (n)
awk -F, 'NR>1{ n=split($1,a,"_"); tag=a[1]; arm=substr($1,length(tag)+2); grp=(tag=="fresh")?"fresh":"aged"; k=arm SUBSEP grp; v[k]=v[k] " " $11; if(!(arm in seen)){seen[arm]=1; order[++na]=arm} }
END{ print "| arm | fresh (1 round) GB/s | aged median GB/s | aged min..max | aged n |"; print "|---|---|---|---|---|";
 for(i=1;i<=na;i++){ arm=order[i]; fr=v[arm SUBSEP "fresh"]; ag=v[arm SUBSEP "aged"]; n=split(ag,x," "); for(p=1;p<=n;p++)for(q=p+1;q<=n;q++)if(x[q]<x[p]){t=x[p];x[p]=x[q];x[q]=t}; med=(n%2)?x[(n+1)/2]:(x[n/2]+x[n/2+1])/2;
  printf "| %s | %s | %.3f | %.3f..%.3f | %d |\n", arm, fr, med, x[1], x[n], n } }' "$1"
