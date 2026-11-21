#!/usr/bin/env python3
"""Diagnose speculative-read usage via route_miss/slot_claim and page-cache hits."""
import csim, collections, bisect
events, spans, starts, meta = csim.load()

# claim keys (block,expert) from decode routes
claims = collections.Counter((e[2], e[4]) for e in events if e[0]=='miss')
spec_reads = [e for e in events if e[0]=='read' and e[4]]
print("spec reads", len(spec_reads), "claims", sum(claims.values()))

# For each spec read key (block,expert), is there a claim for same (block,expert)?
n_with_claim = sum(1 for e in spec_reads if claims[(e[2][0], e[2][1])] > 0)
print("spec reads with matching (block,expert) claim:", n_with_claim, n_with_claim/len(spec_reads))

# page-cache "used" = later read (spec or demand) of same key
seen = collections.Counter()
later = 0
for e in events:
    if e[0]!='read': continue
    k=e[2]
    seen[k]+=1
# count spec reads whose key is read >1 time
kc = collections.Counter(e[2] for e in spec_reads)
n_multi = sum(c for k,c in kc.items() if seen[k]>1)
print("spec reads whose key seen >1:", n_multi, n_multi/len(spec_reads))

# Combined: used if (block,expert) claimed OR key seen >1
used = sum(1 for e in spec_reads if claims[(e[2][0],e[2][1])]>0 or seen[e[2]]>1)
print("used combined:", used, used/len(spec_reads))
