#!/usr/bin/env python3
"""Why remaining-list shuffle is not a general filtered-draw posterior."""
import itertools,json
from collections import Counter
pool=('A1','A2','B')
posterior=Counter()
for order in itertools.permutations(pool):
    selected=next(x for x in order if x.startswith('A'))
    if selected=='A1': posterior[','.join(x for x in order if x!=selected)]+=1
out={'example':'Uniform initial A1,A2,B permutation; first front draw matching A is observed A1.',
'conditional_remaining_counts':dict(posterior),'total_consistent_initial_orders':sum(posterior.values()),
'naive_remaining_shuffle_probability':0.5,
'correct_P_B_before_A2':posterior['B,A2']/sum(posterior.values()),
'conclusion':'Remaining permutations are not uniform: P(B before A2)=2/3, not 1/2. Preserve historical filter constraints and removed slots or accept unquantified approximation.'}
print(json.dumps(out,indent=2))
