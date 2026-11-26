import math

def cp_bounds(x,n,tail=.0125):
    if n==0:return (None,None)
    if x==0:lower=0.
    else:
        lo,hi=0.,1.
        for _ in range(80):
            p=(lo+hi)/2;surv=1-sum(math.comb(n,k)*p**k*(1-p)**(n-k) for k in range(x))
            if surv<tail:lo=p
            else:hi=p
        lower=(lo+hi)/2
    if x==n:upper=1.
    else:
        lo,hi=0.,1.
        for _ in range(80):
            p=(lo+hi)/2;cdf=sum(math.comb(n,k)*p**k*(1-p)**(n-k) for k in range(x+1))
            if cdf>tail:lo=p
            else:hi=p
        upper=(lo+hi)/2
    return lower,upper

def conservative_difference_ci(onlyfirst,onlysecond,n):
    if not n:return None
    # Two marginal97.5% Clopper-Pearson intervals, union bound gives >=95% joint coverage.
    la,ua=cp_bounds(onlyfirst,n);lb,ub=cp_bounds(onlysecond,n)
    return [max(-1.,lb-ua),min(1.,ub-la)]
