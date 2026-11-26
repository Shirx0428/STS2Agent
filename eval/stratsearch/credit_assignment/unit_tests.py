from pathlib import Path
import sys,json
import numpy as np
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D.parents[2]/'train'))
from sts2ai import fastpool
G=.9998
def gae(r,v,done,lam=.99,trunc=None,nextval=None):
 n=len(r);return fastpool.gae(np.asarray(r,np.float32),np.asarray(v,np.float32),np.asarray(done,bool),np.zeros(n,bool) if trunc is None else trunc,np.full(n,np.nan,np.float32) if nextval is None else nextval,np.zeros(n,np.int32),1,G,lam)[0]
r=np.array([.2,0,1.],np.float32);v=np.array([.3,.4,.5],np.float32);done=np.array([0,0,1],bool);mc=np.array([.2+G**2,G,1])-v;a=gae(r,v,done,1);assert np.allclose(a,mc,atol=1e-6)
t=np.array([0,0,1.],np.float32);left=gae(r,v,done)-gae(r-t,v,done);right=gae(t,np.zeros(3),done);assert np.allclose(left,right,atol=1e-6)
err=gae([.1],[.7],[1],trunc=np.array([1],bool));assert np.allclose(err,[.1+(G-1)*.7],atol=1e-7)
# Deterministic toy MDP: action reveals good/bad branch at t1. Accurate state value bootstraps distant outcome.
N=1000;rr=np.zeros(N);rr[-1]=1;vv=G**np.arange(N-1,-1,-1);vv[0]=.5*G**(N-1);dd=np.zeros(N,bool);dd[-1]=1;good=gae(rr,vv,dd)[0];bad_v=np.zeros(N);bad_v[0]=vv[0];bad=gae(np.zeros(N),bad_v,dd)[0];tail=(G*.99)**(N-1);expected=.5*G**(N-1);assert abs(good-expected)<2e-4 and abs(bad+expected)<2e-4
out=dict(status='PASS',lambda1_complete_episode_matches_MC=True,terminal_reward_ablation_linearity=True,error_truncation_matches_native_self_bootstrap=True,bootstrap_counterexample=dict(kind='synthetic deterministic MDP, NOT game evidence',horizon=N,direct_terminal_trace_coefficient=tail,early_adv_good=float(good),early_adv_bad=float(bad),expected_abs=expected,meaning='tiny direct terminal coefficient does NOT imply missing credit: accurate publicly conditioned bootstrap can propagate it locally'),fixtures_not_training_data=True);(D/'unit_tests.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
