from pathlib import Path
import sys,json,hashlib
import numpy as np
import torch
D=Path(__file__).resolve().parent;R=D.parents[2];sys.path.insert(0,str(R/'train'))
from sts2ai.model import Sts2Net,ModelConfig
torch.set_num_threads(1);ck=torch.load(R/'weights/ironclad_released_ema.pt',map_location='cpu',weights_only=False);m=Sts2Net(ModelConfig(**ck['mcfg']));m.load_state_dict(ck['model']);m.eval();d=np.load(D/'gradient_real_batch.npz');obs={k:torch.from_numpy(d[k]) for k in ['token_cat','token_num','action_cat','action_ref','action_num']};G=json.loads((D/'gradient.json').read_text());losses=[];grads=[]
for field in ['hp0','hp1']:
 m.zero_grad(set_to_none=True);out=m(**obs);loss=.2*((out['v_hp']-torch.tensor(d[field],dtype=torch.float32))**2).mean();loss.backward();losses.append(float(loss.detach()));grads.append({n:None if p.grad is None else p.grad.detach().clone() for n,p in m.named_parameters()})
no_policy_grad=all(g[n] is None for g in grads for n in g if n.startswith(('policy_mlp.','v_return.','v_win.','v_floor.')));assert no_policy_grad
err=[abs(losses[i]-G['loss'+str(i)]) for i in range(2)];assert max(err)<1e-6,err
result=dict(status='PASS',precision='CPU FP32 replay of saved exact public token/action microbatch versus initial CUDA FP32 audit',losses=losses,cuda_losses=[G['loss0'],G['loss1']],absolute_loss_errors=err,no_direct_policy_or_other_value_head_hp_gradient=no_policy_grad,all_model_tensors_unchanged=all(torch.equal(t,ck['model'][n]) for n,t in m.state_dict().items()),optimizer_updates=0);assert result['all_model_tensors_unchanged'];(D/'gradient_replay.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
