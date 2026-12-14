import os, sys, time, json
sys.path.insert(0,'src')
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lcm.architectures.build import make_build, System, local_window_mask, full_causal_dict_mask, n_params, matched_dense_hidden
LIMIT_GB = float(os.environ.get('LCM_MEM_LIMIT_GB', '24'))
def mem():
    return round(torch.mps.driver_allocated_memory()/1e9, 2)
def guard(tag):
    m = mem(); print(tag, 'driver_gb', m, flush=True)
    if m > LIMIT_GB: print('ABORT: memory limit', flush=True); sys.exit(3)
mid='google/gemma-4-E4B'
tok=AutoTokenizer.from_pretrained(mid)
model=AutoModelForCausalLM.from_pretrained(mid,dtype=torch.bfloat16).to('mps').eval()
for p in model.parameters(): p.requires_grad_(False)
guard('loaded')
NL=42; d=2560
ids=tok("A quiet morning in the garden with fresh bread and warm tea on the table.",return_tensors='pt').input_ids.to('mps')
with torch.no_grad():
    l0=model(input_ids=ids,use_cache=False).logits.float()
    s=System(model); s.attn_mask=full_causal_dict_mask(); l1=s(ids).logits.float()
    s.attn_mask=local_window_mask(4); l2=s(ids).logits.float()
print('dictmask_same_maxdiff', float((l0-l1).abs().max()), 'local_window_diff', float((l0-l2).abs().max()), flush=True)
res={}
for name in ['S1','S2','S3','S4','Sfull']:
    res[name]=n_params(make_build(name,d,NL))
h=matched_dense_hidden(d,NL,res['Sfull']); res['C1']=n_params(make_build('C1',d,NL,dense_hidden=h)); res['C1_hidden']=h
print('params',res, flush=True)
guard('pre-train')
g=torch.Generator().manual_seed(0)
for (B,T) in [(1,64),(2,128),(4,128)]:
  for name in ['Sfull','C1']:
    x=torch.randint(0,200000,(B,T),generator=g).to('mps')
    b=make_build(name,d,NL,**({'dense_hidden':h} if name=='C1' else {})).to('mps')
    sysm=System(model,b,name)
    opt=torch.optim.AdamW(b.parameters(),lr=1e-3)
    ts=[]
    for it in range(2):
        t0=time.time()
        out=sysm(x); lg=out.logits
        loss=torch.nn.functional.cross_entropy(lg[:,:-1].float().reshape(-1,lg.shape[-1]),x[:,1:].reshape(-1))
        aux=b.aux_losses(lg,x); tot=loss+sum(aux.values())
        opt.zero_grad(); tot.backward(); opt.step(); torch.mps.synchronize(); ts.append(time.time()-t0)
        guard(f'{name} B{B} T{T} it{it}')
    print(name,B,T,'step_s',[round(t,2) for t in ts],'loss',round(float(loss),3),{k:round(float(v),4) for k,v in aux.items()}, flush=True)
    sysm.remove(); del opt, b, sysm, out, lg, loss, tot; torch.mps.empty_cache()
print('done', flush=True)
