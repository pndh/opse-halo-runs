import json, sys, time, torch, transformers
from transformers import AutoTokenizer, AutoConfig
torch.set_num_threads(120)
M = sys.argv[1]; row = json.loads(open('/root/opse/runs/r1/round1.jsonl').readline())
cfg = AutoConfig.from_pretrained(M); arch = cfg.architectures[0]
cls = getattr(transformers, arch)
tok = AutoTokenizer.from_pretrained(M)
t=time.time(); model = cls.from_pretrained(M, dtype=torch.float32).eval(); print('load', arch, round(time.time()-t), 's', flush=True)
msgs = row['messages']
p_ids = tok.apply_chat_template(msgs[:1], add_generation_prompt=True, return_tensors='pt')
if not torch.is_tensor(p_ids): p_ids = p_ids['input_ids']
a_ids = tok(msgs[1]['content'][:3000], add_special_tokens=False, return_tensors='pt').input_ids
ids = torch.cat([p_ids, a_ids], 1); P = p_ids.shape[1]
with torch.no_grad():
    t=time.time(); lg = model(input_ids=ids).logits[0, P-1:-1].float(); print('fwd', round(time.time()-t),'s', flush=True)
nll = torch.nn.functional.cross_entropy(lg, ids[0, P:], reduction='none')
ent = -(lg.log_softmax(-1)*lg.softmax(-1)).sum(-1)
print('mean NLL on base rollout', nll.mean().item(), 'median', nll.median().item(), 'mean entropy', ent.mean().item())
q = sorted(range(len(nll)), key=lambda i: -nll[i])[:12]
print('worst tokens:', [(tok.decode(ids[0,P+i]), round(nll[i].item(),1)) for i in q])
with torch.no_grad():
    t=time.time(); g = model.generate(input_ids=p_ids, max_new_tokens=int(sys.argv[2]), do_sample=False)
print('gen', round(time.time()-t),'s'); print(repr(tok.decode(g[0, P:])))
