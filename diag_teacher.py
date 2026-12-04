import json, sys, time, torch, transformers
from transformers import AutoTokenizer, AutoConfig
torch.set_num_threads(120)
M = sys.argv[1]; row = json.loads(open('/root/opse/runs/r1/round1.jsonl').readline())
T = "\n\nHere is a reference solution to this problem:\n=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\nAfter reading the reference solution above, make sure you understand the reasoning behind each step."
tok = AutoTokenizer.from_pretrained(M); cls = getattr(transformers, AutoConfig.from_pretrained(M).architectures[0])
model = cls.from_pretrained(M, dtype=torch.float32).eval()
msgs = row['messages']; a_ids = tok(msgs[1]['content'][:3000], add_special_tokens=False, return_tensors='pt').input_ids
def nll(user):
    p = tok.apply_chat_template([{'role':'user','content':user}], add_generation_prompt=True, return_tensors='pt')
    p = p if torch.is_tensor(p) else p['input_ids']; ids = torch.cat([p, a_ids], 1); P = p.shape[1]
    with torch.no_grad(): lg = model(input_ids=ids).logits[0, P-1:-1].float()
    return torch.nn.functional.cross_entropy(lg, ids[0, P:], reduction='none'), lg.log_softmax(-1)
s, ls = nll(msgs[0]['content']); t, lt = nll(msgs[0]['content'] + T.format(solution=row['hint']))
kl = (lt.exp()*(lt-ls)).sum(-1)
print('student NLL', s.mean().item(), 'teacher NLL', t.mean().item(), 'fwdKL mean', kl.mean().item())
q = sorted(range(len(t)), key=lambda i: -t[i])[:12]
print('teacher worst:', [(tok.decode(a_ids[0,i]), round(t[i].item(),1), round(s[i].item(),1)) for i in q])
print('hint head:', repr(row['hint'][:400]))
