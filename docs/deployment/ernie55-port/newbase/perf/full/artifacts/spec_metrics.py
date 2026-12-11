import sys,re

def vals(path):
 out={}
 for line in open(path,errors='ignore'):
  if not line.startswith('vllm:spec_decode_'): continue
  m=re.match(r'(vllm:spec_decode_[a-z_]+)(?:\{([^}]*)\})?\s+([0-9.eE+-]+)',line)
  if not m: continue
  name,labels,val=m.groups(); val=float(val)
  pos=re.search(r'position="(\d+)"',labels or '')
  base=name[:-6] if name.endswith("_total") else name
  key=base+(f'_pos{pos.group(1)}' if pos else '')
  out[key]=out.get(key,0)+val
 return out
before=vals(sys.argv[1]); after=vals(sys.argv[2]); d={k:after.get(k,0)-before.get(k,0) for k in set(after)|set(before)}
drafts=d.get('vllm:spec_decode_num_drafts',0); accepted=d.get('vllm:spec_decode_num_accepted_tokens',0); drafted=d.get('vllm:spec_decode_num_draft_tokens',0)
print('drafts',int(drafts),'draft_tokens',int(drafted),'accepted_tokens',int(accepted),'mean_acceptance_length',round(1+accepted/drafts,4) if drafts else None,'draft_acceptance_rate',round(accepted/drafted,4) if drafted else None)
pos=[]
for k,v in sorted(d.items()):
 m=re.match(r'vllm:spec_decode_num_accepted_tokens_per_pos_pos(\d+)$',k)
 if m: pos.append((int(m.group(1)),v/drafts if drafts else 0))
print('per_position_acceptance', ' '.join(f'{i}:{x:.3f}' for i,x in pos))
