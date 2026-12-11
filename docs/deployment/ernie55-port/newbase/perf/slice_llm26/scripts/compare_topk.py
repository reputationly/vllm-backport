import glob, json, os, sys
import torch

def load_seq(d):
    out=[]
    for p in sorted(glob.glob(os.path.join(d,'L*_s*.pt'))):
        x=torch.load(p, map_location='cpu')
        pos=x['positions']; top=x['topk_indices']
        valid = pos.numel()
        if pos.numel() > 1:
            bad = torch.nonzero(pos[1:] - pos[:-1] != 1).flatten()
            if len(bad):
                valid = int(bad[0]) + 1
        if valid >= 1024:
            out.append((int(pos[0]), os.path.basename(p), top[:valid], pos[:valid]))
    out.sort(key=lambda z:(z[0],z[1]))
    return out

def jac(a,b):
    vals=[]
    for ra,rb in zip(a,b):
        sa=set(ra[ra>=0].tolist()); sb=set(rb[rb>=0].tolist())
        u=sa|sb
        vals.append(len(sa&sb)/len(u) if u else 1.0)
    return sum(vals)/len(vals) if vals else 0.0

A,B,OUT=sys.argv[1],sys.argv[2],sys.argv[3]
sa,sb=load_seq(A),load_seq(B)
with open(OUT,'w') as f:
    for i,(x,y) in enumerate(zip(sa,sb)):
        ta,pa=x[2],x[3]; tb,pb=y[2],y[3]
        rec={'step':i,'file_a':x[1],'file_b':y[1],'rows':int(ta.shape[0]),
             'pos_start':int(pa[0]),'pos_end':int(pa[-1]),
             'shape_equal':tuple(ta.shape)==tuple(tb.shape),
             'positions_exact':bool(torch.equal(pa,pb)),
             'exact_equal':bool(torch.equal(ta,tb)),
             'mean_row_jaccard':round(jac(ta,tb),6)}
        f.write(json.dumps(rec)+'\n'); print(json.dumps(rec),flush=True)
    meta={'steps_a':len(sa),'steps_b':len(sb),'compared':min(len(sa),len(sb))}
    f.write(json.dumps({'summary':meta})+'\n'); print(json.dumps({'summary':meta}),flush=True)
