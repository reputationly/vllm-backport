import gzip,json,sys,collections,os,re
path=sys.argv[1]
out=sys.argv[2] if len(sys.argv)>2 else None
if path.endswith('.gz'):
    data=json.load(gzip.open(path,'rt'))
else:
    data=json.load(open(path))
events=data.get('traceEvents',data if isinstance(data,list) else [])
agg=collections.defaultdict(lambda:[0,0.0])
for e in events:
    cat=str(e.get('cat',''))
    name=e.get('name','')
    dur=e.get('dur')
    if dur is None or not name: continue
    # torch profiler CUDA kernels/memcpys expose device-side events under these cats.
    if cat.lower() in ('kernel','gpu_memcpy','gpu_memset','cuda_runtime') or 'kernel' in cat.lower() or 'memcpy' in cat.lower():
        agg[name][0]+=1; agg[name][1]+=float(dur)/1000.0
rows=sorted(((v[1],v[0],k) for k,v in agg.items()),reverse=True)
lines=[]
lines.append('rank,total_ms,calls,name')
for i,(total,count,name) in enumerate(rows[:30],1):
    lines.append(f'{i},{total:.3f},{count},"{name}"')
lines.append('')
lines.append('collectives')
pat=re.compile(r'(all.?reduce|all.?gather|ncclDevKernel)',re.I)
for total,count,name in rows:
    if pat.search(name):
        lines.append(f'{total:.3f},{count},"{name}"')
text='\n'.join(lines)+'\n'
if out: open(out,'w').write(text)
print(text)
