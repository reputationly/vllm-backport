import json,sys
files=sys.argv[1:]
allrows=[]
for f in files:
 rows={}
 for line in open(f):
  x=json.loads(line); rows[x['tag']]=x.get('reasoning_content','')+'\n<<CONTENT>>\n'+x.get('content','')
 allrows.append(rows)
keys=sorted(set.intersection(*(set(x) for x in allrows)))
out={}
for k in keys:
 ss=[x[k] for x in allrows]
 n=0
 for z in zip(*ss):
  if len(set(z))!=1: break
  n+=1
 out[k]={'common_prefix_chars_all':n,'lengths':[len(s) for s in ss]}
print(json.dumps(out,ensure_ascii=False,indent=2))
