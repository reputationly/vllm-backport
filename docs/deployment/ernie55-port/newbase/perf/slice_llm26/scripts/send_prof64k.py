import json, sys, time, urllib.request, uuid
BASE=sys.argv[1] if len(sys.argv)>1 else 'http://10.0.0.218:19880'
MODEL=sys.argv[2] if len(sys.argv)>2 else 'slice8'
L=int(sys.argv[3]) if len(sys.argv)>3 else 65536
FILLER=('The valley was quiet that morning, and the river ran slowly past the old mill. '
        'Shepherds walked their flocks along the ridge while the clouds gathered above. ')
k=L//35
p=f'[profile {uuid.uuid4()}] '+FILLER*k+'\nAnswer with the word done.'
body={'model':MODEL,'messages':[{'role':'user','content':p}],'max_tokens':1,'temperature':0,
      'stream':True,'stream_options':{'include_usage':True}}
req=urllib.request.Request(BASE+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
t0=time.time(); usage=None; first=None
for line in urllib.request.urlopen(req,timeout=3600):
    line=line.decode().strip()
    if not line.startswith('data: ') or line=='data: [DONE]': continue
    d=json.loads(line[6:])
    if d.get('usage'): usage=d['usage']
    if first is None:
        for ch in d.get('choices') or []:
            if (ch.get('delta') or {}).get('content') or (ch.get('delta') or {}).get('reasoning_content'):
                first=time.time()-t0
print(json.dumps({'prompt_tokens':usage and usage.get('prompt_tokens'),'ttft_s':first,'elapsed_s':round(time.time()-t0,2)}),flush=True)
