import json, sys, time, urllib.request
BASE = sys.argv[1] if len(sys.argv) > 1 else 'http://10.0.0.138:19880'
MODEL = sys.argv[2] if len(sys.argv) > 2 else 'slice8'
FILLER = ('The valley was quiet that morning, and the river ran slowly past the old mill. '
          'Shepherds walked their flocks along the ridge while the clouds gathered above. ')
prompt = 'FIXED-TOPK-16K\n' + FILLER * (16000 // 35) + '\nSummarize the passage in one word.'
body = {'model': MODEL, 'messages': [{'role':'user','content':prompt}], 'max_tokens':1,
        'temperature':0, 'stream':True, 'stream_options':{'include_usage':True}}
req = urllib.request.Request(BASE + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type':'application/json'})
t0=time.time(); usage=None; pieces=0
for line in urllib.request.urlopen(req, timeout=1800):
    line=line.decode().strip()
    if not line.startswith('data: ') or line == 'data: [DONE]': continue
    d=json.loads(line[6:])
    if d.get('usage'): usage=d['usage']
    for ch in d.get('choices') or []:
        if (ch.get('delta') or {}).get('content'): pieces += 1
print(json.dumps({'prompt_tokens': usage and usage.get('prompt_tokens'), 'completion_tokens': usage and usage.get('completion_tokens'), 'elapsed_s': round(time.time()-t0,2), 'pieces': pieces}), flush=True)
