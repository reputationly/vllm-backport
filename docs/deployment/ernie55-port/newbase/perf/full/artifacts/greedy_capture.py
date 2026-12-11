import json,sys,urllib.request
BASE,MODEL,OUT=sys.argv[1],sys.argv[2],sys.argv[3]
PROMPTS=[
 ('code','用 Python 写一个线程安全的 LRU 缓存类，支持 get/put/过期时间，并附带单元测试。'),
 ('essay','写一篇约 800 字的文章，介绍长城的历史、建造方式以及它在今天的意义。'),
 ('math','一个水池有进水管和出水管，进水管 6 小时注满，出水管 9 小时放空。两管同时开，多久注满？请逐步推理。'),
 ('json','生成 10 条虚构的用户订单记录，JSON 数组格式，字段包含 id、user、items、total、created_at。'),
]
with open(OUT,'w') as f:
 for tag,text in PROMPTS:
  body={'model':MODEL,'messages':[{'role':'user','content':text}],'max_tokens':256,'temperature':0,'stream':False}
  req=urllib.request.Request(BASE+'/v1/chat/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
  d=json.loads(urllib.request.urlopen(req,timeout=1800).read())
  ch=d['choices'][0]; msg=ch.get('message') or {}
  rec={'tag':tag,'content':msg.get('content') or '','reasoning_content':msg.get('reasoning_content') or msg.get('reasoning') or '', 'finish_reason':ch.get('finish_reason'), 'usage':d.get('usage')}
  f.write(json.dumps(rec,ensure_ascii=False)+'\n')
print('saved',OUT)
