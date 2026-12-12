import json, sys, time, urllib.request
BASE="http://127.0.0.1:80"; KEY=open("/root/.gpustack_deploy_key").read().strip()
NEW_VER="unified-rc5base-custom"
def req(p,m="GET",b=None):
    r=urllib.request.Request(BASE+p,method=m,data=json.dumps(b).encode() if b is not None else None,headers={"Authorization":f"Bearer {KEY}","Content-Type":"application/json"})
    with urllib.request.urlopen(r,timeout=120) as f:
        d=f.read(); return json.loads(d) if d else None
def model(name): return [m for m in req("/v2/models?page=1&perPage=500")["items"] if m["name"]==name][0]
cmd, name = sys.argv[1], sys.argv[2]
m = model(name)
if cmd=="insts":
    ws={w["id"]:w["name"] for w in req("/v2/workers?page=1&perPage=500")["items"]}
    for i in req("/v2/model-instances?page=1&perPage=1000")["items"]:
        if i["model_id"]==m["id"]:
            sub=[ws.get(s.get("worker_id")) for s in ((i.get("distributed_servers") or {}).get("subordinate_workers") or [])]
            print(i["id"], i["name"], i["state"], i.get("worker_ip"), i.get("port"), ",".join([ws.get(i["worker_id"]) or "?"]+[x for x in sub if x]))
    print("MODEL", m["id"], m["backend_version"], m["replicas"], m["ready_replicas"])
elif cmd=="prep":
    json.dump(m, open("/root/roll_backup_%s_%d.json"%(name,int(time.time())),"w"), indent=1)
    m["backend_version"]=NEW_VER; m["replicas"]=m["replicas"]+1
    r=req("/v2/models/%d"%m["id"],"PUT",m); print("prep", name, r["backend_version"], r["replicas"])
elif cmd=="replicas":
    m["replicas"]=int(sys.argv[3]); r=req("/v2/models/%d"%m["id"],"PUT",m); print("replicas", name, r["replicas"])
elif cmd=="delete":
    iid=int(sys.argv[3]); i=req("/v2/model-instances/%d"%iid); assert i["model_id"]==m["id"]
    req("/v2/model-instances/%d"%iid,"DELETE"); print("deleted", i["name"])
