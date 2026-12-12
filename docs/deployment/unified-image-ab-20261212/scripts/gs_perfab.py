import json, sys, time, urllib.request
BASE="http://127.0.0.1:80"; KEY=open("/root/.gpustack_deploy_key").read().strip()
def req(p,m="GET",b=None):
    r=urllib.request.Request(BASE+p,method=m,data=json.dumps(b).encode() if b is not None else None,headers={"Authorization":f"Bearer {KEY}","Content-Type":"application/json"})
    with urllib.request.urlopen(r,timeout=120) as f:
        d=f.read(); return json.loads(d) if d else None
models={m["name"]:m for m in req("/v2/models?page=1&perPage=500")["items"]}
ws={w["id"]:w["name"] for w in req("/v2/workers?page=1&perPage=500")["items"]}
cmd=sys.argv[1]
if cmd=="create":   # create SRC_ID NAME VERSION worker1,worker2,...
    sid,name,ver,workers=int(sys.argv[2]),sys.argv[3],sys.argv[4],sys.argv[5].split(",")
    assert name.endswith("-perfab") and name not in models
    s=[m for m in models.values() if m["id"]==sid][0]
    args=[]
    for a in s["backend_parameters"]:
        if a.startswith("--kv-transfer-config="):
            cfg=json.loads(a.split("=",1)[1]); cfg["kv_connector_extra_config"]["cache_prefix"]+="-perfab"; a="--kv-transfer-config="+json.dumps(cfg,separators=(",",":"))
        args.append(a)
    keep=("source","local_path","categories","placement_strategy","distributed_inference_across_workers","worker_selector","backend","restart_on_error","cluster_id","access_policy","meta")
    m={k:s[k] for k in keep}
    gpu_ids=[f"{w}:cuda:{i}" for w in workers for i in range(4)]
    m.update({"name":name,"description":"TEMP same-node perf A/B, delete after","replicas":1,"backend_version":ver,"backend_parameters":args,"env":dict(s["env"]),
              "gpu_selector":{"gpu_ids":gpu_ids,"gpus_per_replica":len(gpu_ids)}})
    r=req("/v2/models","POST",m); print("created",r["id"],r["name"],r["backend_version"],len(gpu_ids),"gpus")
elif cmd=="switch":  # switch NAME VERSION : change version and delete instances (caller must stop containers first)
    name,ver=sys.argv[2],sys.argv[3]; assert name.endswith("-perfab")
    m=models[name]; m["backend_version"]=ver; req("/v2/models/%d"%m["id"],"PUT",m)
    for i in req("/v2/model-instances?page=1&perPage=1000")["items"]:
        if i["model_id"]==m["id"]: req("/v2/model-instances/%d"%i["id"],"DELETE"); print("deleted instance",i["name"])
    print("switched",name,"->",ver)
elif cmd=="status":
    ids={m["id"]:m for m in models.values() if m["name"].endswith("-perfab")}
    for i in req("/v2/model-instances?page=1&perPage=1000")["items"]:
        if i["model_id"] in ids:
            sub=[ws.get(s.get("worker_id")) for s in ((i.get("distributed_servers") or {}).get("subordinate_workers") or [])]
            print(i["id"],i["name"],i["state"],ids[i["model_id"]]["backend_version"],"main",ws.get(i["worker_id"]),i.get("worker_ip"),i.get("port"),"subs",sub,(i.get("state_message") or "")[:100])
elif cmd=="delete":
    for m in models.values():
        if m["name"].endswith("-perfab"): req("/v2/models/%d"%m["id"],"DELETE"); print("deleted",m["name"])
