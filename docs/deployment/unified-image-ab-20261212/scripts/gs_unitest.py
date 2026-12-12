import json, sys, time, urllib.request
BASE="http://127.0.0.1:80"; KEY=open("/root/.gpustack_deploy_key").read().strip()
def req(p,m="GET",b=None):
    r=urllib.request.Request(BASE+p,method=m,data=json.dumps(b).encode() if b is not None else None,
        headers={"Authorization":f"Bearer {KEY}","Content-Type":"application/json"})
    with urllib.request.urlopen(r,timeout=120) as f:
        d=f.read(); return json.loads(d) if d else None
NEW_VER="unified-rc5base-custom"
IMG="crpi-xzr81d0490mc3794.cn-shanghai.personal.cr.aliyuncs.com/reputationly/vllm-backport:arm64-sm80-unified-rc5base-20261212-0aa9575a"
SRC=[81,112,62,93,86]
mode=sys.argv[1]
models={m["id"]:m for m in req("/v2/models?page=1&perPage=500")["items"]}
if mode=="create":
    bk=req("/v2/inference-backends/backend_name/vLLM"); before=json.loads(json.dumps(bk["version_configs"]))
    if NEW_VER not in before:
        vc=dict(before); vc[NEW_VER]={"image_name":IMG,"run_command":"","entrypoint":"","built_in_frameworks":None,"custom_framework":"cuda","env":{}}
        body=dict(bk); body["version_configs"]=vc
        after=req(f"/v2/inference-backends/{bk['id']}","PUT",body)["version_configs"]
        ch=[k for k in before if after.get(k)!=before[k]]; ad=[k for k in after if k not in before]
        print("backend versions",len(before),"->",len(after),"changed",ch,"added",ad); assert not ch and ad==[NEW_VER]
    names={m["name"] for m in models.values()}
    keep=("source","local_path","categories","placement_strategy","distributed_inference_across_workers","worker_selector",
          "gpu_selector","backend","restart_on_error","cluster_id","access_policy","meta")
    for sid in SRC:
        s=models[sid]; name=s["name"]+"-unitest"
        if name in names: print("exists",name); continue
        args=[]
        for a in s["backend_parameters"]:
            if a.startswith("--kv-transfer-config="):
                cfg=json.loads(a.split("=",1)[1]); cfg["kv_connector_extra_config"]["cache_prefix"]+="-unitest"; a="--kv-transfer-config="+json.dumps(cfg,separators=(",",":"))
            args.append(a)
        m={k:s[k] for k in keep}
        m.update({"name":name,"description":"TEMP: unified image A/B test, delete after","replicas":1,"backend_version":NEW_VER,
                  "backend_parameters":args,"env":dict(s["env"])})
        r=req("/v2/models","POST",m); print("created",r["id"],r["name"],[a for a in args if "cache_prefix" in a][0][-80:] if any("cache_prefix" in a for a in args) else "")
elif mode=="status":
    ws={w["id"]:w["name"] for w in req("/v2/workers?page=1&perPage=500")["items"]}
    ids={m["id"]:m["name"] for m in models.values() if m["name"].endswith("-unitest")}
    for i in req("/v2/model-instances?page=1&perPage=1000")["items"]:
        if i["model_id"] in ids:
            sub=[ws.get(s.get("worker_id")) for s in ((i.get("distributed_servers") or {}).get("subordinate_workers") or [])]
            print(i["id"],i["name"],i["state"],(i.get("state_message") or "")[:120],"main",ws.get(i["worker_id"]),i.get("worker_ip"),i.get("port"),"subs",sub)
elif mode=="delete":
    for m in models.values():
        if m["name"].endswith("-unitest"): req(f"/v2/models/{m['id']}","DELETE"); print("deleted",m["name"])
