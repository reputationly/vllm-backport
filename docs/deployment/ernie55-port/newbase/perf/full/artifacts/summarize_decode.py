import json,sys,statistics,glob,os
for path in sys.argv[1:]:
 rows=[json.loads(l) for l in open(path) if l.strip()]
 if not rows: print(path,'empty'); continue
 tp=[r['tpot_ms'] for r in rows]; sp=[r['out_tok_per_s'] for r in rows]; comp=sum(r['completion_tokens'] for r in rows)
 wall=max(r['total_s'] for r in rows)
 print(json.dumps({'file':os.path.basename(path),'n':len(rows),'tpot_mean_ms':round(statistics.mean(tp),2),'tpot_p50_ms':round(statistics.median(tp),2),'per_req_tok_s_mean':round(statistics.mean(sp),2),'completion_tokens':comp,'approx_batch_wall_s':round(wall,3),'aggregate_tok_s':round(comp/wall,2),'ttft_mean_s':round(statistics.mean([r['ttft_s'] for r in rows]),3)}))
