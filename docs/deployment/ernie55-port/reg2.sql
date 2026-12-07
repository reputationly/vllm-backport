BEGIN;
INSERT INTO models (source, name, description, replicas, ready_replicas, placement_strategy,
                    distributed_inference_across_workers, worker_selector, gpu_selector,
                    distributable, backend, backend_parameters, backend_version, local_path,
                    categories, meta, env, restart_on_error, cluster_id, access_policy,
                    generic_proxy, lora_list, created_at, updated_at, owner_principal_id)
VALUES ('LOCAL_PATH', 'ernie-5.5-flash', 'ERNIE 5.5 Flash Preview (A100 INT8, external replica)',
        0, 0, 'SPREAD', true, NULL, NULL, false, 'vLLM',
        '["--served-model-name=ernie55","--quantization=experts_int8","--tensor-parallel-size=4","--pipeline-parallel-size=4","--max-model-len=1048576","--block-size=256","--kv-cache-dtype=fp8","--gpu-memory-utilization=0.86","--max-num-batched-tokens=4096","--max-num-seqs=16","--trust-remote-code","--reasoning-parser=ernie5","--tool-call-parser=ernie5","--disable-custom-all-reduce"]'::json,
        'ernie55-a100', '/root/Models/ERNIE-5.5-Flash-Preview-BF16', '["llm"]'::json,
        '{"max_model_len": 1048576}'::json, '{}'::json, false, 1, 'AUTHED', false, '[]'::json,
        now(), now(), 1)
RETURNING id AS new_model_id;
COMMIT;
