BEGIN;
WITH p AS (
  INSERT INTO model_providers (name, description, api_tokens, timeout, config, models,
                               proxy_url, proxy_timeout, created_at, updated_at, owner_principal_id)
  VALUES ('ernie55-a100-local',
          'ERNIE-5.5-Flash-Preview on 4xA100 nodes (TP4xPP4, experts_int8, DSpark), ray backend',
          '["ernie55-local-route-token"]'::json, 600,
          '{"type":"openai","openaiCustomUrl":"http://10.0.0.229:40140/v1"}'::json,
          '[{"name":"ernie-5.5-flash","category":"llm"}]'::json,
          NULL, NULL, now(), now(), 92)
  RETURNING id
), r AS (
  INSERT INTO model_routes (name, description, categories, meta, targets, ready_targets,
                            access_policy, generic_proxy, created_model_id, owner_principal_id,
                            created_at, updated_at)
  VALUES ('ernie-5.5-flash', 'ERNIE 5.5 Flash Preview (A100 INT8)', '["llm"]'::json,
          '{"max_model_len": 1048576}'::json, 1, 1, 'AUTHED', false, NULL, 92, now(), now())
  RETURNING id
)
INSERT INTO model_route_targets (name, route_id, route_name, provider_id, overridden_model_name,
                                 model_id, weight, fallback_status_codes, state, created_at, updated_at)
SELECT 'ernie-5.5-flash-deployment', r.id, 'ernie-5.5-flash', p.id, NULL, NULL, 100, NULL,
       'ACTIVE', now(), now()
FROM p, r;
COMMIT;
SELECT r.id, r.name, t.id AS target_id, t.provider_id, t.state
FROM model_routes r JOIN model_route_targets t ON t.route_id = r.id
WHERE r.name = 'ernie-5.5-flash';
