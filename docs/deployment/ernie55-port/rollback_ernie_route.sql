-- 回滚 ERNIE 路由注册（如需撤销）
BEGIN;
DELETE FROM model_route_principals WHERE route_id = 100;
DELETE FROM model_route_targets  WHERE id = 109;
DELETE FROM model_routes         WHERE id = 100;
DELETE FROM model_providers      WHERE id = 9;
DELETE FROM models               WHERE id = 94;
COMMIT;
