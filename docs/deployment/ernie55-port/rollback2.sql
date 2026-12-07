BEGIN;
DELETE FROM model_instances      WHERE model_id = 95;
DELETE FROM model_route_principals WHERE route_id = 100;
DELETE FROM model_route_targets  WHERE id = 109;
DELETE FROM model_routes         WHERE id = 100;
DELETE FROM model_providers      WHERE id = 9;
DELETE FROM models               WHERE id = 95;
COMMIT;
