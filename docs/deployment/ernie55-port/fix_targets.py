import json
import sys

p = sys.argv[1]
c = json.load(open(p))
c["quantization_config"]["config_groups"]["group_0"]["targets"] = [r"re:.*\.experts\..*"]
json.dump(c, open(p, "w"), indent=1)
print("targets:", c["quantization_config"]["config_groups"]["group_0"]["targets"])
