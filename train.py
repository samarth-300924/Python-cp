import json
from verifai import synth, model
rows = synth.build("data/synthetic", 240)
print(json.dumps({k: {"recall_fake": v["heldout_theme"]["1"]["recall"], "precision_fake": v["heldout_theme"]["1"]["precision"],
                      "confusion": v["confusion"]} for k, v in model.train(rows).items()}, indent=1))
