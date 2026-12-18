"""Export readable deployment configuration from the supplied trusted checkpoint.
Run only on the original or another trusted PyTorch checkpoint. ChatGPT-assisted."""
from pathlib import Path
import json
import torch

root = Path(__file__).resolve().parent / "model"
ck = torch.load(root / "best_model.pth", map_location="cpu", weights_only=True)
config = {"architecture":{"hidden":list(ck["model_config"]["hidden"]), "dropout":ck["model_config"]["dropout"]},
          "features":ck["features"], "threshold":ck["threshold"], "preprocessor":ck["preprocessor"],
          "source":"Milestone 2 best_model checkpoint"}
(root / "config.json").write_text(json.dumps(config, indent=2)+"\n")
(root / "classes.json").write_text(json.dumps({"0":"Legitimate","1":"Potential fraud"},indent=2)+"\n")
print("Exported configuration and class labels.")
