"""Load the original trusted checkpoint once, with CPU-only PyTorch inference.
Deployment code assistance: ChatGPT."""
from pathlib import Path
import json
from time import perf_counter
import numpy as np
import torch
from .model import MLP
from .preprocessing import transform, ENGINEERED, InputError

class FraudDetector:
    def __init__(self, model_dir=None):
        root = Path(model_dir or Path(__file__).resolve().parents[1] / "model")
        # The provided .pth.zip is itself a PyTorch archive, not an outer ZIP.
        ckpt = torch.load(root / "best_model.pth", map_location="cpu", weights_only=True)
        self.config = json.loads((root / "config.json").read_text())
        self.classes = json.loads((root / "classes.json").read_text())
        self.prep = ckpt["preprocessor"]
        self.threshold = float(ckpt["threshold"])
        if (self.config["preprocessor"] != self.prep or self.config["features"] != ckpt["features"]
                or self.config["threshold"] != self.threshold
                or self.config["architecture"] != {"hidden": list(ckpt["model_config"]["hidden"]), "dropout": ckpt["model_config"]["dropout"]}):
            raise RuntimeError("Checkpoint and deployment configuration do not match.")
        if set(self.prep["features"]) != set(ENGINEERED) or len(self.prep["features"]) != 31:
            raise RuntimeError("Unexpected feature schema.")
        self.model = MLP(len(ckpt["features"]), **self.config["architecture"]).cpu()
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()
        self.parameter_count = sum(p.numel() for p in self.model.parameters())
        torch.set_num_threads(1)

    def predict(self, rows):
        if not rows:
            raise InputError("Provide at least one transaction.")
        started = perf_counter()
        x = transform(rows, self.prep)
        with torch.inference_mode():
            probabilities = torch.sigmoid(self.model(torch.from_numpy(x))).numpy()
        if not np.isfinite(probabilities).all():
            raise InputError("The model cannot score these extreme values. Check your input.")
        elapsed = (perf_counter() - started) * 1000
        result = []
        # Only the binary threshold was learned. The app does not invent extra decision boundaries.
        for p in probabilities:
            p = float(p)
            predicted = int(p >= self.threshold)
            result.append({"score": p, "prediction": predicted, "label": self.classes[str(predicted)],
                           "confidence": p if predicted else 1-p,
                           "threshold": self.threshold})
        return result, elapsed
