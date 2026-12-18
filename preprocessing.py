"""Exact feature order and transform from Milestone 2; input checks added with ChatGPT assistance."""
import numpy as np

RAW_FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
PCA_FEATURES = RAW_FEATURES[1:-1]
ENGINEERED = PCA_FEATURES + ["log_amount", "hour_sin", "hour_cos"]

class InputError(ValueError):
    """A correctable input error, safe to show to the user."""

def validate(row):
    if not isinstance(row, dict):
        raise InputError("Provide a transaction object with the 30 required fields.")
    result = {}
    for feature in RAW_FEATURES:
        value = row.get(feature)
        if value is None or value == "":
            raise InputError(f"Missing value for {feature}. All 30 fields are required.")
        try:
            if isinstance(value, bool):
                raise ValueError
            number = float(value)
        except (ValueError, TypeError, OverflowError):
            raise InputError(f"{feature} must be numeric.") from None
        if not np.isfinite(number):
            raise InputError(f"{feature} must be finite.")
        if feature in ("Time", "Amount") and number < 0:
            raise InputError(f"{feature} cannot be negative.")
        result[feature] = number
    return result

def transform(rows, prep):
    ordered = [validate(row) for row in rows]
    raw = np.asarray([[r[k] for k in RAW_FEATURES] for r in ordered], dtype=np.float64)
    time = raw[:, 0]
    hour = (time / 3600.0) % 24
    engineered = np.column_stack((raw[:, 1:-1], np.log1p(raw[:, -1]), 
                                 np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)))
    by_name = {name: i for i, name in enumerate(ENGINEERED)}
    x = engineered[:, [by_name[name] for name in prep["features"]]]
    with np.errstate(over="ignore", invalid="ignore"):
        normalized = ((x - np.array(prep["mean"])) / np.array(prep["std"])).astype(np.float32)
    if not np.isfinite(normalized).all():
        raise InputError("One or more features are too large for the model.")
    return normalized
