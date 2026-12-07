"""Publish a compact, browser-readable copy of the genuine exported snapshot."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import xgboost as xgb


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False))


def clean(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    return obj


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--source-commit", required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name in ("overview", "monitoring", "model", "pipeline"):
        write(a.out / f"{name}.json", clean(read(a.snapshot / f"{name}.json")))
    meta = read(a.snapshot / "meta.json")
    overview = read(a.snapshot / "overview.json")
    alerts = read(a.snapshot / "alerts.json")
    drives = read(a.snapshot / "drives.json")
    for day, rows in alerts.items():
        write(a.out / "alerts" / f"{day}.json", clean(rows))
    for serial, data in drives.items():
        # Encode filenames using a reversible UTF-8 hex string, avoiding path traversal and URL ambiguity.
        write(a.out / "drives" / f"{serial.encode().hex()}.json", clean(data))
    spec = read(a.snapshot / "model_dir" / "feature_spec.json")
    booster = xgb.Booster()
    booster.load_model(a.snapshot / "model_dir" / "booster.ubj")
    model = json.loads(booster.save_raw(raw_format="json"))["learner"]
    assert model["objective"]["name"] == "binary:logistic"
    gb = model["gradient_booster"]
    assert gb["name"] == "gbtree"
    trees = gb["model"]["trees"]
    assert all(not any(t["split_type"]) for t in trees), "categorical split not supported"
    base = json.loads(model["learner_model_param"]["base_score"])
    if isinstance(base, list):
        assert len(base) == 1
        base = base[0]
    assert 0 < float(base) < 1
    names = spec["numeric"] + ["model_code", "model_freq"]
    packed = [
        [
            t["left_children"],
            t["right_children"],
            t["split_indices"],
            t["split_conditions"],
            t["default_left"],
            t["sum_hessian"],
        ]
        for t in trees
    ]
    write(
        a.out / "browser-model.json",
        {"version": meta["champion_version"], "spec": spec, "base": float(base), "trees": packed},
    )
    # Include real snapshot features and missing/unknown-model probes; compare against native XGBoost.
    samples = [d["latest_features"] for d in drives.values() if d.get("latest_features")][:24]
    samples += [{"model": "UNKNOWN"}, {"model": "ST12000NM0008", "smart_9_raw": 20000, "smart_194_raw": 30}]
    matrix = np.array(
        [
            [float(s[k]) if s.get(k) is not None else np.nan for k in spec["numeric"]]
            + [
                spec["model_vocab"].get(str(s.get("model", "UNKNOWN")), -1),
                spec["model_freq"].get(str(s.get("model", "UNKNOWN")), 0),
            ]
            for s in samples
        ],
        dtype=np.float32,
    )
    probs = booster.inplace_predict(matrix, validate_features=False)
    contribs = booster.predict(xgb.DMatrix(matrix, feature_names=names), pred_contribs=True)[:, :-1]
    write(
        a.out / "parity.json",
        clean(
            [
                {"features": s, "probability": float(p), "contributions": c.tolist()}
                for s, p, c in zip(samples, probs, contribs, strict=True)
            ]
        ),
    )
    write(
        a.out / "manifest.json",
        {
            **meta,
            "source_commit": a.source_commit,
            "as_of": overview["as_of"],
            "dates": sorted(alerts),
            "serials": sorted(drives),
            "horizon_days": overview["horizon_days"],
        },
    )


if __name__ == "__main__":
    main()
