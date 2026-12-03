"""Independently check forecast keys, data alignment, coverage, bounds, and replay."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from fixed_origin import (
    DATA,
    END,
    KEY,
    ORIGINS,
    OUTPUT,
    INCREMENT_MODELS,
    NEURAL_MODELS,
    TREE_MODELS,
)


def verify(output, replay=None):
    manifest = json.loads((output / "manifest.json").read_text())
    if manifest.get("path_rule") != "first >= origin; subsequent >= previous":
        raise ValueError(
            "Forecasts use an older path rule. Regenerate them with fixed_origin.py."
        )
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == manifest["data_sha256"]
    for file, checksum in manifest["output_sha256"].items():
        assert hashlib.sha256((output / file).read_bytes()).hexdigest() == checksum, (
            file
        )
    paths = pd.read_parquet(output / "paths.parquet")
    latest = pd.read_parquet(output / "latest.parquet")
    data = pd.read_csv(DATA, keep_default_na=False)
    rates = data.set_index(KEY + ["IFIR_DAY"]).IFIR_RATE
    last = data.groupby(KEY).IFIR_DAY.max()
    all_models = [
        c
        for c in paths
        if c not in KEY + ["batch", "day", "origin", "actual", "origin_rate"]
    ]
    assert set(manifest["models"]).issubset(all_models)
    for frame, historical in ((paths, True), (latest, False)):
        frame = frame.sort_values(KEY + ["origin", "day"])
        assert not frame.duplicated(KEY + ["origin", "day"]).any()
        assert np.isfinite(frame[all_models]).all().all()
        keys = pd.MultiIndex.from_frame(frame[KEY + ["day"]])
        np.testing.assert_allclose(frame.actual, rates.reindex(keys), equal_nan=True)
        keys = pd.MultiIndex.from_frame(frame[KEY + ["origin"]])
        np.testing.assert_allclose(frame.origin_rate, rates.loc[keys])
        for _, part in frame.groupby("origin"):
            age = int(part.origin.iloc[0])
            if historical:
                eligible = last[last >= age]
            else:
                eligible = last[last == age]
            counts = part.groupby(KEY).day.agg(["min", "max", "size"])
            assert eligible.index.equals(counts.index)
            assert (counts["min"] == age + 1).all() and (counts["max"] == END).all()
            assert (counts["size"] == END - age).all()
        for name in set(manifest["models"]).intersection(NEURAL_MODELS):
            raw = frame[name + "_raw"].clip(lower=frame.origin_rate)
            expected = raw.groupby([frame.batch, frame.origin]).cummax()
            np.testing.assert_array_equal(frame[name], expected)
        for col in all_models:
            if col.split("_")[0] in TREE_MODELS or col in (
                *NEURAL_MODELS,
                *INCREMENT_MODELS,
                "Persistence",
            ):
                previous = frame.groupby(KEY + ["origin"])[col].shift()
                floor = np.where(previous.isna(), frame.origin_rate, previous)
                assert (frame[col] >= 0).all()
                assert (frame[col] >= floor).all()
    assert set(paths.origin) == set(ORIGINS)
    assert len(latest) == int((END - last).sum()) and latest.actual.isna().all()
    if replay:
        for file in [
            "paths.parquet",
            "latest.parquet",
            "metrics.csv",
            "endpoint_metrics.csv",
        ]:
            read = pd.read_parquet if file.endswith("parquet") else pd.read_csv
            pd.testing.assert_frame_equal(
                read(output / file), read(replay / file), check_exact=True
            )
    summary = {
        "batches": len(last),
        "completed_batches": int((last == END).sum()),
        "origins": int(paths.groupby(KEY + ["origin"]).ngroups),
        "forecast_rows": len(paths),
        "scored_rows": int(paths.actual.notna().sum()),
        "outstanding_rows": len(latest),
        "incomplete_batches": int((last < END).sum()),
        "exact_replay": True if replay else None,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    verify(args.output, args.compare)
