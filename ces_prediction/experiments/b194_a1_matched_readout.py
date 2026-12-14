"""Score archived native feedback using exactly the B192 interpolation support."""

import json
from pathlib import Path

import numpy as np

from b192_matched_interpolation import ARCHIVE, CURRENT, DATA, ROOT, SHOTS, digest, summarize


def main():
    folder = DATA / "maintenance/b194_native_ces_feedback"
    reference_path = DATA / "maintenance/b192_matched_interpolation/report.json"
    report_path, predictions = folder / "report.json", folder / "predictions.npz"
    reference = json.loads(reference_path.read_bytes())
    report = json.loads(report_path.read_bytes())
    assert reference["all_checks_passed"]
    assert json.loads((folder / "checks.json").read_bytes()) == {
        "all_pass": True, "report_sha256": digest(report_path)}
    assert report["predictions_sha256"] == digest(predictions)
    rows_path, bracket_path = CURRENT / "runs/b73/rows.npz", ARCHIVE / "b83/refs.npz"
    receipts = {Path(key).as_posix(): value for key, value in reference["sources_sha256"].items()}
    for path in (rows_path, bracket_path):
        assert digest(path) == receipts[path.relative_to(ROOT).as_posix()]
    with np.load(predictions, allow_pickle=False) as saved:
        support = saved["support"]
        finite = np.isfinite(support[:, 3])
        forecast = {name: saved[name][finite] for name in ("B180", "native_feedback", "hold_last")}
        support = support[finite]
    assert len(support) == reference["candidate_rows"] == 1517
    gid = support[:, 0].astype(np.int64)
    shot = support[:, 1].astype(np.int64)
    with np.load(rows_path, allow_pickle=False) as rows, np.load(bracket_path, allow_pickle=False) as brackets:
        position = np.minimum(np.searchsorted(rows["gi"], gid), len(rows["gi"]) - 1)
        matched = rows["gi"][position] == gid
        assert np.array_equal(rows["shot"][position[matched]], shot[matched])
        retained = matched & brackets["formed"][position]
        truth = rows["y"][position[retained]]
    assert int((~matched).sum()) == reference["missing_b73_rows"]
    assert int((matched & ~retained).sum()) == reference["missing_brackets"]
    assert len(truth) == 1511 and np.all(abs(truth-support[retained, 3]) <= .001)
    errors = {key: (value[retained]-truth)**2 for key, value in forecast.items()}

    def compare(mask, original):
        current = summarize(truth[mask], {k: v[mask] for k, v in errors.items()})
        assert current["rows"] == original["rows"]
        assert current["mean_ces_eV"] == original["mean_ces_eV"]
        assert current["models"]["B180"] == original["models"]["B180_1ms_BES"]
        current["models"]["linear"] = original["models"]["linear"]
        return current

    pooled = compare(np.ones(len(truth), dtype=bool), reference["pooled"])
    per_shot = {str(s): compare(shot[retained] == s, reference["discharges"][str(s)]) for s in SHOTS}
    output = {"batch": "B194_A1", "sources_sha256": {
        "b192_report": digest(reference_path), "b194_report": digest(report_path),
        "b194_predictions": digest(predictions)}, "pooled": pooled, "discharges": per_shot}
    with (folder / "matched_b192.json").open("x", encoding="utf8") as file:
        json.dump(output, file, indent=2, allow_nan=False)
        file.write("\n")
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
