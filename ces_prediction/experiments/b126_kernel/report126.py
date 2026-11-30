"""B126 readout: docs/paper/b126_kernel.json -> docs/paper/b126_kernel.md.

Mechanical, number-free-by-hand rendering of the result JSON written by
run126.py, following PREREGISTRATION_B126.md section 4 and the fixed reading
rules of PREREGISTRATION_B126_ADDENDUM1.md. It does not refit, rescore or
re-bootstrap anything; it only reads the JSON. Every number in the md is a
formatted JSON value.

Output = run126._render_md(report) byte-for-byte (the same arm / contrast
tables the runner writes) followed by a "Judgement" section:
  - per target and per variant arm, whether its skill-vs-matern32 95% interval
    excludes zero, and in which direction;
  - S1 (CES_TI) / S2 (CES_VT) status: SUPPORTED when both vs-matern32 intervals
    exclude zero, PARTIAL when exactly one does, NOT SUPPORTED when none does;
  - the registration section 6 branch: POSITIVE when any of the four
    vs-matern32 intervals excludes zero, else NEGATIVE, with the largest
    |skill point| among those four (the value the negative sentence needs).
The matern52-vs-sum contrast is reported in the tables but does not decide the
branch (section 4: an arm differs only via its interval vs 3/2).

Fails loudly if the JSON is missing or malformed (real results only). ASCII
print() only (cp949 console). Run from the repo root after run126.py:

  py ces_prediction/experiments/b126_kernel/report126.py
"""

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
JSON_PATH = _ROOT / "docs" / "paper" / "b126_kernel.json"
MD_PATH = _ROOT / "docs" / "paper" / "b126_kernel.md"

TARGETS = ("CES_TI", "CES_VT")
STATEMENT = {"CES_TI": "S1", "CES_VT": "S2"}
BASE = "matern32"
VARIANTS = ("matern52", "matern32_plus_matern52")
ALL_CONTRASTS = (
    "matern52_vs_matern32",
    "matern32_plus_matern52_vs_matern32",
    "matern32_plus_matern52_vs_matern52",
)


def load_report(path=JSON_PATH):
    path = Path(path)
    if not path.exists():
        raise SystemExit(
            "FATAL: %s not found. Run run126.py first (real data only); "
            "no md is written without the result JSON." % path
        )
    report = json.loads(path.read_text(encoding="utf-8"))
    validate(report)
    return report


def validate(report):
    """Check the keys this readout relies on; fail loudly otherwise."""
    if report.get("batch") != "B126":
        raise SystemExit("FATAL: JSON batch is %r, expected 'B126'." % report.get("batch"))
    cons = report.get("consistency_matern32_vs_predict_gp_causal", {})
    if cons.get("ok") is not True:
        raise SystemExit("FATAL: matern32 arm did not reproduce predict_gp_causal; no readout.")
    per_target = report.get("per_target", {})
    for name in TARGETS:
        if name not in per_target:
            raise SystemExit("FATAL: per_target lacks %s." % name)
        pt = per_target[name]
        for a in (BASE,) + VARIANTS:
            if a not in pt.get("rmse", {}):
                raise SystemExit("FATAL: %s rmse lacks arm %s." % (name, a))
        for key in ALL_CONTRASTS:
            res = pt.get("contrasts", {}).get(key)
            if res is None:
                raise SystemExit("FATAL: %s lacks contrast %s." % (name, key))
            if "skill_point" not in res or len(res.get("skill_ci95", ())) != 2:
                raise SystemExit("FATAL: %s %s lacks skill_point/skill_ci95." % (name, key))


def classify(res):
    """Reading of one contrast (registration section 4): lower CI bound > 0 ->
    the variant has lower error; upper bound < 0 -> the baseline has lower
    error; otherwise the interval includes zero."""
    lo, hi = res["skill_ci95"]
    if lo > 0.0:
        return "variant_lower_error"
    if hi < 0.0:
        return "baseline_lower_error"
    return "includes_zero"


def judge(report):
    """Mechanical judgement per PREREGISTRATION_B126.md section 4/6 and
    ADDENDUM1. Returns a plain dict (no formatting)."""
    out = {"targets": {}, "any_excludes_zero": False, "max_abs_point_vs_matern32": 0.0}
    for name in TARGETS:
        contrasts = report["per_target"][name]["contrasts"]
        arms = {}
        n_excl = 0
        for v in VARIANTS:
            res = contrasts["%s_vs_%s" % (v, BASE)]
            reading = classify(res)
            excl = reading != "includes_zero"
            n_excl += int(excl)
            arms[v] = {"reading": reading, "excludes_zero": excl,
                       "skill_point": res["skill_point"], "skill_ci95": list(res["skill_ci95"])}
            out["max_abs_point_vs_matern32"] = max(out["max_abs_point_vs_matern32"],
                                                   abs(res["skill_point"]))
        status = "SUPPORTED" if n_excl == len(VARIANTS) else ("PARTIAL" if n_excl else "NOT SUPPORTED")
        out["targets"][name] = {"statement": STATEMENT[name], "status": status, "arms": arms}
        out["any_excludes_zero"] = out["any_excludes_zero"] or n_excl > 0
    out["branch"] = "POSITIVE" if out["any_excludes_zero"] else "NEGATIVE"
    return out


_READING_TEXT = {
    "variant_lower_error": "interval excludes 0; variant has lower error",
    "baseline_lower_error": "interval excludes 0; matern32 has lower error",
    "includes_zero": "interval includes 0",
}


def render_judgement(report):
    j = judge(report)
    lines = ["## Judgement (PREREGISTRATION_B126.md section 4, ADDENDUM1)", ""]
    lines.append("Split: %s (%s)" % (report["split"], report["note"]))
    lines.append("")
    lines.append("| statement | target | variant vs matern32 | skill | CI95 low | CI95 high | reading |")
    lines.append("|---|---|---|---|---|---|---|")
    for name in TARGETS:
        tj = j["targets"][name]
        for v in VARIANTS:
            a = tj["arms"][v]
            lines.append("| %s | %s | %s | %+.4f | %+.4f | %+.4f | %s |"
                         % (tj["statement"], name, v, a["skill_point"], a["skill_ci95"][0],
                            a["skill_ci95"][1], _READING_TEXT[a["reading"]]))
    lines.append("")
    for name in TARGETS:
        tj = j["targets"][name]
        lines.append("- %s (%s): %s" % (tj["statement"], name, tj["status"]))
    lines.append("")
    lines.append("Section 6 branch: %s. Largest |skill point| among the four vs-matern32 "
                 "contrasts: %.4f." % (j["branch"], j["max_abs_point_vs_matern32"]))
    if j["branch"] == "NEGATIVE":
        lines.append("Measurement that would overturn the negative reading: on the same "
                     "population and the same paired bootstrap, a matern52 or sum-arm "
                     "skill-vs-matern32 interval that excludes 0 (for example with a longer "
                     "neighbor set or a wider signal-variance grid).")
    lines.append("")
    lines.append("Generated by report126.py from docs/paper/b126_kernel.json; do not hand-edit.")
    lines.append("")
    return "\n".join(lines)


def render(report):
    # The runner's own tables, reused byte-for-byte (imported lazily: run126
    # pulls in evaluate/torch, which the judgement logic above does not need).
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run126
    return run126._render_md(report) + "\n" + render_judgement(report)


def main():
    report = load_report()
    MD_PATH.write_text(render(report), encoding="utf-8")
    j = judge(report)
    for name in TARGETS:
        print("[b126 report] %s %s: %s" % (STATEMENT[name], name, j["targets"][name]["status"]))
    print("[b126 report] section 6 branch: %s" % j["branch"])
    print("[b126 report] md saved to %s" % MD_PATH)


if __name__ == "__main__":
    main()
