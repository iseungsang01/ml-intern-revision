# B130 independent checks

{
  "all_pass": true,
  "producer_json_sha256": "89b991ed1581ad7ccf0484b182e6d9f1836b91893bd2440eb1fcbc7144a42486",
  "sources": {
    "ces_prediction/experiments/b130_activity_clock/model130.py": "d03c62b4eb168b824074e65679daf734b4ecb24ba1f428c6bbd5a135416a3df2",
    "ces_prediction/experiments/b130_activity_clock/run130.py": "275a69cd40d19508c1917c20b2a4461eddf8602699485ecfc0ad55d55aa81a01",
    "ces_prediction/experiments/b130_activity_clock/verify130.py": "86589ea0b49fffc2c11693e7e8211eab4af74b0debd63d22c580b7688b19ec35",
    "ces_prediction/experiments/PREREGISTRATION_B130.md": "a2aac99825b55f2b40de21b0acb444dc6ea828c4fcdc08ee629e4b1d17ae5d9e",
    "ces_prediction/experiments/b129_gp_anatomy/common129.py": "ad1d28f76c2918cd87f47242fbfa99f35627c6f4281ee0f197d990cfa1d0def6",
    "ces_prediction/experiments/b129_gp_anatomy/anatomy129.py": "f7e2ca193d6c2062a722c8b911087670774b85238f3214b23edc8d791464aa87",
    "ces_prediction/experiments/b129_gp_anatomy/gpw129.py": "69c471575e749be65f0f2f380e1a53055a2cc1bc847ebc011959335dc76a8114",
    "ces_prediction/experiments/b75_availability/common75.py": "935841cbe84a45c37571e0d0f2cb12074640265774cf036c1dba1ef71400ae85",
    "ces_prediction/experiments/b73_targets/common.py": "5d63e579b1f24c560ba97b73bd76345ac8eae04a5b706a4670326d4ccc87555a",
    "ces_prediction/baselines_interpolation.py": "cb928fb197e565097ac8b7b90951ab9747df2e18b4a80af8893c27db8e1ef6a3"
  },
  "checks": [
    {
      "unit": "V1_r2_k0",
      "rule": "D10",
      "rows": 23214,
      "PASS": true
    },
    {
      "unit": "V1_r2_k0",
      "rule": "D50",
      "rows": 23214,
      "PASS": true
    },
    {
      "unit": "V1_r2_k0",
      "rule": "D100",
      "rows": 23214,
      "PASS": true
    },
    {
      "unit": "V1_r2_k0",
      "rule": "D300",
      "rows": 23214,
      "PASS": true
    },
    {
      "unit": "V1_r2_k0",
      "rule": "D650",
      "rows": 23214,
      "PASS": true
    },
    {
      "unit": "V1_r2_k0",
      "rule": "D1000",
      "rows": 23214,
      "PASS": true
    },
    {
      "unit": "V1_r2_k0",
      "rule": "S",
      "rows": 21378,
      "PASS": true
    },
    {
      "unit": "V2_s1_k0",
      "rule": "D10",
      "rows": 19880,
      "PASS": true
    },
    {
      "unit": "V2_s1_k0",
      "rule": "D50",
      "rows": 19880,
      "PASS": true
    },
    {
      "unit": "V2_s1_k0",
      "rule": "D100",
      "rows": 19880,
      "PASS": true
    },
    {
      "unit": "V2_s1_k0",
      "rule": "D300",
      "rows": 19880,
      "PASS": true
    },
    {
      "unit": "V2_s1_k0",
      "rule": "D650",
      "rows": 19880,
      "PASS": true
    },
    {
      "unit": "V2_s1_k0",
      "rule": "D1000",
      "rows": 19880,
      "PASS": true
    },
    {
      "unit": "V2_s1_k0",
      "rule": "S",
      "rows": 18270,
      "PASS": true
    },
    {
      "unit": "V3_q3",
      "rule": "D10",
      "rows": 23366,
      "PASS": true
    },
    {
      "unit": "V3_q3",
      "rule": "D50",
      "rows": 23366,
      "PASS": true
    },
    {
      "unit": "V3_q3",
      "rule": "D100",
      "rows": 23366,
      "PASS": true
    },
    {
      "unit": "V3_q3",
      "rule": "D300",
      "rows": 23366,
      "PASS": true
    },
    {
      "unit": "V3_q3",
      "rule": "D650",
      "rows": 23366,
      "PASS": true
    },
    {
      "unit": "V3_q3",
      "rule": "D1000",
      "rows": 23366,
      "PASS": true
    },
    {
      "unit": "V3_q3",
      "rule": "S",
      "rows": 22333,
      "PASS": true
    },
    {
      "unit": "V4a",
      "rule": "D10",
      "rows": 22645,
      "PASS": true
    },
    {
      "unit": "V4a",
      "rule": "D50",
      "rows": 22645,
      "PASS": true
    },
    {
      "unit": "V4a",
      "rule": "D100",
      "rows": 22645,
      "PASS": true
    },
    {
      "unit": "V4a",
      "rule": "D300",
      "rows": 22645,
      "PASS": true
    },
    {
      "unit": "V4a",
      "rule": "D650",
      "rows": 22645,
      "PASS": true
    },
    {
      "unit": "V4a",
      "rule": "D1000",
      "rows": 22645,
      "PASS": true
    },
    {
      "unit": "V4a",
      "rule": "S",
      "rows": 21290,
      "PASS": true
    }
  ],
  "max_independent_prediction_difference_eV": 1.9826984498649836e-10,
  "max_clock_difference_seconds": 6.679101716144942e-13,
  "scope": "All VAL prediction rows, clock, TRAIN normalization, saved references and MSE points. Bootstrap intervals/gates and B129 neighbour/parameter choice NOT independently recomputed.",
  "registered_verification_adapter": {
    "sources": {
      "ces_prediction/experiments/b130_check_fix/verify_fix130.py": "4c37ac295487886124f93cc0358d9b7f27805d1e11596df45b49fca1daf1c620",
      "ces_prediction/experiments/PREREGISTRATION_B130_ADDENDUM1.md": "f462d6c29fd08e2ef75cec02921af20df73bf3b4d66aaca353b26a6d01c32e06"
    },
    "original_verifier_sha256": "86589ea0b49fffc2c11693e7e8211eab4af74b0debd63d22c580b7688b19ec35",
    "substitutions": 3,
    "arithmetic_or_tolerances_changed": false,
    "producer_unchanged": true
  }
}
