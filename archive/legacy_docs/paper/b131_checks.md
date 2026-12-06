# B131 independent checks

{
  "all_pass": true,
  "result_sha256": "3ca5e66020cc8266b22adab54460adb67d8a32bd57562a7459a31efe70f0687c",
  "sources": {
    "ces_prediction/experiments/b131_residual_gate/audit131.py": "ee4c3abe88288216bf2476dff411784880ff9d5a96befcc8f7277f1bc682e8cd",
    "ces_prediction/experiments/b131_residual_gate/common131.py": "c533fe3e70903476dacc54681ba98c00d7df40a59b32afe7efda25f06b7172f4",
    "ces_prediction/experiments/b131_residual_gate/gp131.py": "091f59ec34e6badb6ecacaff43e74fb994eb380e933453421e1c0d2a46f4d919",
    "ces_prediction/experiments/b131_residual_gate/run131.py": "89fdd3c19e3f7577cc37fd5623a9b4a62406f571742960f1194aa2782d35f3dd",
    "ces_prediction/experiments/b131_residual_gate/variance131.py": "d1dbf13ea4694ff1cdef7c60428c9fd4710f2f6d4d5539be1394a83269623e6c",
    "ces_prediction/experiments/PREREGISTRATION_B131.md": "e881b47ad30e669864eeaea4f2186645944ac16e6a5fe4618e542650c62ed142",
    "ces_prediction/experiments/b75_availability/stage_fits.py": "9b195d1d993ebee50e69c2ac7241cebf6f372c24c9d725f90b51b33605022548",
    "ces_prediction/experiments/b75_availability/common75.py": "935841cbe84a45c37571e0d0f2cb12074640265774cf036c1dba1ef71400ae85",
    "ces_prediction/experiments/b73_targets/stage_trees.py": "091d308664902edbdc6b6fda322324d97a4b3a154bb9870c66bb2e2ff6ca02b3",
    "ces_prediction/experiments/b73_targets/common.py": "5d63e579b1f24c560ba97b73bd76345ac8eae04a5b706a4670326d4ccc87555a",
    "ces_prediction/baselines_interpolation.py": "cb928fb197e565097ac8b7b90951ab9747df2e18b4a80af8893c27db8e1ef6a3",
    "ces_prediction/experiments/b129_gp_anatomy/common129.py": "ad1d28f76c2918cd87f47242fbfa99f35627c6f4281ee0f197d990cfa1d0def6",
    "ces_prediction/experiments/b129_gp_anatomy/gpw129.py": "69c471575e749be65f0f2f380e1a53055a2cc1bc847ebc011959335dc76a8114"
  },
  "GP": {
    "D10": {
      "rows_mean_replayed": 163220,
      "independent_scalar_GP_samples": 512,
      "max_variance_difference_eV2": 1.7917045624926686e-10
    },
    "D50": {
      "rows_mean_replayed": 163220,
      "independent_scalar_GP_samples": 512,
      "max_variance_difference_eV2": 7.8580342233181e-10
    },
    "D100": {
      "rows_mean_replayed": 163220,
      "independent_scalar_GP_samples": 512,
      "max_variance_difference_eV2": 8.731149137020111e-11
    },
    "D300": {
      "rows_mean_replayed": 163220,
      "independent_scalar_GP_samples": 512,
      "max_variance_difference_eV2": 0.0
    },
    "D650": {
      "rows_mean_replayed": 163220,
      "independent_scalar_GP_samples": 512,
      "max_variance_difference_eV2": 0.0
    },
    "D1000": {
      "rows_mean_replayed": 163220,
      "independent_scalar_GP_samples": 512,
      "max_variance_difference_eV2": 2.2737367544323206e-13
    },
    "S": {
      "rows_mean_replayed": 150259,
      "independent_scalar_GP_samples": 512,
      "max_variance_difference_eV2": 1.8189894035458565e-10
    }
  },
  "independent_tree_max_difference_eV": 0.0,
  "independent_intervals": 680,
  "scope": "All saved gate training equations and VAL predictions/MSE; independent numeric HGB node traversal all VAL and128 real OOF samples per fold/rule/regime. Scalar original GP and variance512 samples per rule; producer mean replay all required rows. Existing fast-feature builder reused, not independently reimplemented."
}
