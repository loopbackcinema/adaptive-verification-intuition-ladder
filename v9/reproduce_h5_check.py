"""Compare a fresh H5 run with the archived results.
Usage:  python run_real_data_study.py results_h5_rerun
        python reproduce_h5_check.py results_h5/h5_real_data.csv results_h5_rerun/h5_real_data.csv
"""
import sys
import pandas as pd

a = pd.read_csv(sys.argv[1]).sort_values(["dataset", "seed"]).reset_index(drop=True)
b = pd.read_csv(sys.argv[2]).sort_values(["dataset", "seed"]).reset_index(drop=True)
assert len(a) == len(b), f"row count differs: {len(a)} vs {len(b)}"
for col in ["delta_auc", "gain_vs_B3_pp", "fast_error_rate"]:
    diff = (a[col] - b[col]).abs().max()
    print(f"{col:16s} max abs difference = {diff:.6g}")
print("Identical" if (a.round(10) == b.round(10)).all().all() else "Not bit-identical: compare the differences above")
