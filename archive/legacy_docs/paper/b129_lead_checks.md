# B129 lead checks (independent recomputation)

Written by lead_checks/verify129.py. Relative tolerance 1e-06; counts exact.

Scope: independent of anatomy129/gpw129 are the weight arithmetic (numpy.linalg.solve, inline Matern-3/2), the decomposition, the row selections and points of C1-C3, the points of C4, of C5/C6 on every judged rule (D10, D300; over GP and over TX) and of every fixed grid point (over GP and over TX), and the shot-cluster interval of C4 (own per-cluster sums, same registered rng name). Taken from the caches data/.b129/weights_{rule}.npz of those rules and therefore NOT checked independently here: the neighbour rows (nbr), the case and the LML selection of (ls, noise); the replay gates of anatomy129 check them against the stored G, H and age. Intervals other than C4, the strata and the rules other than D10, D300 are not recomputed; on D300 only the C5/C6 points are. LSTM table (V1_r2_k0 only): on every rule the row count, MSE and skill points over TX and over GP of each stored LSTM, and on D10 the points of the signed means on the C1 and C3 rows, with the anonymous row codes mapped through row_codes and an own sort (anatomy129 uses row_inverse); the LSTM intervals and strata are not recomputed.

| check | json | recomputed | abs diff | result |
|---|---|---|---|---|
| K CES_TI matern52_vs_matern32 full-population skill vs b126_kernel.json | -0.01270040706 | -0.01270040706 | 4.441e-16 | PASS |
| K CES_TI matern52_vs_matern32 bin (0,15] rows | 37680 | 37680 | 0 | PASS |
| K CES_TI matern52_vs_matern32 bin (0,15] skill | -0.01154124801 | -0.01154124801 | 4.441e-16 | PASS |
| K CES_TI matern52_vs_matern32 bin (15,25] rows | 475 | 475 | 0 | PASS |
| K CES_TI matern52_vs_matern32 bin (15,25] skill | -0.0006426277132 | -0.0006426277132 | 0.000e+00 | PASS |
| K CES_TI matern52_vs_matern32 statement D point | 0.0108986203 | 0.0108986203 | 4.441e-16 | PASS |
| K CES_TI matern32_plus_matern52_vs_matern32 full-population skill vs b126_kernel.json | -0.03288632778 | -0.03288632778 | 8.882e-16 | PASS |
| K CES_TI matern32_plus_matern52_vs_matern32 bin (0,15] rows | 37680 | 37680 | 0 | PASS |
| K CES_TI matern32_plus_matern52_vs_matern32 bin (0,15] skill | -0.03041213835 | -0.03041213835 | 6.661e-16 | PASS |
| K CES_TI matern32_plus_matern52_vs_matern32 bin (15,25] rows | 475 | 475 | 0 | PASS |
| K CES_TI matern32_plus_matern52_vs_matern32 bin (15,25] skill | -0.05097799438 | -0.05097799438 | 2.220e-16 | PASS |
| K CES_TI matern32_plus_matern52_vs_matern32 statement D point | -0.02056585603 | -0.02056585603 | 8.882e-16 | PASS |
| K CES_VT matern52_vs_matern32 full-population skill vs b126_kernel.json | -0.05842388159 | -0.05842388159 | 4.441e-16 | PASS |
| K CES_VT matern52_vs_matern32 bin (0,15] rows | 12115 | 12115 | 0 | PASS |
| K CES_VT matern52_vs_matern32 bin (0,15] skill | -0.05420622121 | -0.05420622121 | 2.220e-16 | PASS |
| K CES_VT matern32_plus_matern52_vs_matern32 full-population skill vs b126_kernel.json | -0.09125056503 | -0.09125056503 | 4.441e-16 | PASS |
| K CES_VT matern32_plus_matern52_vs_matern32 bin (0,15] rows | 12115 | 12115 | 0 | PASS |
| K CES_VT matern32_plus_matern52_vs_matern32 bin (0,15] skill | -0.0929971918 | -0.0929971918 | 4.441e-16 | PASS |
| A V1_r2_k0 D10 cached vs recomputed max |R_c| diff (eV) | - | 3.823e-11 | - | INFO |
| A V1_r2_k0 D10 C5 point (skill over GP) | -0.4760903405 | -0.4760903405 | 4.441e-16 | PASS |
| A V1_r2_k0 D10 C5 point (skill over TX) | -0.8365443962 | -0.8365443962 | 0.000e+00 | PASS |
| A V1_r2_k0 D10 C6 point (skill over GP) | -0.003046826867 | -0.003046826867 | 4.441e-16 | PASS |
| A V1_r2_k0 D10 C6 point (skill over TX) | -0.2479859656 | -0.2479859656 | 0.000e+00 | PASS |
| A V1_r2_k0 C1 rows | 11499 | 11499 | 0 | PASS |
| A V1_r2_k0 C1 point | 16.97932047 | 16.97932047 | 3.553e-15 | PASS |
| A V1_r2_k0 C2 rows | 11499 | 11499 | 0 | PASS |
| A V1_r2_k0 C2 point | -6.117930186 | -6.117930186 | 2.665e-15 | PASS |
| A V1_r2_k0 C3 rows | 805 | 805 | 0 | PASS |
| A V1_r2_k0 C3 point | 62.87118407 | 62.87118407 | 7.105e-15 | PASS |
| L D10 C1 rows | 11499 | 11499 | 0 | PASS |
| L D10 C1 rows TX e point | 10.86139029 | 10.86139029 | 0.000e+00 | PASS |
| L D10 C1 rows B119_anchor_lstm e point | 4.812836743 | 4.812836743 | 8.882e-16 | PASS |
| L D10 C1 rows B119_anchor_lstm minus GP point | -12.16648373 | -12.16648373 | 7.105e-15 | PASS |
| L D10 C1 rows B117_direct_lstm e point | 15.88833263 | 15.88833263 | 0.000e+00 | PASS |
| L D10 C1 rows B117_direct_lstm minus GP point | -1.090987838 | -1.090987838 | 4.219e-15 | PASS |
| L D10 C3 rows | 805 | 805 | 0 | PASS |
| L D10 C3 rows TX e point | -3.565203754 | -3.565203754 | 4.441e-15 | PASS |
| L D10 C3 rows TX minus GP point | -66.43638782 | -66.43638782 | 0.000e+00 | PASS |
| L D10 C3 rows B119_anchor_lstm e point | -70.85712396 | -70.85712396 | 1.421e-14 | PASS |
| L D10 C3 rows B119_anchor_lstm minus GP point | -133.728308 | -133.728308 | 2.842e-14 | PASS |
| L D10 C3 rows B117_direct_lstm e point | -80.46821014 | -80.46821014 | 2.842e-14 | PASS |
| L D10 C3 rows B117_direct_lstm minus GP point | -143.3393942 | -143.3393942 | 0.000e+00 | PASS |
| A V1_r2_k0 C4 point | -0.2592366347 | -0.2592366347 | 3.608e-15 | PASS |
| A V1_r2_k0 C4 cluster interval lower | -0.3098629612 | -0.3098629612 | 3.442e-15 | PASS |
| A V1_r2_k0 C4 cluster interval upper | -0.213177296 | -0.213177296 | 4.302e-15 | PASS |
| A V1_r2_k0 fixed grid ls=0.005 noise=0.0001 skill over GP | -0.1952149792 | -0.1952149792 | 6.661e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.005 noise=0.0001 skill over TX | -0.4870806427 | -0.4870806427 | 4.441e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.005 noise=0.001 skill over GP | -0.1952852053 | -0.1952852053 | 4.441e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.005 noise=0.001 skill over TX | -0.4871680177 | -0.4871680177 | 0.000e+00 | PASS |
| A V1_r2_k0 fixed grid ls=0.005 noise=0.01 skill over GP | -0.1959828309 | -0.1959828309 | 4.441e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.005 noise=0.01 skill over TX | -0.4880360001 | -0.4880360001 | 0.000e+00 | PASS |
| A V1_r2_k0 fixed grid ls=0.005 noise=0.1 skill over GP | -0.2025192453 | -0.2025192453 | 4.441e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.005 noise=0.1 skill over TX | -0.4961685749 | -0.4961685749 | 2.220e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.01 noise=0.0001 skill over GP | -0.1320556725 | -0.1320556725 | 0.000e+00 | PASS |
| A V1_r2_k0 fixed grid ls=0.01 noise=0.0001 skill over TX | -0.4084981416 | -0.4084981416 | 4.441e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.01 noise=0.001 skill over GP | -0.1317621446 | -0.1317621446 | 4.441e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.01 noise=0.001 skill over TX | -0.4081329356 | -0.4081329356 | 0.000e+00 | PASS |
| A V1_r2_k0 fixed grid ls=0.01 noise=0.01 skill over GP | -0.1289577094 | -0.1289577094 | 4.441e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.01 noise=0.01 skill over TX | -0.404643671 | -0.404643671 | 0.000e+00 | PASS |
| A V1_r2_k0 fixed grid ls=0.01 noise=0.1 skill over GP | -0.1106090908 | -0.1106090908 | 2.220e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.01 noise=0.1 skill over TX | -0.3818144093 | -0.3818144093 | 0.000e+00 | PASS |
| A V1_r2_k0 fixed grid ls=0.02 noise=0.0001 skill over GP | -0.5584229759 | -0.5584229759 | 1.998e-15 | PASS |
| A V1_r2_k0 fixed grid ls=0.02 noise=0.0001 skill over TX | -0.9389822592 | -0.9389822592 | 1.776e-15 | PASS |
| A V1_r2_k0 fixed grid ls=0.02 noise=0.001 skill over GP | -0.5509131799 | -0.5509131799 | 1.110e-15 | PASS |
| A V1_r2_k0 fixed grid ls=0.02 noise=0.001 skill over TX | -0.9296386076 | -0.9296386076 | 8.882e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.02 noise=0.01 skill over GP | -0.4857430598 | -0.4857430598 | 1.998e-15 | PASS |
| A V1_r2_k0 fixed grid ls=0.02 noise=0.01 skill over TX | -0.8485542624 | -0.8485542624 | 1.776e-15 | PASS |
| A V1_r2_k0 fixed grid ls=0.02 noise=0.1 skill over GP | -0.2156352758 | -0.2156352758 | 2.220e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.02 noise=0.1 skill over TX | -0.5124874761 | -0.5124874761 | 4.441e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.04 noise=0.0001 skill over GP | -1.52563851 | -1.52563851 | 1.599e-14 | PASS |
| A V1_r2_k0 fixed grid ls=0.04 noise=0.0001 skill over TX | -2.142387105 | -2.142387105 | 1.821e-14 | PASS |
| A V1_r2_k0 fixed grid ls=0.04 noise=0.001 skill over GP | -1.425261608 | -1.425261608 | 8.882e-15 | PASS |
| A V1_r2_k0 fixed grid ls=0.04 noise=0.001 skill over TX | -2.017498654 | -2.017498654 | 1.021e-14 | PASS |
| A V1_r2_k0 fixed grid ls=0.04 noise=0.01 skill over GP | -0.9116550679 | -0.9116550679 | 2.887e-15 | PASS |
| A V1_r2_k0 fixed grid ls=0.04 noise=0.01 skill over TX | -1.378471904 | -1.378471904 | 3.109e-15 | PASS |
| A V1_r2_k0 fixed grid ls=0.04 noise=0.1 skill over GP | -0.230157576 | -0.230157576 | 4.441e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.04 noise=0.1 skill over TX | -0.5305560511 | -0.5305560511 | 1.332e-15 | PASS |
| A V1_r2_k0 fixed grid ls=0.08 noise=0.0001 skill over GP | -2.667800357 | -2.667800357 | 2.549e-13 | PASS |
| A V1_r2_k0 fixed grid ls=0.08 noise=0.0001 skill over TX | -3.5634593 | -3.5634593 | 3.153e-13 | PASS |
| A V1_r2_k0 fixed grid ls=0.08 noise=0.001 skill over GP | -1.945478731 | -1.945478731 | 1.235e-13 | PASS |
| A V1_r2_k0 fixed grid ls=0.08 noise=0.001 skill over TX | -2.664750259 | -2.664750259 | 1.523e-13 | PASS |
| A V1_r2_k0 fixed grid ls=0.08 noise=0.01 skill over GP | -0.7742515705 | -0.7742515705 | 5.551e-15 | PASS |
| A V1_r2_k0 fixed grid ls=0.08 noise=0.01 skill over TX | -1.207515143 | -1.207515143 | 6.217e-15 | PASS |
| A V1_r2_k0 fixed grid ls=0.08 noise=0.1 skill over GP | -0.1646203316 | -0.1646203316 | 2.220e-16 | PASS |
| A V1_r2_k0 fixed grid ls=0.08 noise=0.1 skill over TX | -0.4490149315 | -0.4490149315 | 2.220e-16 | PASS |
| A V2_s1_k0 D10 cached vs recomputed max |R_c| diff (eV) | - | 4.471e-11 | - | INFO |
| A V2_s1_k0 D10 C5 point (skill over GP) | -0.5685467005 | -0.5685467005 | 2.220e-16 | PASS |
| A V2_s1_k0 D10 C5 point (skill over TX) | -0.8793176625 | -0.8793176625 | 2.220e-16 | PASS |
| A V2_s1_k0 D10 C6 point (skill over GP) | -0.002607078207 | -0.002607078207 | 2.220e-16 | PASS |
| A V2_s1_k0 D10 C6 point (skill over TX) | -0.2012502975 | -0.2012502975 | 2.220e-16 | PASS |
| A V2_s1_k0 C1 rows | 9822 | 9822 | 0 | PASS |
| A V2_s1_k0 C1 point | 5.462729419 | 5.462729419 | 8.882e-16 | PASS |
| A V2_s1_k0 C2 rows | 9822 | 9822 | 0 | PASS |
| A V2_s1_k0 C2 point | -4.334974359 | -4.334974359 | 0.000e+00 | PASS |
| A V2_s1_k0 C3 rows | 621 | 621 | 0 | PASS |
| A V2_s1_k0 C3 point | 74.37369658 | 74.37369658 | 0.000e+00 | PASS |
| A V2_s1_k0 C4 point | -0.2751759861 | -0.2751759861 | 5.218e-15 | PASS |
| A V2_s1_k0 C4 cluster interval lower | -0.3328715724 | -0.3328715724 | 1.305e-14 | PASS |
| A V2_s1_k0 C4 cluster interval upper | -0.2155261137 | -0.2155261137 | 3.081e-15 | PASS |
| A V2_s1_k0 fixed grid ls=0.005 noise=0.0001 skill over GP | -0.1941784144 | -0.1941784144 | 2.220e-16 | PASS |
| A V2_s1_k0 fixed grid ls=0.005 noise=0.0001 skill over TX | -0.4307770279 | -0.4307770279 | 2.220e-16 | PASS |
| A V2_s1_k0 fixed grid ls=0.005 noise=0.001 skill over GP | -0.1942365226 | -0.1942365226 | 8.882e-16 | PASS |
| A V2_s1_k0 fixed grid ls=0.005 noise=0.001 skill over TX | -0.430846649 | -0.430846649 | 1.110e-15 | PASS |
| A V2_s1_k0 fixed grid ls=0.005 noise=0.01 skill over GP | -0.1948141485 | -0.1948141485 | 0.000e+00 | PASS |
| A V2_s1_k0 fixed grid ls=0.005 noise=0.01 skill over TX | -0.431538718 | -0.431538718 | 0.000e+00 | PASS |
| A V2_s1_k0 fixed grid ls=0.005 noise=0.1 skill over GP | -0.2002576403 | -0.2002576403 | 0.000e+00 | PASS |
| A V2_s1_k0 fixed grid ls=0.005 noise=0.1 skill over TX | -0.4380607108 | -0.4380607108 | 0.000e+00 | PASS |
| A V2_s1_k0 fixed grid ls=0.01 noise=0.0001 skill over GP | -0.1693650617 | -0.1693650617 | 2.220e-16 | PASS |
| A V2_s1_k0 fixed grid ls=0.01 noise=0.0001 skill over TX | -0.4010474879 | -0.4010474879 | 2.220e-16 | PASS |
| A V2_s1_k0 fixed grid ls=0.01 noise=0.001 skill over GP | -0.1690257483 | -0.1690257483 | 2.220e-16 | PASS |
| A V2_s1_k0 fixed grid ls=0.01 noise=0.001 skill over TX | -0.4006409474 | -0.4006409474 | 2.220e-16 | PASS |
| A V2_s1_k0 fixed grid ls=0.01 noise=0.01 skill over GP | -0.1657659947 | -0.1657659947 | 0.000e+00 | PASS |
| A V2_s1_k0 fixed grid ls=0.01 noise=0.01 skill over TX | -0.3967353496 | -0.3967353496 | 0.000e+00 | PASS |
| A V2_s1_k0 fixed grid ls=0.01 noise=0.1 skill over GP | -0.1431770876 | -0.1431770876 | 0.000e+00 | PASS |
| A V2_s1_k0 fixed grid ls=0.01 noise=0.1 skill over TX | -0.3696709772 | -0.3696709772 | 0.000e+00 | PASS |
| A V2_s1_k0 fixed grid ls=0.02 noise=0.0001 skill over GP | -0.6462076185 | -0.6462076185 | 1.554e-15 | PASS |
| A V2_s1_k0 fixed grid ls=0.02 noise=0.0001 skill over TX | -0.972365281 | -0.972365281 | 1.776e-15 | PASS |
| A V2_s1_k0 fixed grid ls=0.02 noise=0.001 skill over GP | -0.6387489891 | -0.6387489891 | 1.110e-15 | PASS |
| A V2_s1_k0 fixed grid ls=0.02 noise=0.001 skill over TX | -0.963428898 | -0.963428898 | 1.332e-15 | PASS |
| A V2_s1_k0 fixed grid ls=0.02 noise=0.01 skill over GP | -0.5736004139 | -0.5736004139 | 2.220e-16 | PASS |
| A V2_s1_k0 fixed grid ls=0.02 noise=0.01 skill over TX | -0.8853726514 | -0.8853726514 | 2.220e-16 | PASS |
| A V2_s1_k0 fixed grid ls=0.02 noise=0.1 skill over GP | -0.292273585 | -0.292273585 | 0.000e+00 | PASS |
| A V2_s1_k0 fixed grid ls=0.02 noise=0.1 skill over TX | -0.5483074698 | -0.5483074698 | 2.220e-16 | PASS |
| A V2_s1_k0 fixed grid ls=0.04 noise=0.0001 skill over GP | -1.706062669 | -1.706062669 | 1.732e-14 | PASS |
| A V2_s1_k0 fixed grid ls=0.04 noise=0.0001 skill over TX | -2.242205902 | -2.242205902 | 2.087e-14 | PASS |
| A V2_s1_k0 fixed grid ls=0.04 noise=0.001 skill over GP | -1.606777426 | -1.606777426 | 1.110e-14 | PASS |
| A V2_s1_k0 fixed grid ls=0.04 noise=0.001 skill over TX | -2.123249602 | -2.123249602 | 1.332e-14 | PASS |
| A V2_s1_k0 fixed grid ls=0.04 noise=0.01 skill over GP | -1.083516852 | -1.083516852 | 3.553e-15 | PASS |
| A V2_s1_k0 fixed grid ls=0.04 noise=0.01 skill over TX | -1.496317145 | -1.496317145 | 3.997e-15 | PASS |
| A V2_s1_k0 fixed grid ls=0.04 noise=0.1 skill over GP | -0.3333754077 | -0.3333754077 | 6.661e-16 | PASS |
| A V2_s1_k0 fixed grid ls=0.04 noise=0.1 skill over TX | -0.5975526605 | -0.5975526605 | 8.882e-16 | PASS |
| A V2_s1_k0 fixed grid ls=0.08 noise=0.0001 skill over GP | -2.962917669 | -2.962917669 | 2.358e-13 | PASS |
| A V2_s1_k0 fixed grid ls=0.08 noise=0.0001 skill over TX | -3.748077419 | -3.748077419 | 2.824e-13 | PASS |
| A V2_s1_k0 fixed grid ls=0.08 noise=0.001 skill over GP | -2.234735631 | -2.234735631 | 1.239e-13 | PASS |
| A V2_s1_k0 fixed grid ls=0.08 noise=0.001 skill over TX | -2.875623086 | -2.875623086 | 1.483e-13 | PASS |
| A V2_s1_k0 fixed grid ls=0.08 noise=0.01 skill over GP | -0.9585009357 | -0.9585009357 | 4.663e-15 | PASS |
| A V2_s1_k0 fixed grid ls=0.08 noise=0.01 skill over TX | -1.346532239 | -1.346532239 | 5.329e-15 | PASS |
| A V2_s1_k0 fixed grid ls=0.08 noise=0.1 skill over GP | -0.2450793042 | -0.2450793042 | 6.661e-16 | PASS |
| A V2_s1_k0 fixed grid ls=0.08 noise=0.1 skill over TX | -0.4917627425 | -0.4917627425 | 8.882e-16 | PASS |
| A V3_q3 D10 cached vs recomputed max |R_c| diff (eV) | - | 3.726e-11 | - | INFO |
| A V3_q3 D10 C5 point (skill over GP) | -0.4864332039 | -0.4864332039 | 1.332e-15 | PASS |
| A V3_q3 D10 C5 point (skill over TX) | -0.7243656321 | -0.7243656321 | 2.220e-16 | PASS |
| A V3_q3 D10 C6 point (skill over GP) | -0.004071628872 | -0.004071628872 | 3.553e-15 | PASS |
| A V3_q3 D10 C6 point (skill over TX) | -0.1647927431 | -0.1647927431 | 4.885e-15 | PASS |
| A V3_q3 C1 rows | 13684 | 13684 | 0 | PASS |
| A V3_q3 C1 point | - | 3.060765093 | - | SKIP (NOT READ in json) |
| A V3_q3 C2 rows | 13684 | 13684 | 0 | PASS |
| A V3_q3 C2 point | - | -9.497537986 | - | SKIP (NOT READ in json) |
| A V3_q3 C3 rows | 700 | 700 | 0 | PASS |
| A V3_q3 C3 point | - | 119.0669827 | - | SKIP (NOT READ in json) |
| A V3_q3 C4 point | -0.3417558638 | -0.3417558638 | 7.216e-15 | PASS |
| A V3_q3 C4 cluster interval lower | -0.4016235924 | -0.4016235924 | 6.217e-15 | PASS |
| A V3_q3 C4 cluster interval upper | -0.2186742488 | -0.2186742488 | 6.078e-15 | PASS |
| A V3_q3 fixed grid ls=0.005 noise=0.0001 skill over GP | -0.07133872009 | -0.07133872009 | 2.220e-15 | PASS |
| A V3_q3 fixed grid ls=0.005 noise=0.0001 skill over TX | -0.2428272354 | -0.2428272353 | 3.553e-15 | PASS |
| A V3_q3 fixed grid ls=0.005 noise=0.001 skill over GP | -0.07137577767 | -0.07137577767 | 2.442e-15 | PASS |
| A V3_q3 fixed grid ls=0.005 noise=0.001 skill over TX | -0.2428702247 | -0.2428702247 | 2.220e-15 | PASS |
| A V3_q3 fixed grid ls=0.005 noise=0.01 skill over GP | -0.07174467374 | -0.07174467374 | 6.661e-16 | PASS |
| A V3_q3 fixed grid ls=0.005 noise=0.01 skill over TX | -0.2432981697 | -0.2432981697 | 1.776e-15 | PASS |
| A V3_q3 fixed grid ls=0.005 noise=0.1 skill over GP | -0.07526437343 | -0.07526437343 | 2.220e-15 | PASS |
| A V3_q3 fixed grid ls=0.005 noise=0.1 skill over TX | -0.2473812656 | -0.2473812656 | 3.553e-15 | PASS |
| A V3_q3 fixed grid ls=0.01 noise=0.0001 skill over GP | -0.09054553471 | -0.09054553471 | 1.776e-15 | PASS |
| A V3_q3 fixed grid ls=0.01 noise=0.0001 skill over TX | -0.2651084727 | -0.2651084727 | 1.110e-15 | PASS |
| A V3_q3 fixed grid ls=0.01 noise=0.001 skill over GP | -0.09016512986 | -0.09016512986 | 0.000e+00 | PASS |
| A V3_q3 fixed grid ls=0.01 noise=0.001 skill over TX | -0.2646671767 | -0.2646671767 | 1.110e-15 | PASS |
| A V3_q3 fixed grid ls=0.01 noise=0.01 skill over GP | -0.08650056076 | -0.08650056076 | 4.441e-16 | PASS |
| A V3_q3 fixed grid ls=0.01 noise=0.01 skill over TX | -0.2604160223 | -0.2604160223 | 4.441e-16 | PASS |
| A V3_q3 fixed grid ls=0.01 noise=0.1 skill over GP | -0.06030519962 | -0.06030519962 | 2.220e-16 | PASS |
| A V3_q3 fixed grid ls=0.01 noise=0.1 skill over TX | -0.2300275862 | -0.2300275862 | 1.110e-15 | PASS |
| A V3_q3 fixed grid ls=0.02 noise=0.0001 skill over GP | -0.5715587587 | -0.5715587587 | 2.442e-15 | PASS |
| A V3_q3 fixed grid ls=0.02 noise=0.0001 skill over TX | -0.823117181 | -0.823117181 | 1.332e-15 | PASS |
| A V3_q3 fixed grid ls=0.02 noise=0.001 skill over GP | -0.5639363286 | -0.5639363286 | 2.665e-15 | PASS |
| A V3_q3 fixed grid ls=0.02 noise=0.001 skill over TX | -0.8142746333 | -0.8142746333 | 4.441e-15 | PASS |
| A V3_q3 fixed grid ls=0.02 noise=0.01 skill over GP | -0.4976772692 | -0.4976772692 | 4.219e-15 | PASS |
| A V3_q3 fixed grid ls=0.02 noise=0.01 skill over TX | -0.737409528 | -0.737409528 | 5.995e-15 | PASS |
| A V3_q3 fixed grid ls=0.02 noise=0.1 skill over GP | -0.2176338979 | -0.2176338979 | 1.554e-15 | PASS |
| A V3_q3 fixed grid ls=0.02 noise=0.1 skill over TX | -0.4125397903 | -0.4125397903 | 2.665e-15 | PASS |
| A V3_q3 fixed grid ls=0.04 noise=0.0001 skill over GP | -1.577234788 | -1.577234788 | 1.465e-14 | PASS |
| A V3_q3 fixed grid ls=0.04 noise=0.0001 skill over TX | -1.98977114 | -1.98977114 | 1.554e-14 | PASS |
| A V3_q3 fixed grid ls=0.04 noise=0.001 skill over GP | -1.476368325 | -1.476368325 | 1.288e-14 | PASS |
| A V3_q3 fixed grid ls=0.04 noise=0.001 skill over TX | -1.872759045 | -1.872759045 | 1.288e-14 | PASS |
| A V3_q3 fixed grid ls=0.04 noise=0.01 skill over GP | -0.9564796242 | -0.9564796242 | 4.663e-15 | PASS |
| A V3_q3 fixed grid ls=0.04 noise=0.01 skill over TX | -1.269652087 | -1.269652087 | 3.553e-15 | PASS |
| A V3_q3 fixed grid ls=0.04 noise=0.1 skill over GP | -0.2458714465 | -0.2458714465 | 3.775e-15 | PASS |
| A V3_q3 fixed grid ls=0.04 noise=0.1 skill over TX | -0.4452973055 | -0.4452973055 | 3.331e-15 | PASS |
| A V3_q3 fixed grid ls=0.08 noise=0.0001 skill over GP | -2.783227485 | -2.783227485 | 2.518e-13 | PASS |
| A V3_q3 fixed grid ls=0.08 noise=0.0001 skill over TX | -3.38880633 | -3.38880633 | 2.887e-13 | PASS |
| A V3_q3 fixed grid ls=0.08 noise=0.001 skill over GP | -2.048633777 | -2.048633777 | 1.132e-13 | PASS |
| A V3_q3 fixed grid ls=0.08 noise=0.001 skill over TX | -2.536626668 | -2.536626668 | 1.288e-13 | PASS |
| A V3_q3 fixed grid ls=0.08 noise=0.01 skill over GP | -0.815649313 | -0.815649313 | 4.441e-15 | PASS |
| A V3_q3 fixed grid ls=0.08 noise=0.01 skill over TX | -1.106279157 | -1.106279157 | 3.553e-15 | PASS |
| A V3_q3 fixed grid ls=0.08 noise=0.1 skill over GP | -0.1596426865 | -0.1596426865 | 4.441e-16 | PASS |
| A V3_q3 fixed grid ls=0.08 noise=0.1 skill over TX | -0.3452659621 | -0.3452659621 | 1.332e-15 | PASS |
| A V4a D10 cached vs recomputed max |R_c| diff (eV) | - | 3.280e-11 | - | INFO |
| A V4a D10 C5 point (skill over GP) | -0.5812835625 | -0.5812835625 | 2.442e-15 | PASS |
| A V4a D10 C5 point (skill over TX) | -0.9548923931 | -0.9548923931 | 5.329e-15 | PASS |
| A V4a D10 C6 point (skill over GP) | -0.004910549842 | -0.004910549842 | 2.887e-15 | PASS |
| A V4a D10 C6 point (skill over TX) | -0.2423401066 | -0.2423401066 | 1.998e-15 | PASS |
| A V4a C1 rows | 14859 | 14859 | 0 | PASS |
| A V4a C1 point | - | -3.298744615 | - | SKIP (NOT READ in json) |
| A V4a C2 rows | 14859 | 14859 | 0 | PASS |
| A V4a C2 point | - | -7.988395537 | - | SKIP (NOT READ in json) |
| A V4a C3 rows | 793 | 793 | 0 | PASS |
| A V4a C3 point | - | 160.3037079 | - | SKIP (NOT READ in json) |
| A V4a C4 point | -0.2788722442 | -0.2788722442 | 7.994e-15 | PASS |
| A V4a C4 cluster interval lower | -0.3434726765 | -0.3434726765 | 8.160e-15 | PASS |
| A V4a C4 cluster interval upper | -0.2030369832 | -0.2030369832 | 9.076e-15 | PASS |
| A V4a fixed grid ls=0.005 noise=0.0001 skill over GP | -0.02863892069 | -0.02863892069 | 1.998e-15 | PASS |
| A V4a fixed grid ls=0.005 noise=0.0001 skill over TX | -0.2716747641 | -0.2716747641 | 6.661e-16 | PASS |
| A V4a fixed grid ls=0.005 noise=0.001 skill over GP | -0.02865199571 | -0.02865199571 | 0.000e+00 | PASS |
| A V4a fixed grid ls=0.005 noise=0.001 skill over TX | -0.2716909284 | -0.2716909284 | 1.776e-15 | PASS |
| A V4a fixed grid ls=0.005 noise=0.01 skill over GP | -0.02878360011 | -0.02878360011 | 1.110e-15 | PASS |
| A V4a fixed grid ls=0.005 noise=0.01 skill over TX | -0.2718536268 | -0.2718536268 | 4.441e-16 | PASS |
| A V4a fixed grid ls=0.005 noise=0.1 skill over GP | -0.03015820348 | -0.03015820348 | 1.332e-15 | PASS |
| A V4a fixed grid ls=0.005 noise=0.1 skill over TX | -0.2735530069 | -0.2735530069 | 0.000e+00 | PASS |
| A V4a fixed grid ls=0.01 noise=0.0001 skill over GP | -0.1325272718 | -0.1325272718 | 2.665e-15 | PASS |
| A V4a fixed grid ls=0.01 noise=0.0001 skill over TX | -0.4001087478 | -0.4001087478 | 5.107e-15 | PASS |
| A V4a fixed grid ls=0.01 noise=0.001 skill over GP | -0.1319364254 | -0.1319364254 | 6.661e-16 | PASS |
| A V4a fixed grid ls=0.01 noise=0.001 skill over TX | -0.3993783025 | -0.3993783025 | 8.882e-16 | PASS |
| A V4a fixed grid ls=0.01 noise=0.01 skill over GP | -0.1262275096 | -0.1262275096 | 2.220e-16 | PASS |
| A V4a fixed grid ls=0.01 noise=0.01 skill over TX | -0.3923205449 | -0.3923205449 | 1.332e-15 | PASS |
| A V4a fixed grid ls=0.01 noise=0.1 skill over GP | -0.08412120392 | -0.08412120392 | 1.332e-15 | PASS |
| A V4a fixed grid ls=0.01 noise=0.1 skill over TX | -0.34026581 | -0.34026581 | 0.000e+00 | PASS |
| A V4a fixed grid ls=0.02 noise=0.0001 skill over GP | -0.7923341291 | -0.7923341291 | 1.332e-15 | PASS |
| A V4a fixed grid ls=0.02 noise=0.0001 skill over TX | -1.215807739 | -1.215807739 | 3.997e-15 | PASS |
| A V4a fixed grid ls=0.02 noise=0.001 skill over GP | -0.7818367673 | -0.7818367673 | 1.110e-15 | PASS |
| A V4a fixed grid ls=0.02 noise=0.001 skill over TX | -1.202830172 | -1.202830172 | 1.332e-15 | PASS |
| A V4a fixed grid ls=0.02 noise=0.01 skill over GP | -0.6908025277 | -0.6908025277 | 4.663e-15 | PASS |
| A V4a fixed grid ls=0.02 noise=0.01 skill over TX | -1.090287332 | -1.090287332 | 3.109e-15 | PASS |
| A V4a fixed grid ls=0.02 noise=0.1 skill over GP | -0.3104930152 | -0.3104930152 | 3.553e-15 | PASS |
| A V4a fixed grid ls=0.02 noise=0.1 skill over TX | -0.6201223408 | -0.6201223408 | 1.998e-15 | PASS |
| A V4a fixed grid ls=0.04 noise=0.0001 skill over GP | -2.024103652 | -2.024103652 | 2.354e-14 | PASS |
| A V4a fixed grid ls=0.04 noise=0.0001 skill over TX | -2.738606639 | -2.738606639 | 3.419e-14 | PASS |
| A V4a fixed grid ls=0.04 noise=0.001 skill over GP | -1.889168531 | -1.889168531 | 1.776e-14 | PASS |
| A V4a fixed grid ls=0.04 noise=0.001 skill over TX | -2.571790486 | -2.571790486 | 2.620e-14 | PASS |
| A V4a fixed grid ls=0.04 noise=0.01 skill over GP | -1.20626537 | -1.20626537 | 5.329e-15 | PASS |
| A V4a fixed grid ls=0.04 noise=0.01 skill over TX | -1.727538242 | -1.727538242 | 1.066e-14 | PASS |
| A V4a fixed grid ls=0.04 noise=0.1 skill over GP | -0.3182599715 | -0.3182599715 | 1.332e-15 | PASS |
| A V4a fixed grid ls=0.04 noise=0.1 skill over TX | -0.6297243907 | -0.6297243907 | 3.553e-15 | PASS |
| A V4a fixed grid ls=0.08 noise=0.0001 skill over GP | -3.304537383 | -3.304537383 | 3.588e-13 | PASS |
| A V4a fixed grid ls=0.08 noise=0.0001 skill over TX | -4.321567609 | -4.321567609 | 4.512e-13 | PASS |
| A V4a fixed grid ls=0.08 noise=0.001 skill over GP | -2.378997561 | -2.378997561 | 1.568e-13 | PASS |
| A V4a fixed grid ls=0.08 noise=0.001 skill over TX | -3.1773511 | -3.1773511 | 1.990e-13 | PASS |
| A V4a fixed grid ls=0.08 noise=0.01 skill over GP | -0.9243363793 | -0.9243363793 | 8.216e-15 | PASS |
| A V4a fixed grid ls=0.08 noise=0.01 skill over TX | -1.378998074 | -1.378998074 | 1.288e-14 | PASS |
| A V4a fixed grid ls=0.08 noise=0.1 skill over GP | -0.1952912498 | -0.1952912498 | 6.661e-16 | PASS |
| A V4a fixed grid ls=0.08 noise=0.1 skill over TX | -0.4777019298 | -0.4777019298 | 8.882e-16 | PASS |
| A V1_r2_k0 D300 cached vs recomputed max |R_c| diff (eV) | - | 1.592e-12 | - | INFO |
| A V1_r2_k0 D300 C5 point (skill over GP) | -0.444194637 | -0.444194637 | 1.088e-14 | PASS |
| A V1_r2_k0 D300 C5 point (skill over TX) | -1.527032487 | -1.527032487 | 1.643e-14 | PASS |
| A V1_r2_k0 D300 C6 point (skill over GP) | -0.002090287844 | -0.002090287844 | 1.332e-15 | PASS |
| A V1_r2_k0 D300 C6 point (skill over TX) | -0.7534442019 | -0.7534442019 | 8.882e-16 | PASS |
| A V2_s1_k0 D300 cached vs recomputed max |R_c| diff (eV) | - | 2.160e-12 | - | INFO |
| A V2_s1_k0 D300 C5 point (skill over GP) | -0.276741701 | -0.276741701 | 5.995e-15 | PASS |
| A V2_s1_k0 D300 C5 point (skill over TX) | -1.550954985 | -1.550954985 | 1.110e-14 | PASS |
| A V2_s1_k0 D300 C6 point (skill over GP) | 0.0184168237 | 0.0184168237 | 3.331e-16 | PASS |
| A V2_s1_k0 D300 C6 point (skill over TX) | -0.9612224581 | -0.9612224581 | 4.441e-16 | PASS |
| A V3_q3 D300 cached vs recomputed max |R_c| diff (eV) | - | 2.046e-12 | - | INFO |
| A V3_q3 D300 C5 point (skill over GP) | -0.3792684375 | -0.3792684375 | 7.994e-15 | PASS |
| A V3_q3 D300 C5 point (skill over TX) | -0.8541111708 | -0.8541111708 | 6.439e-15 | PASS |
| A V3_q3 D300 C6 point (skill over GP) | 0.019218265 | 0.019218265 | 4.441e-16 | PASS |
| A V3_q3 D300 C6 point (skill over TX) | -0.3184368768 | -0.3184368768 | 2.220e-15 | PASS |
| A V4a D300 cached vs recomputed max |R_c| diff (eV) | - | 1.251e-12 | - | INFO |
| A V4a D300 C5 point (skill over GP) | -0.6017919066 | -0.6017919066 | 1.044e-14 | PASS |
| A V4a D300 C5 point (skill over TX) | -0.7195146117 | -0.7195146117 | 1.021e-14 | PASS |
| A V4a D300 C6 point (skill over GP) | 0.003972081395 | 0.003972081395 | 1.110e-16 | PASS |
| A V4a D300 C6 point (skill over TX) | -0.06923037421 | -0.06923037421 | 4.441e-16 | PASS |
| L V1_r2_k0 D10 rows | 23214 | 23214 | 0 | PASS |
| L D10 B119_anchor_lstm MSE | 28190.76263 | 28190.76263 | 0.000e+00 | PASS |
| L D10 B119_anchor_lstm skill over TX point | -0.1341412183 | -0.1341412183 | 0.000e+00 | PASS |
| L D10 B119_anchor_lstm skill over GP point | 0.0884538917 | 0.0884538917 | 3.331e-16 | PASS |
| L D10 B117_direct_lstm MSE | 28285.54631 | 28285.54631 | 0.000e+00 | PASS |
| L D10 B117_direct_lstm skill over TX point | -0.137954456 | -0.137954456 | 2.220e-16 | PASS |
| L D10 B117_direct_lstm skill over GP point | 0.08538906877 | 0.08538906877 | 4.441e-16 | PASS |
| L V1_r2_k0 D50 rows | 23214 | 23214 | 0 | PASS |
| L D50 B119_anchor_lstm MSE | 33331.07134 | 33331.07134 | 0.000e+00 | PASS |
| L D50 B119_anchor_lstm skill over TX point | -0.07581043573 | -0.07581043573 | 6.661e-16 | PASS |
| L D50 B119_anchor_lstm skill over GP point | 0.234472525 | 0.234472525 | 4.441e-16 | PASS |
| L D50 B117_direct_lstm MSE | 32614.70678 | 32614.70678 | 0.000e+00 | PASS |
| L D50 B117_direct_lstm skill over TX point | -0.05268869278 | -0.05268869278 | 1.110e-15 | PASS |
| L D50 B117_direct_lstm skill over GP point | 0.2509255439 | 0.2509255439 | 7.772e-16 | PASS |
| L V1_r2_k0 D100 rows | 23214 | 23214 | 0 | PASS |
| L D100 B119_anchor_lstm MSE | 37135.08699 | 37135.08699 | 0.000e+00 | PASS |
| L D100 B119_anchor_lstm skill over TX point | -0.07521736286 | -0.07521736286 | 2.220e-16 | PASS |
| L D100 B119_anchor_lstm skill over GP point | 0.2808170409 | 0.2808170409 | 4.441e-16 | PASS |
| L D100 B117_direct_lstm MSE | 36319.58266 | 36319.58266 | 0.000e+00 | PASS |
| L D100 B117_direct_lstm skill over TX point | -0.05160507355 | -0.05160507355 | 6.661e-16 | PASS |
| L D100 B117_direct_lstm skill over GP point | 0.2966106439 | 0.2966106439 | 7.772e-16 | PASS |
| L V1_r2_k0 D300 rows | 23214 | 23214 | 0 | PASS |
| L D300 B119_anchor_lstm MSE | 44075.99673 | 44075.99673 | 0.000e+00 | PASS |
| L D300 B119_anchor_lstm skill over TX point | -0.07106334111 | -0.07106334111 | 2.220e-16 | PASS |
| L D300 B119_anchor_lstm skill over GP point | 0.387889178 | 0.387889178 | 7.772e-16 | PASS |
| L D300 B117_direct_lstm MSE | 43858.58176 | 43858.58176 | 0.000e+00 | PASS |
| L D300 B117_direct_lstm skill over TX point | -0.06578007544 | -0.06578007544 | 2.220e-16 | PASS |
| L D300 B117_direct_lstm skill over GP point | 0.3909085551 | 0.3909085551 | 5.551e-16 | PASS |
| L V1_r2_k0 D650 rows | 23214 | 23214 | 0 | PASS |
| L D650 B119_anchor_lstm MSE | 49964.00287 | 49964.00287 | 0.000e+00 | PASS |
| L D650 B119_anchor_lstm skill over TX point | -0.007218791534 | -0.007218791534 | 2.220e-16 | PASS |
| L D650 B119_anchor_lstm skill over GP point | 0.4704887951 | 0.4704887951 | 6.661e-16 | PASS |
| L D650 B117_direct_lstm MSE | 48890.78958 | 48890.78958 | 0.000e+00 | PASS |
| L D650 B117_direct_lstm skill over TX point | 0.01441599614 | 0.01441599614 | 9.992e-16 | PASS |
| L D650 B117_direct_lstm skill over GP point | 0.4818625528 | 0.4818625528 | 0.000e+00 | PASS |
| L V1_r2_k0 D1000 rows | 23214 | 23214 | 0 | PASS |
| L D1000 B119_anchor_lstm MSE | 54267.66277 | 54267.66277 | 0.000e+00 | PASS |
| L D1000 B119_anchor_lstm skill over TX point | -0.06164333542 | -0.06164333542 | 8.882e-16 | PASS |
| L D1000 B119_anchor_lstm skill over GP point | 0.4970835616 | 0.4970835616 | 7.772e-16 | PASS |
| L D1000 B117_direct_lstm MSE | 54315.76796 | 54315.76796 | 0.000e+00 | PASS |
| L D1000 B117_direct_lstm skill over TX point | -0.06258442176 | -0.06258442176 | 4.441e-16 | PASS |
| L D1000 B117_direct_lstm skill over GP point | 0.4966377548 | 0.4966377548 | 5.551e-16 | PASS |
| L V1_r2_k0 S rows | 21378 | 21378 | 0 | PASS |
| L S B119_anchor_lstm MSE | 46053.07276 | 46053.07276 | 0.000e+00 | PASS |
| L S B119_anchor_lstm skill over TX point | -0.1042659254 | -0.1042659254 | 2.220e-16 | PASS |
| L S B119_anchor_lstm skill over GP point | 0.2713200423 | 0.2713200423 | 0.000e+00 | PASS |
| L S B117_direct_lstm MSE | 43100.02571 | 43100.02571 | 0.000e+00 | PASS |
| L S B117_direct_lstm skill over TX point | -0.03345742026 | -0.03345742026 | 6.661e-16 | PASS |
| L S B117_direct_lstm skill over GP point | 0.3180449637 | 0.3180449637 | 1.110e-16 | PASS |

Overall: PASS
