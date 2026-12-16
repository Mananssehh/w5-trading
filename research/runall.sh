set -x
export YEARS=2024,2025,2026
python wf_eval.py ins > r_ship_cur.log 2>&1
python wf_eval.py ins - 0.15 > r_ship_015.log 2>&1
python wf_eval.py ins - 0 > r_ship_0.log 2>&1
python retrain2.py 2021 > r_train21.log 2>&1
python retrain2.py 2023 > r_train23.log 2>&1
YEARS=2022,2023 DIRM=wf2/dir_2021.joblib TREEM=wf2/tree_2021.joblib python wf_eval.py oos21 - 0.15 > r_wf21_015.log 2>&1
DIRM=wf2/dir_2023.joblib TREEM=wf2/tree_2023.joblib python wf_eval.py oos23 - 0.15 > r_wf23_015.log 2>&1
DIRM=wf2/dir_2023.joblib TREEM=wf2/tree_2023.joblib python wf_eval.py oos23 > r_wf23_cur.log 2>&1
TRAIN_END=2021 DIRM=wf2/dir_2021.joblib TREEM=wf2/tree_2021.joblib python edge_test.py 2022,2023 > r_edge21.log 2>&1
TRAIN_END=2023 DIRM=wf2/dir_2023.joblib TREEM=wf2/tree_2023.joblib python edge_test.py 2024,2025,2026 > r_edge23.log 2>&1
TRAIN_END=2023 DIRM=direction_shipped.joblib TREEM=number_tree_shipped.joblib python edge_test.py 2024,2025,2026 > r_edge_ship.log 2>&1
echo ALLDONE > done.flag
