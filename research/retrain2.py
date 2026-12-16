"""Train the entry model and the trade-number tree on years <= UNTIL only."""
import os, sys, joblib
import direction, fit_number
until = int(sys.argv[1])
os.makedirs("wf2", exist_ok=True)
print(direction.train(until, f"wf2/dir_{until}.joblib"))
df = fit_number.load()
joblib.dump(fit_number.fit_tree(df[df.year <= until]), f"wf2/tree_{until}.joblib")
print("tree done", until)
