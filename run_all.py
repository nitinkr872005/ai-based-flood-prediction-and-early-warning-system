"""
run_all.py - runs the whole project with one command.

SIMULATED demo (no internet needed):
    python run_all.py --simulated

REAL data (needs internet; downloads ERA5 weather + GloFAS river discharge via Open-Meteo):
    python run_all.py --lat 28.66 --lon 77.25 --up-lat 30.07 --up-lon 77.49 --name "Yamuna at Delhi"
    (optional: --start 2000-01-01 --end 2023-12-31 --flood-quantile 0.97 --danger-discharge 3000)

It then trains all models, draws the figures and rebuilds Flood_Prediction_Research_Paper.docx.
Afterwards start the dashboard with:  streamlit run app.py
"""
import os as _os; _os.chdir(_os.path.dirname(_os.path.abspath(__file__)))  # always run relative to the project folder
import subprocess
import sys

args = sys.argv[1:]
py = sys.executable


def run(cmd):
    print("\n>>>", " ".join(cmd))
    if subprocess.call(cmd) != 0:
        sys.exit("Step failed: " + " ".join(cmd))


if "--simulated" in args or not args:
    run([py, "generate_data.py"])
else:
    run([py, "fetch_real_data.py"] + args)
run([py, "train.py"])
run([py, "make_architecture.py"])
run([py, "build_paper.py"])
print("\nDone. Paper: Flood_Prediction_Research_Paper.docx | Dashboard: streamlit run app.py")
