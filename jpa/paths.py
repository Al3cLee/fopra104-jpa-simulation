"""File locations, resolved relative to this package so notebooks work from any cwd."""
from pathlib import Path

SIM_ROOT = Path(__file__).resolve().parents[1]          # .../104/simulation
EXPERIMENT_ROOT = SIM_ROOT.parent                        # .../104
DATA_DIR = EXPERIMENT_ROOT / "FoPra 104" / "data"
RESULTS_DIR = EXPERIMENT_ROOT / "FoPra 104" / "jpa_results" / "measurements"
REPORT_DIR = EXPERIMENT_ROOT / "FoPra_104___Josephson_Parametric_Amplifier"
FIG_DIR = SIM_ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
