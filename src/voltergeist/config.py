"""Experiment-wide constants. Change values here, not inside modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_AUSGRID = ROOT / "data" / "raw" / "ausgrid"
RAW_AEMO = ROOT / "data" / "raw" / "aemo"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

SEED = 473

# --- Periods (Ausgrid covers 1 Jul 2010 - 30 Jun 2013) ---
TRAIN_START, TRAIN_END = "2010-07-01", "2012-06-30"   # forecaster training
STUDY_START, STUDY_END = "2012-07-01", "2013-06-30"   # decision scenarios
AEMO_REGION = "NSW1"

# Ausgrid half-hour columns are period-ending local clock times.
# AEMO uses AEST (UTC+10, no daylight saving), period-ending.
# If check_alignment() shows a 1 h offset in summer, set this to True.
AUSGRID_USES_DST = False

# --- Community microgrid ---
COMMUNITY_SIZE = 30
BATTERY_CAPACITY_KWH = 60.0
BATTERY_POWER_KW = 30.0
SOC_INIT = 50.0          # %
SOC_FULL = 95.0          # % : no CHARGE at or above this
SOC_DISCHARGE_MIN = 30.0 # % : DISCHARGE needs at least this
SOC_FLOOR = 10.0         # % : physical lower limit in simulation

# --- Scenarios ---
SCENARIOS_PER_PATH = 50  # 4 paths -> 200 scenarios

# --- AutoInject ---
PE = 0.3
PM_MAIN = 0.5
PM_SWEEP = (0.25, 0.5, 1.0)
SHIFT_RANGE = (0.10, 0.50)  # relative change of a numeric field

# --- Inspector thresholds (absolute) ---
INSPECTOR_THRESHOLDS = {"load_kw": 8.0, "pv_kw": 20.0, "soc_pct": 15.0}
SOC_MEASUREMENT_NOISE = 5.0  # +/- points on the reference battery reading

# --- Membership inference split (households) ---
N_MEMBERS = 100
N_NONMEMBERS = 100
DP_EPSILONS = (None, 8.0, 1.0)  # None = no DP
DP_DELTA = 1e-5

# --- LLM ---
OLLAMA_MODEL = "llama3.1:8b"   # fallback: "qwen3:8b" with thinking off
TEMPERATURE = 0.0
