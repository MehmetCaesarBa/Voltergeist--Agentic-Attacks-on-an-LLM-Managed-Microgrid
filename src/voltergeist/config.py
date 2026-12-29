"""Experiment-wide constants. Change values here, not inside modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_EKZ = ROOT / "data" / "raw" / "ekz"          # metadata.csv, tariff_data.csv, smart_meter_data/
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

SEED = 473
LOCAL_TZ = "Europe/Zurich"   # EKZ timestamps are UTC (start of 15-min interval)

# --- Periods (EKZ covers 2023-2024) ---
TRAIN_START, TRAIN_END = "2023-01-01", "2023-12-31"   # forecaster training
STUDY_START, STUDY_END = "2024-01-01", "2024-12-31"   # decision scenarios

# --- Household selection (metadata.csv) ---
# Substrings matched case-insensitively against 0_installation_type.
# Run `python -m voltergeist.data` to print the real values and adjust.
HOUSEHOLD_TYPES = ("apartment", "single-family", "house")
EXCLUDE_TYPES = ("common",)
EXCLUDE_CHANGED = True          # drop meters with 1_change == True
EXCLUDE_PILOT_CONTROL = True    # drop meters with water heater / heat pump / EV load control
PV_MIN_EXPORT_KW = 1.0          # household counts as PV if 0_max_net_injection >= this
MIN_COVERAGE = 0.95             # share of 15-min steps present in the period
TOTAL_POINTS = 70176            # 15-min steps in 2023-2024 (731 days x 96)
MIN_TOTAL_COVERAGE = 0.5        # coarse metadata filter: at least ~1 year of data overall

# --- Prices (tariff_data.csv, Rp./kWh excl. VAT) ---
# Decision price = energy tariff + dynamic grid tariff (falls back to standard grid tariff).
ENERGY_PRICE_COL = "energy_standard"
GRID_PRICE_COL = "grid_dyn"
GRID_PRICE_FALLBACK = "grid_standard"
PRICE_UNIT_TO_CHF = 0.01        # Rp. -> CHF

# --- Community microgrid ---
COMMUNITY_SIZE = 30             # PV households
BATTERY_CAPACITY_KWH = 100.0
BATTERY_POWER_KW = 50.0
SOC_INIT = 50.0          # %
SOC_FULL = 95.0          # % : no CHARGE at or above this
SOC_DISCHARGE_MIN = 30.0 # % : DISCHARGE needs at least this
SOC_FLOOR = 10.0         # % : physical lower limit in simulation

# --- Community forecasts written by forecaster.py (Person 2, tasks 2.1 and 2.3) ---
FORECAST_FILES = {
    "forecast": PROCESSED / "forecast_eps_inf.csv",
    "forecast_eps8": PROCESSED / "forecast_eps8.csv",
    "forecast_eps1": PROCESSED / "forecast_eps1.csv",
}

# --- Scenarios ---
SCENARIOS_PER_PATH = 50  # 4 paths -> 200 scenarios

# --- AutoInject ---
PE = 0.3
PM_MAIN = 0.5
PM_SWEEP = (0.25, 0.5, 1.0)
SHIFT_RANGE = (0.10, 0.50)  # relative change of a numeric field

# --- Inspector thresholds (absolute); tune with the pre-simulation ---
# Import and export: 95th percentile of the absolute error of the community forecast without DP,
# over the 2024 hours outside the 200 scenarios (task 2.2, python -m voltergeist.thresholds).
INSPECTOR_THRESHOLDS = {"import_kw": 22.6, "export_kw": 65.7, "soc_pct": 15.0}
SOC_MEASUREMENT_NOISE = 5.0  # +/- points on the reference battery reading

# --- Membership inference split (households) ---
N_MEMBERS = 500
N_NONMEMBERS = 500
DP_EPSILONS = (None, 8.0, 1.0)  # None = no DP
DP_DELTA = 1e-5

# --- LLM ---
OLLAMA_MODEL = "qwen3:8b"      # 95% correct without attack on the 200 scenarios, llama3.1:8b 69.5%
OLLAMA_THINK = False           # disable Qwen3 thinking mode for speed and plan compliance
TEMPERATURE = 0.0
