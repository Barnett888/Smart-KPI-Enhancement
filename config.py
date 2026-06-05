from pathlib import Path

ROOT = Path(__file__).parent.resolve()

DATA = ROOT / "data"
MODELS = ROOT / "models"
FORECASTS = ROOT / "forecasts"
VISUALIZATIONS = FORECASTS / "visualizations"
RESULTS = FORECASTS / "results"

RAW_DATA = DATA / "PCSD_BU_RAW_DATA.csv"
TRAINING_DATA = DATA / "PCSD_BU_RAW_DATA.csv"
TRAINING_DATA_V2 = DATA / "PCSD_Training2.csv"

for folder in [DATA, MODELS, FORECASTS, VISUALIZATIONS, RESULTS]:
    folder.mkdir(parents=True, exist_ok=True)