"""Project-wide constants and canonical repository paths."""

from pathlib import Path

SEED: int = 42

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_RAW: Path = REPO_ROOT / "data" / "raw"
DATA_PROCESSED: Path = REPO_ROOT / "data" / "processed"
REPORTS: Path = REPO_ROOT / "reports"
HILLSTROM_CSV: Path = DATA_RAW / "hillstrom.csv"
HILLSTROM_URL: str = (
    "http://www.minethatdata.com/"
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
)
