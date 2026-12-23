from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "validation"
EDA_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "eda"
FEATURE_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "features"
PREPROCESSING_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "preprocessing"
MODEL_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "models"
TUNING_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "tuning"

CSV_PATH = RAW_DATA_DIR / "telecom_churn.csv"
DATA_DEFINITION_PATH = RAW_DATA_DIR / "Data Definition.xlsx"
DATABASE_PATH = PROJECT_ROOT / "connecttel.db"

TARGET_COLUMN = "is_churn"
IDENTIFIER_COLUMNS = ["customer_id"]

# This field may be created after a customer has already entered a retention
# process. It is excluded until its event timing is proven safe.
HIGH_RISK_LEAKAGE_COLUMNS = ["retention_offer_accepted_flag"]

# This field is usable only if it was known before the churn scoring date.
CONDITIONAL_COLUMNS = ["received_competitor_offer_flag"]
