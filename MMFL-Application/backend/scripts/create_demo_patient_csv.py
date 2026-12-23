"""Create a single-row, exact-schema demo input from the bundled research data.

This is solely for validating the local application pipeline.  It excludes the
label and does not create, infer, or identify a real new patient.
"""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "DATASET" / "TADPOLE" / "ADNI_processed_standard_data.csv"
OUTPUT = ROOT / "MMFL-Application" / "demo_patient_from_research_dataset.csv"

data = pd.read_csv(SOURCE, low_memory=False)
selected = data[data.iloc[:, -1].isin([1, 2, 3])].sample(frac=1, random_state=0).reset_index(drop=True)
selected.iloc[[0], :-1].to_csv(OUTPUT, index=False)
print(OUTPUT)
