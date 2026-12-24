"""Resolve read-only inputs relative to the Day 04 project or an explicit override."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
OUTPUTS = PROJECT / "outputs"
override = os.environ.get("EMPLOYMENT_DATA_DIR")
roots = ([Path(override).expanduser().resolve()] if override else
         [parent / "data" / "employment" for parent in (PROJECT, *PROJECT.parents)])
names = ("employment_2015_2024.parquet", "employment_2015_2024.csv")
matches = [(root, folder / name) for root in roots
           for folder in (root / "processed", root)
           for name in names if (folder / name).is_file()]
if not matches:
    raise FileNotFoundError(
        f"Missing {names} in processed/ or root. Checked {roots}. "
        "Set EMPLOYMENT_DATA_DIR to the absolute path of data/employment."
    )
DATA, EMPLOYMENT = matches[0]
MAJORS = PROJECT / "reference" / "05_major"
SELECTED = MAJORS / "selected.csv"
SCREENING = MAJORS / "screening.csv"
for file in (SELECTED, SCREENING):
    if not file.is_file():
        raise FileNotFoundError(file)

if __name__ == "__main__":
    for path in (EMPLOYMENT, SELECTED, SCREENING):
        print("OK", path)
    print("Output directory", OUTPUTS)
