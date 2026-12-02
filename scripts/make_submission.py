"""
Packaging (not part of the experiment): builds the course submission zip.

  project-cs4714-Mouhamadou-Mbengue.zip
    report.pdf        - final report
    code.py           - the whole project in one file; "python code.py" does everything from the raw data
    dataset.csv       - the raw dataset, unchanged: all 334,415 reviews of the 16 source files
    requirements.txt  - packages to install (latest versions)

Usage: python3 scripts/make_submission.py   (run from the project folder; needs data/raw/ from 00_download.py)
"""
import zipfile
from pathlib import Path

import pandas as pd

NAME = "project-cs4714-Mouhamadou-Mbengue"
OUT = Path("submission")
OUT.mkdir(exist_ok=True)
FILES = ["access_reviews.csv", "ecoBank_reviews.csv", "fbn_reviews.csv", "fcmb_reviews.csv",
         "fidelityBank_reviews.csv", "gtb_reviews.csv", "jaizBank_reviews.csv", "keyStoneBank_reviews.csv",
         "polarisBank_reviews.csv", "stanbicIbtc_reviews.csv", "sterlingBank_reviews.csv", "uba_reviews.csv",
         "unionBank_reviews.csv", "unityBank_reviews.csv", "wemaBank_reviews.csv", "zenithBank_reviews.csv"]
frames = []
for f in FILES:
    df = pd.read_csv(f"data/raw/{f}", dtype=str, keep_default_na=False)
    df.insert(0, "source_file", f)
    frames.append(df[["source_file", "content", "score", "year"]])
pd.concat(frames, ignore_index=True).to_csv(OUT / "dataset.csv", index=False)

zip_path = OUT / f"{NAME}.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    z.write("reports/report.pdf", f"{NAME}/report.pdf")
    z.write("code.py", f"{NAME}/code.py")
    z.write(OUT / "dataset.csv", f"{NAME}/dataset.csv")
    z.write("requirements.txt", f"{NAME}/requirements.txt")
print(f"wrote {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")
