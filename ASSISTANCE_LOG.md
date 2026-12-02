# AI assistance log (CS-4714 capstone)

Earlier sessions (per the handoff and slide 9): ChatGPT assisted with project scoping, proposal drafting and presentation preparation.

## 22 November 2026 — Claude (Anthropic), implementation session 1
- Checked environment: 2 CPU cores, 7.8 GB RAM, no GPU; Python 3.13, scikit-learn 1.9.1, pandas 3.0.5; installed PyTorch 2.15 (CPU use).
- Claude wrote `scripts/01_audit.py` (dataset download check, field validation, audit, removal log).
- Claude downloaded the 16 CSVs and dataset card (README.md) from the pinned revision 27d2b6e7d541a0b713dc8eed56b0daf27476d2a7 and ran the audit. All recorded counts reproduced exactly.
- Claude ran langid on all candidates, inspected samples, proposed and implemented the English
  word-share filter, near-duplicate removal, seeded 100k sample and 80/10/10 split
  (`02_language_id.py`, `03_filter_sample_split.py`). Manual sample check done by Claude
  (`outputs/language_check_notes.md`); not yet reviewed by the student.
- Claude wrote and ran `04_baselines.py` (majority class; TF-IDF + logistic regression, 6-setting
  validation grid) and `05_gru.py` (GRU pilot, then full run with early stopping).
- The test split has not been used.

## 23 November 2026 — Claude, session 2
- Claude ran two more full GRU seeds (1, 2); validation macro-F1 0.9046 / 0.9061 / 0.9089 for seeds 42 / 1 / 2.
- Claude drafted the progress report (Claude Docs) from the recorded outputs. Test split still unused.

## 23 November 2026 — Claude, session 3
- Claude added the unseen-bank extension (decided by the student): Zenith Bank held out, splits rebuilt
  from 15 banks, both models retrained. Earlier results archived in outputs/preliminary_16banks/.
- Claude wrote and ran 06_evaluate.py (single final evaluation on test + Zenith) and
  07_error_analysis.py (rule-based error types, McNemar test).
- Claude read 150 random test errors and assigned each a category (outputs/manual_error_labels.csv);
  this first pass has not yet been checked by the student.
- Claude produced the progress report PDF (reports/).

## 28 November 2026 — Claude, session 4
- Claude drafted the final report (reports/report.pdf) and the final presentation
  (slides/presentation-cs4714-Mouhamadou-Mbengue.pptx, with speaker notes) from the recorded results.
- Claude wrote 08_figures.py (report figure) and make_submission.py (dataset.csv + submission zip).
- Claude merged the pipeline into a single submission file, code.py (python code.py runs everything from
  dataset.csv; --rebuild-data recreates dataset.csv from Hugging Face). Verified: rebuilt dataset.csv is
  identical, and a full run reproduces every reported number.
- 30 Nov: Claude added `python code.py --try "review"` (classify new reviews with the saved models).
  Verified: a --quick run gives the same seed-42 and LR results as before.

## 2 December 2026 — Claude, session 5
- Following the instructor's submission rules, Claude restructured code.py so that "python code.py" does
  everything from the raw data: dataset.csv now holds the 334,415 raw reviews (16 source files, unchanged).
  The 150 hand-read error categories are stored in code.py. Memory figures were removed from the report and
  slides because a single-process run cannot reproduce them.
- Tested in a fresh environment with the latest package versions (pandas 3.1.2, numpy 2.5.5, scikit-learn 1.9.1,
  torch 2.15.0): two full runs gave identical output, matching every number in the report; the prepared splits
  are identical to the original ones; the automatic download path rebuilds a byte-identical dataset.csv.
- Presentation shortened to 10 slides with plain-language titles; AI disclosure moved to its own last slide.
- Fixed a crash the student found on Windows/Python 3.9: a file named code.py shadows Python's standard
  "code" module (imported by pdb, which PyTorch 2.8 imports), causing a circular import. code.py now removes
  its own folder from the import path first. Reproduced the crash on Python 3.9 + PyTorch 2.8, then verified
  the fixed file reproduces every reported number there and with the latest package versions.
