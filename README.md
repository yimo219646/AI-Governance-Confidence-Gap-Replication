# AI Governance Confidence Gap: replication package

This package accompanies the dissertation and reproduces the core survey-weighted and machine-learning outputs. It does not redistribute the public PADAI raw data or live ATRS pages.

## Environment

- Python 3.12.13
- Install the pinned packages with `python -m pip install -r requirements.txt`.

## PADAI input

Download the Wave 3 CAWI respondent workbook from the CDEI/GOV.UK source cited in the dissertation. Retain the filename `CDEI_PADAI_Tracker_-_Wave_3_-_CAWI_-_Raw_data.xlsx` and place it in `work/thesis_revision/` beside `reproduce_analysis.py`.

Expected SHA-256 for the workbook used in the dissertation:

`9AA823E5E0430771598523162D4999CEBDC0F4AC1A614C64036B01AB1D292242`

## Run order

1. From the package root, run `python work/thesis_revision/reproduce_analysis.py`.
2. Check `work/thesis_revision/reproduced_results.json` against the published tables.
3. Run `python work/ml_supplement/run_ml_supplement.py`.
4. Check the JSON/CSV files in `work/ml_supplement/results/` against Table 6, Figure 4 and Appendix E.
5. For the ATRS audit, open the twelve official records listed in `ATRS_evidence_log_template.csv`, apply Appendix D's final rules, and enter the exact field, supporting sentence, access date and ambiguity note for each of the seven dimensions.

ATRS pages are live. A later replication should preserve and report changed wording instead of changing the codebook to force agreement with the dissertation.
