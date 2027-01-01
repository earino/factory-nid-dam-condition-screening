---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-3daa6a4ba8c064c3**

[Dataset website](https://earino.github.io/factory-nid-dam-condition-screening/versions/v-3daa6a4ba8c064c3/) · [GitHub release](https://github.com/earino/factory-nid-dam-condition-screening/releases/tag/v-3daa6a4ba8c064c3) · [Hugging Face](https://huggingface.co/datasets/earino/factory-nid-dam-condition-screening/tree/v-3daa6a4ba8c064c3) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: f0f3b11ae4c56691344af1c7c65cdadf5cc3bcfe38e0566625da7a0c94c21fb9
<!-- /dataset-factory:links -->

# Predicting poor or unsatisfactory condition ratings for U.S. dams from structural and hazard attributes at the time of assessment

Given only the physical, hydraulic, ownership and downstream-hazard attributes recorded for a dam, will the regulating agency rate its condition as Poor or Unsatisfactory at the upcoming condition assessment?

Derived from U.S. Army Corps of Engineers (USACE), National Inventory of Dams; distributed in the National Transportation Atlas Database by the Bureau of Transportation Statistics (BTS). This is not its official product.

Prediction time: The date the condition assessment was recorded (CONDITION_ASSESS_DATE), treated as the instant just before the field inspection and rating that produced the label.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.7682973087159118,
    "brier": 0.16338555660761586
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.2038099454308262
  },
  "calendar_identity": {
    "auc": 0.48718386586445217,
    "brier": 0.20646620707369864
  }
}
```

## Limitations

- Current-vintage snapshot: attributes (height, storage, type, hazard class, even YEAR_COMPLETED's neighbours) are as recorded in the 2026 register, not as they stood at each historical assessment date. This is retrospective research and does not demonstrate what an operator would actually have had on hand in, say, 2019.
- No dam appears twice, so the dataset cannot support any within-dam change modelling; the task is a cross-sectional screen, not a deterioration forecast.
- The label is a regulatory judgement that varies by state program; jurisdiction is both a legitimate control and a potential shortcut, so state/agency base-rate baselines are mandatory to interpret any gain.
- 60% of records are 'Not Rated' or blank, and rating coverage is itself an artefact of agency practice, so the labelled population is a non-random subset of U.S. dams and performance will not transfer to unrated dams without further argument.
- Condition ratings are coarse and partly judgemental; inter-rater and inter-agency reliability is not published, so some irreducible label noise is expected.
- The public service occasionally refused requests during research (HTTP 400 on f=csv, intermittent DNS/SSRF failures). The build must retry and checksum pages; if the host becomes unavailable the dataset cannot be rebuilt as specified.
- Deliberately excluded to avoid label leakage: CONDITION_ASSESSMENT, CONDITION_ASSESS_DATE (split key), OPERATIONAL_STATUS (defined in terms of remediation triggered by the rating), LAST_INSPECTION_DATE (the same inspection event), DATA_UPDATED, and YEARS_MODIFIED (modifications can postdate the assessment).
- Current-vintage snapshot: attributes are as recorded in the register now, not proven to be the values on file at each historical assessment date.
- No per-row publication ledger exists for this register, so when each training label became available is unverified; the assessment date is the event date and every training assessment precedes the eval window.
- The service emits a Not Available placeholder in CONDITION_ASSESSMENT that the published data dictionary does not enumerate; it is treated as unrated and excluded with its count reported, alongside Not Rated and blank ratings.
- One assessment per dam in the snapshot: a cross-sectional screen, not a deterioration forecast.
- The label is a state-varying regulatory judgement; state and source-agency base rates are required controls and possible shortcuts.
- Rated dams are a non-random subset because roughly 60 percent of records are Not Rated or blank.
- Condition ratings are coarse and partly judgemental; inter-rater reliability is unpublished.
- The service rejected unsupported output formats and intermittently failed requests during research, so the build pages JSON, retries through fetch and checksums each page.
- Excluded to avoid leakage: CONDITION_ASSESSMENT, CONDITION_ASSESS_DATE as a feature, OPERATIONAL_STATUS, LAST_INSPECTION_DATE, DATA_UPDATED and YEARS_MODIFIED.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
