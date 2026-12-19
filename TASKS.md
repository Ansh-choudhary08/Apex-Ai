# Apex AI release checklist

## Verified for the educational demo

- [x] Rebuild from the repository CSV with no existing models, processed data or generated reports.
- [x] Fit preprocessing within cross-validation folds and select the simulation cutoff before evaluating test outcomes.
- [x] Generate evaluation, SHAP and simulated drift reports. Keep the optional Evidently HTML export outside the default setup.
- [x] Check single and batch API calls, missing values, prediction boundaries and positive SHAP contributions.
- [x] Build and start the non-root Docker service with a working readiness check.
- [x] Verify the three sample profiles in Chrome at 375 and 1366 pixels wide.
- [x] Exclude local prediction logs from new Git snapshots. Keep applicant fields out of the successful prediction audit records.
- [x] Provide [setup and usage instructions](README.md), a [model card](MODEL_CARD.md) and [interview practice](INTERVIEW_GUIDE.md).

## Before considering real-world use

- [ ] Review the dataset permissions and any previously committed logs. Removing a tracked file leaves earlier Git history intact.
- [ ] Obtain representative, recent, independently labeled data with a time-based holdout. Separate calibration from policy selection and compare equally calibrated models.
- [ ] Quantify uncertainty and review subgroup error rates, calibration, age effects, proxy features and missingness with qualified reviewers.
- [ ] Validate real exposure and outcome assumptions. Evaluate the review process separately, including cost, appeals and overrides.
- [ ] Establish human oversight, documentation, data retention and independent approval appropriate to the intended use.
- [ ] Add access controls and transport protection before network exposure. Define logging, availability and load requirements.
- [ ] Lock transitive dependencies and container versions. Promote a single reviewed model artifact with data lineage, run ID, measured performance and rollback instructions.
- [ ] Connect monitoring to real outcomes and define alert owners, escalation steps and criteria for retraining.
