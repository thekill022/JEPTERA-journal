# Action-effect root-cause diagnosis and readout stabilization

## Observed causes

1. Predictor fine-tuning changes the latent contrast-to-meter mapping. The frozen old readout gave the full-predictor candidate 1.946 m final effect error; train-only recalibration reduced that to 0.0589 m. The old readout was therefore incompatible with the changed predictor.
2. The baseline latent contrasts have about 10 dominant singular directions at a 1% threshold on development validation, while the readout fits 64 coordinates. The baseline readout Frobenius norm is about 550.3. This is evidence of sensitivity/ill-conditioning, not proof that every outlier has one cause.
3. Final errors are elevated in some 3–5 m/s cases. The full-predictor candidate's largest outlier is a vertical branch context at 5 m/s, dominated by horizontal X error. Increasing vertical training alone would not address that observation.
4. Only two training route groups and one development-validation route group exist. Correlated sibling samples do not replace independent routes.

## Implemented repair

Keep the original neural-network checkpoint and stabilize its readout. Select ridge strength from the fixed grid 0.001, 0.01, 0.1, 1, 10 using leave-one-training-route-group-out validation. The score is average held-group final P95. Refit on both training groups with the selected strength. The outer development-validation targets are excluded from fitting and parameter selection.

For the baseline, training-group selection chooses ridge 0.01 instead of 0.001. Readout norm drops from about 550.3 to 276.9. No neural-network weight is edited in this repair.

| Model | Selected ridge | Final mean effect error before (m) | After (m) | Final P95 before (m) | After (m) |
|---|---:|---:|---:|---:|---:|
| Original predictor | 0.01 | 0.062860 | 0.053617 | 0.104989 | 0.092237 |
| Full predictor fine-tuning | 0.1 | 0.058883 | 0.101427 | 0.111560 | 0.282857 |
| Action-column fine-tuning | 0.01 | 0.071009 | 0.069656 | 0.132003 | 0.144553 |

The original predictor with stabilized readout improves final mean error by 14.7% and P95 by 12.1% relative to its old calibration. It also improves at 0.6 s, is essentially unchanged at 0.4 s, and slightly regresses at 0.2 s (0.018148 to 0.018394 m).

Both fine-tuned candidates remain rejected as replacement models: their train-group-selected readouts do not show consistent development-validation improvement.

## Limits and next data

These are development findings, not navigation results or final journal test evidence. The same validation route was inspected in earlier work. P95 is computed over only 36 correlated non-brake branch targets at the final horizon. It is descriptive, not a reliability guarantee.

Use fresh route groups with high-speed turns, braking and combined horizontal/vertical motion for future testing. Keep complete routes and all sibling branches in one split. Do not train on the 50-seed baseline evaluation set or select edits using its outcomes.

Artifacts are research-only with control_eligible=false. The running Gowa baseline and original readout remain untouched.

## Reproduce

    python check_readout_selection.py
    python diagnose_effects.py --runtime RUNTIME --data DATA --pilot PILOT --output NEW_OUTPUT

The report records errors by motion family, command speed and branch, worst individual cases, singular values and every training-group selection score. Raw cached latent arrays stay local; only the report and research readouts are published.

