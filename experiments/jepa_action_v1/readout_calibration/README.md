# Train-only readout calibration

Each frozen predictor receives its own readout fitted on the same 24 training contexts. Validation uses 12 contexts from one separate development route group. Ridge is fixed at 0.001. No validation targets are passed to fitting, and no hyperparameter search or checkpoint selection is performed.

Error is mean Euclidean displacement-effect error relative to the brake sibling at 0.8 s; it is not absolute UAV trajectory error.

| Predictor | Original readout error (m) | Recalibrated error (m) | Recalibrated validation P95 (m) |
|---|---:|---:|---:|
| baseline | 0.062857 | 0.062860 | 0.104989 |
| full_predictor | 1.946134 | 0.058883 | 0.111560 |
| action_columns | 0.162220 | 0.071009 | 0.132003 |

Full-predictor adaptation improves mean final effect error by about 6.3% against the recalibrated baseline. However its P95 worsens from 0.1050 m to 0.1116 m. The action-column variant improves some early horizons but remains worse at the final horizon. These mixed metrics do not establish greater reliability.

The original baseline readout was already calibrated using this same dataset identity. Recalibrating it reproduces the baseline within numerical precision. This is a development diagnosis of predictor/readout compatibility, not fresh independent test evidence.

No neural-network weights changed during this step. Matrices use a research-only format with control_eligible=false. Neither the baseline runtime nor its running experiment was modified.

## Run

    python calibrate_readouts.py --runtime RUNTIME --data DATA --pilot PILOT --output NEW_OUTPUT

The script runs assert-based ridge and input-validation checks before encoding. It verifies dataset/checkpoint identity and the frozen encoder for every candidate. Report sources retain checkpoint hashes.

Next requirement: fresh route-group test data and a recorded-route regression evaluation before navigation deployment.
