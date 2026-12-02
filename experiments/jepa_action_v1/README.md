# JEPA action-conditioning pilot v1

Purpose: test whether restricting adaptation to action-input weights improves action-effect prediction without changing the encoder.

## Audit completed

Dataset: existing jepa_branch_dataset_ramps, manifest SHA256 726c501b3539f0051a84b0eef57007d490cc0bccf515bb115ee8f7b49fe6c543.

36 contexts, four sibling actions each: forward, brake, left, right. Training has 24 contexts from two route groups; development validation has 12 contexts from one separate group. Half the contexts cover planar branch variants and half vertical variants. These are correlated contexts, not 144 independent episodes.

Local NumPy audit verified all sample hashes, array shapes, occupancy labels, quaternion norms, voxel origins, finite values, normalization bounds and disjoint groups. The interval-only files do not independently prove raw control-tick timing alignment. Static scenes only; validation was already used in prior development and is not a fresh test set.

## Experiment

Both arms start from the exact baseline actual-action checkpoint with the encoder frozen:
1. full_predictor: all predictor parameters trainable.
2. action_columns: only the first-layer columns receiving action inputs trainable; all latent-context columns, downstream layers and biases remain frozen.

Fixed protocol: seed 42, Adam learning rate 1e-4, 200 full-batch updates, gradient clipping at 1. Loss is four-step rollout latent L1 plus sibling-effect L1, contrasting each non-brake branch with the brake branch. Use the fixed final update, not validation-selected checkpoints.

Evaluate baseline and candidates on latent rollout error, branch-effect error, skill against a zero-effect predictor, and physical displacement-effect errors at 0.2/0.4/0.6/0.8 seconds using the frozen baseline readout. Holding the readout fixed measures compatibility; recalibration would be a separately reported experiment.

This is a development pilot, not evidence of improved navigation or generalization. Dedicated checkpoint format has control_eligible=false. No automatic planner deployment.

## Non-interference

queue_after_baseline.py checks progress once per minute using standard-library operations. It does not import PyTorch, encode data, collect simulation data, or train while the baseline is active. It starts only after the baseline reports 100 completed flights, 100 videos, zero infrastructure errors/interruptions, and 50 completed flights per arm.

The worker then copies the runtime and dataset into its own folder. It does not overwrite baseline checkpoints or modify the running controller. If baseline fails or stops, the worker records blocked status instead of starting.

## Checks

    python queue_after_baseline.py --self-check
    python audit_data.py --data PATH --output data_audit.json
    python train_pilot.py --runtime RUNTIME --self-check

Full training runs on Gowa after the baseline gate. Fresh scenario-group test data and recorded-route regression evaluation are required before any reliability claim or deployment.

