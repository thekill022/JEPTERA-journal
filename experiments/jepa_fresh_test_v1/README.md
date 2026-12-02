# Fresh prediction test v1

A sealed, model-free collection and read-only evaluation of the original predictor with two readouts: the original calibration and the stabilized research calibration.

## Frozen design

Six new scripted static routes with seeds 3100–3105. Each route has six contexts, each branched into forward, brake, left and right commands: 36 contexts and 144 branch trajectories.

Context target speeds are 2, 3.5 and 4.5 m/s, with different headings, turns and vertical warmup commands. Branch families alternate planar turns and combined turning/vertical motion. Starts, route headings and static landmark placement differ from development route configurations. These are new scripted static routes, not a test of dynamic navigation success.

Readout/checkpoint hashes, development group IDs and the complete protocol are sealed in sealed/lock.json before any new observations are collected. Ridge is fixed at 0.01 for the stabilized baseline. There is no fitting, parameter search, checkpoint selection or automatic deployment on this test.

## Isolation and execution

queue_test.py polls the existing baseline status once per minute using the standard library. It starts only after 100 valid flight outcomes and 100 videos, with zero infrastructure errors/interruptions and 50 completed flights per arm. No training, model encoding or simulator starts while waiting.

It copies the frozen baseline runtime into its own experiment folder, collects the dataset, then runs evaluate.py. Original baseline controller/readout files remain unchanged. Failures preserve partial evidence and stop the planned test; no replacement contexts are selected.

Collector snapshots restore PyBullet, controller, mission, observation map and random states before each sibling action. Forward replay checks deterministic reproduction. Per-tick pre-state, post-state and actual normalized commands are saved. The evaluator verifies exact transition continuity, shared initial state, six-tick averaging and future-state sampling.

## Commands

    python check_test.py PATH_TO_FROZEN_RUNTIME
    python collect.py --runtime RUNTIME --output NEW_DATA
    python evaluate.py --runtime RUNTIME --data NEW_DATA --sealed sealed --output NEW_RESULT

Run actual simulation only on Gowa. check_test.py uses synthetic observations and does not start a simulator.

## Metrics and results

Compare mean Euclidean displacement-effect error and P95 at 0.2, 0.4, 0.6 and 0.8 seconds, with per-route results. Effects use the brake sibling as the reference. These metrics do not measure absolute position accuracy, collision probability or navigation success.

The report includes paired per-route final mean-error differences. Six groups and correlated branches do not justify a broad reliability claim. If results are used to change the model again, this becomes development data and a new test is necessary.

After completion, the worker copies its report and protocol lock into the independent journal website's site/fresh-test-v1/ directory and invokes the journal-only publisher. It does not publish raw model weights or change the IEEE IV website.

Current status: prepared/queued. Collector runtime behavior remains unverified until the baseline gate permits the first simulation. Local synthetic tests cover protocol counts, command limits, split handling and the no-overlap execution gate.

