# JEPTERA journal experiments

New journal-stage evidence, separate from the IEEE IV 2027 reviewer website.

## Experiment 01: Extended gym

- Controllers: MPC–PID + safety and JEPA–MPC–PID + safety.
- Seeds: 2000–2049, identical conditions for both controllers, 100 flights total.
- Run sequentially on Gowa with frozen model, readout and planner source.
- 12,000 steps maximum, 30 Hz, 400 simulation seconds; solver budget 0.2 s.
- Success means reaching the goal and landing without collision.
- No seed replacement or outcome-based reruns.

Historical 27/30 and 28/30 covered three gyms. Historical Extended gym counts were 7/10 and 9/10. These are context only and never substituted for new measurements.

## Installation

Copy the existing JEPTERA reproducibility package into an isolated runtime/ directory. Install its gym extra in a separate Python environment:
    
    python -m pip install -e './runtime[gym]'

Use gym-pybullet-drones commit e712698a05a80728b06572819dcf044596707754. On Gowa a separate exported source tree is used on PYTHONPATH, preserving the existing simulator checkout.

## Execute

    python run_experiment.py --self-check
    python run_experiment.py --runtime runtime --output outputs/extended-50 --site site

This validates all 50 generated scene conditions before starting, then invokes the existing ablation runner for exactly 100 jobs. The output retains scene.json, trace.jsonl, report.json and controller diagnostics. Progress snapshots refresh approximately every 15 seconds during the flight batch.

After the flights finish, the script renders all completed runs, including collisions and step limits. Replays use saved poses, not new physics steps. System ffmpeg, NumPy and Matplotlib are required. Videos have a white background, a visible quadcopter, 8× simulation-time playback and 20 fps. The drone drawing is enlarged to a 2 m rotor span and labeled; recorded pose and obstacle geometry are unchanged.

## Resume and inspect

    python run_experiment.py --runtime runtime --output outputs/extended-50 --site site --resume
    python run_experiment.py --runtime runtime --output outputs/extended-50 --site site --publish-only

Resume requires identical source, model, runtime and settings. It skips attempted jobs, including errors and interruptions; those remain visible. Investigate and document any retry separately rather than silently replacing failures. A final 50-seed rate requires 50 completed flights per arm.

A partial video export is not silently overwritten. Preserve and inspect the corresponding outputs/.../replays/ folder before retrying. Each exported video is decoded to check it before public copying.

## Metrics

Success rate is landings / completed flights. Completed outcomes include landed, collision, truncated and step_limit. Errors, interrupted and pending jobs are counted separately and excluded from the completed denominator.

Each rate includes a 95% Wilson confidence interval. The paired table reports both-success, nominal-only, JEPA-only and neither-success counts. An exact two-sided McNemar test uses completed pairs.

Completion time and path averages use successful flights only. Planner latency is observation-to-command wall time on actual navigation decision cycles, excluding physics stepping; run means are aggregated across completed flights.

Seeds vary obstacle initial positions, speeds and motion-profile timing in one fixed map. These results do not establish generalization across all maps. The configured synchronous solver deadline makes host load relevant and is not a hard real-time guarantee.

## Website

    python -m http.server 8769 --directory site

The website exposes data.json, reports, runs.csv, config.json, protocol.json and every rendered replay. Results remain marked provisional until all flights complete. Missing videos do not appear as completed evidence.

GitHub Pages serves the separate journal repository; its root redirects to site/. This repository and website are independent from JEPTERA-preview and the IEEE IV 2027 endpoint.



## Automatic publishing on Gowa

The experiment runs independently of the SSH connection. A second server process copies generated report assets into a separate publication checkout and pushes updates approximately every five minutes. It stops after the experiment reaches complete, incomplete or interrupted status.

Publication uses a write-enabled deploy key scoped only to this journal repository. The private key stays in the experiment directory on Gowa with mode 600; no personal GitHub token or SSH password is stored in this repository. GitHub host verification uses its published ED25519 host key.

The publication process is implemented in publish_from_server.py. It preserves the website source and only synchronizes generated result files. sync_results.py is an optional manual pull utility for Windows; normal publication does not require the laptop to remain on.

The run identity and pinned source archive are included in site/protocol.json. The initial preflight tests used reduced step limits and remain outside the 100-flight result grid.
