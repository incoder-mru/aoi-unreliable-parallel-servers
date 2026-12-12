# Code provenance and packaging changes

This release is based on the numerical code and original replication data previously verified against the draft **Age of Information in Updating Systems With Unreliable Parallel Servers**.

## Original numerical components

- `aoi_matrices.py` is preserved byte for byte from the verified exact evaluator. It includes the QBD stationary tail, finite marked boundary states, departure-phase kernels, Stein equations, and limiting-case checks.
- `aoi_simulator.cpp` retains the verified random-event selection, timestamp handling, FCFS dispatch, failure-return policy, time integration, and metric calculations. Packaging additions validate arguments, report a clear error for an empty delivery sample, catch command-line exceptions, and expose the arrival/departure counts. For the paper's valid parameter sets, the event sequence and original metric values are unchanged.
- `generate_fig2.py` uses the later Figure 2 formatting variant supplied in the original code attachment. Its numerical routines agree with the verified Figure 2 reproduction package. Interactive display has been removed so the command saves files and exits.
- `generate_fig3.py` is based on the verified complementary-figure script. It uses the exact identity `p_I=1` for `c=1` when testing confidence-interval coverage, avoiding three false round-off-related misses.
- The two MC reference JSON files are preserved byte for byte. They contain 60 and 64 parameter cases, eight replications per case, and the seeds used for the paper's figures.
- The reference Figure 3 validation report incorporates the already identified coverage-flag correction. Its numerical MC results and intervals are unchanged.

## New public-repository support

- A shared backend helper places compiled binaries under `build/` and handles the Windows `.exe` suffix.
- Fresh plot caches and reports go under the chosen output folder, normally `outputs/`. Reference data are kept under `data/`.
- Cache reuse checks protocol metadata. Python entry points reject invalid worker counts, times and generated seed ranges.
- `simulate.py` supports independent experiments with explicit rates, warm-up, duration, seed base and replication count.
- `validate.py` checks the reference data, limiting formulas, paper percentages, and a separate mathematical implementation. It can compare regenerated caches or replay every original seed.
- The separate checker under `tests/independent_exact.py` uses a different QBD iteration and sparse boundary solves. It was introduced during the derivation audit; it is not called by the simulation backend.
- The repository adds installation and upload instructions, citation metadata, dependencies, and meaningful model benchmark tests.

See `verification/validation_report.json` and `verification/experiment_manifest.json` for the commands, environment and actual executed checks for this delivery. The numerical data are not fabricated, smoothed, or selected to improve agreement.
