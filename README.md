# Age of Information With Unreliable Parallel Servers

Reproducibility code for **Age of Information in Updating Systems With Unreliable Parallel Servers**, by Aresh Dadlani, Muthukrishnan Senthil Kumar, Omid Ardakanian, and Ioanis Nikolaidis.

This repository contains the exact matrix evaluator, an independent event-driven simulator, the original replication data, and scripts for reproducing Figures 2 and 3 of the paper. The main metrics are average age of information (AAoI), mean peak age of information (PAoI), and the probability that a delivered update is informative.

**Quick start:** install the Python requirements and run the two figure scripts. The supplied data reproduce the paper's MC markers without compiling or running the simulator. Add a C++17 compiler when you want fresh simulations.

![Figure 2: exact and simulated ages](figures/fig2_three_panel.png)

![Figure 3: outage persistence, parallel capacity and informative deliveries](figures/fig3_complementary.png)

## 1. System model

- One source generates time-stamped updates according to a Poisson process of rate $\lambda$.
- Updates enter an infinite common queue. The dispatcher assigns head-of-line updates to operational idle servers, using a fixed server-index tie break.
- There are $c$ homogeneous servers. Each busy server completes service at exponential rate $\mu$.
- Each operational server fails at rate $\beta$, whether busy or idle. Each failed server recovers at rate $\gamma$. Arrival, service, and server-reliability processes are independent.
- When a busy server fails, its interrupted update returns to the **head** of the waiting queue with its original timestamp. It may immediately move to another operational idle server. Each update has at most one active copy.
- Repairs and redispatch are immediate. Detection, sensing, switching and feedback delays are not modeled. There is no restart overhead; exponential memorylessness makes a new service draw equivalent in distribution to remaining active service.
- A delivery reduces the monitor's AoI only if its timestamp is newer than the freshest timestamp previously delivered. Obsolete updates still consume service and are not discarded by the queue.

The availability and switching-rate notation follows the paper:

$$
\delta=\beta+\gamma,\qquad a=\frac{\gamma}{\delta},\qquad
\rho=\frac{\lambda\delta}{c\mu\gamma}<1.
$$

The model concerns independent memoryless outages. Its numerical switching-rate observations are not bounds for arbitrary outage distributions or adaptive attacks.

## 2. Requirements and installation

- Python **3.10 or newer**; the delivered verification used Python 3.12.
- NumPy, SciPy and Matplotlib.
- A C++17 compiler, such as `g++`, for **fresh MC experiments only**.

Open a terminal inside this repository's folder.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe generate_fig2.py
.\.venv\Scripts\python.exe generate_fig3.py
```

Using the virtual environment's Python directly avoids needing to activate it. For commands elsewhere in this README, replace `python` with `.\.venv\Scripts\python.exe` when using this setup.

For fresh simulations on Windows, use either an installed MinGW-w64 `g++` available on `PATH`, or run the Linux instructions below inside WSL. The compiler is detected automatically. Set `CXX` to a different C++17 compiler executable if needed.

### Linux or macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python generate_fig2.py
.venv/bin/python generate_fig3.py
```

For fresh runs on Ubuntu/WSL, install the compiler with `sudo apt install build-essential`. On macOS, install Apple's command-line developer tools with `xcode-select --install`. The examples use `g++`; an alternative compiler executable can be selected through `CXX`.

`requirements-tested.txt` records the exact Python-package versions used for this release's verification. It was tested on Python 3.12; `requirements.txt` allows compatible versions on other supported Python versions.

## 3. Reproduce the paper's figures

### Regenerate from saved MC data

```bash
python generate_fig2.py
python generate_fig3.py
```

The scripts recompute the exact curves and read the supplied independent-run estimates for MC markers. They save vector PDFs and 600-dpi PNGs under `outputs/`, alongside the Figure 3 validation report. No LaTeX installation is required.

| Paper panel | Experiment | Baseline comparison |
|---|---|---|
| Figure 2(a) | AAoI versus $\rho$, $c=1,2,3$, $\beta=0.3$, $\gamma=0.7$ | Reliable servers, $\beta=0$, at matched $\rho$ |
| Figure 2(b) | Mean PAoI for the same systems | Reliable servers at matched $\rho$ |
| Figure 2(c) | AAoI for $\beta=0.1,0.3,0.7$ and $c=1,2,3$ | Failure-rate comparisons at matched $\rho$ |
| Figure 3(a) | AAoI versus $\delta/\mu$, fixed $a=0.7$, $\rho=0.5$ | Reliable servers at matched $\rho$ |
| Figure 3(b) | AAoI versus $c=1,\ldots,6$, fixed $\lambda=0.3$, $\delta=1$; $a=0.5,0.7,0.9$ | Reliable servers at the same $\lambda$ |
| Figure 3(c) | Informative probability versus $\rho$, $\beta=0.3$, $\gamma=0.7$ | Reliable servers at matched $\rho$ |

All figure experiments use $\mu=1$. Matching $\rho$ generally changes $\lambda$: the unreliable system uses $\lambda=\rho c\mu a$, and its reliable baseline uses $\lambda=\rho c\mu$. Figure 3(b) instead keeps the arrival rate fixed.

### Run every figure simulation again

```bash
python generate_fig2.py --recompute --workers 4
python generate_fig3.py --recompute --workers 4
```

This performs **480 runs for Figure 2** and **512 runs for Figure 3**. The defaults are eight independent replications per parameter case, measurement time 150000 and warm-up 1000. Since $\mu=1$, these are the paper's $150000/\mu$ and $1000/\mu$.

Fresh cache files are written under `outputs/`; the reference files in `data/` are preserved. If the output folder already contains a cache with matching protocol metadata, a later run without `--recompute` can use it. Changes to replication count, duration, warm-up or seed base invalidate that cache.

Optional arguments include `--replications`, `--duration`, `--warmup`, `--seed-base`, `--workers`, and `--output`. For example:

```bash
python generate_fig2.py --recompute --replications 16 --duration 300000 --warmup 5000 --output outputs/longer_run/fig2.pdf
```

Dense boundary solves grow with $c$. If a BLAS library creates too many threads, limiting it to one can improve performance. On Linux/macOS, prefix a command with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`; in PowerShell, set `$env:OPENBLAS_NUM_THREADS="1"` and `$env:OMP_NUM_THREADS="1"` before running it.

## 4. Run one experiment with your own parameters

```bash
python simulate.py --c 2 --lambda 0.7 --mu 1 --beta 0.3 --gamma 0.7 --replications 8 --duration 150000 --warmup 1000 --seed-base 20260829 --workers 4 --output outputs/my_experiment.json
```

This compiles the backend when needed, runs independent replications, computes 95% Student-t intervals, and compares AAoI, mean PAoI and informative probability with the exact evaluator. Use `--skip-analysis` for MC only.

The example's exact values are approximately AAoI **2.951085**, mean PAoI **3.431683**, and informative probability **0.840476**. New MC estimates vary with the seed and run length.

`--duration` and `--warmup` are **absolute simulation times**. They do not automatically scale when `--mu` changes. For the paper's dimensionless run lengths, explicitly choose `duration=150000/mu` and `warmup=1000/mu`.

You can also call the exact evaluator directly:

```python
from aoi_matrices import Parameters, exact

result = exact(Parameters(c=2, lam=0.7, mu=1.0, beta=0.3, gamma=0.7))
print(result["average_aoi"])
print(result["mean_paoi"])
print(result["informative_probability"])
```

## 5. Metrics, initialization and statistics

The C++ simulation starts with an empty queue, all servers operational and monitor timestamp zero. It simulates the warm-up without recording statistics, then measures over the specified duration. AoI is integrated exactly over linear segments, including the partial final interval. Mean PAoI averages the age immediately **before informative deliveries only**.

Informative probability is estimated as the number of informative departures divided by all departures in the measurement window. Under stationarity and packet conservation, this estimates the paper's tagged-packet probability $p_{\mathrm I}$. The backend also reports mean occupancy, mean system time, mean operational-server count, throughput and delivery counts.

Each confidence interval is calculated from independent **whole-run estimates**, using

$$
\bar x\;\pm\;t_{0.975,R-1}\frac{s}{\sqrt{R}}.
$$

Correlated individual packet observations are not treated as independent replications. The provided warm-up and run lengths reproduce the paper's protocol; check convergence when exploring substantially slower outages or heavier loads.

The reference seed bases are `20260829` for Figure 2 and `20260830` for Figure 3. Figure scripts use `seed_base + 1000003*case_index + 7919*replication_index`, with deterministic case ordering. The one-case command uses `seed_base + 7919*replication_index`.

## 6. Validate the implementation and saved results

```bash
python -m unittest discover -s tests -p "test_*.py" -v
python validate.py
```

The tests check reliable M/M/1 AAoI and PAoI formulas, the unreliable single-server PAoI formula, Erlang-C occupancy, time scaling, stability rejection, and the positive-rate two-server boundary sizes of **22 and 28**.

The validation script recomputes the saved means and CI widths, checks the paper's **21 quoted numerical claims**, and compares 21 cases with a separate implementation using a different QBD iteration and sparse boundary solves. Its outputs are `outputs/validation_report.json` and `outputs/mc_comparisons.csv`.

After freshly regenerating both figures, compare every saved replication value:

```bash
python validate.py --compare-recomputed outputs
```

Alternatively, replay the original 992 seeds directly:

```bash
python validate.py --replay --workers 4
```

The delivery verification is recorded in `verification/`. In the tested Linux/GCC environment, all 992 fresh figure runs reproduced the reference replication values exactly. The Figure 2 maximum plotted MC discrepancy is **3.505943%**, which rounds to the paper's **3.51%**.

The supplied Figure 3 report fixes three round-off-induced coverage flags at the exactly known single-server value $p_{\mathrm I}=1$. This changes the coverage count from 66 to 69 out of 72 comparisons, without changing MC data or plotted curves. The script uses the exact identity when making this comparison.

Random-distribution implementations can differ between C++ standard libraries. Exact fixed-seed equality is therefore an environment-specific reproducibility check; the model benchmarks and statistical comparisons remain relevant on other toolchains. Native Windows and macOS execution instructions are provided, but this delivery was executed on Linux.

## 7. Repository files

| File or folder | Purpose |
|---|---|
| `aoi_matrices.py` | Exact finite-matrix evaluation with an infinite QBD occupancy tail |
| `aoi_simulator.cpp` | Independent timestamp-level event simulation |
| `simulation_backend.py` | Portable compiler and simulator interface |
| `simulate.py` | One-case MC experiment and exact comparison |
| `generate_fig2.py`, `generate_fig3.py` | Paper figure generation and optional MC recomputation |
| `data/` | Reference replication values, seeds and summary statistics |
| `figures/` | Reproduced PDF figures and PNG previews |
| `validate.py`, `tests/` | Benchmarks, independent mathematical comparison and data validation |
| `verification/` | Executed verification report, environment and comparisons |
| `docs/GITHUB_SETUP.md` | Step-by-step instructions for uploading this project to GitHub |
| `docs/PROVENANCE.md` | Relationship to the verified original code and packaging changes |
| `CITATION.cff` | Citation metadata for the software and accompanying paper |
| `outputs/`, `build/` | Local generated results and binaries, ignored by Git |

## 8. Put this code on GitHub

Follow [the upload guide](docs/GITHUB_SETUP.md). Suggested repository name: **`aoi-unreliable-parallel-servers`**. Upload the extracted repository contents so this README is at the repository root.

## Citation and license

Please cite the accompanying paper by **Aresh Dadlani, Muthukrishnan Senthil Kumar, Omid Ardakanian, and Ioanis Nikolaidis**, titled **Age of Information in Updating Systems With Unreliable Parallel Servers**. Citation metadata are in `CITATION.cff`. Add the final publication details when available.

No software license has been selected in this package. Add the authors' chosen `LICENSE` file to the repository.
