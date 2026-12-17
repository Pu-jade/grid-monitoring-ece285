# Distribution grid alarms with limited meter queries

Both reports were revised after grading and share the same first eight pages.

- [Revised report · 8 pages (PDF)](ECE285_GridMonitoring_revised_8page.pdf) — The training objective and alarm policy appear on page 3. Pages 4–5 distinguish the evaluation cohorts and page 7 covers the second grid.
- [Extended report · 18 pages (PDF)](ECE285_GridMonitoring_extended_18page.pdf) — The ten appendices include results by path and fit (p. 11), reproduction instructions (p. 13), episode detection (p. 15), step and ramp tests (p. 17) and generator limits (p. 18).

ECE 285 course project. When reporting gaps are more likely at high load, which meters should an operator query before deciding whether to raise an alarm?

On three simulated urban paths, the diffusion hybrid reduced mean hourly alarm loss from **0.4416 to 0.3402** with up to two free queries. The paired difference was **−0.1013** (95% block interval **[−0.1268, −0.0744]**). This comparison uses large, simulated feeder stress. On the second grid, the interval includes zero after capping generation.

## Check the results

From the repository root, with Python 3.12 installed, run

```sh
python -m pip install numpy pandas
python verify.py
PYTHONPATH=src python -m unittest discover -s tests
```

[verify.py](verify.py) reconstructs the alarm losses from the decisions and ground truth. It pairs models by clock hour, averages over paths and fits, and resamples 11 aligned blocks 10,000 times with seed 0. Ten blocks contain 168 hours each and the last contains 48. The interval is conditional on these paths and fits.

### Which records go into each comparison?

Each path has 1,728 scored hours after a 24-hour warm-up. The files in [results](results) contain simulation indices and scores. All loss comparisons below allow up to two free queries per hour.

| Experiment | Paths × neural fits | Unsafe hours | Comparison | Loss difference |
|---|---:|---:|---|---:|
| Original urban | 1 × 3 | 192 | Diffusion hybrid − CSDI trained on load-dependent gaps | −0.0542 |
| First urban replication | 3 × 1 | 858 total | Diffusion hybrid − P-boot | −0.0245 |
| Crossed urban, primary | 3 × 3 | 803 total | Diffusion hybrid − P-boot | −0.1013 |
| Semi-urban, uncapped | 3 masks × 1 | 68 shared | Diffusion hybrid − P-boot | −0.0145 |
| Semi-urban, capped | 1 mask × 1 | 40 | Diffusion hybrid − P-boot | −0.0110 |

- `original.csv.gz` and `first_replication.csv.gz` cover the two earlier experiments. The original path informed development. The CSDI and Moirai comparisons use saved outputs only.
- `decisions.csv.gz` covers the crossed and semi-urban experiments. Actions 0, 1 and 2 mean silence, alarm and abstention. Fit 0 identifies the shared P-boot baseline. Each active policy records its actual query count. The probability column is for passive forecasts.
- `forecasts.csv.gz` covers 864 urban path-hours sampled before querying. The Brier score uses passive probabilities for all 5,184 path-hours.
- `ratings.csv.gz` records the semi-urban sensitivity checks. These simulations have no injected feeder stress. At least one generator exceeded its recorded rating in 56 of the 68 uncapped violation hours.

## Method

[Telemetry](src/telemetry.py) simulates gaps lasting one to six hours. We calibrate their start probabilities on the training split. Each model sees 24 hours of reported log power, availability and report ages. The chronological split leaves 5,232 training targets, 1,728 validation targets and 1,728 test targets. Nine training masks yield 47,088 views.

[Training](src/train.py) predicts the change from the last available standardized log power, scaled by its training standard deviation. For a residual vector $r$, a uniformly sampled diffusion step $t$ and Gaussian noise $\epsilon$, the denoiser minimizes

$$
\mathbb{E}\left[\left\|\epsilon - f_\theta\big(\sqrt{\bar\alpha_t}r + \sqrt{1-\bar\alpha_t}\epsilon, t, H\big)\right\|_2^2\right] / d.
$$

Here $H$ is the history, $d$ is the channel count and $\bar\alpha_t$ is cumulative signal retention over the 50-step cosine schedule. The [Gaussian mixture](src/mixture.py) minimizes negative log likelihood per channel with 12 shared mixture components. Both models keep the best validation epoch.

[Evaluation](src/evaluate.py) combines 384 learned samples with 128 [age-matched bootstrap](src/persistence.py) samples on the urban grid, or 256 of each on the semi-urban grid. The baseline uses 512 bootstrap samples. [AC power flow](src/fastpf.py) flags voltage outside 0.95–1.05 per unit or line loading above 100%.

The [policy](src/policy.py) starts with equal weights. For unsafe probability $p$, silence has risk $10p$ and an alarm has risk $1-p$. It alarms when $p>1/11$. Invalid power flow or inadequate support forces abstention at cost 2. Both the surviving count and effective sample size $1/\sum_i w_i^2$ must reach 2 in the primary comparison.

A query reveals a bin defined by training percentiles 25, 75 and 97. Its expected value of sample information is the current risk minus the average risk after a reply, weighted by each bin's probability. The policy queries the highest-value remaining meter only if this value exceeds the query price. It drops inconsistent samples, renormalizes the weights and repeats until it stops or exhausts the budget.

## Run a new experiment

The full workflow uses the SimBench networks supplied by the `simbench` package. Run the following from the repository root to build the urban data, fit both models and score the first eight test hours.

```sh
python -m pip install -r requirements.txt
python src/grid_data.py --workers 2
python src/train.py --grid urban --seed 17
python src/evaluate.py --grid urban --path 52001 --seed 17 --hours 8
```

Omit `--hours` for the full test window. Cross paths 52001–52003 with fits 17–19 for the primary comparison. P-boot uses the same draws for each fit on a path, so count it once per path-hour when combining runs.

```sh
python src/grid_data_natural.py
python src/train.py --grid semi-urban --seed 17
python src/evaluate.py --grid semi-urban --path 63001 --seed 17
python src/evaluate.py --grid capped --path 74011 --seed 17
```

The uncapped mask seeds are 63001–63003. The capped replay uses the same semi-urban fit. New runs go to `runs/`. The published records stay in `results/`. Training from scratch can vary across library versions and hardware.

## Why Table 2 has two MLP rows at the same clipping threshold

Two archived evaluations used the same physical load path but different outage seeds. For the unstarred MLP row with a clipping threshold of 24, `results/mlp24_fixed.csv.gz` holds the outage seed at 17 across all three fits (free-query loss 0.381). For the starred row, `results/original.csv.gz` matches the outage seed to each fit (0.338). Use the fixed mask to compare clipping thresholds. Neither MLP run enters the primary diffusion hybrid comparison.
