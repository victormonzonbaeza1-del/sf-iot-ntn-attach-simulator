# Multi-satellite store-and-forward attach: simulator and data

Code and data for the paper

> V. Monzon Baeza and R. Parada, "Authentication-Vector Placement for the First Attach in Store-and-Forward IoT-NTN Over Sparse LEO Constellations."

A device that attaches for the first time through a store-and-forward satellite must wait until its request reaches the ground and authentication vectors (AVs) reach a satellite that later flies over it. The simulator builds the contact plan of a constellation from public orbits, chooses which satellites receive the AVs, and measures the attach delay, the rejected attempts, the energy and the effect of a limited feeder link.

The orbits and the ground stations are those of the Kinéis constellation. Kinéis has its own radio interface and does not offer NB-IoT: only its geometry is used, so the results do not describe the Kinéis service.

## Install and run

Tested with Python 3.13.

    git clone https://github.com/victormonzonbaeza1-del/sf-iot-ntn-attach-simulator.git
    cd sf-iot-ntn-attach-simulator
    pip install -r requirements.txt
    cd simulation
    python sf_orbits.py download.txt     # once, see "Orbital data" below
    python sf_experiments.py

Every script is run from `simulation/`, reads `params.json` and `kineis.tle` there, and writes its CSV tables next to them, over the ones in this repository. The scripts start worker processes by forking, so they need Linux or macOS. `sf_experiments.py` comes first; the scripts below can then run in the order given.

| Script | Writes |
|---|---|
| `sf_experiments.py` | `scenarios.csv`, `model_validation.csv`, `policy_comparison.csv`, `greedy_gap.csv`, `replication_sweep.csv`, `load_sweep.csv` |
| `sf_energy.py` | `energy.csv`, `energy_sensitivity.csv` |
| `sf_channel.py` | `channel_*.csv` |
| `sf_bundle.py` | `bundle_*.csv` |
| `sf_ablation.py` | `ablation_timer_list.csv`, `ablation_load.csv`, `position_error.csv`, and two tables per request that are not included here |
| `sf_compare.py` | `compare_policies.csv`, `compare_position_900km.csv`, `compare_extra.json` |
| `sf_steady.py` | `steady_sweep.csv`, `steady_rules.csv`, `steady_days.csv` |
| `sf_revisit.py` | `revisit_variants.csv` |
| `sf_checks.py carry success channel load flood`, then `sf_checks.py two`, then `sf_checks.py cap` | `checks_*.csv` |
| `sf_figures.py`, `sf_figure_load.py` | the figures as PDF |

`sf_steady.py` and `sf_checks.py` take longest.

## Where each result of the paper comes from

| Paper | Files in `simulation/` | Script |
|---|---|---|
| Parameters table | `params.json` (its `sources` entry says what is published and what is assumed) | |
| Attach procedure figure | `../figures/fig_timeline.tex` (a drawing, no data) | |
| Delay and rejects by number of satellites | `compare_policies.csv`; first two rows: `checks_carry.csv`; without and with the timer: `ablation_timer_list.csv` | `sf_compare.py`, `sf_checks.py`, `sf_ablation.py` |
| Rules from related work | `compare_policies.csv`, `revisit_variants.csv`; by pass success: `checks_success.csv` | `sf_compare.py`, `sf_revisit.py`, `sf_checks.py` |
| Position error | `position_error.csv`; 900 km: `compare_position_900km.csv` | `sf_ablation.py`, `sf_compare.py` |
| Load figure (`../figures/fig_joint.pdf`) and finite feeder capacity | `steady_sweep.csv`, `steady_rules.csv`, `checks_load.csv`, `checks_two.csv`, `checks_flood.csv`, `checks_cap11.csv` | `sf_steady.py`, `sf_checks.py`; drawn by `sf_figure_load.py` |
| Energy and feeder time | `checks_carry.csv`, `compare_policies.csv`; feeder time is copies x 6600 bytes / 9.6 kbit/s | `sf_checks.py`, `sf_compare.py` |
| Bundle Protocol | `bundle_*.csv` | `sf_bundle.py` |
| 3GPP channel | `channel_policies.csv`, `channel_success.csv`, `channel_validation.csv`; other rules: `checks_channel.csv` | `sf_channel.py`, `sf_checks.py` |
| Validation of the closed form | `model_validation.csv` | `sf_experiments.py` |
| Greedy against exhaustive choice | `greedy_gap.csv` | `sf_experiments.py` |
| Contacts and passes per day | `scenarios.csv` | `sf_experiments.py` |
| Planning times | `compare_extra.json` (depends on the computer) | `sf_compare.py` |

`load_sweep.csv`, `energy*.csv` and `replication_sweep.csv`, and the figures that `sf_figures.py` draws from them, are additional results that the paper does not show.

## Modules

- `sfattach.py`: orbits, contact plans, loss model, closed form of the delay, greedy choice and timer.
- `sfjoint.py`: feeder capacity, timer and list together. `sfload.py`: simpler load model with one day of arrivals.
- `sfrules.py`: choice rules adapted from related work. They are adaptations of an idea and not the published systems.
- `sfbundle.py`: Bundle Protocol version 7 over LTP.
- `sf_orbits.py`: writes `kineis.tle` from a downloaded file.
- `sfsweeps.py`: jobs for the sweeps of `sf_experiments.py`.

## Reproducibility

Random seeds are fixed. Other versions of NumPy or another processor can change the last digits, and in the load experiments the sample itself.

## Orbital data

The orbits are not in this repository. The code expects them in `simulation/kineis.tle`: for each of the 25 Kinéis satellites, a line with its name (`KINEIS-1A` and so on) followed by the two lines of its element set. `simulation/kineis_epochs.csv` lists the satellites, their catalogue numbers and the epochs used in the paper, from 25 to 27 December 2026. To build the file:

1. Create a free account at https://www.space-track.org and sign in.
2. Open this address in the same browser and save the answer as a text file, for example `simulation/download.txt`:

       https://www.space-track.org/basicspacedata/query/class/gp_history/NORAD_CAT_ID/60079,60081,60082,60083,60084,61220,61221,61222,61223,61224,62081,62082,62083,62084,62085,62929,62930,62931,62932,62934,63300,63301,63302,63303,63304/EPOCH/2026-12-25--2026-12-29/orderby/NORAD_CAT_ID/format/tle

3. In `simulation/`, run `python sf_orbits.py download.txt`. It picks the element sets of the paper by their epochs, writes `kineis.tle`, and says which ones are missing if any is not found.

CelesTrak (https://celestrak.org) gives the current elements without an account, at https://celestrak.org/NORAD/elements/gp.php?NAME=KINEIS&FORMAT=TLE. With them, run `python sf_orbits.py download.txt --latest`. The simulated period still starts on 28 December 2026, so the results differ from the paper, and more so the later the elements are.

Source of the element sets used in the paper: USSPACECOM, Space-Track.org, obtained through CelesTrak on 27 December 2026.

## Licence and citation

The code and the result tables are under the MIT licence (`LICENSE`). To cite them, see `CITATION.cff`.
