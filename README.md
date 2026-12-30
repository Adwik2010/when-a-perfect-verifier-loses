# When a Perfect Verifier Loses to the Original Plan

[Read the paper](When-a-Perfect-Verifier-Loses.pdf) · [LaTeX source](paper/main.tex) · [Run the paired diagnostic](study/transfer/check_continuation.py) · [Simulation protocol](study/REPLAY.md)

A planner picks a trajectory. Halfway through, it can finish the trajectory or search again. How much of a verifier's apparent value comes from forcing the planner to search again?

In 4,096 paired MetaWorld Button Press starts, an ideal verifier chose between two initial plans with hindsight. Both plans had to replan at the midpoint. **The ideal choice stayed fixed. Changing the baseline reversed the result.**

| Reference for the same ideal choice | Wins | Losses | Difference in success (percentage points) | Simultaneous 95% interval |
|---|---:|---:|---:|---:|
| Wider planner also replans | 280 | 16 | +6.45 | [+4.81, +8.05] |
| Wider planner finishes its original plan | 2 | 47 | −1.10 | [−1.79, −0.40] |

Finishing the original plan already solved all 280 apparent rescues. The simultaneous intervals establish a reversal on two of four MetaWorld tasks. Giving the oracle the option to keep a plan changes the comparison. Under a persistent disturbance, a midpoint-trained scorer beat keeping the original plan by 8.27 points on Button Press. The Push-T and MetaWorld experiments did not establish a general benefit from using independently trained features.

## Try the diagnostic

With Python and SciPy installed, run this from the repository root.

```sh
cd study
python -B transfer/check_continuation.py followup/tables/example.csv --families 10
```

The example contains one row per Button Press start. The columns `p` and `q` record binary outcomes of the two finalists after compulsory replanning. The columns `replace` and `keep` record the wider winner with and without replanning. The example uses ten pairs of contrasts to match the paper's twenty simultaneous comparisons. Choose your comparison family before examining your own data. See [the assumptions](study/transfer/SKIPCHECK.md).

## Verify the reported results

Run these commands inside `study` using Python 3.12 and an isolated environment. The analyses read saved outcomes, predictions and measured timings. They need no network once the dependencies are installed.

```sh
python -m pip install -r analysis-requirements.txt
python -B transfer/test_skip.py
python -B followup/verify.py
python -B paired_controls.py followup
python -B ctcheck/verify.py results/continuation/4.csv results/frozen/choices.csv
python -B reproduce.py
```

The follow-up check reconstructs 4,342 rows including the worked example. The initial-study check reconstructs 1,520 table rows and verifies the saved model assignments. Enable Python assertions and preserve the files' original line endings for the source checks.

| Paper | Records |
|---|---|
| Figure 2 and Tables 2–3 | [Paired starts](study/followup/raw), [contrasts](study/followup/tables/retention_tests.csv) and [descriptive checks](study/paired_controls.py) |
| Tables 4–5 | [Waveform experiment](study/followup/tables/phase.csv) and [scoring experiment](study/followup/tables/scores.csv) |
| Table 6 and Appendices A–D | [Role comparisons and initial-study tables](study/results/tables) |

See the [simulation guide](study/REPLAY.md) for a full run. The archive excludes model checkpoints, reference images and cached simulator states. The released-model probe uses separate upstream checkpoints and software. Timing results depend on hardware and load.

## Manuscript

The PDF is an anonymous research draft formatted for the UniWorld workshop at ICLR 2027. A human provided the motivating question and direction. AI agents designed and implemented experiments, analyzed outcomes, reviewed literature and wrote the draft. The [AI use statement](paper/backmatter.tex) describes that work. This repository makes no claim of submission, acceptance or human peer review.

[Build the paper](paper/README.md) using the ICLR 2027 template and BibTeX.
