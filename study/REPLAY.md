# Regenerating the simulation records

Run these commands from the study directory. The checks in the repository README work directly with the included scores and records. Simulator regeneration is optional.

## From simulators to decisions

Use an empty workspace and an isolated environment. Commands below use Python 3.12.15 on Windows with one CPU thread per process for numerical libraries unless stated. Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS and MKL_NUM_THREADS to 1 before launching. The complete environment is recorded, including dependencies for the optional released-model run. For the +cpu torch builds use the PyTorch CPU index. The simulator path needs gym-pusht 0.1.8, metaworld 3.1.2 and MuJoCo 3.3.0 with working off-screen OpenGL, plus the analysis dependencies above. Use writable output directories banks and replay outside any prior results tree. The code guards against accidental replacement. Seeds and splits in transfer/banks.md determine the entire raw bank. The 15 large image and trajectory files can be regenerated. Their individual array digests are in results/data/source*.csv.

    python -B transfer/collect.py banks 4 0 1 2 3 4
    python -B transfer/latency.py banks replay/timing pilot 0 1 2 3 4
    python -B transfer/fit.py banks replay/data 0 1 2 3 4
    python -B transfer/audit.py replay freeze
    python -B transfer/latency.py banks replay/timing test 0 1 2 3 4
    python -B transfer/audit.py replay report
    python -B transfer/runfb.py banks replay 0 1 2 3 4
    python -B transfer/extras.py replay summary
    python -B transfer/compare.py replay simple
    python -B transfer/stress.py banks replay/stress 1 2 3 4
    python -B transfer/extras.py replay stress
    python -B transfer/continuation.py banks replay/continuation 4 1 2 3
    python -B transfer/compare.py replay continuation

On other hardware pilot widths and deadline misses can change. To compare deterministic results use the saved timing directory in place of both latency commands. Stress and continuation are separate experiments at fixed width 24. Source locks are in transfer/lock*.txt. They record local file contents, not independently certified dates. Protocol tradeoffs, real task state allowed to the proposal generator, stock controller approaches and calibration rules are explicit in transfer/*.md and pilot/*notes.md, pilot/*protocol.md. The test clocks and predictions were generated in parallel before inspecting test performance. The choice and assignment files were fixed before computing test aggregate tables. The corrected MetaWorld context was frozen before collecting the main MetaWorld banks. The prior renderer hash is in pilot/pre_context_fix.txt.

## Independent checking

The main replay scripts take a software directory, raw bank directory and results directory. Run the following from the archive after generating banks. Assertions must be enabled.

    python -B checks/refit.py transfer banks results
    python -B checks/stock.py transfer banks results
    python -B checks/feedback_choices.py transfer banks results
    python -B checks/rotations.py transfer banks results
    python -B ctcheck/replay.py transfer banks/4_train.npz results/continuation/4.csv

The four checks use original arrays or independent stock rollouts. Refit covers initialization 39801 and the rotation audit uses all saved predictions. The midpoint choices of the follow-up are recomputed during the additional control check. Stock checks sample episodes. These are computational checks.

## Optional released models

For this path put banks, weights and the official jepa-wms source at the same level within a new directory ROOT. The local environment layout used for optional fetch.py was ROOT/env/Scripts/python.exe. Obtain the [official code](https://github.com/facebookresearch/jepa-wms/tree/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0) at the specified commit. The five public checkpoint URLs are in transfer/fetch.py. Verify the files against the hashes in pilot/wmnotes.md before use. Consult the upstream terms for reuse. Weights and upstream software are not redistributed. Only fetch.py contacts public download locations. All training, scoring and inference here ran locally. From a machine with those files already in place run the following with ROOT replaced by its actual local path.

    python -B pilot/wmtest.py ROOT
    python -B transfer/released.py ROOT replay/native
    python -B transfer/extras.py replay released

Run python -B transfer/native_check.py ROOT results to check 36 costs and rankings. See transfer/released.md for the small fixed probe. The CPU implementation uses four threads. Checkpoints are distinct from the matched controlled quartets. Reproducing the original full benchmark would require other data and search settings.


## Continuation studies

To regenerate the outcomes after collecting banks, choose empty destinations. Regenerate the midpoint caches with the phase script. The numerical thread settings in README apply.

    python -B followup/retain.py banks fresh/raw 5
    python -B followup/phase.py banks fresh/phase 3
    python -B followup/isolate.py banks fresh/phase fresh/control 3
    python -B followup/analyze.py fresh fresh/tables retention phase
    python -B followup/cross.py fresh fresh/tables

The 23-candidate comparisons and flexible oracle use the existing paired rows. Run the following to print all four tasks.

    python -B paired_controls.py followup

## Portable diagnostic

Copy transfer/skipcheck.py, transfer/check_continuation.py, transfer/test_skip.py and transfer/SKIPCHECK.md. The two analysis functions need SciPy. Input to check_continuation.py is one row per independent start with four binary fields p, q, replace, keep. The first two are outcomes of both finalists with forced replacement. The others are W with and without the same replacement. Supply the number of pairs of comparisons in your predeclared family. Ten pairs corresponds to the 20 contrasts used for this example, the 4,096 simulated Button Press starts.

    python -B transfer/check_continuation.py followup/tables/example.csv --families 10

The limits assume independent binomial sampling as in the guide. No optional stopping. A sign reversal cannot identify the best checker. A checker that can change the continuation falls outside the fixed two-branch class. Reuse of any exposed starts for new adaptive tests makes those assessments exploratory.
