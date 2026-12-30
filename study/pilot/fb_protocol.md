# Two decisions per start

From the workspace root, put the simulation folder first on the import path. A separate `work/transfer.py` module can shadow that folder.

```python
import sys
sys.path.insert(0, "work/transfer")
import feedback
result = feedback.episode(seed, task, net, width=24)
```

Supply a four-model result of `net.learn`. Task can be `pusht`, a canonical MetaWorld v3 name supported by `mwsim`, or the corresponding integer index in `banks.md`. Width is an integer from 16 through 24 and controls W in both rounds. Run serially inside each process because MetaWorld reuses an environment. The function reads no files, learns no parameters and returns a dictionary of Python numbers and dictionaries.

## Decision rules

| Key | Action selected at the current observation |
| --- | --- |
| p, q | First and second by planner 0 among proposals 0–15 |
| w | Best by planner 0 among the first width proposals |
| w18, w24 | Best by planner 0 among the first 18 or 24 |
| v0, v1, v2, v3 | Prefer Q over P only if its score under the corresponding verifier is higher |
| b0, b1, b2, b3 | Same choice using the sum of planner and verifier scores |

For equal planner scores, earlier proposals win. Verifier 0 shares both encoders with planner 0. Verifier 1 shares the image encoder. Verifiers 2 and 3 use a second image encoder and separate action encoders. They share that second image encoder with each other. All scorers were designed for common training starts. This experiment reuses supplied parameters unchanged.

The offline evaluation scores 24 planner candidates once per distinct decision state and checks only P and Q. The individual rules access only their prescribed subsets. Timing the complete evaluator measures the shared simulation workload. It does not estimate the inference cost of an individual deployed rule.

## Mechanics

Both rounds draw 24 full-length plans. Round one uses the standard seeded reset, observation, geometry and proposal bank. Execute the first half of the chosen plan. Discard the rest. From the actual new state, rerender, regenerate proposals and run the same scoring network. The sampler seed in round two is `(seed << 32) | 0x46424532` for all histories at that start. This gives the policies the same source of random draws. State-dependent geometry and fallback logic can change the resulting proposals. No reward, success, future state or reference frame enters a score.

* **Push-T** executes up to 21 + 42 controls. It stops immediately at coverage above 0.95. The 96 × 96 RGB observations omit the action marker. The new observation uses current pose, velocity and goal. The geometric sampler retains its nominal zero initial velocity assumption for generating target paths. Actual physics carries velocity and contacts across the midpoint. The simulator advances the stock PD update and Pymunk, with a fixed goal geometry and stable polygon order for Shapely coverage. Repeated continuations replay the same reset and first commands, then check the midpoint observation, pusher velocity, prefix quality, success and length. The score is maximum post-action coverage.
* **MetaWorld** executes 14 + 28 controls after the usual unscored approach. The first 14 use public environment steps from the restored integration state, with previous observation and path counter restored. The second decision uses the current frame, hand observation, target, and task sampler. Each continuation uses `mwsim._roll` from that history's midpoint integration state. As in the single-decision bank, all controls run even after success. Quality is maximum post-action reward divided by ten. Success means at least one native success event after the approach.

Both procedures use 1.5 times the maximum number of scored controls in the corresponding single-decision bank. They test one replan with a longer total horizon. Comparing the two formulations directly cannot isolate the effect of extra controls. The new state distribution can also differ from the model's training starts.

## Outputs and interpretation

* `success`, `quality` and `steps` are keyed by rule and apply that rule at both decisions.
* `first_only_success`, `first_only_quality` and `first_only_steps` apply the named rule initially and W at the second decision on the resulting state. W is the same mapping in every branch. The chosen action can differ across states.
* `oracle` is the larger of `first_only_success['p']` and `first_only_success['q']`. It uses outcomes after simulation to measure the opportunity to intervene on the first decision only, under a common W continuation. It does not bound an adaptive intervention at both decisions or a wider initial search.
* `first`, `second` and `first_only_second` hold zero-based plan indices for each rule. Second-round IDs are local to the realized prefix. A value of −1 means termination precluded the second decision. `n_first` counts distinct initial indices, and `n_histories` counts distinct evaluated pairs of indices across both procedures. An early stop counts as a history. The cache is scoped to this call and never merges different prefixes.

Success and step counts are integers. Quality is returned as a Python float after conversion to the float32 precision of the simulation banks. Rules, histories and counterfactuals within a seed are paired observations. One start is one sampling unit.

## Development checks

`work/dev5/fbcheck.py` uses random weights and only Push-T and reach-v3 development seeds 880000–880029. No main data are required. Run from the workspace root with the experiment interpreter, bytecode disabled, caches redirected and single-threaded BLAS. The latest recorded output is in `fbcheck.log`.

For five starts per task, the independent check replays every selected pair uninterrupted with stock simulator steps from a fresh reset. It compares against `net.online` choices, with Q independently read from `net.predict`, and verifies repeatability, success, float32 peak quality and executed lengths. The run covered 25 Push-T histories (1,575 controls) and 21 reach histories (882 controls). It also checked tied scores and a forced early termination sentinel using a synthetic success threshold. No native early success arose in the 30 × 24 development Push-T prefixes inspected. No other task was piloted.

Warm means in the final 30-start timing run were 0.101 s for Push-T and 0.069 s for reach-v3 at width 20. The slowest Push-T call took 0.166 s. These are development timings for a random network. Hardware load, model agreement, contact patterns and the number of distinct selected histories affect throughput. These checks provide no estimate of learned policy performance.
