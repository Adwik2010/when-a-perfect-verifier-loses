# PushT development checks

Only seeds 850000–850039 were used. The installed environment was gym-pusht 0.1.8, Gymnasium 1.4.0, NumPy 2.6.0, Pymunk 6.11.1, Shapely 2.2.0 and Pygame 2.6.1. Run the two scripts with Python from an environment containing these dependencies. They add the sibling `transfer` directory to the module search path.

```
python -X utf8 -B pushsmoke.py
python -X utf8 -B pushconvert_smoke.py
```

## What the sampler knows

The proposal generator uses the reset agent and object poses, the goal, known T geometry, mass and inertia, and the nominal position controller. Every branch starts from the same stock reset seed with no warmup controls. The generator is privileged even if a later scorer uses only images, proprioception and actions.

The idealized planner uses two consecutive pushes. During one push it assumes a constant contact lever arm ℓ in the block frame. It approximates rotation as dθ = ℓ ds / 3000 for displacement ds along the current face normal. Integration yields a circular arc. The planner grids over the first turn and pairs of normals, solves a two-dimensional linear system for the two travel distances, and checks the lever arms against the T faces. It draws uniformly from feasible plans with probability 0.87 when any exist, routes approximately around the T between contacts, and adds a small random position offset. Otherwise it proposes a noisy direct push toward the goal. It inverts the nominal action controller and clips the resulting absolute targets to [0,512]. Arc feasibility does not guarantee contact, obstacle clearance, or success under actual physics. Simulator transitions and candidate outcomes are absent from this computation.

## Labels and replay

Each bank has 24 plans of 42 controls in the development checks. The simulator executes a prefix ending at the first success or the final control. Quality is maximum post-action raw coverage, distinct from reward, which clips coverage divided by 0.95. Success uses the stock strict coverage >0.95 test. Stored actions retain the full plan even on early success. Only the executed prefix has ground truth. The `contact` diagnostic counts steps with any stock contact including walls.

Across 960 branches, 238 succeeded. At least one succeeded on 37 of 40 starts. Mean peak coverage was 0.7050, mean within-start standard deviation was 0.2689 and mean best-of-24 coverage was 0.9622. Reordering, duplication, shorter banks and larger banks reproduced every checked array exactly on four starts. Separate registered Gymnasium instances matched the start pixels and independently replayed selected trajectories. See `pushsmoke.log`. These are development results.

## Decision-time adapter

The agent is kinematic. For each axis, a 0.01-second substep takes v′ = 0.8v + target − x and x′ = x + 0.01v′. Raising this affine update to the tenth power gives one full control transition. Thus `pushconvert.relative_actions` can compute the target minus the pre-action agent position using only initial proprioception and planned absolute targets. Its output is in raw pixels. Divide by 100 if the downstream model expects those units. No success flags, execution lengths, future agent observations or post-action states enter this conversion.

Across 40,308 valid steps, the maximum absolute error in predicted agent coordinates was below 4.55 × 10⁻¹³ pixels. All 40 starts matched the simulator's pre-decision inputs at every tested bank size. The median wall times for 24 plans were 8.66 ms to render and generate, then 0.47 ms for relative conversion. These single-worker measurements on a shared machine exclude reset, simulator rollouts and model inference. See `pushconvert_smoke.log` for other sizes and percentiles. The independent full replay benchmark in `pushsmoke.log` took a median 0.426 s per bank.
