# MetaWorld continuation protocol and checks

Frozen work/transfer/mwsim.py SHA256 C42DDB1CE8CB7031B6072F8D2F3EC82E8379757C7012D4A124C406DA7D0B1234. Tested with MetaWorld 3.1.2 and MuJoCo 3.3.0. Use serial calls within each process because MuJoCo and OpenGL contexts are cached by task.

## What the experiment measures

Each decision is an open-loop 28-control continuation after one common scripted approach. This is a proxy for choosing a continuation from near the task interaction. It excludes the challenge of finding the approach from reset. Each proposal can use the task name and the observable start state, including object and goal positions, even if a model receives only image and proprioception. Candidate actions never query the simulator. A candidate is a four-dimensional constant command plus a single sinusoidal cycle, with Gaussian coefficients, clipped to the native action interval. The task-specific means and scales are in _bank. Independent random numbers per candidate come from NumPy default_rng seeded by the start seed, 90831 and the task index within MetaWorld. Increasing k preserves earlier proposals.

Task | Prefix length | Common approach
---|---:|---
reach-v3 | 14 | Move halfway from the initial hand position toward the target with 5 cm fingertip compensation.
push-v3 | 38 | Align above the puck, descend, close the gripper, begin moving toward the target for 6 controls.
drawer-open-v3 | 35 | Align above the handle and descend with an open gripper.
button-press-v3 | 32 | Move to a point about 9 cm in front of the button.

The first three action coordinates command mocap position increments up to 1 cm per coordinate per control. Physical displacement depends on the simulator. Workspace limits in metres are [-0.5,0.5] for x, [0.4,1] for y and [0.05,0.5] for z. The fourth coordinate commands opposing gripper actuators. All four native action ranges are [-1,1], so denormalize is identity. Control frequency is 80 Hz with five MuJoCo steps per control. The continuation lasts 0.35 seconds. The score is the maximum v2 dense reward after any of the 28 controls divided by ten. Success means the official success event happened at least once over those controls. The approach earns no credit. Simulation continues after success to record the 18 current-frame fields of the final observation. No outcomes are filtered.

## Inputs and replay

Each seed sets the environment RNG with env.seed, samples one legal vector from its reset space with native separation rejection and freezes it across both internal reset_model calls. Original model body and site positions and mjData are restored at each start. A new seed draws a fresh task instance. Each continuation restores mjSTATE_INTEGRATION including warm start, mocap, actuator and time variables. The fast path advances the same physics and extra forward pass as stock step. It reads only current fields required for rewards. Reach and push have batched reward and success equivalents. Drawer and button call the stock evaluate_state directly.

The 39 start fields contain current and previous observations plus target XYZ. prop is the four current hand XYZ and aperture fields. Each 224 by 224 RGB image follows the jepa-wms camera setup using corner2 at [0.75,0.075,0.7], default 60 degree field of view and a vertical flip after Gym rendering. Optional goal_frame replays the corresponding stock controller from the same seeded reset for exactly 160 actions and renders the final frame. This is a separate demonstration and adds task-specific information. It may fail to show the goal. No stopping, reward, success, branch selection or outcome filtering is used in producing it.

## Verification and exposed development

Run mwcheck.py from the workspace root or alongside mwsim.py. It compares the fast path against uninterrupted public env.step executions from independent resets on seeds 860000, 860001, 860017, 860026 for both development tasks. The two sets of 12 candidates on each of four seeds produced 2,688 control intervals. Every reward, success flag, decision observation and final observation matched exactly here. It also compares images and records after reseeding, changing tasks, widening the bank, repeating and reordering indices. See mwcheck.log. The held-out checks in mwsmoke.py use only unscored rendering and restoration of integration state, with no reward or success query. See mwsmoke.log.

Development seeds 860000 through 860014 exposed the first 20 candidates per task. An initial push prefix of 32 steps produced seven all-failure starts out of 15. The six further approach controls reduced this to one. Final development counts were 77/300 successes on reach and 127/300 on push. These are dependent branches of exposed development starts and are unsuitable for estimating generalization. Warm single-process timings here were approximately 0.064 s and 0.145 s per 20-candidate start respectively, excluding optional goal_frame and first-time compilation and rendering overhead. Contact-rich simulation can cost substantially more. The two transfer tasks had no outcome inspection during development.
