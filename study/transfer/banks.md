# Independent simulation banks · 29 December 2026

The earlier 640 cohorts, the shortlist follow-up and the pilots are exposed. The task list, labels and seeds below are fixed before accessing new scores. Push-T (index 0) is the development family. MetaWorld reach-v3 and push-v3 (1, 2) have implementation pilots. Keep drawer-open-v3 and button-press-v3 (3, 4) as the untouched transfer tasks for the allocation rule. A model trained on each task's training starts and selection calibrated on its own calibration starts is task-specific. Transfer refers to freezing the procedure and its hyperparameters across tasks. There is no claim of novel tasks for downloaded models.

Each task index i has base seed 900000 + 10000i. Draw exactly the following without replacing failures. All branches of a single start stay together. Each pilot, including 850000–850039 and 850100–850323 on Push-T, 860000–860029 for engineering the MetaWorld adapter and any other declared pilots must lie outside these ranges.

| Group | First seed relative to base | Number of starts | Plans per start | Use |
|---|---:|---:|---:|---|
| train | 0 | 512 | 8 | 320 common dynamics training starts then 96 planner and 96 checker readout starts |
| cal | 1000 | 512 | 24 | policy design and evaluation budget comparisons |
| test | 2000 | 768 | 24 | untouched evaluation with decisions fixed on calibration |

Collect by explicit seeds, independent of model scores. All proposals can use observable start geometry. No expert action or rendering from the future of a candidate can enter a decision. The stock Push-T simulator starts at reset and executes up to 42 absolute position targets. Each MetaWorld outcome counts only 28 controls following a common approach. This is one choice between complete continuations, no receding horizon or repeated intervention claim. Each primary endpoint is the native success indicator at any step of the evaluated plan. Also store continuous peak coverage or peak reward divided by ten, full-plan terminal state labels, start frames and actions. No exclusions for infeasible starts, duplicates, odd proposals or already successful prefix states. Score usage and physical branch count for an offline replay are different quantities. Cache labels for all actions for audit. Strictly hide from each rule all outcomes it would not have paid to see. Do not tune criteria to transfer observations.

Collection may run before the analysis lock. Only timing and failure logs may be examined for new data until fitting and analysis choices are fixed. The two simulators and sampler are hashed before each main run. Automatic restart only for execution failures with the same inputs. Each transfer task and intervention remains separate. The frozen base seeds have no overlap with prior studies.
