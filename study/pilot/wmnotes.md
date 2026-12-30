# Pretrained latent prediction checks

The adapter in `transfer/wmpredict.py` uses the [JEPA-WMs release](https://github.com/facebookresearch/jepa-wms/tree/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0). Place that checkout at `ROOT/jepa-wms`. All four predictors report epoch 50. The files in `ROOT/weights` were obtained from [Meta's model repository](https://huggingface.co/facebook/jepa-wms/tree/main) and the [DINOv2 ViT-S/14 release](https://github.com/facebookresearch/dinov2#pretrained-models). The table gives the SHA-256 values observed at download.

| Local file | Source filename | SHA-256 |
|---|---|---|
| pt_jepa.pth | jepa_wm_pusht.pth.tar | 9beca3eafe0739c3b3adb5d734fa435ccbda0fea8a65d53d4cccec176aaaa0eb |
| pt_dino.pth | dino_wm_pusht.pth.tar | 8ec9cb05f22812d7f12e3c216b0637f41641055c0653e503e2746edb981b550f |
| mw_jepa.pth | jepa_wm_metaworld.pth.tar | c3297772c7af4e84c28bd0c0937e22398a888848305014bb3ab3f1508a310bd8 |
| mw_dino.pth | dino_wm_metaworld.pth.tar | eab6e241f732db986f98ad224115ed7949ab4ff3f6cc8bc8f95b273cdb9e5d13 |
| dinov2_s.pth | dinov2_vits14_pretrain.pth | b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9 |

## Inference

Use `WM(root, domain, kind)` with domain `pt` or `mw` and kind `jepa` or `dino`. The adapter accepts a single initial RGB uint8 frame in HWC layout. Both families use the same frozen DINOv2 ViT-S/14 weights, but JEPA-WM uses ImageNet RGB statistics and DINO-WM uses 0.5 for each mean and standard deviation. Encode each image separately for the two families. Both use 224 pixels per side, including the MetaWorld JEPA config whose filename mentions 256.

Supply low-level controls as a K × T × A array before z-scoring. T must be a positive multiple of five. The caller chooses the horizon. The adapter never silently pads or discards controls. In Push-T, A = 2 and each relative input is (absolute target − pre-control agent position) / 100 in the 512-unit coordinate system. If converting a candidate sequence before execution, use a prospective position estimate and keep subsequent realized positions out of the model input. Supply the initial agent’s x, y, vx and vy. In MetaWorld, A = 4 and the input is the environment action. Supply the first four observation entries. The [upstream registry](https://github.com/facebookresearch/jepa-wms/blob/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0/app/plan_common/datasets/__init__.py) provides all action and proprioception normalization statistics.

```python
import torch
from wmpredict import WM

torch.set_num_threads(4)
wm = WM(root, "pt", "jepa")
start = wm.encode(rgb)
goal = wm.encode(goal_rgb)
visual = wm.rollout(start, prop, actions)
visual_cost = wm.distance(visual, goal)
# Alternative when goal proprioception is available and appropriate
joint_cost = wm.score(start, prop, actions, goal, goal_prop)
```

The visual cost averages squared errors over 256 patches × 384 channels in the final prediction. Passing a goal proprioceptive vector to `score` adds 0.1 times the mean squared error of the predicted proprioceptive features, matching the [released L2 objective](https://github.com/facebookresearch/jepa-wms/blob/13cf1d9c7e476f53c17714d2e0f1dc239a883ce0/evals/simu_env_planning/planning/planning/objectives.py). Lower is better. These are model predictions. Evaluate actual candidate quality by separate simulator execution.

## Implementation boundaries

The adapter directly instantiates the release's six-layer AdaLN and ViTPredictor models, proprioceptive and action embeddings, and VideoWM. It strictly loads model parameters using weights-only CPU reads. It uses a local timm backbone and [Meta's positional interpolation rule](https://github.com/facebookresearch/dinov2/blob/main/dinov2/models/vision_transformer.py#L167-L199) including the 0.1 offset, excluding the unused mask token. The model starts with one frame. Each subsequent prediction uses at most two frames, with visual and proprioceptive features supplied by earlier predictions. The adapter retains only that window. Inference runs in CPU float32. The upstream CEM planner, optional decoders and full evaluation harness are outside this adapter.

## Synthetic checks

Run `python -X utf8 -B dev5/wmtest.py ROOT` from the directory containing `transfer` and `dev5`. Tested with Python 3.12, torch 2.16.0+cpu, torchvision 0.29.2+cpu, timm 1.0.32, NumPy 2.6.0, PyYAML 6.0.5, tensordict 0.16.2, einops 0.8.2, matplotlib 3.11.2 and tqdm 4.70.2. See `wmtest.log` for raw checks.

Each check compares image preprocessing to the upstream transform, verifies the local encoder against a direct twelve-layer tensor forward using the same weights, and checks a three-step prediction against a separate full-history loop calling VideoWM and the original objective. The reference loop shares the predictor and encoder with the adapter. This checks the wrapper and batching. It does not independently reproduce a published benchmark. All four preprocessing and encoder checks agreed exactly on the synthetic input. Changing the action changed each model's prediction, and repeated identical actions in the batch gave matching predictions. Partial chunks were rejected.

| Domain and predictor | Absolute difference in joint cost | RMS change between two predictions | 5 controls, seconds | 15 controls, seconds |
|---|---:|---:|---:|---:|
| Push-T JEPA-WM | 4.77e-7 | 0.3000 | 0.256 | 1.224 |
| Push-T DINO-WM | 9.54e-7 | 0.1731 | 0.402 | 2.570 |
| MetaWorld JEPA-WM | 4.77e-7 | 0.1653 | 0.266 | 1.694 |
| MetaWorld DINO-WM | 0 | 0.0836 | 0.434 | 1.698 |

The timing columns each record a single warmed batch of four synthetic plans with four CPU threads under concurrent load. The shorter call returned features. The longer call also computed the joint objective. Both exclude RGB encoding. Use these values only to assess feasibility. They provide no estimate of deployed latency or task performance.
