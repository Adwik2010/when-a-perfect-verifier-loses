"""Offline, deterministic inference checks. All images and actions are synthetic."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transfer"))
from wmpredict import WM


def reference_dinov2(image, root):
    """Direct 12-layer forward from checkpoint tensors, independent of timm."""
    w = torch.load(root / "weights/dinov2_s.pth", map_location="cpu", weights_only=True)
    v = F.conv2d(image, w["patch_embed.proj.weight"], w["patch_embed.proj.bias"], stride=14)
    x = torch.cat([w["cls_token"], v.flatten(2).transpose(1, 2)], 1)
    pos = w["pos_embed"]
    patch = pos[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2)
    patch = F.interpolate(patch, scale_factor=16.1/37, mode="bicubic", antialias=False)
    x = x + torch.cat([pos[:, :1], patch.flatten(2).transpose(1, 2)], 1)

    def norm(v, key):
        return F.layer_norm(v, (384,), w[key+".weight"], w[key+".bias"], 1e-6)

    def linear(v, key):
        return F.linear(v, w[key+".weight"], w[key+".bias"])

    for i in range(12):
        key = f"blocks.{i}."
        qkv = linear(norm(x, key+"norm1"), key+"attn.qkv")
        q, k, v = qkv.view(1, 257, 3, 6, 64).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(1, 257, 384)
        x = x + w[key+"ls1.gamma"] * linear(attn, key+"attn.proj")
        h = F.gelu(linear(norm(x, key+"norm2"), key+"mlp.fc1"))
        x = x + w[key+"ls2.gamma"] * linear(h, key+"mlp.fc2")
    return norm(x, "norm")[0, 1:]


def reference_cost(wm, domain, kind, rgb, prop, actions, goal, goal_prop):
    # Compare official transforms, encode_obs and full-history action alignment
    # against the adapter's standalone encoding and rolling two-frame buffer.
    from app.plan_common.datasets import get_data_stats
    from app.plan_common.datasets.preprocessor import Preprocessor
    from app.plan_common.datasets.transforms import make_transforms
    from evals.simu_env_planning.planning.planning.objectives import ReprTargetDistMPCObjective
    stats = get_data_stats("pusht" if domain == "pt" else "metaworld")
    normalize = ([[0.485, 0.456, 0.406], [0.229, 0.224, 0.225]]
                 if kind == "jepa" else [[0.5] * 3, [0.5] * 3])
    transform = make_transforms(random_horizontal_flip=False, random_resize_scale=(1., 1.),
                                random_resize_aspect_ratio=(1., 1.), normalize=normalize)
    pre = Preprocessor(**{k: torch.tensor(v) for k, v in stats.items()
                          if k.endswith(("_mean", "_std"))}, transform=transform)
    obs = pre.transform_obs({"visual": rgb[None, None], "proprio": prop[None, None]})
    torch.testing.assert_close(wm._pixels(rgb), obs["visual"][0], rtol=0., atol=0.)
    model = wm.model
    start = model.encode_obs(obs)
    target = model.encode_obs(pre.transform_obs({"visual": goal[None, None],
                                                 "proprio": goal_prop[None, None]}))
    v, p = start["visual"], start["proprio"]
    a = pre.normalize_actions(torch.tensor(actions))
    a = model.encode_act(a)
    for end in range(1, a.shape[1]+1):
        pred_v, _, pred_p = model.forward_pred(v[:, -2:], a[:, :end][:, -2:], p[:, -2:])
        v = torch.cat([v, pred_v[:, -1:]], 1)
        p = torch.cat([p, pred_p[:, -1:]], 1)
    obj = ReprTargetDistMPCObjective({}, target, alpha=0.1)
    full = TensorDict({"visual": v.transpose(0, 1), "proprio": p.transpose(0, 1)})
    return obj(full, a.transpose(0, 1))


@torch.no_grad()
def check(root, domain, kind):
    wm = WM(root, domain, kind)
    rng = np.random.default_rng(81749)
    rgb = rng.integers(0, 256, (230, 320, 3), dtype=np.uint8)
    goal = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    x = wm.encode(rgb)
    g = wm.encode(goal)
    assert x.shape == g.shape == (256, 384)
    assert wm.epoch == 50
    ref = reference_dinov2(wm._pixels(rgb), root)
    torch.testing.assert_close(x, ref, rtol=1e-5, atol=1e-5)
    initial = [249, 160, 10, -3] if domain == "pt" else [.04, .65, .15, .9]
    prop = np.asarray(initial, dtype=np.float32)
    goal_prop = prop + wm.prop_std.numpy() * .25
    a = rng.uniform(-1, 1, (4, 15, wm.action_dim)).astype(np.float32)
    if domain == "pt":
        a *= .3
    a[3] = a[0]
    wm.rollout(x, prop, a[:, :5])  # warm-up
    t = time.perf_counter()
    pred = wm.rollout(x, prop, a[:, :5])
    one = time.perf_counter()-t
    assert pred.shape == (4, 256, 384) and pred.isfinite().all()
    delta = (pred[0] - pred[1]).square().mean().sqrt().item()
    assert delta > 1e-5
    torch.testing.assert_close(pred[0], pred[3])
    t = time.perf_counter()
    scores = wm.score(x, prop, a, g, goal_prop)
    three = time.perf_counter()-t
    assert scores.shape == (4,) and scores.isfinite().all()
    torch.testing.assert_close(scores[0], scores[3])
    check = reference_cost(wm, domain, kind, rgb, prop, a[:1], goal, goal_prop)
    torch.testing.assert_close(scores[:1], check, rtol=1e-5, atol=1e-6)
    try:
        wm.rollout(x, prop, a[:, :9])
    except ValueError:
        pass
    else:
        raise AssertionError("partial chunk must not be discarded")
    print(domain, kind, "encode_max_abs", float((x-ref).abs().max()),
          "cost_abs", float((scores[:1]-check).abs().max()), "action_rms", delta,
          "one_chunk_s", round(one, 4), "three_chunks_s", round(three, 4), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for d in ("pt", "mw"):
        for k in ("jepa", "dino"):
            check(Path(sys.argv[1]).resolve(), d, k)
