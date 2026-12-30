"""CPU inference for four released facebook/jepa-wms simulation checkpoints.

Needs a local checkout of facebookresearch/jepa-wms at ROOT/jepa-wms and
ROOT/weights/{dinov2_s,pt_jepa,pt_dino,mw_jepa,mw_dino}.pth. No model hub,
training dataset, decoder, or simulator is loaded. All outputs are predictions.
"""
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from timm.models.vision_transformer import vit_small_patch14_dinov2


# The four simulation configs selected by the upstream hubconf.py registry.
# The MW JEPA filename contains r256, but the actual encoder input is 224.
_EVAL = {
    ("pt", "jepa"): "pt_L2_cem_sourcedset_H6_nas6_ctxt2_r224_alpha0.1_ep96_decode.yaml",
    ("pt", "dino"): "pt_L2_cem_sourcedset_H6_nas6_ctxt2_r224_alpha0.1_ep96_decode.yaml",
    ("mw", "jepa"): "reach-wall_L2_cem_sourcexp_H6_nas3_ctxt2_r256_alpha0.1_ep48_decode.yaml",
    ("mw", "dino"): "reach_L2_cem_sourcexp_H6_nas3_ctxt2_r224_alpha0.1_ep48_decode.yaml",
}


class _PatchEncoder(torch.nn.Module):
    """Frozen DINOv2 ViT-S/14, without the CLS output or the unused mask token."""
    def __init__(self, path):
        super().__init__()
        weights = torch.load(path, map_location="cpu", weights_only=True)
        weights.pop("mask_token")
        # Match facebookresearch/dinov2's interpolate_pos_encoding for the
        # non-register model. timm's default resampling uses different settings.
        pos = weights["pos_embed"]
        grid = pos[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, scale_factor=(16.1 / 37,) * 2,
                             mode="bicubic", align_corners=False, antialias=False)
        weights["pos_embed"] = torch.cat((pos[:, :1], grid.flatten(2).transpose(1, 2)), 1)
        self.vit = vit_small_patch14_dinov2(pretrained=False, img_size=224, num_classes=0)
        self.vit.load_state_dict(weights, strict=True)

    def forward(self, images):
        return self.vit.forward_features(images)[:, 1:]


def _build(weights, cfg, n_actions):
    """Instantiate the predictor branches from app/vjepa_wm/utils.init_video_model."""
    from app.plan_common.models.AdaLN_vit import vit_predictor_AdaLN
    from app.plan_common.models.prop_embedding import ProprioceptiveEmbedding
    from app.plan_common.models.vit import ViTPredictor
    m = cfg["pretrain_kwargs"]
    a, p, predictor = (m[k] for k in ("action_encoder", "proprio_encoder", "predictor"))
    common = dict(num_frames=m["num_frames_pred"], tubelet_size=1)
    proprio = ProprioceptiveEmbedding(**common, in_chans=4, embed_dim=p["proprio_emb_dim"],
                                     shift_input=False)
    if predictor["pred_type"] == "AdaLN":
        action = None
        pred = vit_predictor_AdaLN(
            **common, img_size=224, patch_size=14, embed_dim=384,
            predictor_embed_dim=predictor["pred_embed_dim"], depth=predictor["pred_depth"],
            num_heads=predictor["pred_num_heads"], use_rope=predictor["use_rope"],
            local_window=(m["attn"]["local_window_time"], -1, -1),
            action_dim=n_actions, proprio_dim=4, proprio_encoder_inpred=False,
            proprio_emb_dim=p["proprio_emb_dim"], action_encoder_inpred=True)
    elif predictor["pred_type"] == "dino_wm":
        action = ProprioceptiveEmbedding(**common, in_chans=n_actions, embed_dim=a["action_emb_dim"],
                                        shift_input=False)
        pred = ViTPredictor(
            num_frames=m["num_frames_pred"], num_patches=256,
            dim=predictor["pred_embed_dim"] + p["proprio_emb_dim"] + a["action_emb_dim"],
            depth=predictor["pred_depth"], heads=predictor["pred_num_heads"],
            mlp_dim=2048, dropout=0.1, use_sdpa=predictor.get("use_sdpa", False))
    else:
        raise ValueError("Unrecognized predictor")
    for name, model in (("predictor", pred), ("action_encoder", action), ("proprio_encoder", proprio)):
        if model is not None:
            sd = {key.removeprefix("module."): tensor for key, tensor in weights[name].items()}
            model.load_state_dict(sd, strict=True)
    return dict(predictor=pred, action_encoder=action, proprio_encoder=proprio)


class WM:
    """One initial observation and K open-loop sequences, each in groups of five.

    Push-T controls are (target_xy - agent_xy) / 100 in a 512-unit workspace.
    Proprioception is [x, y, vx, vy]. MetaWorld controls are the environment's
    [dx, dy, dz, gripper] inputs, and proprioception is observation[:4].
    Both inputs are supplied BEFORE normalization. Images are RGB uint8 HWC.
    """
    def __init__(self, root, domain, kind):
        root = Path(root).resolve()
        repo = root / "jepa-wms"
        config = repo / "configs/evals/simu_env_planning" / domain / f"{kind}-wm" / _EVAL[domain, kind]
        cfg = yaml.safe_load(config.read_text(encoding="utf-8"))["model_kwargs"]
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from app.plan_common.datasets import get_data_stats
        from app.vjepa_wm.video_wm import VideoWM

        stats = get_data_stats({"pt": "pusht", "mw": "metaworld"}[domain])
        self.action_dim = stats["action_dim"]
        self.action_mean, self.action_std, self.prop_mean, self.prop_std = (
            torch.tensor(stats[k], dtype=torch.float32) for k in
            ("action_mean", "action_std", "proprio_mean", "proprio_std"))
        self.mean, self.std = (torch.tensor(v).view(1, 3, 1, 1) for v in cfg["data_aug"]["normalize"])
        self.window = cfg["wrapper_kwargs"]["ctxt_window"]
        self.skip = cfg["data"]["custom"]["frameskip"]
        m = cfg["pretrain_kwargs"]
        assert self.skip == 5 and self.window == 2 and cfg["data"]["img_size"] == 224
        assert m["visual_encoder"]["enc_version"] == "dinov2_vits14"
        path = root / "weights"
        # Construction initializes parameters before strict loading. Preserve
        # the caller's CPU RNG so loading a checker cannot perturb proposals.
        with torch.random.fork_rng(devices=[]):
            enc = _PatchEncoder(path / "dinov2_s.pth")
            weights = torch.load(path / f"{domain}_{kind}.pth", map_location="cpu", weights_only=True)
            self.epoch = int(weights["epoch"])
            self.model = VideoWM(
                encoder=enc, **_build(weights, cfg, self.action_dim * self.skip),
                enc_type="dino", pred_type=m["predictor"]["pred_type"],
                action_dim=self.action_dim * self.skip, proprio_dim=4, grid_size=16,
                tubelet_size_enc=1, img_size=224, action_skip=1, frameskip=self.skip,
                action_conditioning=m["action_conditioning"], proprio_encoding="feature",
                action_tokens=m["action_encoder"]["action_tokens"], proprio_tokens=0,
                action_encoder_inpred=m["action_encoder"]["action_encoder_inpred"],
                device=torch.device("cpu"), **m["wm_encoding"]).eval().requires_grad_(False)

    def _pixels(self, rgb):
        # Deterministic center-square evaluation crop and bilinear resize, as
        # in hubconf.make_transforms with scale and aspect both fixed to one.
        x = torch.as_tensor(np.ascontiguousarray(rgb))
        if x.dtype != torch.uint8 or x.ndim != 3 or x.shape[-1] != 3:
            raise ValueError("Expected a uint8 RGB image [height,width,3]")
        h, w = x.shape[:2]
        side = min(h, w)
        top, left = (h-side)//2, (w-side)//2
        x = x[top:top+side, left:left+side].permute(2, 0, 1).contiguous()[None].float() / 255
        x = F.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
        return (x - self.mean) / self.std

    @torch.inference_mode()
    def encode(self, rgb):
        """Return [256,384] normalized patch tokens for an RGB image."""
        return self.model.encoder(self._pixels(rgb))[0]

    def _proprio(self, prop):
        x = torch.as_tensor(prop, dtype=torch.float32)
        if x.shape != (4,) or not x.isfinite().all():
            raise ValueError("Expected a single finite four-component proprioceptive vector")
        return self.model.encode_proprio(((x - self.prop_mean) / self.prop_std)[None, None])

    @torch.inference_mode()
    def rollout(self, encoded, prop, actions, *, return_prop=False):
        """Predict the last patch grid [K,256,384] from actions [K,5*n,A].

        return_prop also returns the predicted proprioceptive features [K,256,P].
        No intermediate observation or realized outcome is used.
        """
        a = torch.as_tensor(actions, dtype=torch.float32)
        if (a.ndim != 3 or a.shape[-1] != self.action_dim or a.numel() == 0
                or a.shape[1] % self.skip or not a.isfinite().all()):
            raise ValueError(f"Expected finite nonempty actions [K,5*n,{self.action_dim}]")
        if encoded.shape != (256, 384):
            raise ValueError("Expected a single initial patch grid [256,384]")
        k, n = a.shape[0], a.shape[1] // self.skip
        a = ((a - self.action_mean) / self.action_std).reshape(k, n, -1)
        a = self.model.encode_act(a)
        v = encoded.reshape(1, 1, 1, 16, 16, 384).expand(k, -1, -1, -1, -1, -1)
        p = self._proprio(prop).expand(k, -1, -1, -1)
        # Equivalent to EncPredWM.unroll, retaining only the current window.
        for end in range(1, n+1):
            recent = a[:, max(0, end-self.window):end]
            pv, _, pp = self.model.forward_pred(v, recent, p)
            if end < n:
                v = torch.cat((v[:, -1:], pv[:, -1:]), dim=1)
                p = torch.cat((p[:, -1:], pp[:, -1:]), dim=1)
        visual = pv[:, -1].reshape(k, 256, 384)
        if return_prop:
            return visual, pp[:, -1]
        return visual

    @staticmethod
    def distance(pred, goal_encoded):
        """Visual term of ReprTargetDistMPCObjective (mean squared L2)."""
        return (pred - goal_encoded).square().mean(dim=(-2, -1))

    @torch.inference_mode()
    def score(self, encoded, prop, actions, goal_encoded, goal_prop=None):
        """One predicted cost per plan. Supply goal_prop for the full L2 objective."""
        v, p = self.rollout(encoded, prop, actions, return_prop=True)
        cost = self.distance(v, goal_encoded)
        if goal_prop is not None:
            cost += 0.1 * self.distance(p, self._proprio(goal_prop)[0, 0])
        return cost
