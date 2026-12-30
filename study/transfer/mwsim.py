"""Single-decision MetaWorld v3 continuation banks (MetaWorld 3.1.2, MuJoCo 3.3).

One reusable environment per task and process. Use serially within a process.
The bank has no access to outcomes or reference images. It sees the task
name and branch-start state, including object and target coordinates.
"""
import atexit
import warnings

import mujoco as mj
import numpy as np
from metaworld.env_dict import ALL_V3_ENVIRONMENTS
from metaworld.policies import ENV_POLICY_MAP

TASKS = ("reach-v3", "push-v3", "drawer-open-v3", "button-press-v3")
HORIZON = 28
_STATE = mj.mjtState.mjSTATE_INTEGRATION
_CACHE = {}


@atexit.register
def close():
    # Gym closes GLFW globally on the first viewer.close(). Release each
    # offscreen context before calling close on any environment.
    for e, _, _ in _CACHE.values():
        for viewer in e.mujoco_renderer._viewers.values():
            viewer.free()
    for e, _, _ in _CACHE.values():
        e.close()
    _CACHE.clear()


def denormalize(actions):
    """Identity. MetaWorld consumes [-1,1] XYZ increments and grip effort."""
    a = np.asarray(actions, dtype=np.float32)
    if a.shape[-1] != 4 or not np.all(np.abs(a) <= 1):
        raise ValueError("Expected bounded four-dimensional MetaWorld actions")
    return a


def _reset(seed, task):
    if task not in TASKS:
        raise ValueError(task)
    if task not in _CACHE:
        e = ALL_V3_ENVIRONMENTS[task](render_mode="rgb_array", camera_name="corner2",
                                     width=224, height=224)
        e.model.cam_pos[2] = [.75, .075, .7]  # Meta jepa-wms MetaWorldWrapper
        e._partially_observable = False
        del e.sawyer_observation_space
        e._set_task_called = True
        _CACHE[task] = e, e.model.body_pos.copy(), e.model.site_pos.copy()
    e, bodies, sites = _CACHE[task]
    e.model.body_pos[:] = bodies
    e.model.site_pos[:] = sites
    mj.mj_resetData(e.model, e.data)
    e.seed(int(seed))  # Unlike env.reset(seed=...), sets the RNG used below.
    # Sample one legal reset vector and freeze it across both reset_model
    # calls in SawyerXYZEnv.reset. This also avoids stale drawer positions.
    e.seeded_rand_vec = True
    e._freeze_rand_vec = False
    while True:
        v = e._get_state_rand_vec()
        if task not in TASKS[:2] or np.linalg.norm(v[:2]-v[3:5]) >= .15:
            break
    e._freeze_rand_vec = True
    obs, _ = e.reset()
    return e, obs


def _frame(e):
    # Gym switches contexts between modes, but not between task instances.
    viewer = e.mujoco_renderer._viewers.get("rgb_array")
    if viewer is not None:
        viewer.make_context_current()
    rgb = e.render()[::-1].copy()
    if rgb.shape != (224, 224, 3) or not rgb.any():
        raise RuntimeError("Invalid MetaWorld frame")
    return rgb


def _advance(e, action):
    # Same integrator, mocap update, gripper controls and extra forward pass
    # as SawyerXYZEnv.step. No reward, observation clipping or early stopping.
    e.set_xyz_action(action[:3])
    e.do_simulation([action[-1], -action[-1]], e.frame_skip)
    mj.mj_forward(e.model, e.data)


def goal_frame(seed, task="reach-v3"):
    """Independent stock-policy reference frame, fixed step 160, unfiltered."""
    e, obs = _reset(seed, task)
    controller = ENV_POLICY_MAP[task]()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"Constant.*may be too high.*")
        for _ in range(160):
            a = np.clip(controller.get_action(obs), -1, 1).astype(np.float32)
            _advance(e, a)
            obs = np.clip(e._get_obs(), e.sawyer_observation_space.low,
                          e.sawyer_observation_space.high)
    return _frame(e)


def _prefix(e, obs, task):
    """Fixed-duration approach using task geometry known at reset."""
    obj, goal = obs[4:7], obs[-3:]
    if task == "reach-v3":
        plans = [(14, .50*(goal+[0., 0., .05]+e.hand_init_pos), 0.)]
    elif task == "push-v3":
        p = obj+[-.005, 0., .038]
        direction = goal[:2]-obj[:2]
        follow = p + np.r_[.06*direction/np.max(np.abs(direction)), 0.]
        plans = [(13, np.r_[p[:2], .19], 0.), (7, p, 0.), (12, p, .6), (6, follow, .7)]
    elif task == "drawer-open-v3":
        p = obj+[-.003, -.005, .004]
        plans = [(19, np.r_[p[:2], .20], -1.), (16, p, -1.)]
    else:
        plans = [(32, obj+[-.003, -.094, .001], 0.)]
    prefix = []
    for stage, (steps, target, effort) in enumerate(plans):
        for j in range(steps):
            if stage == len(plans)-1 and j == steps-1:
                e._get_obs()  # Populate the previous-frame half of obs.
            a = np.empty(4, np.float32)
            a[:3] = np.clip((target-e.data.mocap_pos[0])/e.action_scale, -1, 1)
            a[3] = effort
            prefix.append(a)
            _advance(e, a)
    return np.asarray(prefix)


def _bank(seed, obs, task, k):
    # Each row is an independent draw. No normalization across candidates.
    rng = np.random.default_rng([int(seed), 90831, TASKS.index(task)])
    z = rng.normal(size=(k, 8))
    obj, goal = obs[4:7], obs[-3:]
    wave = np.sin(np.linspace(0., 2*np.pi, HORIZON, endpoint=False))
    if task == "reach-v3":
        delta = goal + [0., 0., .05] - obs[:3]
        base = (delta + z[:, :3]*.061)/.21
        scale = [.13, .13, .13]
        grip = .35*z[:, 3]
    elif task == "push-v3":
        d = goal[:2] - obj[:2]
        d = d / np.max(np.abs(d))
        base = np.c_[d[0]+.31*z[:, 0], d[1]+.24*z[:, 1], .11*z[:, 2]]
        scale = [.16, .10, .07]
        grip = .60+.41*z[:, 3]
    elif task == "drawer-open-v3":
        base = np.c_[.24*z[:, 0], -1.+.24*z[:, 1], .22*z[:, 2]]
        scale = [.14, .15, .10]
        grip = -.85+.48*z[:, 3]
    else:
        base = np.c_[.32*z[:, 0], .86+.27*z[:, 1], .30*z[:, 2]]
        scale = [.18, .12, .15]
        grip = .07+.37*z[:, 3]
    a = np.empty((k, HORIZON, 4), dtype=np.float32)
    a[:, :, :3] = base[:, None, :] + wave[None, :, None]*(scale*z[:, 4:7])[:, None, :]
    a[:, :, 3] = grip[:, None] + .15*wave*z[:, 7:8]
    return np.clip(a, -1, 1)


def _start(seed, task):
    e, obs = _reset(seed, task)
    prefix = _prefix(e, obs, task)
    obs = np.clip(e._get_obs(), e.sawyer_observation_space.low, e.sawyer_observation_space.high)
    return e, obs, prefix


def _snapshot(e):
    s = np.empty(mj.mj_stateSize(e.model, _STATE))
    mj.mj_getState(e.model, e.data, s, _STATE)
    return s


def _tolerance(x, lo, hi, margin):
    # MetaWorld tolerance(..., sigmoid="long_tail", value_at_margin=.1).
    delta = np.maximum(lo-x, x-hi)
    ratio = np.divide(delta, margin, out=np.full_like(delta, np.inf), where=margin!=0)
    return np.where(delta <= 0, 1., 1./(1.+(3.*ratio)**2))


def _ham(a, b):
    prod = a*b
    den = a+b-prod
    return np.divide(prod, den, out=np.zeros_like(prod), where=den>0)


def _scores(e, x, a):
    # Batched equivalents of MetaWorld v2 dense rewards for reach and push.
    norm = lambda v: np.linalg.norm(v, axis=-1)
    tcp = .5*(x[..., :3]+x[..., 3:6])
    if e.task_name == "SawyerReachEnvV3":
        d = norm(tcp-e._target_pos)
        return 10.*_tolerance(d, 0., .05, norm(e.hand_init_pos-e._target_pos)), d <= .05
    assert e.task_name == "SawyerPushEnvV3"
    obj, pads = x[..., 6:9], x[..., 9:11]
    y = _tolerance(np.abs(pads-obj[..., 1:2]), .015, .05,
                   np.abs(np.abs(pads-e.obj_init_pos[1])-.05))
    xz = _tolerance(norm((tcp-obj)[..., [0,2]]), 0., .005,
                    norm((e.obj_init_pos-e.init_tcp)[[0,2]])-.005)
    cage = _ham(_ham(y[..., 0], y[..., 1]), xz)
    dist = norm(obj-e._target_pos)
    place = _tolerance(dist, 0., .05, norm(e.obj_init_pos-e._target_pos))
    close = (norm(tcp-obj)<.02) & (norm(x[...,11:14]-x[...,14:17])>0.)
    # MetaWorld's Python scalar path promotes to NumPy float32 only
    # when caging passes threshold and grip effort is positive.
    grip = np.maximum(a[..., 3], 0.)
    c32 = cage.astype(np.float32)
    dense = c32 + _ham(c32, grip)
    dense = np.where(close, dense+(1.+dense+(5.*place).astype(np.float32)), dense)
    other = np.where(close, cage+(1.+cage+5.*place), cage)
    reward = np.where((cage>.97) & (grip>0.), dense, other)
    return np.where(dist<.05, 10., reward), dist <= .05


def _roll(e, actions):
    # Restore all integration state, including warmstart, mocap and controls.
    # The four evaluators use current-frame fields only. Cached views below
    # update in place as MuJoCo advances each branch.
    d, m = e.data, e.model
    snap = _snapshot(e)
    n = len(actions)
    end = np.empty((n, 18))
    reward = np.empty((n, HORIZON))
    success = np.empty_like(reward)
    obs = np.zeros(39)
    batched = e.task_name in ("SawyerReachEnvV3", "SawyerPushEnvV3")
    if batched:
        x = np.zeros((n, HORIZON, 17))
        lf, rf = d.site("leftEndEffector").xpos, d.site("rightEndEffector").xpos
        obj = d.body("obj").xpos
        lp, rp = d.body("leftpad").xpos, d.body("rightpad").xpos
    l, r = d.body("leftclaw").xpos, d.body("rightclaw").xpos
    hand = d.body("hand").xpos
    # Precompute increments in float32 as in set_xyz_action, and accumulate
    # in float64 with workspace clipping after each increment.
    positions = np.empty(actions.shape[:-1]+(3,))
    p = d.mocap_pos[0].copy()
    delta = actions[..., :3]*e.action_scale
    for j in range(HORIZON):
        p = np.clip(p+delta[:, j], e.mocap_low, e.mocap_high)
        positions[:, j] = p
    ctrl = np.stack((actions[...,3], -actions[...,3]), axis=-1)
    for i, branch in enumerate(actions):
        mj.mj_setState(m, d, snap, _STATE)
        for j, a in enumerate(branch):
            # Quat already fixed at [1,0,1,0] by prefix. PostConstraint
            # quantities are overwritten by forward and never read here.
            d.mocap_pos[0] = positions[i,j]
            d.ctrl[:] = ctrl[i,j]
            mj.mj_step(m, d, nstep=e.frame_skip)
            mj.mj_forward(m, d)
            if batched:
                t = x[i,j]
                t[:3], t[3:6], t[6:9] = lf, rf, obj
                t[9], t[10], t[11:14], t[14:17] = lp[1], rp[1], l, r
                continue
            obs[:3] = hand
            obs[3] = min(np.linalg.norm(l-r)/.1, 1.)
            obs[4:7] = e._get_pos_objects()
            reward[i, j], info = e.evaluate_state(obs, a)
            success[i, j] = info["success"]
        end[i] = e._get_curr_obs_combined_no_goal()
    if batched:
        reward, success = _scores(e, x, actions)
    return reward, success, end


def episode(seed, k=24, task="reach-v3", indices=None, *, render=True):
    """Execute all k proposals or a subset in exact requested order.

    The start follows the common prefix. Measure max reward / 10 and any
    official success over only the 28 post-decision controls. All branches
    run to horizon even after success, as in stock MetaWorld v3.
    """
    ids = np.arange(k) if indices is None else np.asarray(indices, dtype=int)
    if k < 1 or ids.ndim != 1 or np.any((ids < 0) | (ids >= k)):
        raise ValueError("Expected positive k and valid 1D indices")
    e, obs, prefix = _start(seed, task)
    rgb = _frame(e) if render else None
    actions = _bank(seed, obs, task, k)[ids]
    reward, success, end = _roll(e, denormalize(actions))
    return dict(rgb=rgb, obs=obs.astype(np.float32), prop=obs[:4].astype(np.float32),
                actions=actions, quality=(reward.max(axis=1)/10.).astype(np.float32),
                success=success.max(axis=1).astype(np.float32), end=end.astype(np.float32),
                indices=ids, lengths=np.full(len(ids), HORIZON, np.int32), prefix=prefix)
