"""Paired two-decision trials using the existing full-horizon scorers.

Run serially per process. No data are loaded and no models are fitted here.
"""
from operator import index

if __package__:
    from . import net as nn
else:
    import net as nn

import numpy as np

POLICIES = ("p", "q", "w", "w18", "w24", "v0", "v1", "v2", "v3",
            "b0", "b1", "b2", "b3")


def choices(net, d, width=24):
    """Evaluate all rules at ONE observation. Look only at P,Q for checking."""
    pix = nn.standard(nn.pixels(d["rgb"][None]), net["dx"])
    mo = nn.standard(nn.motor(d["obs"][None], d["prop"][None], d["actions"][None]),
                     net["dm"])
    images = [nn.apply(im, pix) for im in net["images"]]
    layer, head, _ = net["models"][0]
    features = nn.apply(layer, nn.join(mo, images[0]))[0]
    pred = features @ head[:-1] + head[-1]
    pair = np.argsort(-pred[:16], kind="stable")[:2]
    out = dict(p=int(pair[0]), q=int(pair[1]), w=int(pred[:width].argmax()),
               w18=int(pred[:18].argmax()), w24=int(pred[:24].argmax()))
    for j in range(4):
        layer, _, v = net["models"][j]
        h = features[pair] if not j else nn.apply(layer, nn.join(mo[:, pair], images[j//2]))[0]
        score = h @ v[:-1] + v[-1]
        out[f"v{j}"] = int(pair[score.argmax()])
        out[f"b{j}"] = int(pair[(score + pred[pair]).argmax()])
    return {name: out[name] for name in POLICIES}


def _paired(first, simulate):
    # The keys are local plan indices under a unique seed, task, model, and
    # realized prefix. Never merge by rounded state, image or score.
    second = {}
    fixed = {}
    outcomes = {}
    for i in sorted(set(first.values())):
        names = [n for n in POLICIES if first[n] == i]
        def request(decisions):
            for n in names:
                second[n] = decisions[n]
                fixed[n] = decisions["w"]
            return sorted({decisions[n] for n in names} | {decisions["w"]})
        for j, values in simulate(i, request).items():
            outcomes[i, j] = values
    result = dict(first=first, second=second, first_only_second=fixed,
                  n_first=len(set(first.values())), n_histories=len(outcomes))
    for prefix, ids in (("", second), ("first_only_", fixed)):
        for col, label in enumerate(("success", "quality", "steps")):
            result[prefix + label] = {n: outcomes[first[n], ids[n]][col] for n in POLICIES}
    matched = result["first_only_success"]
    result["oracle"] = max(matched["p"], matched["q"])
    return result


def _mw(seed, next_seed, task, net, width):
    if __package__:
        from . import mwsim as mw
    else:
        import mwsim as mw
    env, start, _ = mw._start(seed, task)
    state = mw._snapshot(env)
    previous = env._prev_obs.copy()
    clock = env.curr_path_length

    def propose(s, obs):
        actions = mw._bank(s, obs, task, 24)
        d = dict(rgb=mw._frame(env), obs=obs.astype("f"), prop=obs[:4].astype("f"),
                 actions=actions)
        return actions, choices(net, d, width)

    plans, first = propose(seed, start)

    def simulate(i, request):
        mw.mj.mj_setState(env.model, env.data, state, mw._STATE)
        env._prev_obs = previous.copy()
        env.curr_path_length = clock
        peak, hit = -np.inf, False
        for a in plans[i, :14]:
            obs, reward, done, cut, info = env.step(a)
            if done or cut or env._did_see_sim_exception:
                raise RuntimeError("Unexpected MetaWorld interruption")
            peak = max(peak, reward)
            hit |= bool(info["success"])
        plans2, second = propose(next_seed, obs)
        ids = request(second)
        # _roll restores the identical midpoint integration state for each j.
        rewards, hits, _ = mw._roll(env, plans2[ids])
        return {j: (int(hit or hits[t].any()), float(np.float32(max(peak, rewards[t].max()) / 10.)), 42)
                for t, j in enumerate(ids)}

    return _paired(first, simulate)


def _push_steps(env, targets, goal_shape):
    """Stock 10-substep PD update and coverage. Cache the fixed goal geometry."""
    from gym_pusht.envs.pusht import pymunk_to_shapely
    agent, step, block = env.agent, env.space.step, env.block
    kp, kv, dt = env.k_p, env.k_v, env.dt
    substeps = int(1 / (dt * env.control_hz))
    peak = -np.inf
    for t, (x, y) in enumerate(targets.tolist(), 1):
        env.n_contact_points = 0
        for _ in range(substeps):
            px, py = agent.position
            vx, vy = agent.velocity
            agent.velocity = (vx + (kp*(x-px) - kv*vx)*dt,
                              vy + (kp*(y-py) - kv*vy)*dt)
            step(dt)
        # Use the fixed construction order. Iterating a set can move the
        # final double-precision coverage by a few ulps across resets.
        shape = pymunk_to_shapely(block, env._block_shapes)
        coverage = goal_shape.intersection(shape).area / goal_shape.area
        peak = max(peak, coverage)
        if coverage > env.success_threshold:
            return 1, float(np.float32(peak)), t
    return 0, float(np.float32(peak)), t


def _push(seed, next_seed, net, width):
    if __package__:
        from . import pushsim, pushconvert
    else:
        import pushsim, pushconvert
    from gym_pusht.envs.pusht import pymunk_to_shapely
    env = pushsim.PushTEnv()
    try:
        state, info = env.reset(seed=seed)
        goal = pymunk_to_shapely(env.get_goal_pose_body(env.goal_pose), env._block_shapes)
        d = pushconvert.render_and_plan(env, seed, state, info, 24)
        plans = pushsim.denormalize(d["actions"])
        first = choices(net, d, width)

        def simulate(i, request):
            if not np.array_equal(env.reset(seed=seed)[0], state):
                raise RuntimeError("PushT reset changed")
            prefix = plans[i, :21]
            hit, peak, length = _push_steps(env, prefix, goal)
            if hit:
                request(dict.fromkeys(POLICIES, -1))
                return {-1: (hit, peak, length)}
            obs = env.get_obs()
            info2 = env._get_info()
            d2 = pushconvert.render_and_plan(env, next_seed, obs, info2, 24)
            ids = request(choices(net, d2, width))
            results = {}
            for t, j in enumerate(ids):
                if t:
                    # Preserve contact history and velocities by replaying the
                    # exact commands. Resetting to a five-vector loses both.
                    env.reset(seed=seed)
                    replay = _push_steps(env, prefix, goal)
                    if (replay != (hit, peak, length) or not np.array_equal(env.get_obs(), obs)
                            or not np.array_equal(env.agent.velocity, info2["vel_agent"])):
                        raise RuntimeError("PushT prefix replay changed")
                run = pushsim.denormalize(d2["actions"][j])
                success, quality, steps = _push_steps(env, run, goal)
                results[j] = (success, max(peak, quality), length + steps)
            return results

        return _paired(first, simulate)
    finally:
        env.close()


def episode(seed, task, net, width=24):
    """Return paired metrics for one start. See work/dev5/fb_protocol.md.

    task is 'pusht', a MetaWorld v3 name, or the corresponding bank index.
    net is a fitted four-model net.learn result. width selects the fixed W
    planner. P and Q always use the first 16 plans. Action IDs are zero-based
    and local to the current observation, or -1 after early termination.
    """
    seed, width = index(seed), index(width)
    if not 16 <= width <= 24:
        raise ValueError("Expected width in [16,24]")
    tasks = ("pusht", "reach-v3", "push-v3", "drawer-open-v3", "button-press-v3")
    if isinstance(task, (int, np.integer)) and 0 <= task < len(tasks):
        task = tasks[task]
    # Domain separation from ordinary first-round seeds. No branch ID or
    # policy ID enters this seed. The sampler sees only current geometry.
    next_seed = (seed << 32) | 0x46424532
    if task in ("pusht", "Push-T", "push-t", "PushT", "PushT-v0"):
        return _push(seed, next_seed, net, width)
    if task not in tasks[1:]:
        raise ValueError(task)
    return _mw(seed, next_seed, task, net, width)
