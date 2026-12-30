"""Open-loop candidate banks and independent stock gym-pusht/PushT-v0 rollouts."""
import os
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
from gym_pusht.envs.pusht import PushTEnv

HORIZON = 42


def _xy(z):
    return np.stack((np.real(z), np.imag(z)), axis=-1)


def denormalize(actions):
    """Map model actions to simulator targets, exactly as used in episode()."""
    return (np.asarray(actions, dtype=np.float32) + 1) * 256


def goal_frame():
    """Render the goal pose with the agent parked at (64,64)."""
    env = PushTEnv()
    try:
        env.reset(seed=850000)
        x, y, theta = env.goal_pose
        # Account for the simulator's legacy order of setting position then angle.
        base = complex(x, y) + 45j*(np.exp(1j*theta) - 1)
        env.reset(seed=850000, options={"reset_to_state": [64., 64., base.real, base.imag, theta]})
        assert env._get_coverage() > .9999
        return env._render()
    finally:
        env.close()


def _contacts(normal, lever):
    """Pusher center in the block frame relative to its center of gravity."""
    if normal == 1j:
        return lever - 60j, abs(lever) < 58
    if normal == -1j:
        a = abs(lever)
        return -lever + np.where(a < 15, 90j, 0j), (a < 14) | ((a > 32) & (a < 58))
    h = -normal * lever
    return -30*normal + 1j*h, (h > 1) & (h < 73)


def _plans(center, angle, goal, target):
    """Two ideal sliding-free arcs. Only kinematics and start geometry are used.

    A normal displacement ds induces dtheta = lever * ds / 3000 for the
    default inertia/mass. Under constant lever the integrated displacement
    is a circular arc. Grid over the first angle and solve the two unknown
    arc lengths so their displacements sum to the desired translation.
    """
    d1 = np.linspace(-3.2, 3.2, 401) + .0001
    d2 = np.angle(np.exp(1j*(target-angle))) - d1
    a = np.exp(1j*(angle+d1/2)) * np.sinc(d1/(2*np.pi))
    b = np.exp(1j*(angle+d1+d2/2)) * np.sinc(d2/(2*np.pi))
    delta = goal-center
    plans = []
    normals = (1, -1, 1j, -1j)
    for n1 in normals:
        for n2 in normals:
            f1, f2 = a*n1, b*n2
            det = (f1.conj()*f2).imag
            with np.errstate(divide="ignore", invalid="ignore"):
                s1 = (delta.conjugate()*f2).imag / det
                s2 = (f1.conj()*delta).imag / det
                p1, ok1 = _contacts(n1, 3000*d1/s1)
                p2, ok2 = _contacts(n2, 3000*d2/s2)
            valid = ok1 & ok2 & (s1 > 2) & (s2 > 2) & (s1 < 228) & (s2 < 228)
            for i in np.flatnonzero(valid):
                plans.append(((n1, p1[i], d1[i], s1[i]), (n2, p2[i], d2[i], s2[i])))
    return plans


def _route(q, p, normal):
    """Approximately circle the block before approaching along a face normal."""
    retreat = p-normal*(106 + (p*normal.conjugate()).real)
    unit = q / max(abs(q), 1e-6)
    entry = unit * 108
    turn = np.angle(retreat/entry) if entry else 0.
    n = max(1, int(np.ceil(abs(turn)/.7)))
    route = [q, entry, *list(108*unit*np.exp(1j*turn*np.arange(1, n+1)/n)), retreat, p]
    distances = np.cumsum([0, *np.abs(np.diff(route))])
    return np.interp(np.linspace(0, distances[-1], 10)[1:], distances, route)


def _path(agent, center, angle, plan):
    path = []
    for normal, p, turn, length in plan:
        direction = np.exp(1j*angle)
        q = (agent-center)/direction
        path.extend(center+direction*_route(q, p, normal))
        path.append(path[-1])
        fraction = np.arange(1, 12)/11
        theta = turn*fraction
        offsets = length*fraction*np.sinc(theta/(2*np.pi))*normal*np.exp(1j*theta/2)
        path.extend(center+direction*(offsets + p*np.exp(1j*theta)))
        center += direction*offsets[-1]
        angle += turn
        agent = path[-1]
    return np.asarray(path)


def _bank(seed, state, goal_pose, k):
    rng = np.random.default_rng([int(seed), 91873])
    agent = complex(*state[:2])
    angle = state[4]
    center = complex(*state[2:4])+45j*np.exp(1j*angle)
    goal = complex(*goal_pose[:2])+45j*np.exp(1j*goal_pose[2])
    plans = _plans(center, angle, goal, goal_pose[2])
    paths = []
    for i in range(k):
        if plans and rng.random() < .87:
            plan = plans[rng.integers(len(plans))]
            path = _path(agent, center, angle, plan)
            path += complex(*rng.normal(size=2))*rng.uniform(0, 2)
        else:
            heading = np.exp(1j*(np.angle(goal-center)+rng.normal(scale=.35)))
            offset = 1j*heading*rng.uniform(-53, 53)
            point = center - heading*100 + offset
            end = goal + offset + heading*rng.uniform(-68, 20)
            path = np.r_[np.linspace(agent, point, 13)[1:], np.linspace(point, end, 30)]
        paths.append(path)
    # Invert the nominal 10-substep PD position controller at 10 Hz.
    targets = np.empty((k, HORIZON), dtype=complex)
    prev, velocity = agent, 0
    for j, point in enumerate(np.asarray(paths).T):
        command = prev + (point-prev-.02993181*velocity)/.29567179
        targets[:, j] = command
        velocity = 3.74147656*(command-prev)-.00655233*velocity
        prev = point
    return np.clip(_xy(targets)/256 - 1, -1, 1).astype(np.float32)


def _pose(state):
    return (*state[:4], np.sin(state[4]), np.cos(state[4]))


def episode(seed, k=24, indices=None):
    """Generate k proposals, then replay all or a specified subset in order.

    Quality is peak post-action coverage until termination or horizon. Success
    is the stock environment's is_success. Action arrays retain the complete
    plan on early success, and lengths specifies the executed prefix.

    obs encodes agent xy, block xy, sin/cos angle, goal xy and sin/cos goal
    angle, with positions normalized to [-1,1]. prop gives the raw reset agent
    xy and velocity. end and peak are raw agent xy, block xy and sin/cos block
    angle at termination and at the first peak respectively. For diagnostics,
    agentpath gives raw xy before each action, padded with the terminal xy.
    contact counts steps with any stock environment contact, including walls.
    Never provide trajectory or outcome fields to the planner at decision time.
    """
    seed = int(seed)
    ids = np.arange(k) if indices is None else np.asarray(indices, dtype=int)
    if k < 1 or ids.ndim != 1 or np.any((ids < 0) | (ids >= k)):
        raise ValueError("Expected k positive and a 1D set of valid branch indices")
    env = PushTEnv()
    try:
        state, info = env.reset(seed=seed)
        goal = info["goal_pose"]
        rgb = env._render()
        prop = np.r_[info["pos_agent"], info["vel_agent"]]
        obs = np.r_[state[:4]/256-1, np.sin(state[4]), np.cos(state[4]),
                    goal[:2]/256-1, np.sin(goal[2]), np.cos(goal[2])].astype(np.float32)
        actions = _bank(seed, state, goal, k)[ids]
        quality = np.zeros(len(ids), dtype=np.float32)
        success = np.zeros_like(quality)
        lengths = np.zeros(len(ids), dtype=np.int32)
        contact = np.zeros_like(lengths)
        end = np.empty((len(ids), 6))
        peak = np.empty_like(end)
        agentpath = np.empty((len(ids), HORIZON, 2))
        for j, branch in enumerate(denormalize(actions)):
            initial, _ = env.reset(seed=seed)
            if not np.array_equal(initial, state):
                raise RuntimeError("PushT branch start changed")
            best = -np.inf
            current = initial
            for length, action in enumerate(branch, 1):
                agentpath[j, length-1] = current[:2]
                current, _, done, cut, step = env.step(action)
                if step["coverage"] > best:
                    best = step["coverage"]
                    at_peak = current
                contact[j] += int(step["n_contacts"] > 0)
                if done or cut:
                    break
            agentpath[j, length:] = current[:2]
            end[j] = _pose(current)
            peak[j] = _pose(at_peak)
            quality[j] = best
            success[j] = step["is_success"]
            lengths[j] = length
        return dict(rgb=rgb, obs=obs, prop=prop, actions=actions, quality=quality,
                    success=success, indices=ids, lengths=lengths, contact=contact,
                    end=end, peak=peak, agentpath=agentpath)
    finally:
        env.close()
