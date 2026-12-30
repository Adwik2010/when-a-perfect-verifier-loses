"""Pre-decision PushT input conversion and start-only proposal generation.

These functions need no branch outcomes or future measurements. The nominal
controller assumes the default kinematic PushT agent, 100 Hz physics, 10 Hz
absolute-position targets, k_p=100 and k_v=20.
"""
from time import perf_counter
import numpy as np

if __package__:
    from . import pushsim
else:
    import pushsim


# One substep changes velocity by dt*(kp*(target-x)-kv*v), then advances
# position with the new velocity. The third component is the constant target.
_STEP = np.linalg.matrix_power(
    np.array([[.99, .008, .01], [-1., .8, 1.], [0., 0., 1.]]), 10
)


def nominal_agentpath(prop, actions):
    """Predict raw agent xy before each planned action without contact data.

    prop has shape (4,) or (batch,4), with raw initial xy and velocity.
    actions has shape (k,h,2) or (batch,k,h,2), in pushsim's [-1,1] units.
    The entire plan is retained. No padding or termination signal is used.
    """
    prop = np.asarray(prop, dtype=np.float64)
    actions = pushsim.denormalize(actions).astype(np.float64)
    if prop.shape[-1:] != (4,) or actions.shape[-1:] != (2,) or actions.ndim < 2:
        raise ValueError("Expected prop (...,4) and actions (...,h,2)")
    if actions.ndim < prop.ndim+1:
        raise ValueError("Each initial state needs at least one action sequence")
    extra = (1,)*(actions.ndim-prop.ndim-1)
    prop = prop.reshape(prop.shape[:-1]+extra+(4,))
    xy, velocity = prop[..., :2], prop[..., 2:]
    path = np.empty_like(actions)
    (a,b,c), (d,e,f) = _STEP[:2]
    for t in range(actions.shape[-2]):
        path[...,t,:] = xy
        target = actions[...,t,:]
        xy, velocity = a*xy+b*velocity+c*target, d*xy+e*velocity+f*target
    return path


def relative_actions(prop, actions):
    """Raw target minus nominal pre-action position, in simulator pixels."""
    return pushsim.denormalize(actions) - nominal_agentpath(prop, actions)


def render_and_plan(env, seed, state, info, k=24):
    """Build the same start inputs as episode(), excluding all branch steps.

    Pass a stock PushTEnv just reset with this seed, and its reset results.
    For a gym.make wrapper pass env.unwrapped. The RGB render omits the
    action marker just like the stock 96x96 pixel observation.
    """
    goal = info["goal_pose"]
    rgb = env._render()
    prop = np.r_[info["pos_agent"], info["vel_agent"]]
    obs = np.r_[state[:4]/256-1, np.sin(state[4]), np.cos(state[4]),
                goal[:2]/256-1, np.sin(goal[2]), np.cos(goal[2])].astype(np.float32)
    actions = pushsim._bank(int(seed), state, goal, k)
    return dict(rgb=rgb, obs=obs, prop=prop, actions=actions)


def timed_render_and_plan(env, seed, state, info, k=24):
    """Return pre-decision inputs and elapsed wall seconds, excluding reset."""
    start = perf_counter()
    inputs = render_and_plan(env, seed, state, info, k)
    return inputs, perf_counter()-start
