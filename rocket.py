"""A tiny 2D rocket simulator and the neural network that flies it."""
import numpy as np

# ---- World and rocket -------------------------------------------------
DT = 0.05             # seconds per simulation step
MAX_STEPS = 400       # longest flight: 20 seconds
GRAVITY = 9.81        # m/s^2
MAX_THRUST = 20.0     # main engine acceleration at full throttle, m/s^2
MAX_TURN = 3.0        # turning acceleration from side thrusters, rad/s^2
PAD_HALF_WIDTH = 10   # the landing pad goes from x = -10 to x = +10 metres

# ---- Neural network size ---------------------------------------------
N_IN, N_HIDDEN, N_OUT = 6, 16, 2
N_WEIGHTS = (N_IN + 1) * N_HIDDEN + (N_HIDDEN + 1) * N_OUT   # +1 = bias

# Scale the inputs so they are all roughly between -1 and 1
INPUT_SCALE = np.array([30.0, 80.0, 10.0, 10.0, 0.5, 0.5])


def random_starts(n, rng):
    """n random starting states: [x, y, vx, vy, tilt, spin]."""
    low = [-30, 60, -5, -10, -0.3, -0.1]
    high = [30, 90, 5, 0, 0.3, 0.1]
    return rng.uniform(low, high, size=(n, 6))


def think(weights, state):
    """The AI pilot: rocket state goes in, throttle and steering come out.

    weights: (pilots, N_WEIGHTS)    state: (pilots, flights, 6)
    """
    pilots = len(weights)
    a = N_IN * N_HIDDEN
    b = a + N_HIDDEN
    c = b + N_HIDDEN * N_OUT
    w1 = weights[:, :a].reshape(pilots, N_IN, N_HIDDEN)
    b1 = weights[:, a:b].reshape(pilots, 1, N_HIDDEN)
    w2 = weights[:, b:c].reshape(pilots, N_HIDDEN, N_OUT)
    b2 = weights[:, c:].reshape(pilots, 1, N_OUT)

    hidden = np.tanh((state / INPUT_SCALE) @ w1 + b1)
    out = np.tanh(hidden @ w2 + b2)

    throttle = (out[..., 0] + 1) / 2   # 0 (off) to 1 (full)
    steering = out[..., 1]             # -1 (turn left) to 1 (turn right)
    return throttle, steering


def physics_step(state, throttle, steering):
    """Move every rocket forward by one time step (Newton's laws)."""
    x, y, vx, vy, tilt, spin = np.moveaxis(state, -1, 0)
    ax = throttle * MAX_THRUST * np.sin(tilt)
    ay = throttle * MAX_THRUST * np.cos(tilt) - GRAVITY
    spin = spin + steering * MAX_TURN * DT
    tilt = tilt + spin * DT
    vx = vx + ax * DT
    vy = vy + ay * DT
    x = x + vx * DT
    y = y + vy * DT
    return np.stack([x, y, vx, vy, tilt, spin], axis=-1)


def fly(weights, starts, record=False):
    """Fly every pilot from every start until touchdown or time runs out."""
    state = np.repeat(starts[None], len(weights), axis=0)
    flying = np.ones(state.shape[:2], dtype=bool)
    fuel = np.zeros(state.shape[:2])
    history = []   # (state, throttle) per step, only if record=True

    for _ in range(MAX_STEPS):
        throttle, steering = think(weights, state)
        if record:
            history.append((state.copy(), throttle * flying))
        new_state = physics_step(state, throttle, steering)
        state = np.where(flying[..., None], new_state, state)  # landed = frozen
        fuel += throttle * flying * DT
        flying &= state[..., 1] > 0
        if not flying.any():
            break

    if record:
        history.append((state.copy(), np.zeros_like(fuel)))
    return state, flying, fuel, history


def safe_landing(state, flying):
    """True if the rocket touched down on the pad, slowly and upright."""
    x, _, vx, vy, tilt, _ = np.moveaxis(state, -1, 0)
    return (~flying
            & (np.abs(x) <= PAD_HALF_WIDTH)
            & (np.abs(vy) <= 4.0)
            & (np.abs(vx) <= 2.0)
            & (np.abs(tilt) <= np.radians(10)))


def score(state, flying, fuel):
    """Higher is better. This is what the AI is trying to maximise."""
    x, y, vx, vy, tilt, spin = np.moveaxis(state, -1, 0)
    mistakes = (np.abs(x) / 10 + np.abs(vx) / 3 + np.abs(vy) / 5
                + np.abs(tilt) * 3 + np.abs(spin))
    hovering = flying * (10 + np.abs(y) / 10)   # never landing is bad
    return 10 * safe_landing(state, flying) - mistakes - hovering - 0.1 * fuel
