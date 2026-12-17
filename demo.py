"""Test the trained pilot on new starting positions and draw the results."""
import matplotlib
matplotlib.use("Agg")   # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from rocket import PAD_HALF_WIDTH, fly, random_starts, safe_landing

BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#008300"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e5e4e0"


def test_pilot(brain):
    starts = random_starts(1000, np.random.default_rng(seed=2024))
    state, flying, _, _ = fly(brain[None], starts)
    ok = safe_landing(state, flying)
    _, _, vx, vy, tilt, _ = np.moveaxis(state, -1, 0)
    print(f"Safe landings on 1000 new starts: {ok.mean() * 100:.1f}%")
    print(f"Average touchdown speed: {np.hypot(vx, vy).mean():.2f} m/s")
    print(f"Average touchdown tilt:  {np.degrees(np.abs(tilt)).mean():.1f} degrees")


def plot_learning_curve():
    history = np.load("history.npy")
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ax.plot(np.arange(1, len(history) + 1), history, color=BLUE, lw=2)
    ax.set_title("The AI learns to land", color=INK, loc="left")
    ax.set_xlabel("Generation", color=MUTED)
    ax.set_ylabel("Safe landings (%)", color=MUTED)
    ax.set_ylim(-3, 103)
    ax.grid(axis="y", color=GRID)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0)
    fig.tight_layout()
    fig.savefig("learning_curve.png")
    plt.close(fig)


def place(points, x, y, tilt):
    """Rotate and move a shape so it follows the rocket."""
    u, w = np.array(points, dtype=float).T
    return np.column_stack([x + u * np.cos(tilt) + w * np.sin(tilt),
                            y - u * np.sin(tilt) + w * np.cos(tilt)])


def make_animation(brain):
    starts = np.array([[-28, 82,  4,  -6,  0.25, 0],
                       [  4, 90, -4,  -9, -0.20, 0],
                       [ 29, 68, -2,  -3, -0.28, 0]], dtype=float)
    _, _, _, history = fly(brain[None], starts, record=True)
    states = np.array([s[0] for s, _ in history])     # (time, rocket, 6)
    throttle = np.array([t[0] for _, t in history])   # (time, rocket)
    frames = list(range(0, len(states), 2)) + [len(states) - 1] * 20

    body = [(-1, 1), (-1, 5), (0, 7), (1, 5), (1, 1)]
    legs = [(-2, 0), (-1, 2), (1, 2), (2, 0)]

    fig, ax = plt.subplots(figsize=(5, 5.6), dpi=80)
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(-45, 45)
    ax.set_ylim(-6, 100)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.axhline(-0.5, color=MUTED, lw=1)
    ax.plot([-PAD_HALF_WIDTH, PAD_HALF_WIDTH], [-0.5, -0.5], color=GREEN, lw=6)
    ax.text(0, -4.5, "LANDING PAD", ha="center", color=MUTED, fontsize=9)
    ax.text(-43, 96, "AI Rocket Lander", color=INK, fontsize=13)

    rockets = []
    for _ in starts:
        trail, = ax.plot([], [], color=BLUE, lw=1, alpha=0.35)
        leg, = ax.plot([], [], color=INK, lw=1.5)
        flame = ax.add_patch(plt.Polygon([(0, 0)] * 3, color=ORANGE))
        hull = ax.add_patch(plt.Polygon([(0, 0)] * 5, color=BLUE))
        rockets.append((trail, leg, flame, hull))

    def draw(frame):
        for i, (trail, leg, flame, hull) in enumerate(rockets):
            x, y, _, _, tilt, _ = states[frame, i]
            trail.set_data(states[:frame + 1, i, 0], states[:frame + 1, i, 1])
            leg.set_data(*place(legs, x, y, tilt).T)
            hull.set_xy(place(body, x, y, tilt))
            power = throttle[frame, i]
            flame.set_xy(place([(-0.7, 1), (0, 1 - 6 * power), (0.7, 1)],
                               x, y, tilt))

    animation = FuncAnimation(fig, draw, frames=frames)
    animation.save("landing.gif", writer=PillowWriter(fps=10))
    plt.close(fig)


if __name__ == "__main__":
    brain = np.load("brain.npy")
    test_pilot(brain)
    plot_learning_curve()
    make_animation(brain)
    print("Saved landing.gif and learning_curve.png")
