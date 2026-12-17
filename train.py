"""Teach the neural network to land, using the Cross-Entropy Method.

Idea: create many pilots with random brains, keep the best ones,
make new pilots similar to them, and repeat.
"""
import numpy as np

from rocket import N_WEIGHTS, fly, random_starts, safe_landing, score

GENERATIONS = 60
PILOTS = 200      # pilots tried in each generation
BEST = 20         # pilots we keep
FLIGHTS = 25      # flights used to judge each pilot


def main():
    rng = np.random.default_rng(seed=1)
    mean = np.zeros(N_WEIGHTS)   # the "average brain"
    spread = np.ones(N_WEIGHTS)  # how different new pilots are from it
    history = []
    test_starts = random_starts(200, np.random.default_rng(seed=100))

    for gen in range(1, GENERATIONS + 1):
        pilots = mean + spread * rng.standard_normal((PILOTS, N_WEIGHTS))
        state, flying, fuel, _ = fly(pilots, random_starts(FLIGHTS, rng))
        points = score(state, flying, fuel).mean(axis=1)

        best = pilots[np.argsort(points)[-BEST:]]
        mean = best.mean(axis=0)
        # a little extra randomness early on stops the search getting stuck
        spread = best.std(axis=0) + 0.1 * max(0, 1 - gen / 100)

        state, flying, _, _ = fly(mean[None], test_starts)
        success = safe_landing(state, flying).mean() * 100
        history.append(success)
        if gen % 10 == 0 or gen == 1:
            print(f"Generation {gen:3d} | safe landings: {success:5.1f}%")

    np.save("brain.npy", mean)
    np.save("history.npy", np.array(history))
    print("Saved the trained pilot to brain.npy")


if __name__ == "__main__":
    main()
