# AI Rocket Lander 🚀

A small neural network learns to land a rocket in a 2D physics simulation.
Built with Python and NumPy only for the AI, with no machine learning libraries.

![The trained AI landing three rockets](landing.gif)

*Three separate flights, shown together.*

## How it works

1. **Physics:** gravity, a main engine and side thrusters, using Newton's laws.
2. **Brain:** a neural network (6 inputs, 16 hidden neurons, 2 outputs).
   - Inputs: position, velocity, tilt and spin
   - Outputs: engine throttle and steering
3. **Learning:** the Cross-Entropy Method. Try 200 random "pilots", keep the
   best 20, make new pilots similar to them, and repeat for 60 generations.

## Results

![Learning curve](learning_curve.png)

Tested on 1000 starting positions:

| Measure | Result |
|---|---|
| Safe landings | 100% |
| Average touchdown speed | 0.76 m/s |
| Average touchdown tilt | 0.3 degrees |

A landing is "safe" if the rocket is on the pad, with vertical speed up to 4 m/s,
sideways speed up to 2 m/s and tilt up to 10 degrees.

## Run it yourself

```bash
pip install -r requirements.txt
python train.py   # trains the AI (under a minute on a normal laptop)
python demo.py    # tests it and creates the GIF and graph
```

## Files

| File | Purpose |
|---|---|
| `rocket.py` | Physics, neural network and scoring |
| `train.py` | Training loop |
| `demo.py` | Testing, graph and animation |
| `brain.npy` | The trained network (146 numbers) |
| `history.npy` | Success rate for each generation |

## Limitations

This is a simplified simulation: 2D, no wind, no air drag, unlimited fuel,
constant mass and perfect sensors. The results do not apply to real rockets.

## Ideas for the next version

- [ ] Add wind gusts
- [ ] Add a limited fuel tank
- [ ] Add noise to the sensors
- [ ] Land on a moving ship
