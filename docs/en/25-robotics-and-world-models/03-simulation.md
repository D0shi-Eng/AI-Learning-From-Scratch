<!-- nav -->
[Contents](README.md) · [العربية](../../ar/25-robotics-and-world-models/03-simulation.md) · [Previous: Search and path planning](../25-robotics-and-world-models/02-search-and-planning.md) · [Next: World models](../25-robotics-and-world-models/04-world-models.md)
<!-- /nav -->

# Simulation

## What you will learn

- Why robots train in simulation before the real world.
- How a physics simulation works step by step, and why integration methods differ in accuracy.
- The sim-to-real gap, and how domain randomisation closes it, measured.

## The problem

Training a walking robot with reinforcement learning (module 15) needs millions of attempts. In the real world, every fall may break the robot, and every attempt takes seconds. Millions of attempts mean years and smashed robots. In simulation, an attempt takes a fraction of a second, falling is free, and a thousand copies can run together. But simulation is not reality: a policy excellent in simulation may fall the moment it runs on the real robot.

## An everyday example

A pilot trains long hours in a flight simulator before flying a real aircraft. They train on failures and storms safely. But their instructor does not repeat the same conditions every time: they change the wind, the load, and suddenly fail an engine. If the pilot trained on one perfect day, they would be confused on the first different day. Variety in training is what makes the skill transfer to reality.

## The idea in a picture

```mermaid
flowchart LR
    S1["Simulation with ideal constants"] --> P1["Policy tuned to one world"]
    S2["Simulation with random constants: length, delay"] --> P2["Policy robust to many worlds"]
    P1 --> R["Reality: unknown constants"]
    P2 --> R
```

## Explanation

**Simulation step by step.** The laws of motion give the acceleration from the forces. The simulator advances in small time steps $\Delta t$: it computes the acceleration, then updates the velocity, then the position. This is "numerical integration". The simple explicit Euler method updates the position with the old velocity, so it adds a little energy at each step: the pendulum swings higher and higher for no reason. The semi-implicit Euler method updates the velocity first, then uses it for the position, so it roughly conserves energy at the same cost. A one-line difference decides whether the simulation explodes or not.

**The sim-to-real gap.** The simulator assumes constants: mass, length, friction, and motor response time. Reality always differs from them a little, and we do not know the difference exactly. And a policy tuned to specific constants may exploit properties that do not exist in reality, such as a motor that responds instantly. So it succeeds in simulation and fails outside it.

**Domain randomisation.** Instead of trying to make the simulator match reality exactly (impossible), we make reality one of the many cases the model has seen. In every training episode we draw the constants at random from a wide range: a length between 0.5 and 1.5, and a motor delay between 0 and 5 steps. A policy that succeeds in all these worlds is usually robust enough for reality, because reality is one of them. The price: a more conservative policy, and longer training.

## Work it out by hand

A pendulum at rest at a small angle, velocity $\omega = 0$, and acceleration $\alpha = -10$. A step $\Delta t = 0.1$. Explicit Euler: the position updates with the old velocity (0), so it does not move, and the velocity becomes $-1$. Semi-implicit: the velocity first, $-1$, then the position moves by $-1 \times 0.1 = -0.1$. The first is always one step behind reality, and this lag pumps energy in every cycle.

## Try it in code

```python
import numpy as np

G, DT = 9.8, 0.02

def pendulum_energy_after(method, seconds=100, dt=0.05):
    theta, omega = 1.0, 0.0
    energy = lambda t, w: 0.5 * w ** 2 + G * (1 - np.cos(t))
    start = energy(theta, omega)
    for _ in range(int(seconds / dt)):
        if method == "explicit Euler":
            theta, omega = theta + dt * omega, omega - dt * G * np.sin(theta)      # position with the old velocity
        else:
            omega = omega - dt * G * np.sin(theta)
            theta = theta + dt * omega                                          # position with the new velocity
    return energy(theta, omega) / start

for method in ("explicit Euler", "semi-implicit Euler"):
    print(f"{method:20} energy after 100 s: {pendulum_energy_after(method):.0f} x the start")

def balance(kp, kd, length, delay, seed, steps=500):
    """an inverted pendulum balanced by a PD controller; the motor lags by delay steps"""
    rng = np.random.default_rng(seed)
    theta, omega = rng.uniform(-0.1, 0.1), 0.0
    pending = [0.0] * delay
    for _ in range(steps):
        pending.append(np.clip(-(kp * theta + kd * omega), -12, 12))
        torque = pending.pop(0)
        omega += DT * (G / length * np.sin(theta) + torque / length ** 2)
        theta += DT * omega
        if abs(theta) > 0.8:
            return False
    return True

def success(kp, kd, worlds):
    return np.mean([balance(kp, kd, length, delay, seed) for seed, (length, delay) in enumerate(worlds)])

rng = np.random.default_rng(1)
ideal = [(1.0, 0)] * 5                                                          # the simulator: 1 metre long, instant motor
randomised = [(rng.uniform(0.5, 1.5), int(rng.integers(0, 6))) for _ in range(30)]
reality = [(rng.uniform(0.5, 1.5), int(rng.integers(0, 6))) for _ in range(200)]   # reality: constants training never saw
gains = [(kp, kd) for kp in np.linspace(10, 60, 6) for kd in np.linspace(0, 6, 7)]
for name, worlds in (("tuned in the ideal sim", ideal), ("tuned with randomisation", randomised)):
    scores = [success(kp, kd, worlds) for kp, kd in gains]
    kp, kd = gains[max(range(len(gains)), key=lambda i: (scores[i], -gains[i][0]))]   # the best, then the gentlest (lowest gain)
    print(f"{name:25} kp={kp:.0f} kd={kd:.0f}: success in its own sim {success(kp, kd, worlds):.0%}, in reality {success(kp, kd, reality):.0%}")
```

```text
explicit Euler       energy after 100 s: 52 x the start
semi-implicit Euler  energy after 100 s: 1 x the start
tuned in the ideal sim    kp=10 kd=0: success in its own sim 100%, in reality 20%
tuned with randomisation  kp=20 kd=3: success in its own sim 100%, in reality 100%
```

Explicit Euler pumped a huge amount of energy into the pendulum over 100 seconds, so it spins endlessly, while the semi-implicit method roughly conserved the energy. This error does not show in one second; it accumulates: a simulator with bad integration teaches the robot physics that does not exist. And in the reality gap: the controller tuned in the ideal simulator succeeded there 100% of the time, and chose the gentlest possible gain with no damping, because an instant motor needs no more. But in reality, with different lengths and a delayed motor, it succeeded in only about a fifth of the cases. The controller tuned with randomisation chose damping that tolerates the delay, and succeeded in all 200 cases of reality.

## Common mistakes

- **Explicit Euler for a long simulation.** The energy explodes.
- **A large time step.** Errors grow, and the simulation may explode.
- **Tuning the policy to one simulator's constants.** It exploits unrealistic properties.
- **Too narrow a randomisation range.** Reality falls outside it.
- **A needlessly wide randomisation range.** An overly conservative policy, or training that fails.

## Exercises

**1.** The velocity is 2, the acceleration −4, and the step 0.5. What is the new position with semi-implicit Euler, if the position is 0?

<details>
<summary>Solution</summary>

Velocity first: $2 + 0.5 \times (-4) = 0$, then position: $0 + 0.5 \times 0 = 0$.

</details>

**2.** Why did the controller tuned in the ideal simulator choose zero damping?

<details>
<summary>Solution</summary>

Because the instant motor balances the pendulum without damping, so all options succeeded 100%, and we chose the gentlest; nothing in the simulator revealed the need for damping.

</details>

**3.** Suggest two other constants to randomise in a simulation of a robot grasping objects.

<details>
<summary>Solution</summary>

For example: the object's surface friction, and its mass; also the lighting and camera angle if it sees through images.

</details>

## Summary

- Simulation: cheap, safe and plentiful attempts.
- The integration method matters; we measured: explicit Euler pumped energy, and semi-implicit conserved it.
- The reality gap: a policy tuned to one world fails in others.
- We measured: domain randomisation raised success in reality from about a fifth to every case.

## References

1. Tobin et al. (2017), [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907)
2. Todorov, Erez & Tassa (2012), [MuJoCo: A physics engine for model-based control](https://doi.org/10.1109/IROS.2012.6386109)
3. Hairer, Lubich & Wanner (2003), [Geometric numerical integration illustrated by the Störmer–Verlet method](https://doi.org/10.1017/S0962492902000144)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/25-robotics-and-world-models/03-simulation.md) · [Previous: Search and path planning](../25-robotics-and-world-models/02-search-and-planning.md) · [Next: World models](../25-robotics-and-world-models/04-world-models.md)
<!-- /nav -->
