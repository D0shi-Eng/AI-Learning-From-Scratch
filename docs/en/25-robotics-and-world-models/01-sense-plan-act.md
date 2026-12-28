<!-- nav -->
[Contents](README.md) · [العربية](../../ar/25-robotics-and-world-models/01-sense-plan-act.md) · [Previous: Model cards and responsibility](../24-safety/06-model-cards.md) · [Next: Search and path planning](../25-robotics-and-world-models/02-search-and-planning.md)
<!-- /nav -->

# Sense, plan, act

## What you will learn

- The basic robot loop: sense, then plan, then act, then sense again.
- Why sensors are noisy, and how a Kalman filter combines measurement with prediction.
- Feedback control (PID): how a robot keeps correcting its error, measured.

## The problem

A small robot must stop 10 metres from its starting point. Its distance sensor is noisy: it errs by half a metre on each reading. And the motors are imprecise: the command "move one metre" moves 0.9 or 1.1. If you give it one command "move 10 metres" and close its eyes, the errors accumulate. And if it believes every sensor reading as it is, it jitters back and forth. How does it arrive precisely?

## An everyday example

Driving a car on a road: you do not turn the wheel once and close your eyes. You keep looking at the road (sense), decide how much to turn (plan), turn a little (act), then look again. And when fog blurs your view, you rely more on what you expect from your speed and direction, and less on what you see. This is exactly what a robot does.

## The idea in a picture

```mermaid
flowchart LR
    S["Sense: noisy reading"] --> E["Estimate: combine reading with prediction"]
    E --> P["Plan: how far left?"]
    P --> A["Act: command the motor"]
    A --> W["The world changes"]
    W --> S
```

## Explanation

**The loop.** Every robot, from the robot vacuum to the self-driving car, repeats the same loop dozens of times a second. The power is in the repetition: an error in one step is detected in the next reading and corrected. This is "closed-loop control", the opposite of "open loop", which executes a command without checking its result.

**Estimation: the Kalman filter.** The robot has two sources of information about its position: the prediction (where should I be after the command I gave?) and the measurement (what does the sensor say?). Both are noisy. The Kalman filter combines them with a weighted average: the bigger weight goes to the less noisy source. And the weight is computed automatically from the variances: $K = P / (P + R)$, where $P$ is the uncertainty in the prediction and $R$ in the measurement. Then the uncertainty shrinks after each combination. The result is more precise than either source alone.

**Action: the PID controller.** It computes the motor command from the error $e$ (the remaining distance) with three terms: proportional $K_p e$ (big error, big push), integral $K_i \sum e$ (corrects the accumulated steady drift), and derivative $K_d \Delta e$ (brakes when the target approaches fast, preventing overshoot). Tuning the three constants is an art: too large a proportional term makes the robot overshoot the target and oscillate. In the code we compare P and PI; the derivative amplifies sensor noise unless the estimate is clean.

## Work it out by hand

The prediction: position 5.0 with uncertainty $P = 0.4$. The measurement: 5.6 with uncertainty $R = 0.25$. The weight $K = 0.4 / (0.4 + 0.25) = 0.615$. The estimate $5.0 + 0.615 \times (5.6 - 5.0) = 5.37$. And the new uncertainty $(1 - 0.615) \times 0.4 = 0.154$: less than both sources. The estimate is closer to the measurement because it is less noisy.

## Try it in code

```python
import numpy as np

K = 0.4 / (0.4 + 0.25)
print(f"by hand: estimate {5.0 + K * (5.6 - 5.0):.2f}, uncertainty {(1 - K) * 0.4:.3f}")

TARGET, STEPS = 10.0, 80
SENSOR_NOISE, MOTOR_NOISE = 0.5, 0.1
SLIP, SLOPE = 0.9, -0.03                                                   # wheels slip 10%, and a slope pushes back

def run(estimator, controller, seed):
    rng = np.random.default_rng(seed)
    position, estimate, uncertainty, integral, path = 0.0, 0.0, 0.01, 0.0, []
    for step in range(STEPS):
        reading = position + rng.normal(0, SENSOR_NOISE)                    # sense
        if estimator == "kalman":
            gain = uncertainty / (uncertainty + SENSOR_NOISE ** 2)          # estimate: trust the less noisy source
            estimate += gain * (reading - estimate)
            uncertainty *= 1 - gain
        else:
            estimate = reading                                              # believe the sensor as is
        error = TARGET - estimate                                           # plan
        integral = np.clip(integral + error, -20, 20)                       # a bounded integral: prevents windup
        if controller == "open loop":
            command = 0.5 if step < 20 else 0.0                             # a fixed plan: 20 × 0.5 = 10 metres, without looking
        else:
            kp, ki = controller
            command = np.clip(kp * error + ki * integral, -1, 1)
        position += command * rng.normal(SLIP, MOTOR_NOISE) + SLOPE        # act, and the world does not quite obey
        if estimator == "kalman":
            estimate += command                                             # prediction: where I should be after the command
            uncertainty += (MOTOR_NOISE * abs(command)) ** 2 + 0.01
        path.append(position)
    path = np.array(path)
    return abs(path[-1] - TARGET), path.max() - TARGET, np.abs(np.diff(path[-20:])).mean()

setups = [("open loop", "raw", "open loop"), ("P, raw sensor", "raw", (0.5, 0)), ("P, Kalman estimate", "kalman", (0.5, 0)),
          ("PI, Kalman estimate", "kalman", (0.5, 0.01)), ("P too aggressive, Kalman", "kalman", (2.4, 0))]
for name, estimator, controller in setups:
    final, overshoot, jitter = np.array([run(estimator, controller, seed) for seed in range(200)]).mean(0)
    print(f"{name:25} final error {final:.2f} m, overshoot {max(overshoot, 0):.2f} m, jitter at the end {jitter:.3f} m/step")
```

```text
by hand: estimate 5.37, uncertainty 0.154
open loop                 final error 3.38 m, overshoot 0.00 m, jitter at the end 0.030 m/step
P, raw sensor             final error 0.23 m, overshoot 0.53 m, jitter at the end 0.205 m/step
P, Kalman estimate        final error 0.23 m, overshoot 0.01 m, jitter at the end 0.036 m/step
PI, Kalman estimate       final error 0.12 m, overshoot 0.28 m, jitter at the end 0.037 m/step
P too aggressive, Kalman  final error 0.39 m, overshoot 0.66 m, jitter at the end 0.723 m/step
```

The hand calculation matches. In 200 trials per setup: the open loop executed a "10 metres" plan without looking, so wheel slip and the slope lost more than 3 metres. The proportional controller with the raw sensor got close, but jitters at the end because it chases the noise of each reading. The Kalman filter cut the jitter to about a sixth: the robot knows its position better than any single reading. But a small steady offset caused by the slope remained, which the integral term partly removed, at the price of a small overshoot. And the aggressive controller oscillates around the target, as the explanation predicts.

## Common mistakes

- **An open loop for a precise task.** Errors accumulate without correction.
- **Believing every sensor reading.** The robot chases noise.
- **Too large a proportional term.** Overshoot and oscillation.
- **An unbounded integral term.** It accumulates and causes a big overshoot (integral windup).
- **A wrong uncertainty estimate in the Kalman filter.** It trusts the wrong source.

## Exercises

**1.** The prediction has uncertainty 1.0, and the measurement uncertainty 1.0. What is the Kalman weight?

<details>
<summary>Solution</summary>

$1.0 / (1.0 + 1.0) = 0.5$: a plain average, because both sources are equally trusted.

</details>

**2.** A robot always stops a little before the target. Which PID term fixes that?

<details>
<summary>Solution</summary>

The integral: it accumulates the small steady error until it is enough to push the robot to the target.

</details>

**3.** Why does the uncertainty shrink after each measurement in the Kalman filter?

<details>
<summary>Solution</summary>

Because combining two independent sources gives more information than either; and motion increases it a little again because the motor is imprecise.

</details>

## Summary

- The loop: sense, estimate, plan, act, repeat.
- The Kalman filter combines prediction and measurement with a weight from uncertainty.
- PID: proportional, integral and derivative.
- We measured: the open loop lost more than 3 metres, Kalman cut the jitter, and the integral removed part of the steady offset.

## References

1. Kalman (1960), [A New Approach to Linear Filtering and Prediction Problems](https://doi.org/10.1115/1.3662552)
2. Thrun (2002), [Probabilistic Robotics](https://doi.org/10.1145/504729.504754)
3. Åström & Murray (2021), [Feedback Systems: An Introduction for Scientists and Engineers](https://fbswiki.org/wiki/index.php/Main_Page)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/25-robotics-and-world-models/01-sense-plan-act.md) · [Previous: Model cards and responsibility](../24-safety/06-model-cards.md) · [Next: Search and path planning](../25-robotics-and-world-models/02-search-and-planning.md)
<!-- /nav -->
