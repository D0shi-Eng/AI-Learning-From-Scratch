"""عربة تحمل عمودًا (CartPole) بمعادلات الفيزياء الكلاسيكية، بلا أي مكتبة خارجية. تستعملها دروس الوحدة 15."""
import math

import numpy as np

# الثوابت هي نفسها في مسألة Barto وSutton وAnderson (1983) كي تُقارن النتائج بالمراجع
GRAVITY, CART_MASS, POLE_MASS, HALF_LENGTH, FORCE, DT = 9.8, 1.0, 0.1, 0.5, 10.0, 0.02
X_LIMIT, ANGLE_LIMIT, MAX_STEPS = 2.4, 12 * 2 * math.pi / 360, 500


class CartPole:
    """الحالة: موضع العربة وسرعتها وزاوية العمود وسرعته الزاوية. الفعل 0 يدفع يسارًا و1 يمينًا."""

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.state, self.steps = self.rng.uniform(-0.05, 0.05, 4), 0
        return self.state.astype(np.float32)

    def step(self, action):
        x, speed, angle, spin = self.state
        force = FORCE if action == 1 else -FORCE
        cos, sin = math.cos(angle), math.sin(angle)
        total = CART_MASS + POLE_MASS
        temp = (force + POLE_MASS * HALF_LENGTH * spin ** 2 * sin) / total
        spin_acc = (GRAVITY * sin - cos * temp) / (HALF_LENGTH * (4 / 3 - POLE_MASS * cos ** 2 / total))
        speed_acc = temp - POLE_MASS * HALF_LENGTH * spin_acc * cos / total
        # تكامل أويلر البسيط كما في المسألة الأصلية: خطوة 20 مللي ثانية
        self.state = np.array([x + DT * speed, speed + DT * speed_acc, angle + DT * spin, spin + DT * spin_acc])
        self.steps += 1
        fell = abs(self.state[0]) > X_LIMIT or abs(self.state[2]) > ANGLE_LIMIT
        return self.state.astype(np.float32), 1.0, fell or self.steps >= MAX_STEPS

    def fell(self):
        """هل انتهت المحاولة بالسقوط لا ببلوغ الحد الأقصى؟ يفرق بين «لا مستقبل» و«قُطع الوقت»."""
        return self.steps < MAX_STEPS


def evaluate(policy, episodes=10, seed=123):
    """متوسط عدد الخطوات التي يبقى فيها العمود قائمًا، على محاولات ثابتة البذرة."""
    env, totals = CartPole(seed), []
    for _ in range(episodes):
        observation, total, done = env.reset(), 0, False
        while not done:
            observation, reward, done = env.step(policy(observation))
            total += reward
        totals.append(total)
    return float(np.mean(totals))
