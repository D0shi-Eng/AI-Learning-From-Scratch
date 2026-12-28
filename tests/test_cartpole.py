import unittest

import numpy as np

from labs.cartpole import MAX_STEPS, CartPole, evaluate


class CartPoleTest(unittest.TestCase):
    def test_same_seed_same_episode(self):
        a, b = CartPole(4), CartPole(4)
        self.assertTrue(np.array_equal(a.reset(), b.reset()))
        for action in (1, 0, 1, 1):
            self.assertTrue(np.array_equal(a.step(action)[0], b.step(action)[0]))

    def test_pushing_one_way_falls_fast(self):
        self.assertLess(evaluate(lambda o: 1), 30)

    def test_balancing_rule_beats_random_and_stops_at_limit(self):
        # قاعدة يدوية: ادفع نحو جهة ميل العمود وسرعته
        steady = evaluate(lambda o: int(o[2] + 0.5 * o[3] > 0))
        rng = np.random.default_rng(0)
        self.assertGreater(steady, 5 * evaluate(lambda o: int(rng.integers(2))))
        self.assertLessEqual(steady, MAX_STEPS)

    def test_fell_distinguishes_timeout(self):
        env = CartPole(0)
        env.reset()
        done = False
        while not done:
            done = env.step(1)[2]
        self.assertTrue(env.fell())


if __name__ == "__main__":
    unittest.main()
