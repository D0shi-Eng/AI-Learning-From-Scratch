"""تعلّم اختيار الأفعال في ممر من خمس خانات."""
import random

def train():
    rng = random.Random(7)
    q = [[0.,0.] for _ in range(5)]
    for episode in range(300):
        state = 2
        for _ in range(30):
            action = rng.randrange(2) if rng.random()<0.25 else int(q[state][1]>q[state][0])
            nxt = state + (-1,1)[action]
            reward = 1 if nxt==4 else -1 if nxt==0 else -0.02
            target = reward + 0.9*max(q[nxt])
            q[state][action] += 0.2*(target-q[state][action])
            if nxt in (0,4):
                break
            state = nxt
    for state in (1,2,3):
        print(f"state={state} left={q[state][0]:.3f} right={q[state][1]:.3f}")
    return q

if __name__=="__main__":
    train()
