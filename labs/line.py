"""تعلّم معدل الإنتاج من أمثلة بسيطة."""
import argparse

def train(rate=0.1, steps=40):
    # الزمن بالدقائق وعدد القطع في تجربة افتراضية
    data = [(1, 3), (2, 6), (3, 9)]
    weight = 0.0
    for step in range(steps + 1):
        loss = sum((weight*x-y)**2 for x,y in data)/len(data)
        if step in (0, 1, steps):
            print(f"step={step} weight={weight:.5f} loss={loss:.6g}")
        if step < steps:
            gradient = sum(2*x*(weight*x-y) for x,y in data)/len(data)
            weight -= rate*gradient
    print(f"test x=4 prediction={4*weight:.4f} target=12")
    return weight

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rate", type=float, default=0.1)
    train(parser.parse_args().rate)
