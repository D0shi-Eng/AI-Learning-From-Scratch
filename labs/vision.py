"""تصنيف خطوط في صور من تسعة بكسلات."""
def predict(pixels):
    rows = [sum(pixels[i:i+3]) for i in (0,3,6)]
    cols = [sum(pixels[i::3]) for i in range(3)]
    if max(rows) == max(cols):
        return "uncertain"
    return "horizontal" if max(rows) > max(cols) else "vertical"

if __name__ == "__main__":
    for sample in ("000111000","010010010","100010001","010111010"):
        print(*[sample[i:i+3] for i in (0,3,6)], predict(list(map(int,sample))), sep="\n")
