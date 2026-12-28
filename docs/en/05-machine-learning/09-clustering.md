<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/09-clustering.md) · [Previous: Support vector machines](../05-machine-learning/08-svm.md) · [Next: Dimensionality reduction and PCA](../05-machine-learning/10-pca.md)
<!-- /nav -->

# Clustering and k-means

## What you will learn

- Discovering groups in data that has no answers.
- Writing the K-Means algorithm from scratch.
- Choosing the number of groups, and knowing when groups are an illusion.

## The problem

You have 10,000 customers and no column that says "customer type". You suspect there are patterns: some buy often in small amounts, and others buy once a year for a large sum. Everything so far needed correct answers to learn from. Here there are none, and we want the algorithm to suggest the grouping itself.

## An everyday example

You want to place three coffee stands in a crowded square. First you put them in random spots, and everyone goes to the nearest one. Then you move each stand to the middle of its customers. For some people the nearest stand changes, so you move them again. After a few rounds nothing moves. That is the whole K-Means algorithm.

## The idea in a picture

```mermaid
flowchart TB
    A["Pick k centres"] --> B["Assign each point to the nearest centre"]
    B --> C["Move each centre to the mean of its points"]
    C --> D{"Did anything change?"}
    D -->|"yes"| B
    D -->|"no"| E["Done"]
```

## Explanation

**What does the algorithm improve?** The sum of squared distances between each point and its centre, called inertia. Each of the two steps lowers it or leaves it unchanged, so the algorithm must stop. But it may stop at a poor solution if it started badly. So we repeat it from different starts and keep the best, and pick well-spread first centres with the **k-means++** method.

**How do we choose k?** There is not always one right answer. Do not pick the lowest inertia, because it normally falls as k grows, reaching zero when every point is its own group. A useful measure is the **silhouette**: for each point it compares the distance to its own group with the distance to the nearest other group. A value of 1 means clear separation, and 0 means overlap. The most important measure is usefulness: will you really treat the groups differently?

**Limits of K-Means.** It assumes groups are round and of similar size, and it forces every point to belong somewhere, even outliers. Two important alternatives:

- **DBSCAN:** joins points that are densely packed, finds any shape, and leaves distant points without a group. Instead of k you give it a neighbourhood distance.
- **Hierarchical clustering:** merges the two closest groups again and again, giving a tree that you cut at the level you like.

**An important warning.** K-Means **always** gives you k groups, even from random noise with no structure. Groups in the output are not evidence of groups in reality. We will see this in the code.

Clustering is also used to compress images (each colour becomes the nearest of 16), to speed up search over similar vectors, and to organise thousands of comments after turning them into vectors.

## Work it out by hand

Points on a line: 1, 2, 9, 10. We start with two bad centres, 1 and 2.

- Round 1: point 1 goes to the first centre and the rest (2, 9, 10) to the second. New centres: 1 and 7.
- Round 2: point 2 is closer to 1 (distance 1) than to 7 (distance 5), so it moves. Centres: 1.5 and 9.5.
- Round 3: nothing changes. $\text{Inertia} = 4 \times 0.5^2 = 1$.

## Try it in code

```python
import numpy as np

def kmeans(points, centres):
    while True:
        distance = ((points[:, None] - centres[None]) ** 2).sum(axis=2)
        group = distance.argmin(axis=1)
        moved = np.array([points[group == k].mean(axis=0) if (group == k).any() else centres[k] for k in range(len(centres))])
        if np.allclose(moved, centres):
            return group, centres, distance.min(axis=1).sum()
        centres = moved

line = np.array([[1.0], [2.0], [9.0], [10.0]])
group, centres, inertia = kmeans(line, line[:2])
print("by hand:", centres.ravel(), "inertia", inertia)

rng = np.random.default_rng(0)
blobs = np.vstack([rng.normal(c, 0.6, (100, 2)) for c in [(0, 0), (4, 0), (0, 4), (4, 4)]])
runs = [kmeans(blobs, blobs[rng.choice(400, 4, replace=False)])[2] for _ in range(20)]
print(f"20 random starts: best={min(runs):.0f} worst={max(runs):.0f}")
```

```text
by hand: [1.5 9.5] inertia 1.0
20 random starts: best=287 worst=1052
```

Same data and same algorithm, and the only difference is the start. That is why one run is not enough. Now we choose k, try noise, and try a shape that is not round:

```python
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score, silhouette_score

noise = rng.uniform(0, 4, (400, 2))
for name, data in [("blobs", blobs), ("noise", noise)]:
    s = {k: silhouette_score(data, KMeans(k, n_init=10, random_state=0).fit_predict(data)) for k in range(2, 7)}
    print(name, {k: round(float(v), 2) for k, v in s.items()})

moons, truth = make_moons(400, noise=0.05, random_state=0)
print("moons K-Means:", round(adjusted_rand_score(truth, KMeans(2, n_init=10, random_state=0).fit_predict(moons)), 2),
      "DBSCAN:", round(adjusted_rand_score(truth, DBSCAN(eps=0.2).fit_predict(moons)), 2))
```

```text
blobs {2: 0.47, 3: 0.54, 4: 0.71, 5: 0.61, 6: 0.52}
noise {2: 0.37, 3: 0.4, 4: 0.42, 5: 0.4, 6: 0.4}
moons K-Means: 0.27 DBSCAN: 1.0
```

The silhouette rose clearly at 4 for the real groups. Noise gave middling values close to one another with no clear peak, although K-Means divided it with full confidence. On the moons, K-Means failed and DBSCAN succeeded.

## Common mistakes

- **Forgetting to standardize.** The salary column will decide the groups alone.
- **Choosing k by the lowest inertia.** You will always choose the largest k.
- **Believing groups without checking.** Read examples from each, and cluster half of the data again to see whether they hold.
- **Naming groups of people and then treating the names as facts.** The name came from you, not from the data.

## Exercises

**1.** Points: 0, 2, 10, 12, with centres 0 and 10. Compute the centres after one round and then the inertia.

<details>
<summary>Solution</summary>

The centres are 1 and 11. Each point is 1 away from its centre, so $\text{Inertia} = 4$.

</details>

**2.** Why can we not compute the "accuracy" of clustering with real customers?

<details>
<summary>Solution</summary>

Because there is no correct answer to compare with. We measure cohesion, stability and practical usefulness instead.

</details>

**3.** How would you use K-Means to compress an image to 16 colours?

<details>
<summary>Solution</summary>

Treat each pixel as a point of three numbers (RGB), cluster with k=16, then store each pixel's group number (4 bits instead of 24) plus the table of sixteen colours.

</details>

## Summary

- Clustering suggests groups without answers.
- K-Means repeats two steps: assign, then move.
- Run it from several starts, and choose k by a measure and by usefulness.
- It always gives groups, so check that they are real.

## References

1. scikit-learn, [Clustering](https://scikit-learn.org/stable/modules/clustering.html)
2. Arthur, Vassilvitskii (2007), [k-means++: The Advantages of Careful Seeding](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)
3. James et al., [An Introduction to Statistical Learning](https://www.statlearning.com/)

<!-- nav -->
[Contents](README.md) · [العربية](../../ar/05-machine-learning/09-clustering.md) · [Previous: Support vector machines](../05-machine-learning/08-svm.md) · [Next: Dimensionality reduction and PCA](../05-machine-learning/10-pca.md)
<!-- /nav -->
