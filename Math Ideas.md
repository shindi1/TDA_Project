# Topology-Based Dataset Reduction using H0 Persistence

## 1. Objective

Given a dataset

[
D = {x_1, x_2, \dots, x_n},
]

we aim to construct a reduced subset

[
S \subset D, \quad |S| = k \ll n,
]

such that training a model on (S) yields similar performance to training on the full dataset (D):

[
A(M_S) \approx A(M_D).
]

The goal is to reduce data while preserving learning-relevant structure.

---

## 2. Representation

Each data point is embedded into a vector space:

[
\phi : \mathcal{X} \to \mathbb{R}^d, \quad e_i = \phi(x_i).
]

We obtain a point cloud:

[
E = {e_1, \dots, e_n} \subset \mathbb{R}^d.
]

We normalize embeddings:

[
\tilde e_i = \frac{e_i}{|e_i|}.
]

Distance is defined as cosine distance:

[
d(e_i, e_j) = 1 - \frac{e_i \cdot e_j}{|e_i||e_j|}.
]

---

## 3. Topological Construction (H0 Only)

We construct a Vietoris–Rips filtration:

[
VR_\epsilon(E) = {\sigma \subset E \mid d(e_i,e_j) \le \epsilon}.
]

We compute persistent homology in dimension 0:

[
H_0(VR_\epsilon(E)).
]

This yields connected components and persistence values.

### 3.1 Birth and Death Times ((b_j, d_j))

For (H_0), each data point initially forms its own connected component at scale

[
b_j = 0.
]

As (\epsilon) increases, components merge when an edge appears between them. Each merge event corresponds to a **death time** (d_j) for one of the components (the younger component in the filtration).

A computationally equivalent and practical way to obtain (H_0) persistence is via the **minimum spanning tree (MST)** of the complete graph with edge weights (d(e_i,e_j)):

* The sorted edge weights of the MST correspond to the merge scales.
* Each edge weight (w) is a death time (d_j) for some component.

Thus for (H_0):

[
p_j = d_j - b_j = d_j.
]

**Interpretation:**

* Small (d_j): the component quickly merges with others (less isolated / less distinctive).
* Large (d_j): the component persists longer (more isolated / more distinctive region of the data).

**Essential (infinite) component:** one component persists to infinity. In practice, replace

[
d_j = \infty \quad \text{by} \quad d_j = \epsilon_T,
]

where (\epsilon_T) is the maximum filtration value considered.

---

## 4. Components

At a chosen scale (\epsilon^*), the dataset splits into connected components:

[
C_1, C_2, \dots, C_M.
]

Each component represents a region of the data manifold. The choice of (\epsilon^*) can be tied to a quantile of the MST edge weights (e.g., 80th percentile), which controls how coarse the partition is.

---

## 5. Persistence-Based Weighting

We normalize persistence values:

[
\tilde p_j = \frac{p_j}{\sum_{m=1}^M p_m}.
]

These define relative importance of each component.

---

## 6. Budget Allocation

Given total budget (k), allocate samples per component:

[
k_j = \left\lfloor k \cdot \tilde p_j \right\rfloor
= \left\lfloor k \cdot \frac{p_j}{\sum_{m=1}^M p_m} \right\rfloor.
]

### 6.1 Meaning of (k)

* (k) is the **target size of the reduced dataset** (S).
* Typically chosen as a fraction of the original size: (k = \lfloor f \cdot n \rfloor) with (f \in (0,1)).
* It controls the compression level (e.g., 10%, 25%, 50%).

Because of the floor operation, in general

[
\sum_{j=1}^M k_j \le k.
]

To match the exact budget, distribute the remainder

[
r = k - \sum_{j=1}^M k_j
]

to the components with the largest fractional parts of (k \cdot \tilde p_j) (largest-remainder apportionment).

---

## 7. Reduction Operator

Define

[
R(C_j, k_j) = \arg\min_{S \subseteq C_j, |S| = k_j} \sum_{x \in C_j} \min_{y \in S} d(x,y).
]

This selects representative points minimizing reconstruction error.

In practice, this is approximated (e.g., greedy farthest-point sampling or k-medoids).

---

## 8. Final Reduced Dataset

[
S = \bigcup_{j=1}^M R(C_j, k_j).
]

This combines reduced components into the final dataset.

---

## 9. Interpretation

* Embedding defines geometry
* H0 captures connectivity structure
* (d_j) (and thus (p_j)) measure how long components remain distinct
* Allocation distributes sampling budget according to persistence
* Reduction operator selects representatives within each region

---

## 10. Hypothesis

[
\text{Topo}(S) \approx \text{Topo}(D) \implies A(M_S) \approx A(M_D).
]

Preserving topological structure preserves training performance.

---

## 11. Notes for Implementation

* Compute embeddings (e_i = \phi(x_i))
* Normalize to (\tilde e_i)
* Compute pairwise distances or k-NN graph
* Compute MST (for H0 persistence) to obtain (d_j)
* Choose (\epsilon^*) (e.g., quantile of MST weights)
* Extract connected components (C_j)
* Compute (p_j = d_j) (with truncation for the essential class)
* Allocate (k_j) using normalized persistence
* Apply reduction operator (R(C_j,k_j))
* Combine into (S)

---

This formulation is intentionally minimal: H0 + persistence only, avoiding higher-dimensional homology and additional weighting terms for clarity and stability.
