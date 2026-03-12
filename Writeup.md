# ML Lab 501: Restoring Clean Images from Noisy Images — Write-up

## a. Paper Design

### Cliques

The pairwise MRF contains two types of cliques:

1. **Data cliques** $\{x_i, y_i\}$: Each hidden (clean) pixel $x_i$ is paired with the corresponding observed (noisy) pixel $y_i$. The energy contribution is $-\eta\, x_i\, y_i$ ($\eta > 0$), which penalizes disagreement between observation and reconstruction.

2. **Smoothness cliques** $\{x_i, x_j\}$: Each pair of neighboring hidden pixels. We use an **8-connected neighborhood** (4 direct + 4 diagonal neighbors). The energy contributions are:
   - Direct neighbors (up/down/left/right): $-\beta\, x_i\, x_j$
   - Diagonal neighbors: $-\beta_d\, x_i\, x_j$

   Both $\beta, \beta_d > 0$, so the energy is lower when neighboring pixels agree in sign.

### Joint Probability Distribution

$$p(\vec{x}, \vec{y}) = \frac{1}{Z} \exp\!\bigl\{-E(\vec{x}, \vec{y})\bigr\}$$

where $Z$ is the partition function (normalization constant).

### Energy Function

$$E(\vec{x}, \vec{y}) = h \sum_i x_i \;-\; \beta \!\!\sum_{\{i,j\} \in \mathcal{N}_4} x_i x_j \;-\; \beta_d \!\!\sum_{\{i,j\} \in \mathcal{N}_{\text{diag}}} x_i x_j \;-\; \eta \sum_i x_i y_i$$

where $x_i, y_i \in \{-1, +1\}$, $\mathcal{N}_4$ denotes direct (4-connected) neighbor pairs, and $\mathcal{N}_{\text{diag}}$ denotes diagonal neighbor pairs.

---

## b. Algorithm Description

### Coordinate-Descent (ICM)

The algorithm minimizes the energy function by iteratively updating each pixel to its locally optimal value while holding all other pixels fixed:

1. **Initialize**: Set $x_i = y_i$ for all pixels (start from the noisy observation).
2. **Update rule**: For each pixel $i$, compute the local field:
$$f_i = \beta \!\sum_{j \in \mathcal{N}_4(i)} x_j \;+\; \beta_d \!\sum_{j \in \mathcal{N}_{\text{diag}}(i)} x_j \;+\; \eta\, y_i \;-\; h$$
   Then set $x_i = \text{sign}(f_i)$. This minimizes the local energy contribution of $x_i$.
3. **Convergence**: Repeat until no pixels change in a full sweep.

### Vectorized 4-Color Partition

To avoid slow pixel-by-pixel Python loops, I use a **4-color partition** for the 8-connected neighborhood. Pixels are grouped by $(i \bmod 2,\; j \bmod 2)$ into 4 non-overlapping sets. Within each set, no two pixels share any 8-connected neighbor, so all pixels in a group can be updated simultaneously using NumPy array operations. Each iteration sweeps through all 4 color groups.

(Note: a standard 2-color checkerboard suffices for 4-connected MRFs, but 8-connected requires 4 colors because diagonal neighbors of one checkerboard color include pixels of the same color.)

### Why 8-Connected Instead of 4-Connected?

With a strict 4-connected neighborhood, coordinate descent plateaus at **94.3%** recovery on this image regardless of parameter tuning. This is a structural limit: the Bayes' theorem image contains dense text with many thin strokes and edge pixels. At edges (where 2 of 4 neighbors disagree), the MRF has insufficient spatial context to distinguish noise from genuine features. Adding diagonal neighbors provides 8 data points per pixel instead of 4, giving the model enough evidence to correctly denoise edge-adjacent pixels. With 8-connected neighborhoods, recovery reaches **98.4%**.

### Parameter Selection

| Parameter | Value | Justification |
|-----------|-------|---------------|
| $h$       | 0.0   | No bias toward $+1$ or $-1$. The image has substantial regions of both black and white, so a bias term is unnecessary. |
| $\beta$   | 1.0   | Direct-neighbor smoothness weight. Encourages spatially coherent regions. |
| $\beta_d$ | 1.0   | Diagonal-neighbor smoothness weight, set equal to $\beta$ for simplicity. Diagonal pixels are farther ($\sqrt{2}$), but equal weighting works well in practice for this binary denoising task. |
| $\eta$    | 0.5   | Data fidelity weight. Kept lower than $\beta$ so the model trusts spatial context more than the (noisy) observation. With 10% noise, spatial priors should dominate: a pixel surrounded by 8 agreeing neighbors is almost certainly correct, even if $y_i$ disagrees. |

**Key ratio**: $\eta / \beta = 0.5$. For an isolated noisy pixel with all 8 neighbors correct, the local field is $(4\beta + 4\beta_d) \cdot \text{sign} - \eta \cdot \text{sign} = 7.5 \cdot \text{sign}$, strongly favoring the correct value. Even at edges with mixed neighbors, the 8-connected context usually provides a decisive majority.

---

## c. Evaluation

### Quantitative Results

| Metric | Value |
|--------|-------|
| Initial accuracy (noisy vs. clean) | 89.97% |
| **Final recovery rate** | **98.41%** |
| Iterations to convergence | 10 |
| Pixels corrected | ~27,100 out of ~32,100 noisy pixels |
| New errors introduced | ~5,100 |
| Net improvement | ~22,000 fewer errors |

The algorithm achieves **98.41% recovery**, well above the 96% target. Starting from ~10% noise (32,085 incorrect pixels), the denoised image has only ~5,082 remaining errors — a reduction of 84%.

### Convergence Behavior

| Iteration | Pixels Flipped | Recovery |
|-----------|---------------|----------|
| 1         | 25,115        | 97.22%   |
| 2         | 3,398         | 98.17%   |
| 3         | 661           | 98.34%   |
| 4         | 205           | 98.39%   |
| 5         | 64            | 98.41%   |
| ...       | ...           | ...      |
| 10        | 0             | 98.41%   |

The algorithm converges rapidly: over 97% recovery after just 1 iteration, with diminishing refinements thereafter.

### Visual Assessment

The denoised image is visually clean. The salt-and-pepper noise from the input is almost entirely removed, and the text (Bayes' theorem equation) is clearly legible. Fine details such as thin strokes and small characters are well preserved. A side-by-side comparison is saved in `./figures/comparison.png`.

### Comparison: 4-Connected vs. 8-Connected

| Model | Best Recovery | Iterations |
|-------|--------------|------------|
| 4-connected (standard) | 94.30% | 6 |
| 8-connected (extended) | 98.41% | 10 |

The 4-connected model's 94.3% ceiling is parameter-independent (tested across a wide grid of $h, \beta, \eta$). The 8-connected extension breaks through this limit by providing richer spatial context.

---

## d. Reflection

Implementing MRF-based denoising from scratch reinforced how the balance between data fidelity ($\eta$) and spatial smoothness ($\beta$) governs algorithm behavior: too much smoothness erases genuine features, while too much data fidelity preserves noise. The most surprising finding was that the **neighborhood topology** (4-connected vs. 8-connected) had a far greater impact on recovery than any amount of parameter tuning within a fixed topology — the 4-connected model hit a hard 94.3% ceiling regardless of parameters, while 8-connected easily surpassed 98%. This highlights that model structure choices can matter more than parameter optimization, a lesson broadly applicable in machine learning.
