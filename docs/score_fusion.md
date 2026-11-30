# Handcrafted features and score-level fusion

This document describes the optional Stage 4 fusion path in this repository: the eight
handcrafted features computed from each preprocessed signature, and the three fusion rules
that combine them with the ConvNeXt-Tiny deep cosine score.

The fusion path is **optional**. Running `training/evaluate.py` without
`--fusion-config` reproduces the deep baseline exactly; the fusion code is only reached
when a fitted config is supplied.

## Why fuse at all

The deep Siamese embedding captures global appearance but is trained on identity
discrimination. It is already strong on random forgeries. On **skilled** forgeries the
writer deliberately imitates the reference, so global appearance is close and a
single similarity score can saturate. Cheap geometric evidence — ink-zone layout, stroke
orientation, projection profiles, slant — is complementary and cheap to compute. Fusing
both at the score level (rather than the feature level) keeps each modality's
representation intact and lets the fusion be fitted and audited separately.

How the two modalities are combined matters as much as what they measure. A weighted
average lets a high deep score carry weak hand evidence over the threshold, which is one
route to a same-length random false accept; the `min` (veto) rule exists to prevent that.
See "Fusion rules" below.

## Feature contract

Every feature is computed from the same `uint8` grayscale image the CNN consumes:
the Stage 2.2 output of `preprocessing.signature_preprocessing.preprocess_signature`
(or an already preprocessed Stage 2.2 grayscale file). Reading through the shared
loader is what prevents train/serve skew between the CNN and the handcrafted branch.

All eight values are bounded to `[0, 1]`. Seven are similarities where larger means
"more alike"; `x_slant_diff` is a normalised distance where smaller means "more alike".

| Feature | Direction | Description |
| --- | --- | --- |
| `sim_zone_8x8` | similarity | `1 - 0.5 * L1` between 8x8 ink-fraction layouts over the ink bbox |
| `sim_zone_4x4` | similarity | Same, on a 4x4 grid |
| `sim_zone_3x3` | similarity | Same, on a 3x3 grid |
| `sim_orient_hist` | similarity | `1 - 0.5 * L1` between 12-bin magnitude-weighted gradient-orientation histograms |
| `sim_slant_std` | similarity | Symmetric ratio of the orientation spread (circular std) of the strokes |
| `h_proj` | similarity | `1 - 0.5 * L1` between L1-normalised horizontal ink profiles |
| `v_proj` | similarity | `1 - 0.5 * L1` between L1-normalised vertical ink profiles |
| `x_slant_diff` | distance | Normalised angular difference of dominant slant, in `[0, 1]` |

### Why this vector, and what was retired

The vector was re-selected with `scripts/analyze_feature_separation.py`, which reports each
feature's separation from genuine pairs at the *deployed operating point* inside a **hard
stratum** of impostors that match the reference in script, length and stroke. AUC alone was
misleading: the deep score's AUC was about 0.97 while same-length random impostors still
cleared the threshold.

Retired, because they measure the document or the pen rather than the writer:

| Retired feature | Hard-stratum AUC | Hard FAR at a 3% budget |
| --- | --- | --- |
| `sim_ink_aspect_similarity` | 0.53 | ~15% |
| `sim_density_similarity` | 0.53 | ~14% |
| `sim_hu_similarity` | 0.66 | — |
| `x_endpoints_ratio` | 0.69 | — |
| `x_junctions_ratio` | 0.70 | — |

The two size ratios are symmetric ratios of *absolute* size, so a same-length impostor
**scores highly on them** — they were the single largest contributor to the random
false-accept rate. Mean stroke width (`ink_area / skeleton_length`) was retired earlier for
the same reason: it is an absolute pen property, so two writers sharing a pen look alike
while one writer using two pens looks different.

The absolute scalars (`aspect`, `density`, `endpoint_density`, `junction_density`, `hu`)
are still computed and cached, so the separation audit can recompute the retired vector and
keep before/after numbers reproducible.

The `_ratio` helper is symmetric: `min(a, b) / max(a, b)`, returning `1.0` when both
values are zero. Histogram similarity is `1 - 0.5 * L1` between L1-normalised vectors,
which is bounded to `[0, 1]`. Slant difference is wrapped modulo π and divided by π/2
so it lands in `[0, 1]`.

### Zone layout

The grid is laid over the tight ink bounding box and holds the fraction of ink in each
cell, so the feature measures *where* the ink sits, not how large the signature is. That is
what makes it a writer property instead of a length proxy: two same-length signatures with
different stroke placement get different zone histograms. Three nested resolutions are kept
because the coarse grid is robust to stroke jitter while the fine grid is sensitive to it.

### Skeleton and topology

`binarize_ink` produces a boolean ink mask. For an already-binary image (whose only
values are 0 and 255, as written by `preprocessing.preprocess_dataset` without
`--grayscale`) it applies the fixed cut
`INK_THRESHOLD = 200`; for any other grayscale image it falls back to Otsu's method.
Because Stage 2.2 output is dark ink on a pure-white background -- grayscale strokes are
preserved by default and only the background is forced to 255 -- the fixed cut is safe
there and avoids re-estimating Otsu per image. An image with no ink raises
`ValueError` so a blank crop is routed to review instead of being scored.

Skeletonisation uses `cv2.ximgproc.thinning` when the OpenCV contrib build happens to be
installed, and otherwise falls back to a **pure-NumPy Zhang–Suen thinning**
implementation. No `opencv-contrib-python` or `scikit-image` dependency is added, so the
module runs on the plain `opencv-python` wheel that `requirements.txt` already pins.

Endpoints and junctions are counted from the **Rutovitz crossing number** of each skeleton
pixel -- the number of `0 -> 1` transitions around its 8-neighbourhood ring -- and
normalised by skeleton length. It is 1 at an endpoint, 2 along an ordinary stroke, and 3+
at a junction. Counting raw 8-neighbours instead is wrong: an ordinary 8-connected
diagonal stride also has three-neighbour pixels, so a plain circle reports hundreds of
junctions and the junction density degenerates to a constant. The count is computed
with NumPy shifts rather than `cv2.filter2D`, because an integer kernel with a
same-as-source output silently saturates on some OpenCV builds and destroys the count.

### Slant and orientation

Dominant slant is estimated from a doubled-angle circular mean over Sobel gradients,
restricted to a dilated ink region so paper texture and background gradients do not
vote. The gradient is perpendicular to the stroke, so the mean is rotated by 90° to
describe the stroke itself. The estimate is wrapped modulo π; only differences between
images are used, so the absolute convention does not matter. The comparison is the
wrapped angular difference, so a slant of `+5°` and `-5°` do not count as a large
mismatch.

The same gradients give two more features. `sim_slant_std` is the *spread* of stroke
orientation, `sqrt(-2 ln R) / 2` where `R` is the resultant length of the doubled angles: 0
for perfectly parallel strokes and larger for a signature that mixes orientations. Unlike a
raw slant difference it is a per-image property, so it separates a writer who always holds
one pen angle from one who varies. `sim_orient_hist` keeps the full 12-bin angular
distribution instead of collapsing it to a single angle, so a signature mixing several
stroke directions is described by the mix. One Sobel pass feeds all three.

### Hu moments (retired)

The seven Hu moments are still computed on the ink mask cropped to its tight bounding box,
then converted to *signed* log space as `sign(h) * log10(|h| + 1e-12)` so a moment
changing sign is not hidden by the magnitude compression. The pair feature that compared
them is **retired** from the fused vector: on the hard stratum it carried almost no writer
signal (AUC 0.66). It is retained in the separation audit so the retired vector stays
reproducible.

## Fusion rules

Three rules combine `S_deep` with `mean(H_hand)`, where `H_hand` is the "higher is more
similar" handcrafted vector (`x_slant_diff` is inverted first):

| Rule | Score | Fitted parameters |
| --- | --- | --- |
| `weighted` | `w1 * S_deep + w2 * mean(H_hand)`, `w1 + w2 = 1` | `w1`, grid-searched |
| `logistic` | `sigmoid(c0 * S_deep + Σ ci * H_hand_i + b)` | all coefficients |
| `min` | `min(S_deep, mean(H_hand))` | none — the veto |

The `min` rule is the one that targets same-length random false accepts. A weighted average
is compensatory: a deep score of 0.98 lifts a hand score of 0.62 to
`0.7*0.98 + 0.3*0.62 = 0.872`, over the deployed threshold; `min` returns 0.62, below it.
The cost is that genuine pairs whose hand features are noisy are pulled down too, which is
why the rule is fitted and compared against the others through the same out-of-fold
protocol and kept only when it wins.

`fit_fusion --fusion-type all` fits all three and keeps the one with the best out-of-fold
score at the requested operating point; `--target-far` calibrates the stored threshold to a
FAR budget on skilled forgeries instead of the equal-error point.

Note that `min` and `logistic` are applied **per reference pair and then averaged**, because
that is what `scoring.fusion.score_queries` does at evaluation time. `--fit-unit query` (the
default) therefore applies only to the `weighted` rule; for the other two the threshold is
calibrated in the per-pair space the scorer actually produces.
