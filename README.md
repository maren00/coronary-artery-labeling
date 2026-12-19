# Coronary Artery Labeling

Automatic labeling of the 18 standard coronary artery segments from cardiac CT, comparing anatomical rules, classical machine learning, a graph neural network and nnU-Net.

![Four coronary trees from the public ASOCA dataset, relabeled by segment](assets/labeled_trees.png)

*Cases from the public ASOCA dataset, relabeled with the SCCT segment definitions.*

> Research code. It is not a medical device and must not be used for diagnosis or any clinical decision.

## Overview

To report coronary artery disease, a cardiologist needs to know which segment of the tree a lesion is in: a narrowing in the proximal LAD matters far more than one in a distal branch. Segmentation networks usually return a single binary mask, so the segment names still have to be assigned by hand.

This project takes the 3D binary mask of the coronary arteries from a CT angiography (CCTA) and assigns each centerline point to one of the 18 segments defined by the Society of Cardiovascular Computed Tomography (SCCT) [1]. It was developed in collaboration with Hospital de la Santa Creu i Sant Pau, Barcelona.

Why it is hard:

- **Anatomy varies.** Several segments are optional, and branches differ in number, length and position between people.
- **Boundaries are conventions.** Some segments end at a bifurcation, others at a change of curvature or at a fraction of the vessel length.
- **Labeled data is scarce.** No public dataset with these labels was found, so the 40 training cases of the ASOCA challenge [2] were relabeled in 3D Slicer, with review by clinical experts.

## Approach

```mermaid
flowchart LR
    A[Binary coronary mask] --> B[Split right and left artery]
    B --> C[3D skeleton]
    C --> D[Points in mm]
    D --> E[Minimum spanning tree]
    E --> F[Rules: image axes]
    E --> G[Rules: distance to heart chambers]
    E --> H[18 classifiers on graph features]
    E --> I[GraphSAGE]
    D --> J[18 classifiers on coordinates]
    K[CCTA image] --> L[nnU-Net, 19 classes]
```

**Centerlines.** The mask is split into right (RCA) and left (LCA) coronary arteries by connected components. The tree is thinned to a one-voxel skeleton as a whole, so neighboring segments stay connected, and voxels become points in millimetres.

**Tree graph.** Points are joined with a minimum spanning tree. Nodes with more than two neighbors are bifurcations, and the highest leaf is the vessel origin.

| Strategy | Idea |
|---|---|
| Bifurcation angle and curvature | Start a new segment where the tangent turns by more than 35° |
| Topological rules | Walk the tree from its origin and choose each branch by its position along the image axes |
| Chamber-aware rules | Same walk, but choose branches by distance to ventricles, atria and apices, segmented with TotalSegmentator [3] |
| Classical ML, coordinates | 18 classifiers on (x, y, z) |
| Classical ML, graph features | The same classifiers with depth, geodesic distance, visit order and degree (the first version also used the node index, see Results) |
| Transition detection | Logistic regression that looks for the points where the segment changes |
| GraphSAGE [4] | Two graph convolutions on the tree, coordinates as node features |
| nnU-Net [5] | Segments directly from the CCTA image, 3D full resolution, 5 folds, 2000 epochs |

## Results

Classical models use a 70/30 split and GraphSAGE an 80/20 split. Both keep each case entirely in train or test. Accuracy is measured per centerline point.

| Method | Right artery (5 segments) | Left artery (11 segments) |
|---|---|---|
| Coordinates, best classifier | 0.71 (SVM) | 0.44 (logistic regression) |
| Graph features, logistic regression, first reported | 0.93 * | 0.57 * |
| **Graph features, logistic regression, leak removed** † | **0.78** | **0.44** |
| GraphSAGE, last training epoch | 0.65 | 0.43 |

\* **These two are inflated by a leak.** The strongest feature was the node index, which is just the row number of the point. The centerline tables are written one segment after another, so the row number follows the reference labels and would not exist for a new, unlabeled tree.

† **Corrected numbers, measured in a later rerun** on the same cases and the same test split. The rerun first reproduced the original scores (0.93 and 0.58), then dropped the node index and shuffled the points inside each case. Values are the mean of five shuffles (0.760 to 0.791 right, 0.431 to 0.451 left). With the leak removed, graph features still help on the right artery (0.70 with coordinates and the same classifier) but not on the left (0.44).

<p align="center"><img src="assets/feature_importance_rca.png" width="560" alt="Mean absolute logistic regression coefficient per feature for the right coronary artery; the node index dominates"></p>

**Rule-based labeling.** Both rule sets labeled the tree they were developed on (ASOCA *Normal 1*) correctly on visual comparison with the reference. They were not evaluated on other cases, so this shows feasibility, not accuracy.

![Right and left coronary arteries labeled with chamber-aware rules, with the heart chambers shown as point clouds](assets/chamber_rules.png)

**nnU-Net.** Mean Dice over five folds is high for large proximal vessels and collapses for small or rare ones:

| pRCA | mRCA | dRCA | LM | pLAD | mLAD | pLCx | dLAD | R-PDA | D1 | OM1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.823 | 0.761 | 0.712 | 0.811 | 0.780 | 0.569 | 0.664 | 0.385 | 0.168 | 0.116 | 0.039 |

In three of the five folds the network never recovered most of the side branches, which pulls their averages towards zero. The remaining predictions also contain gaps and label changes inside a vessel:

![nnU-Net prediction on a public ASOCA case with fragmented branches enlarged](assets/nnunet_prediction.png)

Full tables are in [docs/results.md](docs/results.md).

### Limitations

- Only 40 cases, all right-dominant, so segments 15 and 18 never appear and left-dominant anatomy is untested.
- The best of 18 classifiers was chosen on the test set, with a single split and no separate validation set.
- Point-wise models ignore neighbors, which produces label jumps along a vessel. The small two-layer GraphSAGE on raw coordinates does not fix this.
- Transition detection reaches 0.99 accuracy by predicting "no transition" everywhere. It found no transition at all.
- The rules expect clean centerlines: no tertiary branches and exactly two children per bifurcation. They do not assign OM2.
- Each rule compares only the first point of every child branch. When the branches leave at similar angles, a small shift of the bifurcation point can swap two labels.
- The chamber-aware rule at the left main takes the branch closer to the right ventricle as the LCx, the opposite of what anatomy suggests. It is kept as it was run; check it before using other data.

## Repository structure

```
coronary_labeling/
  preprocessing.py   artery separation, skeleton, voxels to points
  graph.py           minimum spanning tree and traversal
  geometry.py        tangent and bifurcation angles
  heuristic.py       axis and chamber rules
  chambers.py        distances to heart chambers and apices
  features.py        graph features, transition labels
  models.py          18 classifiers, split by case
  gnn.py             GraphSAGE
  evaluation.py      per-segment reports, nnU-Net Dice tables
  synthetic.py       synthetic trees for tests and demo
scripts/             command-line entry points
notebooks/           walkthrough on synthetic data
tests/               pytest suite on synthetic data
docs/results.md      full result tables
```

## Getting started

```bash
pip install -r requirements.txt
pytest
```

The tests and [the walkthrough notebook](notebooks/01_synthetic_walkthrough.ipynb) run on synthetic trees and need no download.

**Data.** No images, masks, annotations or trained weights are distributed here. Request the CCTA images and binary masks from the [ASOCA challenge](https://asoca.grand-challenge.org/). Training also needs multi-label masks with the values 1 to 19 (19 = tertiary branch):

```
data/
  labels/   Normal_1.nii.gz ... Diseased_20.nii.gz   multi-label masks
  binary/   same file names                          binary masks
```

```bash
python scripts/prepare_centerlines.py data/labels data/centerlines --binary data/binary
python scripts/train_classifiers.py data/centerlines --artery rca --features coordinates
python scripts/train_classifiers.py data/centerlines --artery lca --features graph --drop-node-index --shuffle-rows 0
python scripts/train_graphsage.py data/centerlines --artery rca
```

nnU-Net was trained with the [official framework](https://github.com/MIC-DKFZ/nnUNet); `evaluation.nnunet_dice_table` reads its `summary.json` files.

## Tech stack

Python, NumPy, SciPy, pandas, scikit-image, NiBabel, NetworkX, scikit-learn, XGBoost, LightGBM, CatBoost, PyTorch Geometric, nnU-Net, TotalSegmentator, 3D Slicer, Plotly.

The skeletonization by segments is adapted from existing research code.

## References

1. Leipsic et al. *SCCT guidelines for the interpretation and reporting of coronary CT angiography.* Journal of Cardiovascular Computed Tomography, 2014.
2. Gharleghi et al. *Automated segmentation of normal and diseased coronary arteries – The ASOCA challenge.* Computerized Medical Imaging and Graphics, 2022.
3. Wasserthal et al. *TotalSegmentator: Robust segmentation of 104 anatomical structures in CT images.* 2023.
4. Hamilton, Ying and Leskovec. *Inductive Representation Learning on Large Graphs.* NeurIPS, 2017.
5. Isensee et al. *nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.* Nature Methods, 2021.
