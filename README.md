# Coronary Artery Labeling

**Teaching a computer to name the coronary arteries, in collaboration with [Hospital de la Santa Creu i Sant Pau](https://www.santpau.cat), Barcelona.**

Automatic labeling of the 18 standard coronary segments from cardiac CT: a clinically reviewed dataset, a centerline and graph pipeline, and seven labeling strategies, from anatomical rules to graph neural networks and nnU-Net.

![Four coronary trees from the public ASOCA dataset, relabeled by segment](assets/labeled_trees.png)

*Cases from the public ASOCA dataset, relabeled with the 18-segment clinical standard.*

[Published paper](https://doi.org/10.1007/978-3-032-17734-6_2) · [Full written report (open access)](https://repositori.upf.edu/items/098ce11d-7dfb-4ae0-8943-ca46a01f50aa) · [All result tables](docs/results.md) · [Walkthrough notebook](notebooks/01_synthetic_walkthrough.ipynb)

> Research code. It is not a medical device and must not be used for diagnosis or any clinical decision.

## Why it matters

In coronary artery disease, *where* a narrowing is matters as much as how severe it is. A lesion in the proximal left anterior descending artery threatens a large part of the heart muscle; the same lesion in a distal branch affects far less. That is why every finding is reported by segment, following the 18-segment standard of the Society of Cardiovascular Computed Tomography (SCCT) [1].

At the hospital, cardiologists identify those segments by hand. Analysing one scan takes **between twenty minutes and one hour**. This project is the labeling step of a larger effort in the hospital's cardiac imaging unit to automate that workflow:

```mermaid
flowchart LR
    A[CT angiography] --> B[Artery<br>segmentation]
    B --> C["<b>Segment labeling</b><br>(this project)"]
    C --> D[Stenosis and plaque<br>quantification]
    D --> E[Automatic<br>report]
    E --> F[Priority queue<br>of cases]
    style C fill:#2a7f9e,color:#fff
```

Severity per segment, the report and the priority of a patient all depend on knowing which segment is which.

**What makes it hard**

- **Anatomy varies.** Several segments are optional, and branches differ in number, length and position between people.
- **Boundaries are conventions.** Some segments end at a bifurcation, others at a change of curvature or at a fraction of the vessel length.
- **Labeled data did not exist.** No public dataset with these labels was found, so it had to be created first.

## Highlights

- **A new ground truth.** The 40 training cases of the public ASOCA challenge [2] were relabeled in 3D with the 18-segment standard, and the labels were reviewed and validated by clinical experts of the hospital.
- **Used in a published paper.** The segment annotations made the evaluation in [*A Clinically-Informed Benchmark for Topology-Aware Coronary Artery Segmentation*](https://doi.org/10.1007/978-3-032-17734-6_2) possible (STACOM 2025, Springer LNCS). I am a co-author. See [Publication](#publication).
- **Clinical knowledge turned into code.** Rules built with input from cardiologists walk the arterial tree and use the distance to the heart chambers to decide which branch is which.
- **Seven strategies on the same cases**, so their strengths and failures can be compared: geometry, two rule systems, 18 classical classifiers on two feature sets, GraphSAGE and nnU-Net.
- **Results that were questioned.** A label leak that had inflated the best score was found, removed and measured again (see [Results](#results)).

## The dataset

The original ASOCA masks say where the arteries are, not their names, and many branches were cut short. The masks were completed and then divided into segments by hand in 3D Slicer, with an extra label for non-standard branches.

| Completing the original mask | Assigning the segments |
|---|---|
| ![Original ASOCA mask next to the completed mask](assets/dataset_completion.png) | ![Binary coronary tree and the same tree divided into segments](assets/segment_annotation.png) |

Half of the cases are healthy and half diseased. The main vessels appear in all or nearly all of the 40 cases, while branches such as the second obtuse marginal or the ramus intermedius appear in fewer than half, which makes them hard to learn. The masks and annotations are not distributed here.

## Publication

The relabeled dataset was also the basis for evaluating segmentation models in a peer-reviewed paper:

> C. Acebes, A. Galdran, A. H. Moustafa, **M. Clapers**, O. Camara. **A Clinically-Informed Benchmark for Topology-Aware Coronary Artery Segmentation.** *Statistical Atlases and Computational Models of the Heart (STACOM 2025)*, Lecture Notes in Computer Science, vol. 16459, pp. 13-22. Springer, 2026. [doi:10.1007/978-3-032-17734-6_2](https://doi.org/10.1007/978-3-032-17734-6_2)

The paper compares loss functions designed to preserve the topology of the vessels. With labels for every segment, performance can be measured separately for primary, secondary and tertiary branches instead of only for the whole tree. That reveals what a single score hides: the methods perform similarly on the clinically most important segments, and in the smaller branches the quality of the annotations matters more than the choice of method.

The benchmark code belongs to the paper and is not part of this repository.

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

![Skeleton of the whole tree combined with the division by segments](assets/skeletonization.png)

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

### Rules with anatomical context

The first rule system decides by direction: up, down, front, back. That depends on how the heart is oriented in the scan. The second one replaces directions with anatomy. It segments the heart chambers with TotalSegmentator and measures how far each branch runs from the ventricles, the atria and the two apices.

![Heart chambers, anatomical features extracted from them, and the labeled left coronary artery](assets/chamber_overview.png)

## Results

Classical models use a 70/30 split and GraphSAGE an 80/20 split. Both keep each case entirely in train or test. Accuracy is measured per centerline point.

| Method | Right artery (5 segments) | Left artery (11 segments) |
|---|---|---|
| Coordinates, best classifier | 0.71 (SVM) | 0.44 (logistic regression) |
| **Graph features, logistic regression** † | **0.78** | **0.44** |
| GraphSAGE, last training epoch | 0.65 | 0.43 |

The structure of the tree helps on the right artery (0.78 against 0.70 with coordinates and the same classifier). On the left artery, with more and more variable branches, it does not.

† **Corrected value.** The first version of this experiment, also in the written report, gave 0.93 and 0.57. Its strongest feature was the index of each point, and the points were stored one segment after another, so the index gave away the label. The rerun reproduced the original scores on the same test split, then removed the index and shuffled the points (mean of five shuffles). Details and all 18 models are in [docs/results.md](docs/results.md).

**Rule-based labeling.** Both rule sets labeled the tree they were developed on (ASOCA *Normal 1*) correctly on visual comparison with the reference. They were not evaluated on other cases, so this shows feasibility, not accuracy.

![Right and left coronary arteries labeled with chamber-aware rules, with the heart chambers shown as point clouds](assets/chamber_rules.png)

**nnU-Net.** Mean Dice over five folds is high for large proximal vessels and collapses for small or rare ones:

| pRCA | mRCA | dRCA | LM | pLAD | mLAD | pLCx | dLAD | R-PDA | D1 | OM1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.823 | 0.761 | 0.712 | 0.811 | 0.780 | 0.569 | 0.664 | 0.385 | 0.168 | 0.116 | 0.039 |

In three of the five folds the network never recovered most of the side branches, which pulls their averages towards zero. The remaining predictions also contain gaps and label changes inside a vessel:

![nnU-Net prediction on a public ASOCA case with fragmented branches enlarged](assets/nnunet_prediction.png)

Full tables are in [docs/results.md](docs/results.md).

### What was learned

- The three learning-based labelers share one weakness: they decide point by point or voxel by voxel, and an artery is not a set of independent points. Labels jump along a vessel that a person would name in one go.
- The rules have the opposite profile. They give continuous, explainable labels, but they need a clean tree and typical anatomy.
- The natural next step is a hybrid: let a model propose labels per branch, and let anatomy and topology decide which combinations are possible. Published methods that model topology on larger datasets report F1-scores of 0.87 to 0.96.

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
