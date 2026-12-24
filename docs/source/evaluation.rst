Evaluation
==========

This document describes how submitted data is scored in the CellMap Segmentation Challenge.

Resampling
----------
Before scoring, the predicted volumes are resampled to ensure they are compared to the ground truth at the same resolution and region of interest (ROI). For more details on the resampling process, refer to `evaluation_resampling.rst`.

Instance Segmentations
----------------------

- **Classes Included**: The following classes are included in the instance segmentation evaluation:

  - Cell (`cell`)
  - Endosome (`endo`)
  - Lipid droplet (`ld`)
  - Lysosome (`lyso`)
  - Mitochondria (`mito`)
  - Microtubule (`mt`)
  - Nuclear pore (`np`)
  - Nucleus (`nuc`)
  - Peroxisome (`perox`)
  - Vesicle (`ves`)
  - Vimentin (`vim`)

- **Scoring Components**:

  - **Hausdorff Distance**: The Hausdorff distance is calculated in nanometers between the predicted and ground truth instance segmentations. This metric measures the maximum distance between any point on the predicted instance and its nearest point on the ground truth instance, and vice versa.

  - **F1 Score**: The F1 score is calculated as :math:`\frac{2 \cdot \text{TP}}{2 \cdot \text{TP} + \text{FP} + \text{FN}}`, where TP, FP, and FN count matched and unmatched instances after optimal 1:1 matching via min-cost flow.

- **Score Normalization and Combination**:

  - The Hausdorff distance is normalized to a range of [0.1, 1] using the maximum distance of the crop, which is half of its smallest physical side. Specifically, the normalized Hausdorff distance is :math:`0.1 + 0.9 \cdot \frac{1.01^{-d/\|\text{voxel\_size}\|} - 1.01^{-D/\|\text{voxel\_size}\|}}{1 - 1.01^{-D/\|\text{voxel\_size}\|}}`, where :math:`d` is the Hausdorff distance and :math:`D` is the maximum distance of the crop.

  - The combined score is calculated as the geometric mean of the F1 score and the normalized Hausdorff distance.

  - The F1 score and the normalized Hausdorff distance are pooled over all crops for each class. The final instance score is the mean of the combined scores of all instance classes.

Semantic Segmentations
----------------------

- **All non-instance classes are included as semantic labels**

- **Scoring Components**:

  - **Intersection over Union (IoU)**: The IoU is calculated as the intersection of the predicted and ground truth segmentations divided by their union. This metric measures the overlap between the predicted and ground truth segmentations.

- **Score Normalization and Combination**:

  - The IoU of each class is calculated from the voxel counts summed over all crops. The final semantic score is the mean of the IoU of all semantic classes.
