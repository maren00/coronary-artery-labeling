"""From a coronary segmentation volume to labeled centerline points.

Three steps: split the tree into right and left coronary arteries, thin it to a
one-voxel-wide skeleton, and convert skeleton voxels to millimetre coordinates.
"""

import nibabel as nib
import numpy as np
import pandas as pd
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

COORDINATES = ["Px", "Py", "Pz"]


def separate_rca_lca(mask):
    """Split a binary coronary mask into ``(rca, lca)`` masks.

    Components are found with 26-connectivity. The one whose center of mass has
    the lowest index on the first axis is the RCA and the highest is the LCA, so
    the volume must follow that orientation. Small disconnected islands should be
    removed beforehand because every component takes part in the comparison.
    """
    components, count = label(np.asarray(mask), return_num=True, connectivity=3)
    if count < 2:
        raise ValueError("Expected at least two connected components (RCA and LCA).")

    x_centers = [region.centroid[0] for region in regionprops(components)]
    rca_id = int(np.argmin(x_centers)) + 1
    lca_id = int(np.argmax(x_centers)) + 1
    return (
        (components == rca_id).astype(np.uint8),
        (components == lca_id).astype(np.uint8),
    )


def skeletonize_by_segment(multilabel, binary=None):
    """Return a labeled skeleton of a multi-label coronary volume.

    The whole tree is skeletonized once and the segment labels are then read at
    the skeleton voxels. Thinning each segment on its own would leave gaps at the
    segment boundaries. Procedure adapted from existing research code.

    ``binary`` optionally provides the mask to thin; by default it is every
    non-zero voxel of ``multilabel``.
    """
    multilabel = np.asarray(multilabel)
    mask = (multilabel if binary is None else np.asarray(binary)) > 0
    skeleton = skeletonize(mask) > 0
    return np.where(skeleton, multilabel, 0).astype(np.uint8)


def voxels_to_points(volume, voxel_size):
    """Convert non-zero voxels to millimetre coordinates of their centers.

    The image origin is taken as (0, 0, 0): ``(index + 0.5) * voxel_size``.
    """
    indices = np.column_stack(np.where(np.asarray(volume) > 0)).astype(float)
    return (indices + 0.5) * np.asarray(voxel_size, dtype=float)


def skeleton_to_dataframe(labeled_skeleton, voxel_size, segments):
    """Return a ``Px, Py, Pz, label`` table for the requested segments.

    Rows are grouped by segment, in the order given by ``segments``. Features
    derived from the row position therefore carry label information; see
    ``ORDER_DEPENDENT_FEATURE`` in :mod:`coronary_labeling.features`.
    """
    labeled_skeleton = np.asarray(labeled_skeleton)
    tables = []
    for segment in segments:
        points = voxels_to_points(labeled_skeleton == segment, voxel_size)
        table = pd.DataFrame(points, columns=COORDINATES)
        table["label"] = segment
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def load_nifti(path):
    """Load a NIfTI file and return ``(data, voxel_size)``."""
    image = nib.load(str(path))
    return image.get_fdata(), image.header.get_zooms()[:3]
