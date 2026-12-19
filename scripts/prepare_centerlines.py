"""Convert labeled coronary masks into centerline tables.

Input files are named ``Normal_<n>.nii.gz`` and ``Diseased_<n>.nii.gz``. Each one
produces ``df_rca_<n|d><n>.csv`` and ``df_lca_<n|d><n>.csv``.
"""

import argparse
import re
from pathlib import Path

import _path  # noqa: F401
from coronary_labeling.preprocessing import (
    load_nifti,
    skeleton_to_dataframe,
    skeletonize_by_segment,
)
from coronary_labeling.segments import ARTERY_SEGMENTS

CASE_NAME = re.compile(r"(Normal|Diseased)_(\d+)\.nii\.gz$")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path, help="folder with multi-label masks")
    parser.add_argument("output", type=Path, help="folder for the CSV tables")
    parser.add_argument("--binary", type=Path, help="folder with the binary masks to thin")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    for path in sorted(args.labels.glob("*.nii.gz")):
        match = CASE_NAME.search(path.name)
        if not match:
            continue
        labels, voxel_size = load_nifti(path)
        binary = load_nifti(args.binary / path.name)[0] if args.binary else None
        skeleton = skeletonize_by_segment(labels, binary)
        case = match.group(1)[0].lower() + match.group(2)
        for artery, segments in ARTERY_SEGMENTS.items():
            table = skeleton_to_dataframe(skeleton, voxel_size, segments)
            table.to_csv(args.output / f"df_{artery}_{case}.csv", index=False)
        print(f"{path.name}: done")


if __name__ == "__main__":
    main()
