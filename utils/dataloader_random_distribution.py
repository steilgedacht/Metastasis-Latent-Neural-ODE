"""Baseline sampler: training points drawn uniformly over the whole volume.

Same as ``DenseLesionDataset`` (same items, times, preloading, crops and
coordinates), but without importance sampling: no positive/negative balancing
and no border band. Every point is a uniformly random voxel of the full volume,
exactly like the far-background samples of the dense sampler, and its label is
read from the masks. Positives therefore only appear in proportion to the
lesion's volume share (usually far below 1 %).

Observed points (target scan time): label = target mask at that voxel.
Intermediate points (random time between the first and last training scan):
label 1 inside the core (positive in all other scans), 0 outside the union
(negative in all other scans). Voxels in between have no known label at an
intermediate time; they are rejected and redrawn, so the distribution is
uniform over the voxels with a defined label.
"""
import numpy as np

from .dataloader_dense import DenseLesionDataset, _crop_lookup


class RandomDistributionLesionDataset(DenseLesionDataset):
    """``DenseLesionDataset`` with uniform sampling over the full volume."""

    @staticmethod
    def _uniform_voxels(shape, count):
        return np.random.randint(0, np.asarray(shape, dtype=np.int64), size=(count, 3))

    def _sample_observed(self, crop, target_mask, sample_count):
        voxels = self._uniform_voxels(crop.shape, sample_count)
        labels = _crop_lookup(target_mask, crop.origin, voxels).astype(np.float32)
        return voxels, labels

    def _sample_intermediate(self, crop, core, union, sample_count):
        if sample_count == 0:
            return np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=np.float32)
        ambiguous = union & ~core  # label unknown at an intermediate time
        accepted, total = [], 0
        while total < sample_count:
            draw = max(2 * (sample_count - total), 64)
            candidates = self._uniform_voxels(crop.shape, draw)
            keep = candidates[~_crop_lookup(ambiguous, crop.origin, candidates)]
            accepted.append(keep)
            total += len(keep)
        voxels = np.concatenate(accepted)[:sample_count]
        labels = _crop_lookup(core, crop.origin, voxels).astype(np.float32)
        return voxels, labels
