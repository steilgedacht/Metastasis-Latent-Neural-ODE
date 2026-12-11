import json
import numpy as np
from .paths import DatasetPaths
from torch.utils.data import Dataset
from scipy.ndimage import binary_dilation

class LesionDataset(Dataset):
    def __init__(self, 
                 trajectories, 
                 device='cuda', 
                 dialation_iterations=5, 
                 background_samples=3000,
                 oversample_positive_samples=True):

        self.device = device
        self.trajectories = trajectories
        self.oversample_positive_samples = oversample_positive_samples

        with open(DatasetPaths().patient_to_idx(), "r") as f:
            self.patient_to_idx = json.load(f)

        with open(DatasetPaths().validation_samples(), "r") as f:
            self.validation_samples = json.load(f)
            self.validation_patients = [sample["Patient"] + "_" + sample["Lesion"]  for sample in self.validation_samples]
            self.validation_samples = {sample["Patient"] + "_" + sample["Lesion"] : sample for sample in self.validation_samples}

        self.dialation_iterations = dialation_iterations
        self.max_samples = background_samples
        self.proportion_dialation_background = 5
        self.proportion_pos_neg_samples = 2


    def __len__(self):
        return len(self.trajectories)
    
    def __getitem__(self, idx):
        trj = self.trajectories[idx]
            
        dates_list = trj.allowed_dates if hasattr(trj, 'allowed_dates') else trj.dates

        if (l_id := f"{trj.patient_id}_{trj.label_id}") in self.validation_patients:
            extrapolation_time = self.validation_samples[l_id]["extrapolation_dates"]
            interpolation_index = int(self.validation_samples[l_id]["interpolation"])

            dates_list = [date for date in dates_list if date not in extrapolation_time]
            if interpolation_index >= 0:  # -1 = no interpolation scan
                dates_list.pop(interpolation_index)

        random_time_point = str(np.random.choice(dates_list))

        coords, labels_sampled = self.prepare_data(random_time_point, trj)

        return coords, labels_sampled, self.get_embedding_id(trj)

    def get_embedding_id(self, trj):
        return np.int64((self.patient_to_idx[trj.patient_id] * 100) + trj.label_id)

    def prepare_data(self, random_time_point, trj):
        return self.sample_from_scan(self.load_scan(random_time_point, trj))

    def load_scan(self, date, trj):
        """Everything prepare_data needs from one scan that does not depend on
        the random draws (the expensive part: file load and dilation). Callers
        that sample the same scan many times can cache the result and pass it to
        sample_from_scan; the samples are the same as with prepare_data."""
        (labels, time_point), affine = trj.load_labels_for_inr(selected_date=date, absolute_day_number=True, affine=True)
        border_samples = binary_dilation(labels, iterations=self.dialation_iterations) - labels
        return {
            "labels": labels,
            "time_point": time_point,
            "affine": affine,
            "pos_coords": np.argwhere(labels),
            "border_samples_coords": np.argwhere(border_samples),
        }

    def sample_from_scan(self, scan):
        labels, time_point, affine = scan["labels"], scan["time_point"], scan["affine"]
        pos_coords = scan["pos_coords"]
        border_samples_coords = scan["border_samples_coords"]

        target_pos_samples = self.max_samples // self.proportion_pos_neg_samples
        target_sample_count = 2 * target_pos_samples
        if len(pos_coords) == 0:
            num_pos_samples = 0
            num_neg_needed = target_pos_samples
        else:
            num_pos_samples = (
                target_pos_samples
                if self.oversample_positive_samples
                else min(len(pos_coords), target_pos_samples)
            )
            num_neg_needed = target_sample_count - num_pos_samples

        # Arrays instead of Python lists (the list conversion was most of the
        # sampling time); same random draws and samples as before.
        neg_coords = border_samples_coords

        if len(neg_coords) > num_neg_needed // self.proportion_dialation_background:
            neg_coords = neg_coords[np.random.choice(len(neg_coords), size=num_neg_needed // 2, replace=True)]

        parts = [neg_coords]
        collected = len(neg_coords)
        while collected < num_neg_needed:
            candidate_coords = np.array([
                np.random.randint(0, s, num_neg_needed) for s in labels.shape
            ]).T
            is_bg = labels[candidate_coords[:,0], candidate_coords[:,1], candidate_coords[:,2]] <= 0.5
            parts.append(candidate_coords[is_bg])
            collected += int(is_bg.sum())

        neg_coords = np.concatenate(parts, axis=0)[:num_neg_needed]
        
        if len(pos_coords) == 0:
            all_sampled_indices = np.concatenate([neg_coords, neg_coords], axis=0)
        else:
            pos_idx = np.random.choice(
                len(pos_coords),
                size=num_pos_samples,
                replace=self.oversample_positive_samples,
            )
            pos_sampled = pos_coords[pos_idx]
            all_sampled_indices = np.vstack([pos_sampled, neg_coords])

        # Randomize before the meta split so support and query both contain
        # positive and negative samples instead of one class each.
        permutation = np.random.permutation(len(all_sampled_indices))
        all_sampled_indices = all_sampled_indices[permutation]

        # Convert sampled voxel indices to physical coordinates (mm) using the affine,
        # then center the volume and scale so 1 INR unit = 10 cm.
        i, j, k = all_sampled_indices.T
        voxel_indices = np.stack([i, j, k, np.ones_like(i)], axis=1)
        physical_coords = (affine @ voxel_indices.T).T[:, :3]

        volume_center_voxel = (np.array(labels.shape) - 1) / 2.0
        volume_center_phys = affine[:3, :3] @ volume_center_voxel + affine[:3, 3]

        coords = np.concatenate([
            ((physical_coords - volume_center_phys) / 100.0),
            np.full((len(i), 1), time_point, dtype=np.float32)
        ], axis=1)

        labels_sampled = labels[i, j, k]

        return coords.astype(np.float32), labels_sampled.astype(np.float32)


class MetaLesionDataset(LesionDataset):
    """Create temporal support/query tasks for meta-learning."""

    def __getitem__(self, idx):
        trj = self.trajectories[idx]
        dates_list = list(trj.allowed_dates if hasattr(trj, 'allowed_dates') else trj.dates)

        if f"{trj.patient_id}_{trj.label_id}" in self.validation_patients:
            dates_list = dates_list[:-1]

        if len(dates_list) < 2:
            raise ValueError("Meta-learning requires at least two scans per trajectory")

        query_idx = np.random.randint(1, len(dates_list))
        support_idx = np.random.randint(0, query_idx)
        support_coords, support_labels = self.prepare_data(str(dates_list[support_idx]), trj)
        query_coords, query_labels = self.prepare_data(str(dates_list[query_idx]), trj)

        return (
            np.concatenate([support_coords, query_coords], axis=0),
            np.concatenate([support_labels, query_labels], axis=0),
            self.get_embedding_id(trj),
        )


class Validation_Extrapolation_LesionDataset(LesionDataset):
    def __init__(self, 
                 trajectories, 
                 device='cuda', 
                 dialation_iterations=5, 
                 background_samples=3000):
        super().__init__(trajectories, device=device, dialation_iterations=dialation_iterations, background_samples=background_samples)
        trajectories = [trj for trj in self.trajectories if f"{trj.patient_id}_{trj.label_id}" in self.validation_patients]

        self.trajectories = []
        for trj in trajectories: # we need to duplicate the samples that have multiple extrapolation steps in the last 180 days
            l_id = f"{trj.patient_id}_{trj.label_id}"
            for T, date in zip(self.validation_samples[l_id]["extrapolation_T_minus"], self.validation_samples[l_id]["extrapolation_dates"]):
                self.trajectories.append((T, date, trj))

    def __getitem__(self, idx):
        T, extrapolation_timestep, trj = self.trajectories[idx]

        dates_list = trj.allowed_dates if hasattr(trj, 'allowed_dates') else trj.dates

        p_id = f"{trj.patient_id}_{trj.label_id}"
        extrapolation_time = self.validation_samples[p_id]["extrapolation_dates"]
        dates_list = [date for date in dates_list if date not in extrapolation_time]

        coords, labels_sampled = self.prepare_data(extrapolation_timestep, trj)
        return coords, labels_sampled, self.get_embedding_id(trj), T

class Validation_Interpolation_LesionDataset(LesionDataset):
    def __init__(self, 
                 trajectories, 
                 device='cuda', 
                 dialation_iterations=5, 
                 background_samples=3000):
        super().__init__(trajectories, device=device, dialation_iterations=dialation_iterations, background_samples=background_samples)
        # interpolation == -1 means the lesion has no interpolation scan.
        self.trajectories = [
            trj for trj in self.trajectories
            if f"{trj.patient_id}_{trj.label_id}" in self.validation_patients
            and int(self.validation_samples[f"{trj.patient_id}_{trj.label_id}"]["interpolation"]) >= 0
        ]

    def __getitem__(self, idx):
        trj = self.trajectories[idx]

        dates_list = trj.allowed_dates if hasattr(trj, 'allowed_dates') else trj.dates

        p_id = f"{trj.patient_id}_{trj.label_id}"
        interpolation_timestep = dates_list[int(self.validation_samples[p_id]["interpolation"])]

        coords, labels_sampled = self.prepare_data(interpolation_timestep, trj)
        return coords, labels_sampled, self.get_embedding_id(trj), -1


class Plotting_LesionDataset(LesionDataset):
    def __init__(self, 
                 trajectories, 
                 device='cuda', 
                 dialation_iterations=5, 
                 background_samples=3000):
        super().__init__(trajectories, device=device, dialation_iterations=dialation_iterations, background_samples=background_samples)
        with open(DatasetPaths().plotting_samples(), "r") as f:
            self.plotting_samples = [sample["Patient"] + "_" + sample["Lesion"]  for sample in json.load(f)]

        self.trajectories = [trj for trj in self.trajectories if f"{trj.patient_id}_{trj.label_id}" in self.plotting_samples]

    def __getitem__(self, idx):
        trj = self.trajectories[idx]

        dates_list = trj.allowed_dates if hasattr(trj, 'allowed_dates') else trj.dates

        coords, labels = self.prepare_data(dates_list[0], trj)
        trj.embedding_id = self.get_embedding_id(trj)
        trj.coords = coords
        trj.labels = labels
        return self.trajectories[idx]
