import importlib.util
from pathlib import Path
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import mlflow
import mlflow.pytorch
from tqdm import tqdm
from utils.mri_dataloader import MRI_Dataloader
from utils.region_prior import attach_region_boxes
from utils.compute_tracker import TrainingComputeTracker, samples_per_epoch
from utils.schedulers import build_scheduler
from utils.dataloader import Validation_Extrapolation_LesionDataset, Validation_Interpolation_LesionDataset, Plotting_LesionDataset
from utils.train_plotting import *
from utils.grid_validation import evaluator_from_config, grid_validation_metrics, lesion_validation_cases
import argparse
import requests
import json
import os
import socket
import tempfile
from mlflow.artifacts import get_artifact_repository

hostname = socket.gethostname()
print(f"Hostname: {hostname}")

def check_if_mlflow_is_running(config):
    try:
        requests.get(f"{config.mlflow_tracking_uri}/version")
    except Exception as e:
        import shutil
        import time
        shutil.os.system("tmux new-session -d -s mlflow_server 'mlflow server --port 5124'")
        print("Starting Mlflow in a new tmux session...")
        time.sleep(5)

def load_config(config_path: str):
    config_file = Path(config_path)
    spec = importlib.util.spec_from_file_location(config_file.stem, config_file)
    config_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config_module)
    return config_module.Config()


def _dataset_item_to_trajectory_and_date(item):
    """Return the trajectory object and the date used for that dataset item."""
    if isinstance(item, tuple) and len(item) == 3:
        _, date, trj = item
        return trj, str(date)
    return item, None


def _voxel_volume_cm3_from_trajectory(trj, selected_date=None):
    """Compute the physical voxel volume for the given trajectory at one date."""
    if selected_date is None:
        selected_date = str(trj.allowed_dates[0] if hasattr(trj, 'allowed_dates') else trj.dates[0])
    _, affine = trj.load_labels_for_inr(selected_date=selected_date, absolute_day_number=True, affine=True)
    voxel_volume_mm3 = float(np.prod(np.abs(np.diag(affine)[:3])))
    return voxel_volume_mm3 / 1000.0

def plot_extrapolation_time(loss_T_pairs, global_step):
    loss_np = np.array([[l[0], l[1].item()] for l in loss_T_pairs])

    x = 180 - loss_np[:, 1]
    y = 1 - loss_np[:, 0]

    # Calculate linear regression slope (m) and intercept (b)
    m, b = np.polyfit(x, y, 1)

    plt.scatter(x, y, label="Extrapolation Scan")
    x_line = np.linspace(1, 180, 200)
    plt.plot(x_line, m * x_line + b, color="red", linestyle="--", label=f"Linear Fit (Slope = {m:.6f})")

    plt.title("Extrapolation Dice Score after t_days in the last 180 days")
    plt.ylabel("Dice Score")
    plt.ylim(0, 1)
    plt.xlabel("t [days]")
    plt.xlim(1, 183)
    plt.xticks(list(range(0, 181, 20)))
    plt.legend()
    output_path = f"/tmp/Extrapolation_Dice_Score_Distribution_Step{global_step}.png"
    plt.savefig(output_path)
    mlflow.log_artifact(output_path)
    plt.close()

_GRID_EVALUATOR = None


def _grid_evaluator():
    """One evaluator per run so the fine ground-truth grids are cached across epochs."""
    global _GRID_EVALUATOR
    if _GRID_EVALUATOR is None:
        _GRID_EVALUATOR = evaluator_from_config(config)
    return _GRID_EVALUATOR


def validate_polation_grid(data_loader, text, plot, global_step, criterion):
    """Coarse-to-fine uniform-grid Dice, matching validation_arena.py (see utils/grid_validation.py)."""
    del criterion
    evaluator = _grid_evaluator()
    lesion_ids, results, loss_T_pairs = [], [], []
    for trj, date, embedding_id, T in tqdm(
        lesion_validation_cases(data_loader.dataset), desc=text, total=len(data_loader.dataset)
    ):
        result = evaluator.evaluate(model, trj, date, embedding_id)
        lesion_ids.append(f"{trj.patient_id}_{trj.label_id}")
        results.append(result)
        loss_T_pairs.append((1.0 - result.dice_score, torch.tensor(T)))

    metrics, mean_dice = grid_validation_metrics(
        text.lower().replace(" ", "_"), lesion_ids, results, evaluator,
        extrapolation=(text == "Valid Extrapolation"),
    )
    mlflow.log_metrics(metrics, step=global_step)

    if text == "Valid Extrapolation" and plot:
        plot_extrapolation_time(loss_T_pairs, global_step)

    return 1.0 - mean_dice


def validate_polation(data_loader, text, plot, global_step, criterion):
    """Dispatch on config.validation_mode: "grid" (default) or "sampled" (legacy)."""
    mode = getattr(config, "validation_mode", "grid")
    if mode == "grid":
        return validate_polation_grid(data_loader, text, plot, global_step, criterion)
    if mode == "sampled":
        return validate_polation_sampled(data_loader, text, plot, global_step, criterion)
    raise ValueError(f"Unknown validation_mode: {mode!r} (expected 'grid' or 'sampled').")


def validate_polation_sampled(data_loader, text, plot, global_step, criterion):
    """Legacy: Dice on the importance-sampled points of the dataset (biased towards the lesion)."""
    loss = 0.0
    volume_error_cm3 = []

    batch_size = getattr(data_loader, 'batch_size', 1) or 1

    loss_T_pairs = []

    for batch_idx, (v_coords, v_labels, v_p_idx, T) in enumerate(tqdm(data_loader, desc=text, total=len(data_loader))):
        v_coords, v_labels, v_p_idx = v_coords.to(config.device), v_labels.unsqueeze(-1).to(config.device), v_p_idx.to(config.device)
        v_preds = model(v_coords, v_p_idx)
        l = criterion.dice_loss(v_preds, v_labels).item()
        loss += l 

        loss_T_pairs.append((l, T))

        dataset_start = batch_idx * batch_size
        dataset_end = dataset_start + v_coords.shape[0]
        for local_idx, sample_p_idx in enumerate(v_p_idx.cpu().tolist()):
            data_idx = dataset_start + local_idx
            if data_idx >= len(data_loader.dataset.trajectories):
                break
            dataset_item = data_loader.dataset.trajectories[data_idx]
            trj, date = _dataset_item_to_trajectory_and_date(dataset_item)
            voxel_volume_cm3 = _voxel_volume_cm3_from_trajectory(trj, date)

            pred_count = (torch.sigmoid(v_preds[local_idx]).squeeze(-1) > 0.5).sum().item()
            true_count = (v_labels[local_idx].squeeze(-1) > 0.5).sum().item()
            volume_error_cm3.append(abs(pred_count - true_count) * voxel_volume_cm3)

    mlflow.log_metrics({
        text.lower().replace(" ", "_") + "_dice_loss"  : loss / len(data_loader),
        text.lower().replace(" ", "_") + "_dice_score" : 1 - loss / len(data_loader),
        text.lower().replace(" ", "_") + "_median_wrongly_predicted_volume_cm3" : np.median(np.array(volume_error_cm3)),
        text.lower().replace(" ", "_") + "_average_wrongly_predicted_volume_cm3" : np.array(volume_error_cm3).mean(),
        text.lower().replace(" ", "_") + "_wrongly_predicted_volume_cm3" : np.sum(np.array(volume_error_cm3)),
    }, step=global_step)

    if text == "Valid Extrapolation" and plot:
        plot_extrapolation_time(loss_T_pairs, global_step)

    return loss / len(data_loader)


def train_inr(
        model, 
        train_loader, 
        valid_interpolation_loader, 
        valid_extrapolation_loader,
        plotting_LesionDataset, 
        config,
    ):
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=config.lr, 
        weight_decay=config.weight_decay
    )
    scheduler = build_scheduler(optimizer, config)  # config.scheduler, default cosine
    criterion = config.loss_fn

    model.to(config.device)
    losses = []
    best_val_loss = float("inf")
    best_model_logged = False
    
    global_step = epoch = grads = 0
    compute = TrainingComputeTracker(model)

    for epoch in range(1, config.epochs + 1):
        total_loss = 0

        # ==== Training Loop ====
        model.train()
        for i, (coords, labels, patient_idx) in tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch}/{config.epochs}"):

            coords = coords.to(config.device).requires_grad_(True)
            labels = labels.to(config.device)
            patient_idx = patient_idx.to(config.device)

            if coords.ndim == 4:
                batch_size, num_timepoints, num_points, coord_dim = coords.shape
                coords = coords.reshape(
                    batch_size * num_timepoints, num_points, coord_dim
                )
                labels = labels.reshape(batch_size * num_timepoints, num_points)
                patient_idx = patient_idx.repeat_interleave(num_timepoints)

            labels = labels.unsqueeze(-1)
            if coords.shape[1] == 0: continue

            optimizer.zero_grad()

            with compute.measure():
                predictions = model(coords, patient_idx)

                loss = criterion(predictions, labels, coords=coords if config.use_total_variation_loss else None)

                if loss.requires_grad: # only used for baseline models with no parameters
                    loss.backward()
            if loss.requires_grad:
                grads = [ p.grad.detach().flatten() for p in model.parameters() if p.grad is not None]
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.max_grad_norm_clip) 
                optimizer.step()
            compute.update(n_samples=coords.shape[0], n_points=labels.numel())
            compute.log_estimate(samples_per_epoch(train_loader), config.epochs)

            total_loss += loss.item()

            if i % config.train_log_interval == 0:
                if grads:
                    all_grads = torch.cat(grads)

                    # Log statistical distribution metrics
                    mlflow.log_metric(
                        "grad_mean", all_grads.mean().item(), step=global_step
                    )
                    mlflow.log_metric("grad_max", all_grads.max().item(), step=global_step)
                    mlflow.log_metric("grad_min", all_grads.min().item(), step=global_step)
                    mlflow.log_metric("grad_std", all_grads.std().item(), step=global_step)
                mlflow.log_metrics(
                    {
                        "training_loss" : loss.item(),
                        **criterion.loss_to_report,
                        "wrongly_predicted_total_volume" : (predictions > 0.5).sum().item() - (labels > 0.5).sum().item(),
                        **compute.metrics(),
                    },
                    step=global_step
                )

            global_step += 1

            if i % config.train_delete_cache_interval == 0:
                del coords, labels, patient_idx, predictions, loss
                torch.cuda.empty_cache()

        if config.only_train: continue

        # ==== Evaluation Loop ====
        model.eval()

        if epoch % config.validation_interval == 0:
            with torch.no_grad():
                val_loss = validate_polation(valid_extrapolation_loader, "Valid Extrapolation", epoch % config.plot_validation_interval == 0, global_step, criterion)
                validate_polation(valid_interpolation_loader, "Valid Interpolation", epoch % config.plot_validation_interval == 0 , global_step, criterion)
            if val_loss < best_val_loss:
                active_run = mlflow.active_run()
                if active_run is None:
                    raise RuntimeError("Cannot log the best model without an active MLflow run.")

                with tempfile.TemporaryDirectory() as temp_dir:
                    model_path = Path(temp_dir) / "best_model"
                    mlflow.pytorch.save_model(
                        model,
                        str(model_path),
                        serialization_format="pickle",
                    )
                    if best_model_logged:
                        get_artifact_repository(active_run.info.artifact_uri).delete_artifacts("best_model")
                    mlflow.log_artifacts(str(model_path), artifact_path="best_model")

                best_val_loss = val_loss
                best_model_logged = True
        if epoch % config.plot_validation_interval == 0:
            with torch.no_grad():
                for trj in plotting_LesionDataset:
                    plot_contanct_sheet(model, epoch, trj, config)
                    plot_lesion_time_evolution(model, epoch, trj, config, final_side_length=True)

        mlflow.log_metric("learning_rate", scheduler.get_last_lr()[0], step=global_step)
        scheduler.step()
        
        avg_loss = total_loss / len(train_loader)
        losses.append(avg_loss)
        
        if (epoch + 1) % config.print_loss_interval == 0:
            print(f"Epoch {epoch+1}/{config.epochs}, Loss: {avg_loss:.6f}")

    # ==== Final Logging and Visualization ====
    mlflow.log_metrics(compute.metrics(), step=global_step)
    
    mlflow.pytorch.log_model(
        model, 
        name=config.model_save_name, 
        serialization_format="pickle"
    )

    with torch.no_grad():
        for trj in plotting_LesionDataset:  
            plot_contanct_sheet(model, epoch, trj, config, final_side_length=True)
            plot_lesion_time_evolution(model, epoch, trj, config, final_side_length=True)

    return losses

def add_base_configurations(config):
    with open("configs/base_config.json", "r") as f:
        base_config = json.load(f)
    for key, value in base_config.items():
        if not hasattr(config, key):
            setattr(config, key, value)
    return config

if __name__ == "__main__":
    argument_parser = argparse.ArgumentParser(description="Train a Lesion Trajectory model.")
    argument_parser.add_argument("--config", type=str, default="configs/00_default/config.py", help="Path to the configuration file.")
    args = argument_parser.parse_args()
    config = load_config(args.config)
    config = add_base_configurations(config)
    print(f"Using configuration from: {args.config}")

    mlflow.set_tracking_uri(config.mlflow_tracking_uri)
    check_if_mlflow_is_running(config)
    mlflow.set_experiment(config.mlflow_experiment_name)

    with mlflow.start_run(run_name=config.mlflow_run_name):
        mri_dataloader = MRI_Dataloader()
        mri_dataloader.cache_lesion_trajectories_from_n_scans(
            n_scans=config.lesion_trajectories_with_more_than_n_scans, 
            only_growing=config.use_only_growing_lesions
        )

        assert mri_dataloader.cache_lesion_trajectories is not None, "No Lesions cached"
            
        trajectories = mri_dataloader.cache_lesion_trajectories * config.training_dataset_samples_duplication_factor
        
        train_dataset = config.train_dataset_class(
            trajectories, 
            dialation_iterations=config.dialation_iterations, 
            device=config.device, 
            background_samples=config.background_samples,
            oversample_positive_samples=config.oversample_positive_samples,
            # opt-in dense sampler options (other dataset classes do not take them)
            **{key: getattr(config, key) for key in ("near_field_fraction", "near_field_margin_mm", "voxel_jitter",
                                    "single_time_items")
               if hasattr(config, key)},
        )
        train_loader = DataLoader(
            train_dataset, 
            batch_size=config.batchsize, 
            shuffle=True, 
            num_workers=config.num_workers, 
            prefetch_factor=config.prefetch_factor, 
            pin_memory=config.pin_memory, 
            persistent_workers=config.persistent_workers
        )
        
        interpolation_dataset_class = getattr(
            config,
            "validation_interpolation_dataset_class",
            Validation_Interpolation_LesionDataset,
        )
        extrapolation_dataset_class = getattr(
            config,
            "validation_extrapolation_dataset_class",
            Validation_Extrapolation_LesionDataset,
        )

        valid_interpolation_dataset = interpolation_dataset_class(
            mri_dataloader.cache_lesion_trajectories, 
            dialation_iterations=1, 
            device=config.device, 
            background_samples=config.background_samples
        )
        valid_interpolation_loader = DataLoader(
            valid_interpolation_dataset, 
            shuffle=False
        )

        valid_extrapolation_dataset = extrapolation_dataset_class(
            mri_dataloader.cache_lesion_trajectories, 
            dialation_iterations=1, 
            device=config.device, 
            background_samples=config.background_samples
        )
        valid_extrapolation_loader = DataLoader(
            valid_extrapolation_dataset, 
            shuffle=False
        )

        plotting_dataset_class = getattr(
            config,
            "plotting_dataset_class",
            Plotting_LesionDataset,
        )
        plotting_LesionDataset = plotting_dataset_class(
            mri_dataloader.cache_lesion_trajectories.copy(), 
        )

        max_embedding_id = max(
            train_dataset.get_embedding_id(trj)
            for trj in mri_dataloader.cache_lesion_trajectories
        )
        num_patients = int(max_embedding_id) + 1

        model_params = dict(config.model_params)
        model_params.setdefault("num_patients", num_patients)

        model = config.model(
            trajectories=trajectories, 
            **model_params
        )
        # Fills the per-lesion boxes if the model was built with use_region_prior=True
        region_prior_lesions = attach_region_boxes(
            model, mri_dataloader.cache_lesion_trajectories, train_dataset.get_embedding_id
        )
        # Warm start: copy the weights of a finished run (its MLflow model) into
        # the freshly built model, which keeps this config's settings.
        warm_start_run_id = getattr(config, "warm_start_run_id", None)
        if warm_start_run_id:
            source = mlflow.pytorch.load_model(
                f"runs:/{warm_start_run_id}/{config.model_save_name}", map_location="cpu"
            )
            model.load_state_dict(source.state_dict())
            del source
            print(f"Warm start from run {warm_start_run_id}")
        # if config.load_model:
        #     if config.load_model_path.startswith("runs"):
        #         model = mlflow.pytorch.load_model(config.load_model_path)
        #     else:
        #         model.load_state_dict(torch.load(config.load_model_path, weights_only=True))

        
        mlflow.log_params({
            "dataset_size": len(train_dataset),
            "loss_function": type(config.loss_fn).__name__,
            "region_prior_lesions": region_prior_lesions,
            **{key: getattr(config, key) for key in dir(config) if not key.startswith("_")}
        })
        mlflow.log_artifact(args.config)
        mlflow.log_artifact(os.path.basename(__file__))

        losses = train_inr(
            model, 
            train_loader, 
            valid_interpolation_loader, 
            valid_extrapolation_loader, 
            plotting_LesionDataset,
            config
        )
        if len(losses) != 0:
            mlflow.log_metric("final_train_loss", losses[-1])