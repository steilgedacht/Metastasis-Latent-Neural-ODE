# How to reproduce the results of the paper

First set up the dataset like described in README.md and then you can run the individual training runs. The exact configs are copied in the bottom of this file, so replace the `--config` argument with the file you find at the end of the file.

```bash
python3 train_ode.py --config configs/06_neural_ode/config_region_prior.py
python train_inr.py --config configs/02_tv_regulation/config_region_prior.py
python train_point_lstm.py  --config configs/09_point_lstm/config_sdf.py
python train_point_mamba.py --config configs/07_mamba/config.py
python3 train_ode_patientwise.py --config configs/06_neural_ode/config_patient_wise.py
```

Afterwards, we have to run everything through the validation_arena.py script. For the evaluation, we have to query every point of the brain volume and the more points we query, the more accurate our results get. This accuracy is determined by the resolution argument, where 400 means, that we evaluate on a 3D grid with side length 400, so 400³ points. Replace the run-ids by the run-ids that your MLFlow created for you. 

```bash
python validation_arena.py \
  --node-run-id b9d08dec5e6c4c37bc9e1beeb01159b2 \
  --inr-run-id cb74b240872d45cf9a3f5f507e34fbba \
  --plstm-run-id 63b41672844e4ee3a9b71dd274df8222 \
  --pmamba-run-id 61a0671bc2b94ceca8ae40ee315bf2da \
  --node-patientwise-run-id b50bea3ab10148d69258d4bbfb6daff9 \
  --embedding-lesion-list experiments/03_new_patient_fit/yale_15_big_growing_lesions.json \
  --embedding-workers 1 \
  --resolution 400 \
  --max-horizon-days 2000 \
```

The valdiation arena produces tons of values, which are all nicely visualized by running this streamlit page: 


```bash
streamlit run experiments/11_paper/validation_arena_visualization.py
```

Then you should see a nice overview in your browser.


## configs

I could link you to the config files in the configs folder, but if this repo gets updated, then the file lies somewhere in the past and for easier finding, the files are provided here:

### Latent Neural ODE
```python
import torch


class Config:
    """Tracking parameters"""

    try:
        mlflow_tracking_uri = f"http://{open('/home/optima/bbergmann/mlflow_host.txt').read().strip()}:5124"
        print(f"Using MLflow tracking URI: {mlflow_tracking_uri}")
    except FileNotFoundError:
        mlflow_tracking_uri = "http://127.0.0.1:5124"
        print(f"Using default MLflow tracking URI: {mlflow_tracking_uri}")
    mlflow_experiment_name = "Lesion_ODE_Training"
    mlflow_run_name = "ODE higher lr, lower epoch"

    """ Dataloading parameters """
    batchsize = 8
    num_workers = 7
    prefetch_factor = 2
    pin_memory = True
    persistent_workers = True

    lesion_trajectories_with_more_than_n_scans = 6
    use_only_growing_lesions = True

    # with that the same lesions can be in the same training batch
    training_dataset_samples_duplication_factor = 20

    dialation_iterations = 8
    background_samples_proportion = 1
    from utils.dataloader_dense import DenseLesionDataset

    train_dataset_class = DenseLesionDataset

    # Repeat positive voxels to keep training samples balanced with negatives.
    # Disable to use each positive voxel at most once and fill with negatives.
    oversample_positive_samples = False

    """ Training parameters """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = 100
    background_samples = 10000
    lr = 1e-4
    weight_decay = 1e-6
    scheduler_eta_min = lr * 0.0001
    scheduler = "cosine_warm_restarts_damped"
    max_grad_norm_clip = 1.0
    only_train = False

    from utils.loss_node import Loss_BCE_Dice_TV


    # Total Variation regularization for spatial smoothness
    use_total_variation_loss = True
    tv_loss_weight = 0.01

    # Instantiate loss with dynamic weighting
    loss_fn = Loss_BCE_Dice_TV(
        lambda_space=3e-3,
        lambda_time=0.001,
        use_dynamic_pos_weight=False,
    )

    """ Model parameters """
    from utils.model_neural_ode_translation import NeuralODETranslationINR

    model = NeuralODETranslationINR

    model_params = dict(
        patient_embed_dim=512,
        latent_dim=512,
        ode_hidden_dim=512,
        ode_layers=3,
        ode_steps=8,
        ode_method="rk4",
        max_t=3650.0,
        spatial_layers=8,
        num_fourier_frequencies=8,
        translation_ode_hidden_dim=64,
        translation_ode_layers=2,
        spatial_hidden_dim = 256,
        use_region_prior = True,
        region_margin_mm = 10.0,
        region_strength_per_mm = 1.0,
        region_prior_in_training = False,

    )

    model_save_name = "lesion_ode_model"

    """ Logging parameters """
    train_log_interval = 10
    train_delete_cache_interval = 1000
    n_monitoring_samples_to_visualize = 5
    validation_interval = 5
    plot_validation_interval = 15

    # Validation on a uniform grid over [-1, 1]^3 like validation_arena.py.
    # "grid": coarse pass (one query per sector) -> refine sectors that are
    # predicted positive, contain the lesion, or neighbour those, at fine res.
    # "sampled": legacy Dice on the importance-sampled dataset points.
    validation_mode = "grid"
    validation_grid_coarse_resolution = 15  # sectors per axis
    validation_grid_fine_resolution = 150  # points per axis (multiple of coarse)
    validation_grid_neighbor_sectors = 1  # dilation of the refined sector set
    validation_grid_chunk_size = 65536  # points per forward pass
    print_loss_interval = 10

    time_evolution_steps = 100
    time_evolution_side_length = 50

    full_size_side_length = 500

    voxel_jitter = True
    single_time_items = True
    near_field_fraction = 0.5
    near_field_margin_mm = 20.0

```

### Impilict Neural Representation
```python
import torch

class Config:
    """ Tracking parameters """
    mlflow_tracking_uri = "http://127.0.0.1:5124"
    mlflow_experiment_name = "Lesion_INR_Training"
    mlflow_run_name = "INR Dense and Dialation" 


    """ Dataloading parameters """
    batchsize = 48  
    num_workers = 7
    prefetch_factor = 2
    pin_memory = True
    persistent_workers = True

    lesion_trajectories_with_more_than_n_scans = 6
    use_only_growing_lesions = True

    # with that the same lesions can be in the same training batch
    training_dataset_samples_duplication_factor = 20 

    dialation_iterations = 8
    background_samples_proportion = 1

    from utils.dataloader_dense import DenseLesionDataset
    train_dataset_class = DenseLesionDataset


    """ Training parameters """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    epochs = 200
    background_samples = 1500
    lr = 1e-4
    weight_decay = 1e-6
    scheduler_eta_min = lr * 0.0001
    max_grad_norm_clip = 1.0
    only_train = False

    from utils.loss_bce_dice_tv import Loss_BCE_Dice_TV
    loss_fn = Loss_BCE_Dice_TV(
        lambda_space=3e-2, 
        lambda_time=10
    )
    use_total_variation_loss = False
    

    """ Model parameters """
    from utils.model_inr import LesionINR
    model = LesionINR
    model_params = {
        "latent_dim" : 128,
        "input_dim" : 4,
        "hidden_dim" : 512,
        "output_dim" : 1,
        "omega_0" : 45.0,
        "n_layers" : 8,
        "time_freqs" : 6,
        "max_t" : 3650.0,
        "region_prior_in_training": False,
        "use_region_prior": True,
        "region_margin_mm": 10.0,
        "region_strength_per_mm": 1.0,        
    }
    model_save_name = "lesion_inr_model"


    """ Logging parameters """
    train_log_interval = 10
    train_delete_cache_interval = 1000
    n_monitoring_samples_to_visualize = 5
    validation_interval = 10   
    validation_grid_chunk_size = 65536 
    plot_validation_interval = 50
    print_loss_interval = 10
    
    time_evolution_steps = 100
    time_evolution_side_length = 100

    full_size_side_length = 500


    """ Memory / runtime for a 6 GB GPU """
    oversample_positive_samples = False
    near_field_fraction = 0.5
    near_field_margin_mm = 20.0
    voxel_jitter = True
    single_time_items = True
```

### Latent LSTM
```python
import torch


def _mlflow_uri():
    try:
        host = open('/home/optima/bbergmann/mlflow_host.txt').read().strip()
        return f"http://{host}:5124"
    except OSError:
        return "http://127.0.0.1:5124"


class Config:
    """ Tracking parameters """
    mlflow_tracking_uri = _mlflow_uri()
    mlflow_experiment_name = "Lesion_Point_LSTM_Training"
    mlflow_run_name = "Point-LSTM"
    seed = 0


    """ Dataloading parameters """
    batchsize = 32
    validation_batchsize = 8
    num_workers = 7
    prefetch_factor = 2
    pin_memory = True
    persistent_workers = True
    preload_processes = 8 

    lesion_trajectories_with_more_than_n_scans = 6
    use_only_growing_lesions = True
    training_dataset_samples_duplication_factor = 20

    dataset_params = dict(
        query_points=3000,
        consecutive_history_probability=0.5,
        ring_mm=3.0,
    )


    """ Training parameters """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    epochs = 250
    lr = 4e-4
    weight_decay = 1e-6
    scheduler_eta_min = lr * 0.01
    max_grad_norm_clip = 1.0
    only_train = False

    from utils.loss_node import Loss_BCE_Dice_TV
    loss_fn = Loss_BCE_Dice_TV(lambda_space=3e-3, lambda_time=0.001, use_dynamic_pos_weight=False)


    """ Model parameters """
    from utils.model_point_lstm import PointLSTM
    model = PointLSTM
    model_params = dict(
        num_fourier_frequencies=8,
        encoder_hidden_dim=256,
        encoder_layers=3,
        scan_code_dim=256,
        lstm_hidden_dim=256,
        lstm_layers=2,
        latent_dim=256,
        head_hidden_dim=256,
        spatial_hidden_dim=256,
        spatial_layers=8,
        time_frequencies=4,
        max_t=3650.0,
        history_points=1024,
        max_history_len=5,
        use_sdf_prior=False,
        sdf_clip_mm=20.0,
        use_lesion_embedding=False,
        lesion_embed_dim=32,
        lesion_embedding_dropout=0.5,
        use_sdf_prior=True
    )
    model_save_name = "point_lstm_model"


    """ Logging parameters """
    train_log_interval = 10
    validation_interval = 25
    plot_validation_interval = 250
    n_monitoring_samples_to_visualize = 5

    time_evolution_steps = 100
    time_evolution_side_length = 50
    full_size_side_length = 500

    # Validation on a uniform grid over [-1, 1]^3 like validation_arena.py
    # (coarse-to-fine, see utils/grid_validation.py); "sampled" = legacy.
    validation_mode = "grid"
    validation_grid_coarse_resolution = 15 
    validation_grid_fine_resolution = 150
    validation_grid_neighbor_sectors = 1
    validation_grid_chunk_size = 262144

```

### Latent Mamba
```python
import torch


def _mlflow_uri():
    try:
        host = open('/home/optima/bbergmann/mlflow_host.txt').read().strip()
        return f"http://{host}:5124"
    except OSError:
        return "http://127.0.0.1:5124"


class Config:
    """ Tracking parameters """
    mlflow_tracking_uri = _mlflow_uri()
    mlflow_experiment_name = "Lesion_Point_LSTM_Training"
    mlflow_run_name = "Point-LSTM"
    seed = 0


    """ Dataloading parameters """
    batchsize = 32
    validation_batchsize = 8
    num_workers = 7
    prefetch_factor = 2
    pin_memory = True
    persistent_workers = True
    preload_processes = 8

    lesion_trajectories_with_more_than_n_scans = 6
    use_only_growing_lesions = True
    training_dataset_samples_duplication_factor = 20

    # history_points / max_history_len are taken from model_params
    dataset_params = dict(
        query_points=3000,
        consecutive_history_probability=0.5,
        ring_mm=3.0,
    )


    """ Training parameters """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    epochs = 1000
    lr = 4e-4
    weight_decay = 1e-6
    scheduler_eta_min = lr * 0.01
    max_grad_norm_clip = 1.0
    only_train = False

    from utils.loss_node import Loss_BCE_Dice_TV
    loss_fn = Loss_BCE_Dice_TV(lambda_space=3e-3, lambda_time=0.001, use_dynamic_pos_weight=False)


    """ Model parameters """
    from utils.model_point_lstm import PointLSTM
    model = PointLSTM
    model_params = dict(
        num_fourier_frequencies=8,
        encoder_hidden_dim=256,
        encoder_layers=3,
        scan_code_dim=256,
        lstm_hidden_dim=256,
        lstm_layers=2,
        latent_dim=256,
        head_hidden_dim=256,
        spatial_hidden_dim=256,
        spatial_layers=8,
        time_frequencies=4,
        max_t=3650.0,
        history_points=1024,
        max_history_len=5,
        use_sdf_prior=False,
        sdf_clip_mm=20.0,
        use_lesion_embedding=False,
        lesion_embed_dim=32,
        lesion_embedding_dropout=0.5,
    )
    model_save_name = "point_lstm_model"


    """ Logging parameters """
    train_log_interval = 10
    validation_interval = 25
    plot_validation_interval = 250
    n_monitoring_samples_to_visualize = 5

    # Time-evolution GIF (utils/train_plotting_point_lstm.py), as for INR / ODE
    time_evolution_steps = 100
    time_evolution_side_length = 50
    full_size_side_length = 500

    # Validation on a uniform grid over [-1, 1]^3 like validation_arena.py
    # (coarse-to-fine, see utils/grid_validation.py); "sampled" = legacy.
    validation_mode = "grid"
    validation_grid_coarse_resolution = 15
    validation_grid_fine_resolution = 150 
    validation_grid_neighbor_sectors = 1
    validation_grid_chunk_size = 262144 
```

### Latent Neural ODE Patientwise
```python
import torch


class Config:
    """Tracking parameters"""

    mlflow_tracking_uri = "http://127.0.0.1:5124"
    mlflow_experiment_name = "Lesion_ODE_Training"
    mlflow_run_name = "ODE Patient-wise Model"

    """ Dataloading parameters """
    batchsize = (
        16
    )
    num_workers = 7
    prefetch_factor = 2
    pin_memory = True
    persistent_workers = True

    lesion_trajectories_with_more_than_n_scans = 6
    use_only_growing_lesions = True

    training_dataset_samples_duplication_factor = 20
    validation_protocol = "lesion_copy_cutoff"
    interval_sample_fraction = 0.3
    border_fraction = 0.5

    dialation_iterations = 1
    background_samples_proportion = 1
    from utils.dataloader_patient import PatientDataset

    train_dataset_class = PatientDataset
    from utils.dataloader_patient import (
        PatientValidationExtrapolationDataset,
        PatientValidationInterpolationDataset,
    )

    validation_extrapolation_dataset_class = PatientValidationExtrapolationDataset
    validation_interpolation_dataset_class = PatientValidationInterpolationDataset
    validation_crop_margin_mm = 10.0

    oversample_positive_samples = False

    """ Training parameters """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = 450
    background_samples = 3000
    lr = 1e-4
    weight_decay = 1e-6
    scheduler_eta_min = lr * 0.0001
    scheduler = "cosine"
    max_grad_norm_clip = 1.0
    only_train = False

    from utils.loss_node import Loss_BCE_Dice_TV

    use_dynamic_pos_weight = True

    use_total_variation_loss = True
    tv_loss_weight = 0.01

    loss_fn = Loss_BCE_Dice_TV(
        lambda_space=3e-3,
        lambda_time=0.001,
        use_dynamic_pos_weight=use_dynamic_pos_weight,
    )

    """ Model parameters """
    from utils.model_neural_ode_translation import NeuralODETranslationINR

    model = NeuralODETranslationINR
    model_params = dict(
        patient_embed_dim=32,
        latent_dim=512,
        ode_hidden_dim=512,
        ode_layers=8,
        ode_steps=16,
        ode_method="rk4",
        max_t=3650.0,
        spatial_hidden_dim=512,
        spatial_layers=10,
        num_fourier_frequencies=12, 
    )

    model_save_name = "lesion_ode_model"

    warm_start_model_uri = None

    """ Logging parameters """
    train_log_interval = 10
    train_delete_cache_interval = 10
    n_monitoring_samples_to_visualize = 5
    validation_interval = 5
    plot_validation_interval = 50
    print_loss_interval = 10

    time_evolution_steps = 100
    time_evolution_side_length = 50

    full_size_side_length = 500
```