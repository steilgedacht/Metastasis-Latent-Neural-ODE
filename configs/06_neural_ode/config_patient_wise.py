import torch


class Config:
    """Tracking parameters"""

    mlflow_tracking_uri = "http://127.0.0.1:5124"
    mlflow_experiment_name = "Lesion_ODE_Training"
    mlflow_run_name = "ODE Patient-wise Model"

    """ Dataloading parameters """
    batchsize = (
        16  # measured on the free 6 GB GPU: 16 -> 4.5 GB, 18 -> 5.0 GB, 20 -> OOM
    )
    num_workers = 7
    prefetch_factor = 2
    pin_memory = True
    persistent_workers = True

    lesion_trajectories_with_more_than_n_scans = 6
    use_only_growing_lesions = True

    # samples per patient and epoch (one sample = one patient at one time point)
    training_dataset_samples_duplication_factor = 20

    # Patient files from experiments/12_patient-specific/prepare_yale_patient_wise.py
    # Validation protocol (which prepared data is trained on):
    #   "lesion"          (default) only the evaluation lesion is hidden on its evaluation scans
    #   "patient_cutoff"  no information from the evaluation dates of any lesion: the patient's
    #                     scans from the first extrapolation date on and the interpolation scans
    #                     are dropped for all lesions (needs: prepare_yale_patient_wise.py --protocol patient_cutoff)
    #   "lesion_copy_cutoff"  the patient as in "lesion", plus one copy with its own embedding per
    #                     evaluation lesion, cut at that lesion's evaluation dates; the lesion is
    #                     evaluated with its copy's embedding, so no data is lost
    #                     (needs: prepare_yale_patient_wise.py --protocol lesion_copy_cutoff)
    validation_protocol = "lesion_copy_cutoff"
    # share of samples drawn at a random time between two scans (background only)
    interval_sample_fraction = 0.3
    # share of the negatives taken from the lesion border (dilation <= dialation_iterations)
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

    # Repeat positive voxels to keep training samples balanced with negatives.
    # Disable to use each positive voxel at most once and fill with negatives.
    oversample_positive_samples = False

    """ Training parameters """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    epochs = 450
    background_samples = 3000
    lr = 1e-4
    weight_decay = 1e-6
    scheduler_eta_min = lr * 0.0001
    # "cosine" (default if not set): one cosine decay over all epochs
    # "cosine_warm_restarts": restarts after T_0 epochs, cycles grow by T_mult (25, 75, 225, ...),
    #                         set with scheduler_params = dict(T_0=25, T_mult=3)
    scheduler = "cosine"
    max_grad_norm_clip = 1.0
    only_train = False

    from utils.loss_node import Loss_BCE_Dice_TV

    # Dynamic class weighting based on ground truth imbalance
    # Automatically adapts pos_weight per batch from label class ratio
    use_dynamic_pos_weight = True

    # Total Variation regularization for spatial smoothness
    use_total_variation_loss = True
    tv_loss_weight = 0.01

    # Instantiate loss with dynamic weighting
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
        ode_steps=16,  # mehr = genauer, aber langsamer/mehr Speicher (Backprop through time)
        ode_method="rk4",  # oder "euler"
        max_t=3650.0,
        spatial_hidden_dim=512,
        spatial_layers=10,
        num_fourier_frequencies=12,  # 0 = deaktiviert
    )

    model_save_name = "lesion_ode_model"

    # Initialise from a saved model (None = random init); the architecture above must match
    # warm_start_model_uri = "mlflow-artifacts:/8/1419f95e706148bd8500ff6e811d39b5/artifacts/best_model/data/model.pth"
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

