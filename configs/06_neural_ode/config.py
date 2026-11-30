import torch

class Config:
    """ Tracking parameters """
    try:
        mlflow_tracking_uri = f"http://{open('/home/optima/bbergmann/mlflow_host.txt').read().strip()}:5124"
        print(f"Using MLflow tracking URI: {mlflow_tracking_uri}")
    except FileNotFoundError:
        mlflow_tracking_uri = "http://127.0.0.1:5124"
        print(f"Using default MLflow tracking URI: {mlflow_tracking_uri}")
    mlflow_experiment_name = "Lesion_ODE_Training"
    mlflow_run_name = "ODE higher lr, lower epoch" 


    """ Dataloading parameters """
    batchsize = 16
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
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    epochs = 100
    background_samples = 10000
    lr = 4e-4
    weight_decay = 1e-6
    scheduler_eta_min = lr * 0.0001
    # "cosine_warm_restarts": restarts after T_0 epochs, cycles grow by T_mult (25, 75, 225, ...)
    # "cosine" (default if not set): one cosine decay over all epochs
    scheduler = "cosine_warm_restarts"
    scheduler_params = dict(T_0=25, T_mult=3)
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
        lambda_space=0.0, 
        lambda_time=0.001,
        use_dynamic_pos_weight=False,
    )


    """ Model parameters """
    from utils.model_neural_ode_translation import NeuralODETranslationINR
    model = NeuralODETranslationINR
    # model_params = dict(
    #     patient_embed_dim=32,
    #     latent_dim=512,
    #     ode_hidden_dim=128,
    #     ode_layers=12,
    #     ode_steps=16,        # mehr = genauer, aber langsamer/mehr Speicher (Backprop through time)
    #     ode_method="rk4",    # oder "euler"
    #     max_t=3650.0,
    #     spatial_hidden_dim=128,
    #     spatial_layers=16,
    #     num_fourier_frequencies=14,  # 0 = deaktiviert
    # )

    model_params = dict(
        patient_embed_dim=512,
        latent_dim=512,
        ode_hidden_dim=512,
        ode_layers=3,
        ode_steps=8,
        ode_method="rk4",
        max_t=3650.0,
        spatial_hidden_dim=512,
        spatial_layers=8,
        num_fourier_frequencies=8,
        # new: add as separate args in NeuralODETranslationINR
        translation_ode_hidden_dim=64,
        translation_ode_layers=2,
    )


    model_save_name = "lesion_ode_model"


    """ Logging parameters """
    train_log_interval = 10
    train_delete_cache_interval = 10
    n_monitoring_samples_to_visualize = 5
    validation_interval = 5
    plot_validation_interval = 25

    # Validation on a uniform grid over [-1, 1]^3 like validation_arena.py.
    # "grid": coarse pass (one query per sector) -> refine sectors that are
    # predicted positive, contain the lesion, or neighbour those, at fine res.
    # "sampled": legacy Dice on the importance-sampled dataset points.
    validation_mode = "grid"
    validation_grid_coarse_resolution = 15    # sectors per axis
    validation_grid_fine_resolution = 150     # points per axis (multiple of coarse)
    validation_grid_neighbor_sectors = 1      # dilation of the refined sector set
    validation_grid_chunk_size = 262144       # points per forward pass
    print_loss_interval = 10
    
    time_evolution_steps = 100
    time_evolution_side_length = 50

    full_size_side_length = 500