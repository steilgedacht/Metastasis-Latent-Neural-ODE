"""Neural ODE as in config.py, but training points are sampled uniformly over the
whole volume (utils/dataloader_random_distribution.py) instead of the
importance sampling of the dense sampler. Baseline to test how much the sampler
helps. Everything else is inherited from config.py.
"""
import importlib.util
from pathlib import Path

_base_path = Path(__file__).with_name("config.py")
_spec = importlib.util.spec_from_file_location("neural_ode_base_config", _base_path)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


class Config(_base.Config):
    mlflow_run_name = "ODE random (uniform) sampling"

    from utils.dataloader_random_distribution import RandomDistributionLesionDataset

    train_dataset_class = RandomDistributionLesionDataset
    scheduler = "cosine"
    lr = 2e-4


    # Uniform sampling gives almost no positives per batch (~0.01 %), so weight
    # them dynamically (negatives / positives), capped at max_pos_weight so a
    # batch with only a handful of positives does not get weights of ~1e4.
    # config.py uses a fixed pos weight of 1.0 (its sampler is already balanced).
    from utils.loss_node import Loss_BCE_Dice_TV

    max_pos_weight = 100.0
    loss_fn = Loss_BCE_Dice_TV(
        lambda_space=0.0,
        lambda_time=0.001,
        use_dynamic_pos_weight=True,
        max_pos_weight=max_pos_weight,
    )

    # config.py (width 512, batch 16) does not fit on a 6 GB GPU (see
    # config_region_prior.py). On small GPUs use the same memory settings as
    # config_region_prior.py; on larger GPUs this stays identical to config.py.
    import torch as _torch

    _small_gpu = (
        _torch.cuda.is_available()
        and _torch.cuda.get_device_properties(0).total_memory < 8 * 1024**3
    )
    if _small_gpu:
        batchsize = 8                       # config.py: 16
        validation_grid_chunk_size = 65536  # config.py: 262144
        train_delete_cache_interval = 1000  # config.py: 10
        model_params = {
            **_base.Config.model_params,
            "spatial_hidden_dim": 256,      # config.py: 512
        }
        print("Small GPU detected: using 6 GB settings (batch 8, decoder width 256)")
