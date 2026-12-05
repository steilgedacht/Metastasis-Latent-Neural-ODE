"""Point-Mamba with the signed-distance prior.

Identical to configs/09_point_lstm/config_sdf.py (data, loss, training,
validation, decoder) except that the LSTM core is replaced by Mamba blocks.

    python train_point_mamba.py --config configs/07_mamba/config.py
"""
import importlib.util
from pathlib import Path

_lstm_dir = Path(__file__).resolve().parents[1] / "09_point_lstm"
_base_path = _lstm_dir / "config_sdf.py"
_spec = importlib.util.spec_from_file_location("point_lstm_sdf_config", _base_path)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)

_lstm_params = dict(_base.Config.model_params)
_lstm_params.pop("lstm_hidden_dim")
_lstm_params.pop("lstm_layers")


class Config(_base.Config):
    mlflow_experiment_name = "Lesion_Point_Mamba_Training"
    mlflow_run_name = "Point-Mamba + SDF prior (4 blocks, 250 ep)"
    extra_config_files = [str(_base_path), str(_lstm_dir / "config.py")]

    # Compute budget: 250 epochs x 4736 samples x 3000 query points ~ 3.55 B
    # coordinates seen (the base config's 1000 epochs would be ~14.2 B).
    epochs = 250
    validation_interval = 10
    # Plots only run in validation epochs, so keep this a multiple of
    # validation_interval: plots at epochs 70, 140, 210 and the final 250.
    plot_validation_interval = 70

    from utils.model_point_mamba import PointMamba
    model = PointMamba
    # 4 Mamba blocks (~438 K parameters each) -> 3,764,738 parameters in total
    model_params = {
        **_lstm_params,
        "mamba_d_model": 256,
        "mamba_layers": 4,
        "mamba_d_state": 16,
        "mamba_d_conv": 4,
        "mamba_expand": 2,
    }
    model_save_name = "point_mamba_model"
