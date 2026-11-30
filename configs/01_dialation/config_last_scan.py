"""Copy-last-scan baseline (utils/model_last_scan.py): at time t the mask of the
most recent training scan at or before t. Same lesion selection as the neural
models (>= 6 scans, growing). Run with train_dilation.py."""
import importlib.util
from pathlib import Path

_base_path = Path(__file__).with_name("config.py")
_spec = importlib.util.spec_from_file_location("dilation_base_config", _base_path)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


class Config(_base.Config):
    mlflow_run_name = "Copy_Last_Scan_Model"
    training_dataset_samples_duplication_factor = 1   # nothing is trained

    from utils.model_last_scan import Last_Scan_Model
    model = Last_Scan_Model
    model_params = {}
    model_save_name = "lesion_last_scan_model"
