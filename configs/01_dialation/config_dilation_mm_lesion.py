"""Continuous dilation in mm (utils/model_last_scan.Continuous_Dilation_Model):
the last training scan at or before t, grown by the lesion rate (equivalent-sphere
radius, mm/day) times the days since that scan. Run with train_dilation.py."""
import importlib.util
from pathlib import Path

_base_path = Path(__file__).with_name("config_last_scan.py")
_spec = importlib.util.spec_from_file_location("last_scan_config", _base_path)
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)


class Config(_base.Config):
    mlflow_run_name = "Dilation_mm_lesion"

    from utils.model_last_scan import Continuous_Dilation_Model
    model = Continuous_Dilation_Model
    model_params = {"rate": "lesion"}
    model_save_name = "lesion_dilation_mm_lesion_model"
