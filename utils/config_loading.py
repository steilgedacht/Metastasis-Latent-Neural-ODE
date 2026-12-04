"""Load experiment configs and log them (including all base configs) to MLflow.

Usage:
    from utils.config_loading import load_config, log_config_files
    config = load_config(args.config)
    with mlflow.start_run():
        log_config_files(config)
"""
import importlib.util
import sys
from pathlib import Path

import mlflow

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str):
    """Load the config and record every config file it pulls in (recursively).

    Base configs are loaded with importlib.util.spec_from_file_location inside the
    config files, so that function is wrapped while the config executes. Bases imported
    as regular modules are picked up from the Config class's MRO. The collected paths
    are stored in ``config._config_source_files`` (entry config first).
    """
    config_file = Path(config_path)
    loaded_files = [config_file.resolve()]
    original_spec_from_file_location = importlib.util.spec_from_file_location

    def recording_spec_from_file_location(name, location=None, *args, **kwargs):
        if location is not None and str(location).endswith(".py"):
            loaded_files.append(Path(location).resolve())
        return original_spec_from_file_location(name, location, *args, **kwargs)

    importlib.util.spec_from_file_location = recording_spec_from_file_location
    try:
        spec = original_spec_from_file_location(config_file.stem, config_file)
        config_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(config_module)
    finally:
        importlib.util.spec_from_file_location = original_spec_from_file_location

    config = config_module.Config()

    # Bases imported the normal way (e.g. `from configs.x.config import Config`)
    repo_root = REPO_ROOT
    for cls in type(config).__mro__:
        module = sys.modules.get(cls.__module__)
        module_file = getattr(module, "__file__", None)
        if module_file and Path(module_file).resolve().is_relative_to(repo_root):
            loaded_files.append(Path(module_file).resolve())

    config._config_source_files = list(dict.fromkeys(loaded_files))  # dedupe, keep order
    return config


def log_config_files(config):
    """Log all config files (entry config + its bases) under the "configs" artifact dir."""
    repo_root = REPO_ROOT
    for path in getattr(config, "_config_source_files", []):
        try:
            artifact_dir = Path("configs") / path.parent.relative_to(repo_root)
        except ValueError:
            artifact_dir = Path("configs") / "external"
        mlflow.log_artifact(str(path), artifact_path=str(artifact_dir))
