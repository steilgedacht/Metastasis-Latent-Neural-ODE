"""Learning-rate scheduler chosen in the config (stepped once per epoch).

Config options:
    scheduler         "cosine" (default if not set): CosineAnnealingLR over all epochs
                      "cosine_warm_restarts": CosineAnnealingWarmRestarts
    scheduler_params  extra arguments of the scheduler, e.g. for warm restarts
                      dict(T_0=25, T_mult=3)  (restart after 25, 75, 225, ... epochs)
    scheduler_eta_min minimum learning rate (both schedulers)
"""
from torch import optim

WARM_RESTART_DEFAULTS = dict(T_0=25, T_mult=3)


def build_scheduler(optimizer, config, default="cosine"):
    name = getattr(config, "scheduler", None) or default
    params = dict(getattr(config, "scheduler_params", None) or {})
    params.setdefault("eta_min", config.scheduler_eta_min)

    if name == "cosine":
        params.setdefault("T_max", config.epochs)
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, **params)
    if name == "cosine_warm_restarts":
        for key, value in WARM_RESTART_DEFAULTS.items():
            params.setdefault(key, value)
        return optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, **params)
    raise ValueError(
        f"Unknown scheduler {name!r}, use 'cosine' or 'cosine_warm_restarts'."
    )
