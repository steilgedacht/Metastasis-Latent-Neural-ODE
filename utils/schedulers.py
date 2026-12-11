"""Learning-rate scheduler chosen in the config (stepped once per epoch).

Config options:
    scheduler         "cosine" (default if not set): CosineAnnealingLR over all epochs
                      "cosine_warm_restarts": CosineAnnealingWarmRestarts
                      "cosine_warm_restarts_damped": like cosine_warm_restarts, but
                          every cycle after the first has only `restart_amplitude`
                          (default 1/3) of the first cycle's amplitude
    scheduler_params  extra arguments of the scheduler, e.g. for warm restarts
                      dict(T_0=25, T_mult=3)  (restart after 25, 75, 225, ... epochs)
    scheduler_eta_min minimum learning rate (both schedulers)
"""
import math

from torch import optim

WARM_RESTART_DEFAULTS = dict(T_0=25, T_mult=3)
DAMPED_RESTART_DEFAULTS = dict(T_0=25, T_mult=3, restart_amplitude=1 / 3)


class CosineAnnealingWarmRestartsDamped(optim.lr_scheduler.LRScheduler):
    """Cosine annealing with warm restarts, where the restarted cycles have a
    smaller amplitude: the first cycle goes base_lr -> eta_min, every later
    cycle goes eta_min + restart_amplitude * (base_lr - eta_min) -> eta_min.
    Stepped once per epoch (integer epochs)."""

    def __init__(self, optimizer, T_0, T_mult=1, eta_min=0.0,
                 restart_amplitude=1 / 3, last_epoch=-1):
        if T_0 <= 0 or not isinstance(T_0, int):
            raise ValueError(f"T_0 must be a positive integer, got {T_0}")
        if T_mult < 1 or not isinstance(T_mult, int):
            raise ValueError(f"T_mult must be an integer >= 1, got {T_mult}")
        self.T_0 = T_0
        self.T_mult = T_mult
        self.eta_min = eta_min
        self.restart_amplitude = restart_amplitude
        super().__init__(optimizer, last_epoch)

    def _cycle_position(self, epoch):
        """Return (cycle index, epoch within cycle, cycle length)."""
        cycle, T_i = 0, self.T_0
        while epoch >= T_i:
            epoch -= T_i
            cycle += 1
            T_i *= self.T_mult
        return cycle, epoch, T_i

    def get_lr(self):
        cycle, T_cur, T_i = self._cycle_position(max(self.last_epoch, 0))
        amplitude = 1.0 if cycle == 0 else self.restart_amplitude
        cos = (1 + math.cos(math.pi * T_cur / T_i)) / 2
        return [
            self.eta_min + amplitude * (base_lr - self.eta_min) * cos
            for base_lr in self.base_lrs
        ]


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
    if name == "cosine_warm_restarts_damped":
        for key, value in DAMPED_RESTART_DEFAULTS.items():
            params.setdefault(key, value)
        return CosineAnnealingWarmRestartsDamped(optimizer, **params)
    raise ValueError(
        f"Unknown scheduler {name!r}, use 'cosine', 'cosine_warm_restarts' "
        "or 'cosine_warm_restarts_damped'."
    )
