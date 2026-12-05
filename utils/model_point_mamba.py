"""Point-Mamba: the Point-LSTM with a Mamba (selective state-space) core.

    scan_i (sampled points) --PointSetEncoder--> e_i
    Mamba over [e_i, tau(dt_i), tau(t_i), log volume_i]          -> h_k
    head([h_k, tau(t* - t_k), tau(t*) (, lesion embedding)])     -> z*
    SpatialDecoder(Fourier(xyz) (, sdf), z*)                     -> occupancy logit

Everything except the sequence core is inherited unchanged from PointLSTM
(encoder, time features, head, decoder, SDF prior, lesion embedding, and the
encode_history / latent / decode / forward interface), so the two models are
directly comparable and the validation arena treats this model as a PointLSTM.

The sequence core: Linear(step features -> mamba_d_model), n stacked
pre-norm residual MambaBlocks (pure PyTorch, utils/model_mamba.py), final
LayerNorm. Histories are right-padded; the scan is causal (causal depthwise
conv + recurrent scan), so the output at the last valid step only depends on
valid steps. Padded steps are zeroed anyway.
"""

import torch
import torch.nn as nn

from .model_mamba import MambaBlock
from .model_point_lstm import PointLSTM


class PointMamba(PointLSTM):
    def __init__(
        self,
        mamba_d_model=256,
        mamba_layers=2,
        mamba_d_state=16,
        mamba_d_conv=4,
        mamba_expand=2,
        **kwargs,
    ):
        # Unused LSTM arguments from a shared config are dropped; the head is
        # built for lstm_hidden_dim inputs, so it is set to the Mamba width.
        kwargs.pop("lstm_layers", None)
        kwargs["lstm_hidden_dim"] = mamba_d_model
        super().__init__(**kwargs)

        step_dim = self.lstm.input_size
        del self.lstm
        self.mamba_in = nn.Linear(step_dim, mamba_d_model)
        self.mamba_layers = nn.ModuleList(
            MambaBlock(mamba_d_model, d_state=mamba_d_state, d_conv=mamba_d_conv, expand=mamba_expand)
            for _ in range(mamba_layers)
        )
        self.mamba_norm = nn.LayerNorm(mamba_d_model)

    def encode_history(self, history):
        points, times, mask = history["points"], history["times"], history["mask"]
        lengths = mask.sum(dim=1)
        if bool((lengths < 1).any()):
            raise ValueError("Every item needs at least one history scan")
        codes = self.encoder(points)                                   # [B, L, C]
        previous = torch.cat([times[:, :1], times[:, :-1]], dim=1)
        dt = (times - previous).clamp_min(0.0)
        steps = torch.cat(
            [codes, self.time_features(dt), self.time_features(times),
             (history["log_volume"] / 10.0).unsqueeze(-1)],
            dim=-1,
        )
        valid = mask.unsqueeze(-1).to(steps.dtype)
        hidden = self.mamba_in(steps) * valid
        for layer in self.mamba_layers:
            hidden = layer(hidden) * valid
        hidden = self.mamba_norm(hidden)

        last = (lengths - 1).long()
        state = hidden.gather(1, last.view(-1, 1, 1).expand(-1, 1, hidden.shape[-1])).squeeze(1)
        last_time = times.gather(1, last.unsqueeze(1)).squeeze(1)
        return {"state": state, "last_time": last_time}
