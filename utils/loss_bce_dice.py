import torch

class Loss_BCE_Dice():
    """Combined BCEWithLogits + Dice loss + optional TV regularization.

    The BCE and Dice terms are the same as in utils/loss_node.py (the NODE's
    training loss): BCE with a positive-class weight, and a Dice loss whose
    positive voxels are weighted by that same weight.

    Parameters:
      use_dynamic_pos_weight: if True, compute pos_weight per batch as
                              negatives / positives (at least 1). If False
                              (default, as in loss_node), use ``pos_weight``.
      pos_weight: fixed positive-class weight (only used if use_dynamic_pos_weight=False).
      max_pos_weight: upper limit for the dynamic pos_weight (None = no limit).
      device: accepted for compatibility with loss_node; the weight is always
              created on the prediction's device.
      use_tv_loss: if True, add total variation regularization on a voxel grid
                   (LSTM-style [N, C, D, H, W] or [B, T, C, D, H, W] predictions).
      tv_weight: coefficient for TV loss term (default 0.01).
      edge_weight: extra BCE weight in a one-voxel band around the target's edges
                   (grid targets only; 0 = off).
    """
    def __init__(self, use_dynamic_pos_weight=False,
                 use_tv_loss=False, tv_weight=0.01, edge_weight=0.0,
                 pos_weight=1.0, max_pos_weight=None, device=None):
        self.use_dynamic_pos_weight = use_dynamic_pos_weight
        self.pos_weight = pos_weight
        self.max_pos_weight = max_pos_weight
        self.edge_weight = edge_weight

        self.use_tv_loss = use_tv_loss
        self.tv_weight = tv_weight
        self.loss_bce = 0.0
        self.loss_dice = 0.0
        self.loss_tv = 0.0
        self.current_pos_weight = pos_weight  # Track the applied weight for logging

        self.report_losses()

    def __call__(self, pred, target, coords=None):
        # Same weighting as loss_node.Loss_BCE_Dice_TV
        if self.use_dynamic_pos_weight:
            positive_pixels = target.sum().item()
            negative_pixels = target.numel() - positive_pixels
            self.current_pos_weight = max(1.0, negative_pixels / (positive_pixels + 1e-7))
            if self.max_pos_weight is not None:
                self.current_pos_weight = min(self.current_pos_weight, self.max_pos_weight)
        else:
            self.current_pos_weight = self.pos_weight

        pw = torch.tensor(self.current_pos_weight, dtype=pred.dtype, device=pred.device)
        bce_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            pred, target, pos_weight=pw, reduction='none'
        )

        if self.edge_weight > 0:
            edge_band = self._edge_band(target)
            bce_loss = bce_loss * (1.0 + self.edge_weight * edge_band)
        self.loss_bce = bce_loss.mean()

        self.loss_dice = self.dice_loss(pred, target, pos_weight=self.current_pos_weight)

        total_loss = self.loss_bce + self.loss_dice

        if self.use_tv_loss:
            self.loss_tv = self.tv_loss(pred)
            total_loss = total_loss + self.tv_weight * self.loss_tv
        else:
            self.loss_tv = 0.0

        self.report_losses()

        return total_loss

    @staticmethod
    def _edge_band(target):
        """Return a one-voxel boundary band for 3D binary targets."""
        if target.ndim != 5:
            raise ValueError(f"Expected [N, C, D, H, W] target, got {target.shape}")
        dilated = torch.nn.functional.max_pool3d(target, kernel_size=3, stride=1, padding=1)
        eroded = -torch.nn.functional.max_pool3d(-target, kernel_size=3, stride=1, padding=1)
        return (dilated - eroded).clamp(0.0, 1.0)

    @staticmethod
    def _loss_value(value):
        if isinstance(value, torch.Tensor):
            return float(value.detach().cpu().item())
        return float(value)

    def report_losses(self):
        self.loss_to_report = {
            "training_loss_bce": self._loss_value(self.loss_bce),
            "training_loss_dice": self._loss_value(self.loss_dice),
            "dynamic_pos_weight": float(self.current_pos_weight),
        }
        if self.use_tv_loss:
            self.loss_to_report["training_loss_tv"] = self._loss_value(self.loss_tv)

    def dice_loss(self, pred, target, pos_weight=1.0, smooth=1e-6):
        pred = torch.sigmoid(pred)
        weights = torch.where(target == 1, pos_weight, 1.0)
        intersection = (pred * target * weights).sum()
        denominator = (pred * weights).sum() + (target * weights).sum()
        return 1 - (2.0 * intersection + smooth) / (denominator + smooth)

    def dice_score(self, pred, target, smooth=1e-6):
        with torch.no_grad():
            return 1 - self.dice_loss(pred, target, smooth=smooth)

    def tv_loss(self, pred):
        """
        Total Variation loss for spatial smoothness.
        Encourages neighboring voxels to have similar predicted values,
        reducing spurious noise and promoting coherent lesion regions.

        Computed on the predicted logits (not probabilities).
        """
        # Compute differences along spatial dimensions (D, H, W)
        # pred shape: [B, T, 1, D, H, W] for LSTM or [B, 1, D, H, W] for single step

        # Handle both 6D (sequences) and 5D (single frame) tensors
        if pred.dim() == 6:
            # Batch, Time, Channels, D, H, W
            diff_d = torch.abs(pred[:, :, :, 1:, :, :] - pred[:, :, :, :-1, :, :]).mean()
            diff_h = torch.abs(pred[:, :, :, :, 1:, :] - pred[:, :, :, :, :-1, :]).mean()
            diff_w = torch.abs(pred[:, :, :, :, :, 1:] - pred[:, :, :, :, :, :-1]).mean()
        else:
            # Batch, Channels, D, H, W (single step)
            diff_d = torch.abs(pred[:, :, 1:, :, :] - pred[:, :, :-1, :, :]).mean()
            diff_h = torch.abs(pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]).mean()
            diff_w = torch.abs(pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]).mean()

        return diff_d + diff_h + diff_w
