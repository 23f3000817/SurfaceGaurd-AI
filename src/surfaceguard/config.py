import os
import tempfile
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_MODEL_SPECS = {
    # pretrained CNN U-Net, scSE attention decoder + auxiliary classification head
    "unet_resnet34": dict(kind="pretrained", epochs=22, scale=2.0, batch_size=8,
                          lr=6e-4, encoder_lr=2e-4, weight_decay=1e-4, cnn=True),
    # trained from scratch (course requirement)
    "unet_scratch":  dict(kind="scratch", epochs=5, scale=1.0, batch_size=16,
                          lr=1.2e-3, encoder_lr=1.2e-3, weight_decay=1e-4, cnn=True),
    # transformer model (kept from the previous project)
    "segformer_b2":  dict(kind="pretrained", epochs=26, scale=1.5, batch_size=6,
                          lr=2e-4, encoder_lr=4e-5, weight_decay=1e-4, cnn=False)
}


def _default_cache_dir():
    for p in ("/kaggle/temp", "/content", tempfile.gettempdir()):
        if Path(p).exists():
            return Path(p) / "surfaceguard_cache"
    return Path("surfaceguard_cache")


@dataclass
class Config:
    seed: int = 42
    image_height: int = 128
    image_width: int = 800
    val_fraction: float = 0.20
    num_workers: int = 4

    # models in the order they should be trained / compared
    model_names: tuple = ("unet_resnet34", "unet_scratch", "segformer_b2")
    models: dict = field(default_factory=lambda: deepcopy(DEFAULT_MODEL_SPECS))

    # set False only for offline development / smoke tests (no weight download)
    pretrained: bool = True

    # training tricks
    use_ema: bool = True
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    early_stopping_patience: int = 8
    min_epochs: int = 10
    # loss weights (see losses.py)
    bce_weight: float = 1.0
    dice_weight: float = 1.0
    pos_dice_weight: float = 1.0
    cls_weight: float = 0.3

    # sampler: how much more often images with (rare) defects are drawn
    class_weight: dict = field(default_factory=lambda: {0: 3.0, 1: 6.0, 2: 1.5, 3: 2.0})

    # optuna (optional, off by default because every trial costs GPU time)
    run_optuna: bool = False
    optuna_trials: int = 3
    optuna_epochs: int = 3
    optuna_scale: float = 1.0

    # experiment tracking
    run_wandb: bool = True
    wandb_project: str = "23f3000817-t32026"

    # inference
    use_tta: bool = True            # 4-way flip TTA (none, h, v, hv)
    ensemble_max_members: int = 2   # greedy forward selection budget

    # post-processing search grids (pixel threshold, minimum area, image-level gate)
    thresholds: tuple = (0.20, 0.30, 0.40, 0.50, 0.60, 0.70)


    output_dir: Path = Path(os.environ.get("SG_OUTPUT_DIR", "/kaggle/working/surfaceguard_outputs"))
    cache_dir: Path = field(default_factory=_default_cache_dir)
    defect_types: tuple = ("defect_a", "defect_b", "defect_c", "defect_d")

    def spec(self, name):
        return self.models[name]


CFG = Config()
