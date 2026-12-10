"""Training loop: AMP, EMA weights, OneCycle LR, resumable checkpoints, early stopping, optional W&B."""
import copy
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import CFG
from .data import make_train_loader, make_val_loader
from .losses import SegLoss
from .metrics import accumulate_counts, summarize_counts
from .models import build_model, parameter_groups

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_everything(seed=None):
    seed = CFG.seed if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_images(images, channels_last=False):
    """uint8 (B,1,H,W) or (B,3,H,W)  ->  normalised float (B,3,H,W) on the GPU."""
    device = get_device()
    x = images.to(device, non_blocking=True).float()
    if x.shape[1] == 1:
        x = x.expand(-1, 3, -1, -1)
    x = (x - MEAN.to(device)) / STD.to(device)
    return x.contiguous(memory_format=torch.channels_last) if channels_last else x.contiguous()



class ModelEMA:
    """Exponential moving average of the weights.  Usually +1 to +2 Dice points for free."""

    def __init__(self, model, decay=0.999):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.updates = decay, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))
        source = model.state_dict()
        for key, value in self.module.state_dict().items():
            if value.dtype.is_floating_point:
                value.mul_(d).add_(source[key].detach(), alpha=1 - d)
            else:
                value.copy_(source[key])



def forward_probs(model, x, tta=False):
    """Probabilities (B,4,H,W) and image-level class probabilities (B,4), optionally flip-TTA averaged."""
    model.eval()
    flips = [(), (3,), (2,), (2, 3)] if tta else [()]
    prob_sum, cls_sum = 0, 0
    use_amp = x.device.type == "cuda"
    for dims in flips:
        xi = torch.flip(x, dims) if dims else x
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            seg, cls = model(xi)
        p = torch.sigmoid(seg.float())
        prob_sum = prob_sum + (torch.flip(p, dims) if dims else p)
        cls_sum = cls_sum + torch.sigmoid(cls.float())
    return prob_sum / len(flips), cls_sum / len(flips)


@torch.no_grad()
def evaluate_model(model, loader, tta=False, criterion=None, channels_last=False):
    """Counts dict for one model on a loader that yields (images, masks).  Returns (counts, mean_loss)."""
    device = get_device()
    state = dict(loss=0.0, n=0)

    def batches():
        for images, masks in loader:
            x = prepare_images(images, channels_last)
            probs, cls = forward_probs(model, x, tta)
            if criterion is not None:
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                    seg, cls_logits = model(x)
                state["loss"] += float(criterion(seg, cls_logits, masks.to(device)))
                state["n"] += 1
            yield probs, cls, masks

    counts = accumulate_counts(batches(), device)
    return counts, state["loss"] / max(state["n"], 1)



def make_optimizer(model, name, params):
    spec = CFG.spec(name)
    lr = params.get("lr", spec["lr"])
    enc_lr = params.get("encoder_lr", spec["encoder_lr"])
    wd = params.get("weight_decay", spec["weight_decay"])
    encoder, other = parameter_groups(model, name)
    if encoder is None:
        return torch.optim.AdamW(other, lr=lr, weight_decay=wd), [lr]
    groups = [{"params": encoder, "lr": enc_lr}, {"params": other, "lr": lr}]
    return torch.optim.AdamW(groups, weight_decay=wd), [enc_lr, lr]


def _wandb_start(name, config):
    if not CFG.run_wandb:
        return None
    try:
        import wandb
        key = os.environ.get("WANDB_API_KEY")
        if not key:
            print("[W&B] WANDB_API_KEY not set -> training continues without remote logging.")
            return None
        wandb.login(key=key)
        return wandb.init(project=CFG.wandb_project, name=name, config=config, reinit="finish_previous")
    except Exception as exc:
        print(f"[W&B] unavailable ({exc}); training continues without it.")
        return None


def _atomic_save(obj, path):
    tmp = Path(str(path) + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def fit_model(name, train_loader, val_loader, params=None, output_dir=None, max_epochs=None,
              trial=None, scale=None, resume=True, tag=None):
    """Train one model.  Returns (model_with_best_weights, history, best_score)."""
    device = get_device()
    spec = CFG.spec(name)
    params = dict(params or {})
    output_dir = Path(output_dir or CFG.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tag = tag or name
    best_path, last_path = output_dir / f"best_{tag}.pth", output_dir / f"last_{tag}.pth"
    epochs = int(max_epochs or spec["epochs"])
    amp = device.type == "cuda"
    channels_last = bool(spec.get("cnn")) and amp
    if amp:
        torch.backends.cudnn.benchmark = True

    seed_everything()
    model = build_model(name, device, pretrained=CFG.pretrained, scale=scale)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    ema = ModelEMA(model, CFG.ema_decay) if CFG.use_ema else None
    optimizer, max_lrs = make_optimizer(model, name, params)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lrs, epochs=epochs, steps_per_epoch=max(len(train_loader), 1),
        pct_start=0.12, div_factor=20, final_div_factor=100)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = SegLoss()

    history = dict(train_loss=[], val_loss=[], score=[], fg_dice=[], fp_score=[], empty_acc=[], image_f1=[])
    best_score, best_epoch, bad_epochs, start_epoch = -1.0, 0, 0, 1

    if resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        if ema is not None and ck.get("ema") is not None:
            ema.module.load_state_dict(ck["ema"])
            ema.updates = ck["ema_updates"]
        history, best_score, best_epoch, bad_epochs = ck["history"], ck["best_score"], ck["best_epoch"], ck["bad_epochs"]
        start_epoch = ck["epoch"] + 1
        print(f"[{tag}] resumed from epoch {ck['epoch']} (best {best_score:.4f} @ {best_epoch})")

    if resume and (start_epoch > epochs or bad_epochs >= CFG.early_stopping_patience) and best_path.exists():
        print(f"[{tag}] already finished (best {best_score:.4f} @ epoch {best_epoch}); loading best weights")
        return load_best(name, output_dir, tag=tag, device=device), history, best_score

    run = None
    if trial is None:
        run = _wandb_start(tag, {**params, "model": name, "epochs": epochs, "scale": model.scale,
                                 "batch_size": train_loader.batch_size, "ema": CFG.use_ema})

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, steps = 0.0, 0
        for images, masks in train_loader:
            x = prepare_images(images, channels_last)
            y = masks.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                seg, cls = model(x)
            loss = criterion(seg, cls, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), CFG.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            loss_sum += float(loss.detach())
            steps += 1
        train_loss = loss_sum / max(steps, 1)

        eval_model = ema.module if ema is not None else model
        counts, val_loss = evaluate_model(eval_model, val_loader, tta=False, criterion=criterion, channels_last=channels_last)
        result = summarize_counts(counts)                       # tuned (threshold, min-area, gate) score
        for key, value in (("train_loss", train_loss), ("val_loss", val_loss), ("score", result["score"]),
                           ("fg_dice", result["pos_dice"]), ("fp_score", result["fp_score"]),
                           ("empty_acc", result["empty_acc"]), ("image_f1", result["image_f1"])):
            history[key].append(float(value))

        improved = result["score"] > best_score + 1e-4
        if improved:
            best_score, best_epoch, bad_epochs = result["score"], epoch, 0
            _atomic_save(dict(model_state_dict=eval_model.state_dict(), best_score=best_score, best_epoch=best_epoch,
                              history=history, params=result["params"], model_name=name, scale=model.scale,
                              train_params=params,
                              encoder=getattr(model.core, "_sg_encoder", None)), best_path)
        elif epoch >= CFG.min_epochs:
            bad_epochs += 1

        print(f"[{tag}] epoch {epoch:02d}/{epochs} | train {train_loss:.4f} | val {val_loss:.4f} | "
              f"score {result['score']:.4f} (all-empty {result['baseline_all_empty']:.2f}) | fg {result['pos_dice']:.4f} | "
              f"fp {result['fp_score']:.4f} | empty {result['empty_acc']:.4f} | f1 {result['image_f1']:.4f} | "
              f"{time.time() - t0:.0f}s" + (" | BEST" if improved else ""))

        if run is not None:
            run.log({"epoch": epoch, "train/loss": train_loss, "val/loss": val_loss, "val/score": result["score"],
                     "val/fg_dice": result["pos_dice"], "val/fp_score": result["fp_score"],
                     "val/empty_acc": result["empty_acc"], "val/image_f1": result["image_f1"],
                     "val/image_acc": result["image_acc"], "lr": optimizer.param_groups[-1]["lr"]})
        if trial is not None:
            trial.report(result["score"], step=epoch)
            if epoch >= 2 and trial.should_prune():
                import optuna
                raise optuna.TrialPruned()

        if trial is None:     # resumable state (skipped for the short Optuna trials)
            _atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                              scaler=scaler.state_dict(), ema=ema.module.state_dict() if ema is not None else None,
                              ema_updates=ema.updates if ema is not None else 0, history=history, best_score=best_score,
                              best_epoch=best_epoch, bad_epochs=bad_epochs, epoch=epoch), last_path)
        if bad_epochs >= CFG.early_stopping_patience:
            print(f"[{tag}] early stopping; best epoch {best_epoch}, score {best_score:.4f}")
            break

    if run is not None:
        run.finish()
    best = load_best(name, output_dir, tag=tag, device=device)
    return best, history, best_score


def load_best(name, output_dir=None, tag=None, device=None, pretrained=False):
    """Rebuild a model and load its best weights (no pretrained download needed)."""
    device = device or get_device()
    path = Path(output_dir or CFG.output_dir) / f"best_{tag or name}.pth"
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(name, device, pretrained=pretrained, scale=ck.get("scale"), encoder=ck.get("encoder"))
    model.load_state_dict(ck["model_state_dict"])
    return model.eval()


def train_named_model(name, data, params=None, output_dir=None, max_epochs=None, resume=True):
    """Convenience wrapper: build loaders with the model's own batch size and train."""
    spec = CFG.spec(name)
    train_loader = make_train_loader(data, spec["batch_size"])
    val_loader = make_val_loader(data, max(spec["batch_size"], 8))
    return fit_model(name, train_loader, val_loader, params=params, output_dir=output_dir,
                     max_epochs=max_epochs, resume=resume)
