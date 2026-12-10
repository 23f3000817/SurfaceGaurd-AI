import json
from pathlib import Path

from .config import CFG
from .engine import fit_model


def default_params(name):
    spec = CFG.spec(name)
    return {"lr": spec["lr"], "encoder_lr": spec["encoder_lr"], "weight_decay": spec["weight_decay"]}


def tune_model(name, train_loader, val_loader, output_dir=None):
    if not CFG.run_optuna:
        return default_params(name), None
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    spec = CFG.spec(name)

    def objective(trial):
        wd = trial.suggest_float("weight_decay", 1e-6, 5e-4, log=True)
        lr = trial.suggest_float("lr", spec["lr"] / 3, spec["lr"] * 2.5, log=True)
        params = {"lr": lr, "weight_decay": wd}
        if spec["kind"] == "pretrained":
            params["encoder_lr"] = trial.suggest_float("encoder_lr", spec["encoder_lr"] / 4, spec["encoder_lr"] * 2.5, log=True)
        else:
            params["encoder_lr"] = lr
        trial_dir = Path(output_dir or CFG.output_dir) / "optuna_trials" / f"{name}_trial_{trial.number}"
        _, _, score = fit_model(name, train_loader, val_loader, params=params, output_dir=trial_dir,
                                max_epochs=CFG.optuna_epochs, trial=trial, scale=CFG.optuna_scale, resume=False)
        return score

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=CFG.seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=2))
    study.optimize(objective, n_trials=CFG.optuna_trials, gc_after_trial=True)
    out = Path(output_dir or CFG.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    study.trials_dataframe().to_csv(out / f"optuna_{name}_trials.csv", index=False)
    best = default_params(name)
    best.update(study.best_params)
    (out / f"optuna_{name}_best.json").write_text(json.dumps({"best_value": study.best_value, "best_params": best}, indent=2))
    print(f"[Optuna] {name}: best trial score={study.best_value:.4f}, params={best}")
    return best, study
