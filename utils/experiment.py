import copy
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from .models import build_model_from_config


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_graph_dimensions(graphs, num_classes):
    return {
        "num_node_features": graphs[0].x.shape[1],
        "num_edge_features": graphs[0].edge_attr.shape[1],
        "num_global_features": graphs[0].global_x.shape[1],
        "num_classes": num_classes,
    }


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()

    total_loss = 0

    for data in loader:
        data = data.to(device)

        optimizer.zero_grad()

        out = model(data)
        loss = criterion(out, data.y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * data.num_graphs

    return total_loss / len(loader.dataset)


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0
    all_y = []
    all_prob = []
    all_pred = []

    with torch.no_grad():
        for data in loader:
            data = data.to(device)

            out = model(data)
            loss = criterion(out, data.y)

            prob = F.softmax(out, dim=1)[:, 1]
            pred = out.argmax(dim=1)

            total_loss += loss.item() * data.num_graphs

            all_y.extend(data.y.cpu().numpy())
            all_prob.extend(prob.cpu().numpy())
            all_pred.extend(pred.cpu().numpy())

    all_y = np.array(all_y)
    all_prob = np.array(all_prob)
    all_pred = np.array(all_pred)

    try:
        auroc = roc_auc_score(all_y, all_prob)
    except ValueError:
        auroc = np.nan

    return {
        "loss": total_loss / len(loader.dataset),
        "acc": accuracy_score(all_y, all_pred),
        "balanced_acc": balanced_accuracy_score(all_y, all_pred),
        "f1": f1_score(all_y, all_pred),
        "auroc": auroc,
    }


def get_predictions(model, loader, device):
    model.eval()

    all_y = []
    all_pred = []
    all_prob = []

    with torch.no_grad():
        for data in loader:
            data = data.to(device)

            out = model(data)
            prob = F.softmax(out, dim=1)[:, 1]
            pred = out.argmax(dim=1)

            all_y.extend(data.y.cpu().numpy())
            all_pred.extend(pred.cpu().numpy())
            all_prob.extend(prob.cpu().numpy())

    return np.array(all_y), np.array(all_pred), np.array(all_prob)


def prediction_report(model, loader, device):
    y_true, y_pred, y_prob = get_predictions(model, loader, device)

    return {
        "confusion_matrix": confusion_matrix(y_true, y_pred),
        "classification_report": classification_report(y_true, y_pred),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def run_experiment(
    config,
    loaders,
    graph_dimensions,
    criterion,
    device,
    seed,
    max_epochs=150,
    early_stop_patience=20,
    scheduler_patience=8,
):
    set_seed(seed)

    model = build_model_from_config(
        config=config,
        **graph_dimensions,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=scheduler_patience,
    )

    best_valid_auroc = -np.inf
    best_epoch = 0
    best_state = None
    patience_counter = 0
    history = []

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(
            model,
            loaders["train"],
            optimizer,
            criterion,
            device,
        )

        train_metrics = evaluate(model, loaders["train"], criterion, device)
        valid_metrics = evaluate(model, loaders["valid"], criterion, device)
        valid_auroc = valid_metrics["auroc"]

        scheduler.step(valid_auroc)

        history.append({
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            "train_auroc": train_metrics["auroc"],
            "train_acc": train_metrics["acc"],
            "valid_loss": valid_metrics["loss"],
            "valid_auroc": valid_metrics["auroc"],
            "valid_acc": valid_metrics["acc"],
            "valid_balanced_acc": valid_metrics["balanced_acc"],
            "valid_f1": valid_metrics["f1"],
        })

        if valid_auroc > best_valid_auroc:
            best_valid_auroc = valid_auroc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= early_stop_patience:
            break

    model.load_state_dict(best_state)

    best_train_metrics = evaluate(model, loaders["train"], criterion, device)
    best_valid_metrics = evaluate(model, loaders["valid"], criterion, device)

    result = {
        "model_name": config["model_name"],
        "hidden_channels": config["hidden_channels"],
        "dropout": config["dropout"],
        "lr": config["lr"],
        "weight_decay": config["weight_decay"],
        "num_layers": config.get("num_layers", None),
        "num_timesteps": config.get("num_timesteps", None),
        "best_epoch": best_epoch,
        "best_valid_auroc": best_valid_metrics["auroc"],
        "best_valid_acc": best_valid_metrics["acc"],
        "best_valid_balanced_acc": best_valid_metrics["balanced_acc"],
        "best_valid_f1": best_valid_metrics["f1"],
        "best_valid_loss": best_valid_metrics["loss"],
        "best_train_auroc": best_train_metrics["auroc"],
        "best_train_acc": best_train_metrics["acc"],
        "epochs_ran": len(history),
    }

    return result, pd.DataFrame(history), best_state


def run_search(
    configs,
    loaders,
    graph_dimensions,
    criterion,
    device,
    seed,
    output_dir,
    summary_filename,
    run_name_prefix="",
    max_epochs=150,
    early_stop_patience=20,
    scheduler_patience=8,
):
    output_dir = Path(output_dir)
    models_dir = output_dir / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    all_results = []
    all_histories = {}
    best_states = {}

    for i, config in enumerate(configs, start=1):
        run_name = make_run_name(i, config, prefix=run_name_prefix)
        print(f"\nRunning {run_name}")

        result, history_df, best_state = run_experiment(
            config=config,
            loaders=loaders,
            graph_dimensions=graph_dimensions,
            criterion=criterion,
            device=device,
            seed=seed,
            max_epochs=max_epochs,
            early_stop_patience=early_stop_patience,
            scheduler_patience=scheduler_patience,
        )

        result["run_name"] = run_name
        all_results.append(result)
        all_histories[run_name] = history_df
        best_states[run_name] = best_state

        save_model_state(
            state_dict=best_state,
            config=config,
            graph_dimensions=graph_dimensions,
            path=models_dir / f"{run_name}.pt",
        )

        print(
            f"Best epoch: {result['best_epoch']} | "
            f"Valid AUROC: {result['best_valid_auroc']:.4f} | "
            f"Valid Acc: {result['best_valid_acc']:.4f}"
        )

    results_df = pd.DataFrame(all_results)
    results_df = results_df.sort_values(
        by="best_valid_auroc",
        ascending=False,
    ).reset_index(drop=True)

    results_df.to_csv(output_dir / summary_filename, index=False)

    return results_df, all_histories, best_states


def make_run_name(index, config, prefix=""):
    parts = [
        f"{index:02d}",
        config["model_name"],
        f"h{config['hidden_channels']}",
        f"d{config['dropout']}",
        f"lr{config['lr']}",
    ]

    if prefix:
        parts.insert(0, prefix)

    return "_".join(parts)


def save_model_state(state_dict, config, graph_dimensions, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "state_dict": state_dict,
            "config": config,
            "graph_dimensions": graph_dimensions,
        },
        path,
    )

    metadata_path = path.with_suffix(".json")
    metadata_path.write_text(
        json.dumps(
            {
                "config": config,
                "graph_dimensions": graph_dimensions,
                "model_file": path.name,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_model_state(path, device):
    return torch.load(Path(path), map_location=device)
