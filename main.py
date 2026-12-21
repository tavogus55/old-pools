import argparse
import json
from pathlib import Path
import random
import time
from datetime import datetime

import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold
from torch_geometric.datasets import MoleculeNet, QM7b, TUDataset
from torch_geometric.loader import DataLoader, DenseDataLoader
from torch_geometric.transforms import ToDense

from dataset_loader import CSVMoleculeDataset, prepare_qm7b_graph, scalar_edge_weight
from pooling_adapters import prepare_sep_dataset
from pooling_models import CountSketchPooling, DensePool, sparse_pooling
from utils import ExperimentProgress, ResultPersistenceError, get_logger, log_experiment_settings


DENSE_MAX_NODES = {
    "MUTAG": 300,
    "DD": 500,
    "IMDB-MULTI": 500,
    "PROTEINS": 700,
    "IMDB-BINARY": 500,
    "COLLAB": 300,
    "NCI1": 300,
    "NCI109": 300,
    "ESOL": 300,
    "FreeSolv": 300,
    "lipo": 300,
    "QM7": 200,
    "QM8": 200,
    "BACE": 300,
    "QM7b": 200,
    "ENZYMES": 300,
    "PTC_MR": 300,
    "AIDS": 200,
    "MUTAGENICITY": 500,
    "REDDIT-BINARY": 500,
    "REDDIT-MULTI-5K": 500,
    "BZR": 300,
    "COX2": 300,
    "DHFR": 300,
    "MSRC_9": 300,
    "MSRC_21": 300,
    "COIL-DEL": 300,
    "Synthie": 300,
}

REGRESSION_DATASETS = {
    "QM7",
    "QM8",
    "BACE",
    "ESOL",
    "FreeSolv",
    "lipo",
    "QM7b",
}


def forward_model(model, batch, device, is_dense):
    """Run a model using either sparse or precomputed dense batch data."""
    # Dense pooling models use precomputed features, adjacency matrices, and masks.
    if is_dense:
        return model(
            batch.x,
            adj=batch.adj,
            mask=batch.mask,
        )

    # Featureless datasets (IMDB-MULTI, IMDB-BINARY, and COLLAB) receive constant features.
    if batch.x is None or batch.x.size(1) == 0:
        x = torch.ones(
            (batch.num_nodes, 1),
            dtype=torch.float,
            device=batch.edge_index.device,
        )
    # Feature-aware datasets (PROTEINS, DD, MUTAG, NCI1, and NCI109) use supplied features.
    else:
        # MoleculeNet atom features may be stored as integer tensors, while
        # all message-passing layers operate on floating-point features.
        x = batch.x.float()

    pool_kwargs = {}
    if getattr(model, "model", None) == "sep":
        pool_kwargs["pool_assignments"] = (
            batch.sep_assignment1, batch.sep_assignment2
        )
    return model(
        x,
        batch.edge_index,
        batch.batch,
        edge_weight=scalar_edge_weight(batch),
        **pool_kwargs,
    )


def evaluate_classification(model, loader, device, is_dense):
    model.eval()
    model.reset_pool_timing()
    predictions = []
    targets = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = forward_model(model, batch, device, is_dense)
            predictions.append(output.argmax(dim=1).cpu())
            targets.append(batch.y.view(-1).cpu())

    # Resolve pooling events once for the complete evaluation pass.
    model.finish_pool_timing()

    predictions = torch.cat(predictions).numpy()
    targets = torch.cat(targets).numpy()
    return {
        "accuracy": accuracy_score(targets, predictions),
        "micro_f1": f1_score(
            targets,
            predictions,
            average="micro",
            zero_division=0,
        ),
        "macro_f1": f1_score(
            targets,
            predictions,
            average="macro",
            zero_division=0,
        ),
    }


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronized_time(device):
    """Return a wall-clock timestamp after all CUDA work has completed."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def evaluate_regression(model, loader, device, is_dense, target_mean, target_std):
    """Evaluate regression predictions after returning them to target units."""
    model.eval()
    model.reset_pool_timing()
    predictions = []
    targets = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            output = forward_model(model, batch, device, is_dense)
            # Keep multi-target regression labels (QM7b has 14 targets) aligned with the model output.
            target = batch.y.float().view_as(output)
            output = output * target_std + target_mean
            predictions.append(output.view(-1).cpu())
            targets.append(target.view(-1).cpu())

    model.finish_pool_timing()
    predictions = torch.cat(predictions)
    targets = torch.cat(targets)
    error = predictions - targets
    mse = torch.mean(error.pow(2))
    if not torch.isfinite(mse):
        raise FloatingPointError("Non-finite regression MSE during evaluation")
    mse = mse.item()
    return {
        "mse": mse,
        "rmse": mse ** 0.5,
        "mae": torch.mean(error.abs()).item(),
    }


def normalize_regression_dataset(dataset, mean, std):
    """Clone graphs and normalize only their regression targets."""
    normalized = []
    for data in dataset:
        item = data.clone()
        item.y = (item.y.float() - mean) / std
        normalized.append(item)
    return normalized


def main(
    dataset_name: str,
    model_name: str,
    epochs: int,
    hidden: int,
    pratio: float,
    learning_rate: float,
    weight_decay: float,
    dropout: float,
    batch_size: int,
    mp_layer: str,
    k_folds: int,
    seeds,
    logger,
    args,
    timestamp: str,
) -> None:
    task_type = "regression" if dataset_name in REGRESSION_DATASETS else "multiclass"
    progress = ExperimentProgress(args, task_type, timestamp, logger)
    max_nodes = DENSE_MAX_NODES.get(dataset_name, 0)
    progress.save(max_nodes)
    if len(progress.results) == len(progress.planned):
        logger.info("All %s seed-fold runs already completed; skipping.", len(progress.planned))
        return
    try:
        _run_experiment(
            dataset_name, model_name, epochs, hidden, pratio, learning_rate,
            weight_decay, dropout, batch_size, mp_layer, k_folds, seeds,
            logger, args, timestamp, progress,
        )
    except ResultPersistenceError:
        progress.report_error(f"Could not persist results for {dataset_name}/{model_name}")
        raise
    except Exception as error:
        progress.report_error(f"Experiment setup failed: {dataset_name}/{model_name}")
        for seed, fold in progress.planned:
            if (seed, fold) not in progress.results:
                progress.fail(seed, fold, error)
        progress.save(max_nodes)
        raise
    if len(progress.results) != len(progress.planned):
        remaining = len(progress.planned) - len(progress.results)
        raise RuntimeError(
            f"{dataset_name}/{model_name}: {remaining} unresolved seed-fold failures"
        )


def _run_experiment(
    dataset_name: str,
    model_name: str,
    epochs: int,
    hidden: int,
    pratio: float,
    learning_rate: float,
    weight_decay: float,
    dropout: float,
    batch_size: int,
    mp_layer: str,
    k_folds: int,
    seeds,
    logger,
    args,
    timestamp: str,
    progress,
) -> None:
    project_dir = Path(__file__).resolve().parent
    data_dir = project_dir / "data"

    preprocessing_start = time.perf_counter()
    task_type = "regression" if dataset_name in REGRESSION_DATASETS else "multiclass"
    if dataset_name in {"QM7", "QM8", "BACE"}:
        target_cols = ["pIC50"] if dataset_name == "BACE" else None
        dataset = CSVMoleculeDataset(
            root=data_dir / dataset_name,
            csv_file=data_dir / dataset_name / f"{dataset_name.lower()}.csv",
            target_cols=target_cols,
        )
    elif dataset_name == "QM7b":
        dataset = QM7b(root=data_dir / dataset_name)
    elif task_type == "regression":
        dataset = MoleculeNet(root=data_dir, name=dataset_name)
    else:
        dataset = TUDataset(root=data_dir, name=dataset_name)
    output_path = data_dir / f"{dataset_name}.pt"
    target_dim = int(dataset[0].y.numel())
    num_classes = dataset.num_classes if task_type != "regression" else target_dim

    is_dense = model_name in {
        "diff",
        "mincut",
        "gaus",
        "unif",
        "dmon",
        "hosc",
        "justb",
        "asym",
    }
    if model_name == "diff":
        logger.info("DiffPool variant: degree-normalized pooled adjacency; pooled self-loops retained")
    if model_name == "asapool":
        logger.info(
            "ASAPooling backend: %s",
            "batched dense coarsening (QM7b)" if dataset_name == "QM7b" else "stock PyG",
        )
    if model_name == "asym":
        logger.info(
            "AsymCheegerCut: original MLP assignments; unused auxiliary "
            "diagnostics disabled for the pipeline's task-only objective"
        )
    # Apply the same graph-size limit to every model so sparse and dense
    # methods process exactly the same dataset and cross-validation splits.
    max_nodes = DENSE_MAX_NODES[dataset_name]
    original_graph_count = len(dataset)
    dataset = [data for data in dataset if data.num_nodes <= max_nodes]
    if dataset_name == "QM7b":
        divisor = args.qm7b_atomic_number_divisor
        dataset = [prepare_qm7b_graph(data, divisor) for data in dataset]
        logger.info("QM7b input: atomic numbers / %g and dimensionless Coulomb weights", divisor)
    input_dim = max(1, dataset[0].num_features)
    # Keep graph-level regression targets independent of node padding.
    if task_type == "regression":
        for data in dataset:
            data.y = data.y.float().view(-1)
    logger.info(
        f"Max-node filter: kept {len(dataset)}/{original_graph_count} graphs "
        f"with at most {max_nodes} nodes"
    )

    if model_name == "sep":
        dataset = prepare_sep_dataset(
            dataset, data_dir / "sep_trees" / f"{dataset_name}_depth3_v1.pt"
        )
        logger.info("SEP: precomputed original depth-three coding trees; ratio is structural")

    # Save the filtered dataset used by the experiment.
    torch.save(dataset, output_path)
    dense_dataset = None
    if is_dense:
        # Convert dense inputs once before training instead of rebuilding
        # padded features and adjacency matrices inside every forward pass.
        to_dense = ToDense(max_nodes)
        dense_dataset = []
        for data in dataset:
            dense_data = data.clone()
            # ToDense may pad graph attributes such as y; preserve the target
            # separately because regression labels are graph-level values.
            graph_target = dense_data.y.clone()
            # DenseGCNConv expects a 2D adjacency matrix per graph, so do not
            # let MUTAG edge features create an extra adjacency dimension.
            dense_data.edge_attr = scalar_edge_weight(dense_data)
            dense_data.edge_weight = None
            if dense_data.x is None or dense_data.x.size(1) == 0:
                dense_data.x = torch.ones((dense_data.num_nodes, 1))
            else:
                dense_data.x = dense_data.x.float()
            dense_data = to_dense(dense_data)
            dense_data.y = graph_target
            if dense_data.adj.dim() == 3:
                dense_data.adj = (
                    dense_data.adj.abs().sum(dim=-1) > 0
                ).float()
            dense_dataset.append(dense_data)

    preprocessing_time = time.perf_counter() - preprocessing_start
    logger.info(f"Preprocessing time: {preprocessing_time:.2f}s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    criterion = torch.nn.MSELoss() if task_type == "regression" else torch.nn.CrossEntropyLoss()
    indices = list(range(len(dataset)))
    splitter = KFold(n_splits=k_folds, shuffle=True, random_state=42)
    fold_splits = list(splitter.split(indices))
    # Tuning can request only the first split while keeping the 10-fold
    # partition definition unchanged. The default runs every fold.
    if args.folds_to_run > 0:
        fold_splits = fold_splits[:args.folds_to_run]

    def run_seed_fold(seed, fold, train_val_indices, test_indices):
        set_seed(seed)
        train_val_indices = list(train_val_indices)
        random.shuffle(train_val_indices)
        validation_size = max(1, int(0.1 * len(train_val_indices)))
        validation_indices = train_val_indices[:validation_size]
        train_indices = train_val_indices[validation_size:]

        # Final tuning retraining uses the original train+validation graphs
        # together. The test fold remains untouched and is evaluated only once.
        if args.retrain_on_train_val:
            train_indices = train_val_indices
            validation_indices = train_val_indices

        train_dataset = [dataset[i] for i in train_indices]
        validation_dataset = [dataset[i] for i in validation_indices]
        test_dataset = [dataset[i] for i in test_indices]

        if task_type == "regression":
            # Compute normalization statistics from the training split only.
            train_targets = torch.cat(
                [data.y.view(1, -1).float() for data in train_dataset], dim=0
            )
            target_mean = train_targets.mean(dim=0).to(device)
            target_std = train_targets.std(dim=0, unbiased=False).clamp_min(1e-8).to(device)
            normalized_train_dataset = normalize_regression_dataset(
                train_dataset, target_mean.cpu(), target_std.cpu()
            )
        else:
            target_mean = target_std = None
            normalized_train_dataset = train_dataset

        # Start the end-to-end run clock before model construction.
        run_start = synchronized_time(device)

        if is_dense:
            dense_train_dataset = [dense_dataset[i] for i in train_indices]
            dense_validation_dataset = [dense_dataset[i] for i in validation_indices]
            dense_test_dataset = [dense_dataset[i] for i in test_indices]
            if task_type == "regression":
                dense_train_dataset = normalize_regression_dataset(
                    dense_train_dataset, target_mean.cpu(), target_std.cpu()
                )
            train_loader = DenseDataLoader(
                dense_train_dataset, batch_size=batch_size, shuffle=True
            )
            validation_loader = DenseDataLoader(
                dense_validation_dataset, batch_size=batch_size, shuffle=False
            )
            test_loader = DenseDataLoader(
                dense_test_dataset, batch_size=batch_size, shuffle=False
            )
        else:
            train_loader = DataLoader(
                normalized_train_dataset, batch_size=batch_size, shuffle=True
            )
            validation_loader = DataLoader(
                validation_dataset, batch_size=batch_size, shuffle=False
            )
            test_loader = DataLoader(
                test_dataset, batch_size=batch_size, shuffle=False
            )

        if is_dense:
            model = DensePool(
                input_dim,
                num_classes,
                model=model_name,
                hidden=hidden,
                pratio=pratio,
                dropout=dropout,
                max_nodes=max_nodes,
                mp_layer=mp_layer,
                output_dim=target_dim if task_type == "regression" else None,
            ).to(device)
        elif model_name in {"count1", "count2", "count4"}:
            model = CountSketchPooling(
                input_dim,
                num_classes,
                q=int(model_name.removeprefix("count")),
                hidden=hidden,
                pratio=pratio,
                dropout=dropout,
                mp_layer=mp_layer,
                output_dim=target_dim if task_type == "regression" else None,
            ).to(device)
        else:
            model = sparse_pooling(
                input_dim,
                num_classes,
                model=model_name,
                hidden=hidden,
                pratio=pratio,
                dropout=dropout,
                mp_layer=mp_layer,
                output_dim=target_dim if task_type == "regression" else None,
                dataset_name=dataset_name,
            ).to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

        logger.info(
            f"Seed {seed}, Fold {fold}/{k_folds}: "
            f"train={len(train_dataset)}, "
            f"validation={len(validation_dataset)}, test={len(test_dataset)}"
        )

        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        training_start = synchronized_time(device)
        run_pool_time = 0.0
        run_training_time = 0.0
        completed_epochs = 0
        best_val_mse = float("inf")
        best_val_macro_f1 = float("-inf")
        best_state = None
        epochs_without_improvement = 0

        for epoch in range(1, epochs + 1):
            model.reset_pool_timing()
            epoch_start = synchronized_time(device)
            total_loss = 0.0
            total_graphs = 0

            for batch_number, batch in enumerate(train_loader, start=1):
                batch = batch.to(device)
                optimizer.zero_grad()
                output = forward_model(model, batch, device, is_dense)
                if task_type == "regression":
                    # Match one or many regression targets to the graph-level output shape.
                    target = batch.y.float().view_as(output)
                else:
                    target = batch.y.view(-1)
                    # Match the benchmark paper: optimize classification loss only.
                    # Pooling auxiliary objectives remain available on the model for
                    # diagnostics but are not added to the training objective.
                loss = criterion(output, target)
                context = (
                    f"{dataset_name}/{model_name}, seed {seed}, fold {fold}, "
                    f"epoch {epoch}, batch {batch_number}"
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss: {context}")
                loss.backward()
                finite_gradients = [
                    torch.isfinite(parameter.grad).all()
                    for parameter in model.parameters()
                    if parameter.grad is not None
                ]
                if finite_gradients and not torch.stack(finite_gradients).all():
                    raise FloatingPointError(f"Non-finite training gradients: {context}")
                optimizer.step()
                graph_count = output.size(0)
                total_loss += loss.item() * graph_count
                total_graphs += graph_count

            # Resolve all pooling events once per epoch, rather than once per batch.
            model.finish_pool_timing()
            run_pool_time += model.last_pool_time
            average_loss = total_loss / total_graphs
            epoch_duration = time.perf_counter() - epoch_start
            run_training_time += epoch_duration
            completed_epochs += 1
            logger.info(
                f"Seed {seed}, Fold {fold} Epoch {epoch}/{epochs} "
                f"- loss: {average_loss:.4f} "
                f"- Epoch Time: {epoch_duration:.2f}s "
                f"- Pool Time: {model.last_pool_time:.2f}s"
            )

            if args.retrain_on_train_val:
                # The final tuning retrain uses a fixed epoch budget on the
                # combined train+validation set, so validation is not used
                # for early stopping or checkpoint selection.
                continue

            if task_type == "regression":
                epoch_validation = evaluate_regression(
                    model, validation_loader, device, is_dense,
                    target_mean, target_std
                )
                if epoch_validation["mse"] < best_val_mse:
                    best_val_mse = epoch_validation["mse"]
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= args.early_stop:
                        logger.info(
                            f"Seed {seed}, Fold {fold}: early stopping at epoch {epoch}"
                        )
                        break
            else:
                # Use validation Macro-F1 for classification early stopping so
                # the patience setting applies to PROTEINS and every other
                # multiclass dataset as well as to regression datasets.
                epoch_validation = evaluate_classification(
                    model, validation_loader, device, is_dense
                )
                if epoch_validation["macro_f1"] > best_val_macro_f1:
                    best_val_macro_f1 = epoch_validation["macro_f1"]
                    best_state = {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    }
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= args.early_stop:
                        logger.info(
                            f"Seed {seed}, Fold {fold}: early stopping at epoch {epoch}"
                        )
                        break

            # Validation switches the model to evaluation mode; restore
            # training mode before the next epoch if patience did not stop it.
            model.train()

        # Training time excludes validation and final test inference. The
        # epoch count reflects early stopping when it terminates a run early.
        training_time = run_training_time
        training_peak_memory = 0.0
        if device.type == "cuda":
            training_peak_memory = (
                torch.cuda.max_memory_reserved(device) / (1024 ** 2)
            )

        evaluation_start = synchronized_time(device)

        if task_type == "regression":
            if best_state is not None:
                model.load_state_dict(best_state)
            validation_metrics = evaluate_regression(
                model, validation_loader, device, is_dense,
                target_mean, target_std
            )
            validation_time = synchronized_time(device) - evaluation_start
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            test_start = synchronized_time(device)
            test_metrics = evaluate_regression(
                model, test_loader, device, is_dense,
                target_mean, target_std
            )
            inference_time = synchronized_time(device) - test_start
        else:
            if best_state is not None:
                model.load_state_dict(best_state)
            validation_metrics = evaluate_classification(
                model, validation_loader, device, is_dense
            )
            validation_time = synchronized_time(device) - evaluation_start
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            test_start = synchronized_time(device)
            test_metrics = evaluate_classification(
                model, test_loader, device, is_dense
            )
            inference_time = synchronized_time(device) - test_start
        evaluation_time = synchronized_time(device) - evaluation_start
        inference_throughput = len(test_dataset) / max(inference_time, 1e-12)
        inference_peak_memory = 0.0
        if device.type == "cuda":
            inference_peak_memory = (
                torch.cuda.max_memory_reserved(device) / (1024 ** 2)
            )
        end_to_end_time = synchronized_time(device) - run_start
        logger.info(
            f"Seed {seed}, Fold {fold} timing - "
            f"End-to-end: {end_to_end_time:.2f}s, "
            f"Training: {training_time:.2f}s, "
            f"Evaluation: {evaluation_time:.2f}s, "
            f"Test inference: {inference_time:.2f}s, "
            f"Training epochs: {completed_epochs}, "
            f"Throughput: {inference_throughput:.2f} graphs/s"
        )
        raw_result = {
            "timestamp": timestamp,
            "exp_name": args.exp_name,
            "model": model_name,
            "dataset": dataset_name,
            "task": task_type,
            "seed": seed,
            "fold": fold,
            "test_graphs": len(test_dataset),
            "end_to_end_time": end_to_end_time,
            "training_time": training_time,
            "training_time_per_epoch": training_time / max(completed_epochs, 1),
            "training_epochs": completed_epochs,
            "evaluation_time": evaluation_time,
            "inference_time": inference_time,
            "throughput_graphs_per_sec": inference_throughput,
            "pool_time": run_pool_time,
            "training_gpu_memory_mb": training_peak_memory,
            "inference_gpu_memory_mb": inference_peak_memory,
            "peak_gpu_memory_mb": max(training_peak_memory, inference_peak_memory),
            "preprocessing_time": preprocessing_time,
        }
        # Keep one stable raw schema across classification and regression runs.
        for metric_name in ("accuracy", "micro_f1", "macro_f1", "mse", "rmse", "mae"):
            raw_result[f"validation_{metric_name}"] = validation_metrics.get(metric_name, "")
            raw_result[f"test_{metric_name}"] = test_metrics.get(metric_name, "")
        if task_type == "regression":
            logger.info(
                f"Seed {seed}, Fold {fold} validation - "
                f"MSE: {validation_metrics['mse']:.4f}, "
                f"RMSE: {validation_metrics['rmse']:.4f}, "
                f"MAE: {validation_metrics['mae']:.4f}"
            )
            logger.info(
                f"Seed {seed}, Fold {fold} test - "
                f"MSE: {test_metrics['mse']:.4f}, "
                f"RMSE: {test_metrics['rmse']:.4f}, "
                f"MAE: {test_metrics['mae']:.4f}"
            )
        else:
            logger.info(
                f"Seed {seed}, Fold {fold} validation - "
                f"Accuracy: {validation_metrics['accuracy']:.4f}, "
                f"Micro-F1: {validation_metrics['micro_f1']:.4f}, "
                f"Macro-F1: {validation_metrics['macro_f1']:.4f}"
            )
            logger.info(
                f"Seed {seed}, Fold {fold} test - "
                f"Accuracy: {test_metrics['accuracy']:.4f}, "
                f"Micro-F1: {test_metrics['micro_f1']:.4f}, "
                f"Macro-F1: {test_metrics['macro_f1']:.4f}"
            )

        return raw_result

    for seed, fold in progress.planned:
        if (seed, fold) in progress.results:
            logger.info("Skipping completed seed %s, fold %s", seed, fold)
            continue
        train_val_indices, test_indices = fold_splits[fold - 1]
        try:
            raw_result = run_seed_fold(seed, fold, train_val_indices, test_indices)
        except Exception as error:
            progress.report_error(f"Seed {seed}, Fold {fold} failed; continuing remaining runs")
            progress.fail(seed, fold, error)
            progress.save(max_nodes)
        else:
            progress.results[(seed, fold)] = raw_result
            progress.save(max_nodes)
        logger.info("Progress: %s/%s successful seed-fold runs",
                    len(progress.results), len(progress.planned))
    logger.info("Completed %s/%s seed-fold runs successfully",
                len(progress.results), len(progress.planned))

    raw_results = list(progress.results.values())
    if not raw_results:
        return
    total_runs = len(raw_results)

    def values(field):
        return [float(row[field]) for row in raw_results]

    end_to_end_times = values("end_to_end_time")
    training_times = values("training_time")
    training_epoch_counts = values("training_epochs")
    evaluation_times = values("evaluation_time")
    inference_times = values("inference_time")
    test_graph_counts = values("test_graphs")
    pool_times = values("pool_time")
    fold_memories = values("peak_gpu_memory_mb")
    training_peak_memories = values("training_gpu_memory_mb")
    inference_peak_memories = values("inference_gpu_memory_mb")
    metric_names = (
        ("mse", "rmse", "mae") if task_type == "regression"
        else ("accuracy", "micro_f1", "macro_f1")
    )
    fold_metrics = [{metric: float(row[f"test_{metric}"]) for metric in metric_names}
                    for row in raw_results]

    total_end_to_end_time = sum(end_to_end_times)
    logger.info(
        f"Total end-to-end time across {total_runs} fold/seed runs: "
        f"{total_end_to_end_time:.2f}s"
    )
    logger.info(
        f"Average end-to-end time per run: "
        f"{sum(end_to_end_times) / total_runs:.2f}s"
    )
    logger.info(
        f"Average training time per run: "
        f"{sum(training_times) / total_runs:.2f}s"
    )
    logger.info(
        f"Average training time per epoch: "
        f"{sum(training_times) / max(sum(training_epoch_counts), 1):.2f}s"
    )
    logger.info(
        f"Total training epochs across runs: {sum(training_epoch_counts)}"
    )
    logger.info(
        f"Total training time across runs: {sum(training_times):.2f}s"
    )
    logger.info(
        f"Average evaluation time per run: "
        f"{sum(evaluation_times) / total_runs:.2f}s"
    )
    logger.info(
        f"Average pooling time per run: "
        f"{sum(pool_times) / total_runs:.2f}s"
    )
    logger.info(
        f"Total test inference time across runs: "
        f"{sum(inference_times):.2f}s"
    )
    logger.info(
        f"Test throughput across runs: "
        f"{sum(test_graph_counts) / max(sum(inference_times), 1e-12):.2f} graphs/s"
    )

    average_metrics = {
        key: sum(metrics[key] for metrics in fold_metrics) / total_runs
        for key in fold_metrics[0]
    }
    if task_type == "regression":
        logger.info(f"Average MSE: {average_metrics['mse']:.4f}")
        logger.info(f"Average RMSE: {average_metrics['rmse']:.4f}")
        logger.info(f"Average MAE: {average_metrics['mae']:.4f}")
    else:
        logger.info(f"Average Accuracy: {average_metrics['accuracy']:.4f}")
        logger.info(f"Average Micro-F1: {average_metrics['micro_f1']:.4f}")
        logger.info(f"Average Macro-F1: {average_metrics['macro_f1']:.4f}")

    if device.type == "cuda":
        logger.info(
            f"Average peak GPU memory reserved: "
            f"{sum(fold_memories) / len(fold_memories):.2f} MB"
        )
        logger.info(
            f"Peak training GPU memory reserved: "
            f"{max(training_peak_memories):.2f} MB"
        )
        logger.info(
            f"Peak inference GPU memory reserved: "
            f"{max(inference_peak_memories):.2f} MB"
        )
    else:
        logger.info("GPU usage: unavailable (running on CPU)")

    logger.info(f"Loaded {len(dataset)} graphs from the {dataset_name} dataset.")
    logger.info(f"Saved dataset to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=(
            "PROTEINS",
            "DD",
            "IMDB-MULTI",
            "IMDB-BINARY",
            "MUTAG",
            "NCI1",
            "NCI109",
            "COLLAB",
            "ESOL",
            "FreeSolv",
            "lipo",
            "QM7",
            "QM8",
            "BACE",
            "QM7b",
            "ENZYMES",
            "PTC_MR",
            "AIDS",
            "MUTAGENICITY",
            "REDDIT-BINARY",
            "REDDIT-MULTI-5K",
            "BZR",
            "COX2",
            "DHFR",
            "MSRC_9",
            "MSRC_21",
            "COIL-DEL",
            "Synthie",
        ),
        default="DD",
        help="TU dataset to use.",
    )
    parser.add_argument(
        "--model",
        choices=(
            "sag",
            "topk",
            "ndrp",
            "ndrp-v3",
            "ndp",
            "graclus",
            "asapool",
            "pan",
            "cop",
            "cgi",
            "kmis",
            "gsap",
            "hgpsl",
            "pars",
            "sep",
            "diff",
            "mincut",
            "dmon",
            "hosc",
            "justb",
            "asym",
            "gaus",
            "unif",
            "count1",
            "count2",
            "count4",
        ),
        default="topk",
        help="Pooling layer to use.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=2000,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--hidden",
        type=int,
        default=32,
        help="Node embedding hidden dimension.",
    )
    parser.add_argument(
        "--pratio",
        type=float,
        default=0.5,
        help="Pooling ratio.",
    )
    parser.add_argument(
        "--lr",
        "--learning-rate",
        dest="lr",
        type=float,
        default=1e-3,
        help="Optimizer learning rate.",
    )
    parser.add_argument(
        "--weight_decay",
        "--weight-decay",
        dest="weight_decay",
        type=float,
        default=1e-4,
        help="Optimizer weight decay.",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout probability.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Training batch size.",
    )
    parser.add_argument(
        "--mp-layer",
        choices=("gcn", "graphconv"),
        default="graphconv",
        help="Message-passing layer for sparse models and its dense counterpart for dense models.",
    )
    parser.add_argument(
        "--k_folds",
        "--k-folds",
        dest="k_folds",
        type=int,
        default=10,
        help="Number of shuffled cross-validation folds.",
    )
    parser.add_argument(
        "--folds-to-run",
        type=int,
        default=0,
        help="Run only the first N folds; 0 runs all configured folds.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        nargs="+",
        default=[str(seed) for seed in range(42, 47)],
        help="Random seeds to run for every fold.",
    )
    parser.add_argument(
        "--log_level",
        choices=("debug", "info", "warning", "error", "critical"),
        default="info",
    )
    parser.add_argument("--log_path", default="local")
    parser.add_argument(
        "--qm7b-atomic-number-divisor",
        type=float,
        help="QM7b atomic-number divisor (default: 10 for TopK/GCN, 100 otherwise).",
    )
    parser.add_argument("--exp_name", default="exp")
    parser.add_argument("--early_stop", type=int, default=50)
    parser.add_argument(
        "--retrain-on-train-val",
        action="store_true",
        help="Train for the full epoch budget on train+validation and evaluate the held-out test fold.",
    )
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--ddp", action="store_true")
    args = parser.parse_args()
    if args.qm7b_atomic_number_divisor is None:
        topk_gcn = args.dataset == "QM7b" and args.model == "topk" and args.mp_layer == "gcn"
        args.qm7b_atomic_number_divisor = 10.0 if topk_gcn else 100.0
    args.seeds = [
        int(seed)
        for seed_group in args.seeds
        for seed in seed_group.split(",")
        if seed
    ]

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    logger_settings = {
        "logger": {
            "model": args.model,
            "log_path": args.log_path,
            "dataset": args.dataset,
            "log_level": args.log_level.upper(),
        }
    }
    with open("global_settings.json", "w") as file:
        json.dump(logger_settings, file, indent=4)

    logger = get_logger(args.exp_name, timestamp)
    log_experiment_settings(logger, args)
    main(
        args.dataset,
        args.model,
        args.epochs,
        args.hidden,
        args.pratio,
        args.lr,
        args.weight_decay,
        args.dropout,
        args.batch_size,
        args.mp_layer,
        args.k_folds,
        args.seeds,
        logger,
        args,
        timestamp,
    )
