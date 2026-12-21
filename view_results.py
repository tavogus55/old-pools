"""Browse final pooling experiment summaries without training dependencies."""

import argparse
import csv
import math
from pathlib import Path


RESULTS_DIR = Path(__file__).resolve().parent / "results"
NODE_DROP_METHODS = (
    "topk", "sag", "asap", "cop", "pan", "cgi", "kmis", "gsa", "hgpsl", "ndp",
    "graclus", "ndrp", "ndrp-v2",
)
CLUSTERING_TAIL = ("gaus", "unif", "count1", "count2", "count4")
METHOD_ORDER = NODE_DROP_METHODS + (
    "asym", "diff", "mincut", "dmon", "hosc", "justb", "sep", "pars",
) + CLUSTERING_TAIL
METHOD_POSITIONS = {method: index for index, method in enumerate(METHOD_ORDER)}
METHOD_ALIASES = {"asapool": "asap", "gsap": "gsa"}
REGRESSION_DATASETS = {"qm7", "qm7b", "qm8", "bace", "esol", "freesolv", "lipo"}
CLASSIFICATION = {
    "accuracy": ("avg_test_acc_micro_f1", "Test accuracy / micro-F1 (%)", 100),
    "macro-f1": ("avg_macro_f1", "Test macro-F1 (%)", 100),
    "val-accuracy": ("avg_best_val_acc", "Best validation accuracy (%)", 100),
}
REGRESSION = {
    "rmse": ("avg_test_rmse", "Test RMSE", 1),
    "mae": ("avg_test_mae", "Test MAE", 1),
    "mse": ("avg_test_mse", "Test MSE", 1),
    "val-mse": ("avg_best_val_mse", "Best validation MSE", 1),
}
EFFICIENCY = {
    "time": ("avg_time", "Average end-to-end time (s)", 1),
    "train-time": ("avg_training_time", "Average training time (s)", 1),
    "epoch-time": ("avg_training_time_per_epoch", "Average training time per epoch (s)", 1),
    "epochs": ("total_training_epochs", "Total completed training epochs", 1),
    "total-train-time": ("total_training_time", "Total training time (s)", 1),
    "inference-time": ("avg_inference_time", "Average test inference time (s)", 1),
    "throughput": ("test_throughput_graphs_per_sec", "Test throughput (graphs/s)", 1),
    "pool-time": ("avg_pool_time", "Average pooling time (s)", 1),
    "preprocessing-time": ("avg_preprocessing_time", "Average preprocessing time (s)", 1),
    "train-memory": ("peak_training_gpu_memory_mb", "Peak training GPU memory (MB)", 1),
    "inference-memory": ("peak_inference_gpu_memory_mb", "Peak inference GPU memory (MB)", 1),
}
METRICS = {**CLASSIFICATION, **REGRESSION, **EFFICIENCY}
TASK_METRICS = {"Classification": CLASSIFICATION, "Regression": REGRESSION}
HIGHER_IS_BETTER = {metric[0] for metric in CLASSIFICATION.values()} | {EFFICIENCY["throughput"][0]}


def metric_value(row, metric):
    return number(row.get(metric[0]))


def number(value):
    try:
        value = float(value)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def has_values(rows, metric):
    return any(metric_value(row, metric) is not None for row in rows)


def discover(directory):
    paths = [*directory.glob("*.csv"), *directory.glob("hyperparameter_tuning/*/final/*.csv")]
    for path in sorted(paths, key=lambda item: item.as_posix().casefold()):
        if not path.is_file() or path.stem.lower().endswith(
            ("_raw", "_failed", "-raw", "-failed", "-raw-results")
        ):
            continue
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = set(reader.fieldnames or ())
            if not {"model", "dataset"} <= columns:
                continue
            rows = [
                row for row in reader
                if row.get("dataset") and row.get("model")
                and ("successful_runs" not in columns or (number(row["successful_runs"]) or 0) > 0)
                and any(metric_value(row, metric) is not None for metric in METRICS.values())
            ]
        if rows:
            yield path.relative_to(directory).with_suffix("").as_posix(), rows


def split_tasks(rows):
    tasks = {task: [] for task in TASK_METRICS}
    by_dataset = {}
    for row in rows:
        by_dataset.setdefault(row["dataset"], []).append(row)
    for dataset, dataset_rows in by_dataset.items():
        matches = [task for task, metrics in TASK_METRICS.items()
                   if any(has_values(dataset_rows, metric) for metric in metrics.values())]
        if len(matches) > 1:
            raise ValueError(f"{dataset} has both classification and regression metrics.")
        fallback = "Regression" if dataset.lower() in REGRESSION_DATASETS else "Classification"
        tasks[matches[0] if matches else fallback].extend(dataset_rows)
    return tasks


def method_sort_key(method):
    name = method.casefold()
    canonical = METHOD_ALIASES.get(name, name)
    position = METHOD_POSITIONS.get(canonical, len(METHOD_ORDER))
    return canonical in CLUSTERING_TAIL, position, name, method


def ranks(scores, descending=False):
    """Rank scores with ties sharing the same position (1, 1, 3)."""
    result = {}
    previous = None
    for position, (method, score) in enumerate(
        sorted(scores.items(), key=lambda item: item[1], reverse=descending), 1
    ):
        if score != previous:
            rank = position
            previous = score
        result[method] = rank
    return result


def table_matrix(rows, metric):
    scale = metric[2]
    datasets = sorted({row["dataset"] for row in rows}, key=str.casefold)
    methods = sorted({row["model"] for row in rows}, key=method_sort_key)
    values = {}
    for row in rows:
        key = (row["model"], row["dataset"])
        if key in values:
            raise ValueError(f"Multiple summaries for {key[0]} on {key[1]}; cannot choose one cell.")
        values[key] = metric_value(row, metric)

    per_method = {method: [] for method in methods}
    for dataset in datasets:
        scores = {method: values[(method, dataset)] for method in methods
                  if values.get((method, dataset)) is not None}
        for method, rank in ranks(scores, descending=metric[0] in HIGHER_IS_BETTER).items():
            per_method[method].append(rank)
    overall = ranks({method: sum(positions) / len(positions)
                     for method, positions in per_method.items() if positions})

    def format_value(value):
        return "-" if value is None else f"{value * scale:.5g}"

    method_rows = [
        [method, *(format_value(values.get((method, dataset))) for dataset in datasets),
         str(overall.get(method, "-"))]
        for method in methods
    ]
    clustering_start = next(
        (index for index, method in enumerate(methods)
         if len(NODE_DROP_METHODS) <= method_sort_key(method)[1] < len(METHOD_ORDER)),
        len(methods),
    )
    empty_cells = [""] * (len(datasets) + 1)
    return [
        ["Pooling method", *datasets, "Rank"],
        ["Node drop pooling methods", *empty_cells],
        *method_rows[:clustering_start],
        ["Node clustering methods", *empty_cells],
        *method_rows[clustering_start:],
    ]


def render_table(matrix):
    widths = [max(map(len, column)) for column in zip(*matrix)]
    lines = [
        " | ".join(value.rjust(width) if index else value.ljust(width)
                   for index, (value, width) in enumerate(zip(line, widths)))
        for line in matrix
    ]
    lines.insert(1, "-+-".join("-" * width for width in widths))
    return "\n".join(lines)


def result_tables(tasks, key):
    for task, rows in tasks.items():
        if key == "quality":
            metric = CLASSIFICATION["accuracy"] if task == "Classification" else REGRESSION["rmse"]
        elif key in TASK_METRICS[task] or key in EFFICIENCY:
            metric = METRICS[key]
        else:
            continue
        if has_values(rows, metric):
            yield f"{task} - {metric[1]}", table_matrix(rows, metric)


def show(tasks, key):
    tables = [f"{title}\n{render_table(matrix)}" for title, matrix in result_tables(tasks, key)]
    print("\n" + "\n\n".join(tables) if tables else "No results for that metric.")


def metric_options(tasks):
    options = {key: f"{metric[1]} [{key}]" for key, metric in METRICS.items()
               if any((key in TASK_METRICS[task] or key in EFFICIENCY) and has_values(rows, metric)
                      for task, rows in tasks.items())}
    if len(tasks) > 1 and ("accuracy" in options or "rmse" in options):
        return {"quality": "Test accuracy / RMSE [quality]", **options}
    return options


def open_gui(experiments, initial_experiment, initial_metric, initial_task=None):
    try:
        import tkinter as tk
        from tkinter import font, ttk

        root = tk.Tk()
    except ImportError as error:
        raise ValueError("The desktop viewer needs Python with Tkinter. Omit --gui to use the CLI.") from error
    except tk.TclError as error:
        raise ValueError(f"Could not open a desktop window: {error}. Omit --gui to use the CLI.") from error

    root.title("Pooling experiment results")
    root.geometry("1000x600")
    root.minsize(440, 320)

    content = ttk.Frame(root, padding=14)
    content.pack(fill="both", expand=True)
    controls = ttk.Frame(content)
    controls.pack(fill="x")
    controls.columnconfigure(1, weight=1)
    names = list(experiments)
    experiment_picker = ttk.Combobox(controls, values=names, state="readonly")
    task_picker = ttk.Combobox(controls, state="readonly")
    metric_picker = ttk.Combobox(controls, state="readonly")
    for index, (label, picker) in enumerate((
        ("Experiment", experiment_picker), ("Task Type", task_picker), ("Metric", metric_picker)
    )):
        ttk.Label(controls, text=label).grid(row=index, column=0, sticky="w", padx=(0, 12))
        picker.grid(row=index, column=1, sticky="ew", pady=4)
    experiment_picker.set(initial_experiment or names[0])

    tables = ttk.Frame(content)
    tables.pack(fill="both", expand=True, pady=(12, 6))
    ttk.Label(content, text="Rank: 1 is best, based on average rank across available datasets.").pack(anchor="w")
    ttk.Label(content, text="- = no result recorded for this method, dataset, and metric").pack(anchor="w")
    text_font = font.nametofont("TkDefaultFont")
    tasks = {}
    keys = []

    def clear_tables():
        for widget in tables.winfo_children():
            widget.destroy()

    def draw_tables(event=None):
        clear_tables()
        if metric_picker.current() < 0:
            ttk.Label(tables, text="No metrics available for this task type.").pack(anchor="w")
            return
        task = task_picker.get()
        try:
            results = list(result_tables({task: tasks[task]}, keys[metric_picker.current()]))
        except ValueError as error:
            ttk.Label(tables, text=str(error)).pack(anchor="w")
            return
        for title, (headers, *data) in results:
            panel = ttk.LabelFrame(tables, text=title, padding=8)
            panel.pack(fill="both", expand=True, pady=(0, 6))
            panel.rowconfigure(0, weight=1)
            panel.columnconfigure(0, weight=1)
            columns = [f"column{index}" for index in range(len(headers))]
            table = ttk.Treeview(panel, columns=columns, show="headings", height=min(len(data), 8))
            for index, (column, cells) in enumerate(zip(columns, zip(headers, *data))):
                anchor = "w" if not index else "e"
                table.heading(column, text=cells[0], anchor=anchor)
                width = max(90, max(map(text_font.measure, cells)) + 24)
                table.column(column, width=width, stretch=False, anchor=anchor)
            for row in data:
                table.insert("", "end", values=row)
            horizontal = ttk.Scrollbar(panel, orient="horizontal", command=table.xview)
            vertical = ttk.Scrollbar(panel, orient="vertical", command=table.yview)
            table.configure(xscrollcommand=horizontal.set, yscrollcommand=vertical.set)
            table.grid(row=0, column=0, sticky="nsew")
            horizontal.grid(row=1, column=0, sticky="ew")
            vertical.grid(row=0, column=1, sticky="ns")

    def select_task(event=None, preferred=None):
        nonlocal keys
        previous = metric_picker.current()
        if preferred is None and previous >= 0:
            preferred = keys[previous]
        task = task_picker.get()
        if preferred == "quality":
            preferred = "accuracy" if task == "Classification" else "rmse"
        options = metric_options({task: tasks[task]})
        keys = list(options)
        metric_picker.configure(values=list(options.values()), state="readonly" if keys else "disabled")
        if keys:
            metric_picker.current(keys.index(preferred) if preferred in options else 0)
        else:
            metric_picker.set("")
        draw_tables()

    def select_experiment(event=None):
        nonlocal tasks, keys
        preferred_task = initial_task if event is None else task_picker.get()
        try:
            tasks = split_tasks(experiments[experiment_picker.get()])
        except ValueError as error:
            keys = []
            for picker in (task_picker, metric_picker):
                picker.configure(values=(), state="disabled")
                picker.set("")
            clear_tables()
            ttk.Label(tables, text=str(error)).pack(anchor="w")
            return
        available = [task for task, rows in tasks.items() if rows]
        if preferred_task not in available:
            preferred_task = next((task for task in available
                                   if event is None and initial_metric in metric_options({task: tasks[task]})),
                                  available[0])
        task_picker.configure(values=available, state="readonly")
        task_picker.set(preferred_task)
        select_task(preferred=initial_metric if event is None else None)

    experiment_picker.bind("<<ComboboxSelected>>", select_experiment)
    task_picker.bind("<<ComboboxSelected>>", select_task)
    metric_picker.bind("<<ComboboxSelected>>", draw_tables)
    select_experiment()
    root.mainloop()


def choose(options, prompt, exit_label, default=None):
    for index, label in enumerate(options.values(), 1):
        print(f"  {index:>2}. {label}")
    print(f"   0. {exit_label}")
    keys = list(options)
    while True:
        choice = input(prompt).strip()
        if choice == "0":
            return None
        if not choice and default is not None:
            return default
        if choice in options:
            return choice
        if choice.isdecimal() and 1 <= int(choice) <= len(keys):
            return keys[int(choice) - 1]
        print("Choose a listed number or name.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="?", help="Summary name from --list (without .csv)")
    parser.add_argument("--list", action="store_true", help="List available final summaries")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--gui", action="store_true", help="Open an interactive desktop table")
    parser.add_argument("--task-type", choices=[task.lower() for task in TASK_METRICS],
                        help="Filter the CLI or set the initial desktop task type")
    parser.add_argument("--metric", choices=["quality", *METRICS],
                        help="Select a metric (print it and exit without --gui)")
    args = parser.parse_args()
    try:
        experiments = dict(discover(args.results_dir))
        if not experiments:
            parser.error(f"No final summaries with usable results found in {args.results_dir}")
        if args.list:
            print("\n".join(experiments))
            return
        if args.experiment is not None and args.experiment not in experiments:
            parser.error(f"Unknown experiment {args.experiment!r}; see --list")
        task_type = args.task_type.capitalize() if args.task_type else None
        if args.gui:
            open_gui(experiments, args.experiment, args.metric, task_type)
            return
        if args.metric and not args.experiment:
            parser.error("--metric requires an experiment name")
        while True:
            experiment = args.experiment or choose(
                {name: name for name in experiments}, "Experiment: ", "Quit"
            )
            if experiment is None:
                return
            tasks = split_tasks(experiments[experiment])
            if task_type:
                tasks = {task_type: tasks[task_type]}
            if args.metric:
                show(tasks, args.metric)
                return
            options = metric_options(tasks)
            if not options:
                print(f"No {args.task_type} results for {experiment}.")
                if args.experiment:
                    return
                continue
            while True:
                print(f"\n{experiment} - metrics")
                key = choose(options, "Metric [Enter for first]: ",
                             "Quit" if args.experiment else "Back to experiments", next(iter(options)))
                if key is None:
                    break
                show(tasks, key)
            if args.experiment:
                return
    except (EOFError, KeyboardInterrupt):
        print()
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
