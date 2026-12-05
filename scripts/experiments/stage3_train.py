"""Fit B6 and compact MLP rankers and report held-out label diagnostics."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np
from scipy.optimize import minimize

from evrp_v2.ranking import FEATURES, GEOMETRY, outcomes
from evrp_v2.ranking_model import Ranker, sigmoid
from scripts.experiments.run_stage2 import append, write_record
from scripts.experiments.stage3_data import ROOT, manifest, read, setup, sha


def load_groups(path):
    partitions = defaultdict(list)
    exclusions = Counter()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            result = outcomes(row["status"], row["delta_h"])
            if result is None or not row["rank_eligible"]:
                exclusions[row["partition"], row["status"],
                           "unknown" if result is None else "bound_rejected"] += 1
                continue
            row["y"] = result
            partitions[row["partition"]].append(row)
    # Partition at instance level, independently of sampled candidate outcomes.
    identities = [{r["instance_sha256"] for r in entries} for entries in partitions.values()]
    if sum(map(len, identities)) != len(set().union(*identities)):
        raise ValueError("instance overlap across fit, calibration and diagnostic data")
    return partitions, [(*key, count) for key, count in sorted(exclusions.items())]


def arrays(rows, width):
    x = np.asarray([r["x"][:width] for r in rows], dtype=np.float32)
    y = np.asarray([r["y"] for r in rows], dtype=np.float32)
    y[:, 2] = np.log1p(60 * y[:, 2])
    # Clip large survey weights within each fit to keep any one state from dominating.
    weights = np.asarray([min(10, 1 / r["sample_probability"]) for r in rows], dtype=np.float32)
    return x, y, weights / weights.mean()


def preprocessing(x, quadratic=False):
    return Ranker(x.mean(axis=0), np.maximum(x.std(axis=0), 1e-6), [],
                  np.asarray([[1, 1], [0, 0]], dtype=np.float32), quadratic)


def tabular(data, quadratic):
    x, y, weight = data
    model = preprocessing(x, quadratic)
    design = model.design(x).astype(np.float64)
    design = np.column_stack((design, np.ones(len(design))))
    fits = []
    params = []
    for head in range(3):
        keep = np.ones(len(y), dtype=bool) if head < 2 else (y[:, 1] > 0)
        features, actual, mass = design[keep], y[keep, head], weight[keep]
        mass = mass / mass.sum()

        def loss(beta):
            prediction = features @ beta
            if head < 2:
                terms = np.logaddexp(0, prediction) - prediction * actual
                derivative = sigmoid(prediction) - actual
            else:
                residual = prediction - actual
                absolute = np.abs(residual)
                terms = np.where(absolute <= 1, residual ** 2 / 2, absolute - 0.5)
                derivative = np.clip(residual, -1, 1)
            regularized = beta.copy()
            regularized[-1] = 0
            return (mass @ terms + 0.0005 * (regularized @ regularized),
                    features.T @ (mass * derivative) + 0.001 * regularized)

        fit = minimize(loss, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                       options={"maxiter": 150})
        fits.append(dict(head=head, loss=float(fit.fun), converged=bool(fit.success),
                         iterations=fit.nit, message=str(fit.message), rows=int(keep.sum())))
        params.append(fit.x)
    coefficients = np.asarray(params, dtype=np.float32).T
    model.layers = [(coefficients[:-1], coefficients[-1])]
    return model, fits


def mlp(data, seed, settings):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, y, weight = data
    model = preprocessing(x)
    batch = settings["batch_size"]
    width = settings["mlp_width"]
    network = nn.Sequential(nn.Linear(x.shape[1], width), nn.ReLU(),
                            nn.Linear(width, width), nn.ReLU(), nn.Linear(width, 3))
    optimize = torch.optim.AdamW(network.parameters(), lr=settings["mlp_lr"])
    inputs = torch.from_numpy(model.design(x))
    actual = torch.from_numpy(y)
    weights = torch.from_numpy(weight)
    history = []
    for epoch in range(settings["mlp_epochs"]):
        losses = []
        for indexes in torch.randperm(len(y)).split(batch):
            prediction = network(inputs[indexes])
            expected = actual[indexes]
            mass = weights[indexes]
            classification = F.binary_cross_entropy_with_logits(
                prediction[:, :2], expected[:, :2], reduction="none")
            gain = F.smooth_l1_loss(prediction[:, 2], expected[:, 2], reduction="none")
            positive_mass = mass * expected[:, 1]
            objective = (classification * mass[:, None]).mean() + (
                gain * positive_mass).sum() / positive_mass.sum().clamp(min=1.0)
            optimize.zero_grad()
            objective.backward()
            optimize.step()
            losses.append(float(objective.detach()))
        history.append(dict(epoch=epoch + 1, train_loss=mean(losses)))
    model.layers = [(layer.weight.detach().numpy().T.copy(), layer.bias.detach().numpy().copy())
                    for layer in network if isinstance(layer, nn.Linear)]
    return model, history


def calibrate(model, rows, width):
    x, y, weight = arrays(rows, width)
    logits = model.raw(x)
    fits = []
    for head in range(2):
        def loss(ab):
            z = logits[:, head] * ab[0] + ab[1]
            residual = (sigmoid(z) - y[:, head]) * weight
            return (np.mean((np.logaddexp(0, z) - y[:, head] * z) * weight),
                    np.array([np.mean(residual * logits[:, head]), residual.mean()]))

        fit = minimize(loss, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B",
                       bounds=[(0.05, 8), (-12, 12)])
        model.calibration[:, head] = fit.x
        fits.append(dict(head=head, loss=float(fit.fun), converged=bool(fit.success)))
    return fits


def diagnostics(rows, name, score, feasible=None, joint=None):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["size"], row["regime"], row["instance_id"], row["step"]].append(i)
    metrics = defaultdict(lambda: defaultdict(list))
    for (size, regime, _, _), members in groups.items():
        values = metrics[size, regime]
        gains = [rows[i]["y"][2] for i in members]
        best = max(gains)
        values["positive_groups"].append(int(best > 0))
        if feasible is not None:
            for i in members:
                status, improve, _ = rows[i]["y"]
                values["brier_feasible"].append((feasible[i] - status) ** 2)
                values["brier_joint"].append((joint[i] - improve) ** 2)
                values["true_positive"].append(int(feasible[i] >= 0.5 and status == 1))
                values["false_positive"].append(int(feasible[i] >= 0.5 and status == 0))
                values["true_negative"].append(int(feasible[i] < 0.5 and status == 0))
                values["false_negative"].append(int(feasible[i] < 0.5 and status == 1))
        ranked = sorted(members, key=lambda i: (-score[i], rows[i]["affected"], rows[i]["routes"]))
        for cutoff in (5, 10, 20, 40):
            top = [rows[i]["y"][2] for i in ranked[:cutoff]]
            values[f"precision_{cutoff}"].append(sum(gain > 0 for gain in top) / len(top))
            if best > 0:
                hit = max(top) >= best - 1e-8
                values[f"best_recall_{cutoff}"].append(float(hit))
                values[f"best_misses_{cutoff}"].append(int(not hit))
                values[f"regret_{cutoff}"].append((best - max(top)) / best)
    return [dict(method=name, size=size, regime=regime, groups=len(values["positive_groups"]),
                 **{key: float(sum(vals)) if key in {"positive_groups", "true_positive", "false_positive",
                                                     "true_negative", "false_negative"} or "misses" in key
                    else float(mean(vals)) for key, vals in values.items()})
            for (size, regime), values in sorted(metrics.items())]


def train(data_dir, output):
    settings, _ = setup()
    output.mkdir(parents=True, exist_ok=True)
    started, cpu = perf_counter(), process_time()
    dataset = data_dir / "labels.jsonl.gz"
    snapshot = read(data_dir / "label_summary.json")
    if (sha(dataset) != snapshot["labels_sha256"] or snapshot["counts"].get("false_safe_rejections")
            or snapshot["counts"]["completed_train"] != snapshot["counts"]["planned_train"]
            or snapshot["counts"]["completed_validation"] != snapshot["counts"]["planned_validation"]):
        raise ValueError("Label completeness, digest or safety check failed")
    partitions, excluded = load_groups(dataset)
    details = manifest(settings, ["train", "validation"], [Path(__file__),
                       ROOT / "evrp_v2/ranking.py", ROOT / "evrp_v2/ranking_model.py"])
    details.update(label_sha256=sha(dataset), excluded=excluded, features=FEATURES,
                   partition_counts={k: len(v) for k, v in partitions.items()})
    write_record(output / "training_manifest.json", details)
    diagnostic = partitions["diagnostics"]
    findings = []
    for name, field in (("B3", "geometry_priority"), ("B4", "charging_priority")):
        findings.extend(diagnostics(diagnostic, name, [-r[field] for r in diagnostic]))
    fits = []
    with (output / "training.jsonl").open("x", encoding="utf-8") as log:
        choices = [("B6", None, len(FEATURES))]
        choices += [("L1", seed, len(FEATURES)) for seed in settings["model_seeds"]]
        choices += [("L1_geometry", settings["model_seeds"][0], len(GEOMETRY))]
        for name, seed, width in choices:
            if perf_counter() - started >= settings["limits"]["training_and_calibration_wall_s"]:
                append(log, dict(method=name, seed=seed, status="NOT_RUN", reason="global fit wall cap"))
                continue
            phase = perf_counter()
            data = arrays(partitions["fit"], width)
            model, history = (tabular(data, settings["tabular_quadratic"]) if seed is None
                              else mlp(data, seed, settings))
            calibration = calibrate(model, partitions["calibration"], width)
            path = output / f"{name}_{seed or 'deterministic'}.npz"
            model.save(path)
            x, _, _ = arrays(diagnostic, width)
            before = perf_counter()
            feasible, joint, positive = Ranker.load(path).predict(x)
            forward_and_load_s = perf_counter() - before
            findings.extend(diagnostics(diagnostic, path.stem, joint * positive, feasible, joint))
            result = dict(method=name, seed=seed, status="OK", checkpoint=path.name,
                          sha256=sha(path), wall_s=perf_counter() - phase,
                          model_load_and_diagnostic_inference_s=forward_and_load_s,
                          preprocessing=dict(mean=model.mean.tolist(), scale=model.scale.tolist()),
                          calibration=calibration, log=history)
            append(log, result)
            fits.append(path.name)
    write_record(output / "ranking_diagnostics.json", findings)
    write_record(output / "training_summary.json", dict(wall_s=perf_counter() - started,
                 cpu_s=process_time() - cpu, fitted=fits, planned=len(choices)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train(args.labels, args.output)
