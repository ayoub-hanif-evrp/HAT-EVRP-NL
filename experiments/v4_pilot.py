"""Generate shared policy-state labels and run interleaved pilot comparisons."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import random

import torch

from experiments.v4_continuations import candidates, label, teachers
from experiments.v4_fit import evaluate_case, model_from, replay
from experiments.v4_stage1 import FOUNDATION, PROTOCOL, new, read, write
from experiments.v4_teacher import LEARNING, cohort, solve_teacher
from rf_nco.charging import Status
from rf_nco.decode import decode, encode
from rf_nco.environment import Environment
from rf_nco.policy import Features, MODES
from rf_nco.v4_data import restore


def models(root, phase, conf, design, device, all_seeds=True):
    output = {}
    for arm in MODES:
        for index in range(len(conf["seeds"]) if all_seeds else 1):
            path = root/f"{phase}_{arm}_{index}/best.pt"
            if not path.with_name("fit.json").exists():
                raise ValueError(f"Incomplete fit: {path}")
            output[arm, conf["seeds"][index]] = model_from(path, design, device), sha256(path.read_bytes()).hexdigest()
    return output


def aggregate(args, conf, protocol, foundation, design, device):
    trained = models(args.root, "warm", conf, design, device, all_seeds=False)
    teacher = teachers(args.root, "training")
    available = [r for r in cohort("training", args.scope, conf) if teacher[r["id"]]["status"] == Status.FEASIBLE.value]
    random.Random(conf["seeds"][0]+17).shuffle(available)
    config = conf["decoding"]
    with new(args.output.parent, args.output.name) as journal:
        for index, row in enumerate(available[:conf["label"]["aggregate_cases"]]):
            if index % args.shards != args.shard:
                continue
            mode = MODES[index % len(MODES)]
            model, checksum = trained[mode, conf["seeds"][0]]
            instance = restore(row, protocol, foundation)
            result, states = decode(instance, model, mode, width=max(config["widths"]), expansion_cap=config["expansion_cap"],
                                    wall_s=config["wall_s"][str(row["size"])], keep_states=2)
            env = Environment(instance)
            labels = []
            for state, ranked in states:
                legal = env.actions(state)
                actions = candidates(instance, state, legal, None, ranked, row["seed"], conf["label"]["alternatives"])
                labels.append(label(env, state, legal, actions, None, conf, row["seed"]))
            write(journal, dict(id=instance.name, mode=mode, model_sha256=checksum, status=result["status"],
                                best_cover=result["best_cover"], labels=labels))
            journal.flush()


@torch.inference_mode()
def action_probe(instance, trajectory, fitted, seed):
    features = Features(instance)
    samples = [(s, eligible) for s, eligible, _ in trajectory]
    expected = [action for _, _, action in trajectory]
    output = {}
    for mode in MODES:
        model, _ = fitted[mode, seed]
        device = next(model.parameters()).device
        observed = features.observe(samples, mode)
        logits = model(encode(model, features, device), *observed.tensors(device))
        output[mode] = dict(top=logits.argmax(dim=-1).cpu().tolist(), tokens=observed.valid.sum(axis=1).tolist())
    return dict(id=instance.name, seed=seed, expected=expected, predictions=output)


def compare(args, conf, protocol, foundation, design, device):
    phase = args.phase
    fitted = models(args.root, phase, conf, design, device)
    source = teachers(args.root, "validation")
    variants = [(mode, seed, width) for mode, seed in fitted for width in conf["decoding"]["widths"]]
    configuration = sha256(LEARNING.read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    with new(args.output, "outcomes.jsonl") as journal, new(args.output, "actions.jsonl") as diagnostic:
        for index, row in enumerate(cohort("validation", args.scope, conf)):
            if index % args.shards != args.shard:
                continue
            instance = restore(row, protocol, foundation)
            wall = conf["decoding"]["wall_s"][str(row["size"])]
            schedule = [*variants, ("Classical", None, None)]
            random.Random(row["seed"]).shuffle(schedule)
            for mode, seed, width in schedule:
                if mode == "Classical":
                    out = solve_teacher(instance, row, conf, wall=wall)
                    out["result"] = out.pop("components")
                    if out["result"] is not None:
                        out["result"].update(orders=out.pop("orders"), routes=out.pop("routes"))
                    checksum = None
                else:
                    model, checksum = fitted[mode, seed]
                    out = evaluate_case(instance, model, mode, conf, width)
                write(journal, dict(method=mode, seed=seed, size=row["size"], primary=row["primary"], windows=row["windows"],
                                    fleet=row["fleet"], energy=row["energy"], K=row["fleet_limit"], budget_s=wall,
                                    model_sha256=checksum, protocol_sha256=configuration, **out))
                journal.flush()
            known = source[instance.name]
            if known["status"] == Status.FEASIBLE.value:
                _, trajectory = replay(instance, known["orders"])
                for seed in conf["seeds"]:
                    write(diagnostic, action_probe(instance, trajectory, fitted, seed))
                diagnostic.flush()
    (args.output/"complete").touch(exist_ok=False)


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("operation", choices=("aggregate", "compare"))
    arg.add_argument("--scope", choices=("cpu", "gpu"), required=True)
    arg.add_argument("--root", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    arg.add_argument("--phase", default="continuation")
    arg.add_argument("--shard", type=int, default=0)
    arg.add_argument("--shards", type=int, default=1)
    args = arg.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    conf, protocol, foundation = read(LEARNING), read(PROTOCOL), read(FOUNDATION)
    design = conf["gpu_design" if args.scope == "gpu" else "cpu_fallback"]
    device = torch.device("cuda" if args.scope == "gpu" else "cpu")
    (aggregate if args.operation == "aggregate" else compare)(args, conf, protocol, foundation, design, device)


if __name__ == "__main__":
    main()
