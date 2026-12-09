"""Train the matched routing policies with a shared two-phase objective."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import mean
from time import perf_counter, process_time

import numpy as np
import torch

from experiments.v4_continuations import replay, teachers
from experiments.v4_stage1 import FOUNDATION, PROTOCOL, ROOT, new, read, rows, write
from experiments.v4_teacher import LEARNING, cohort
from rf_nco.charging import Status
from rf_nco.decode import decode
from rf_nco.environment import CLOSE, Environment
from rf_nco.policy import Features, MODES, Observation, Policy
from rf_nco.v4_data import restore


def model_from(path, design, device):
    model = Policy(design).to(device)
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device)["model"])
    model.eval()
    return model


def replay_partial(instance, orders):
    closed, prefix = orders
    env = Environment(instance)
    state = env.initial()
    for route in (*[[stop[0] for stop in route if stop[0] in instance.customers]+[CLOSE] for route in closed], prefix):
        for action in route:
            step = env.transition(state, action)
            if step.status != Status.FEASIBLE:
                raise ValueError((instance.name, action, step.status, step.reason))
            state = step.state
    for route, actual in zip(closed, state.closed, strict=True):
        if len(route) != len(actual) or any(node != s.node or abs(amount-s.charge_kwh) > 1e-8
                                            for (node, amount), s in zip(route, actual, strict=True)):
            raise ValueError("Replay changed the committed schedule")
    return state, env.actions(state)


def training_actions(teacher_states, count, rng):
    closing = [s for s in teacher_states if s[2] == CLOSE]
    routing = [s for s in teacher_states if s[2] != CLOSE]
    close_count = min(len(closing), max(1, count//4))
    return [*rng.sample(closing, close_count), *rng.sample(routing, min(len(routing), count-close_count))]


def pack(instance, teacher, continuation, mode, seed, count):
    stable = random.Random(seed)
    orders = list(teacher["orders"])
    stable.shuffle(orders)
    _, trajectory = replay(instance, orders)
    selected = training_actions(trajectory, count, stable)
    n_warm = len(selected)
    targets = [[(action, 1.)] for _, _, action in selected]
    domains = [actions for _, actions, _ in selected]
    for label in continuation:
        probabilities = label["target"]
        known = label["known"]
        if not probabilities and known is None:
            continue
        state, legal = replay_partial(instance, label["state"])
        targets.append(probabilities or [(known, 1.)])
        domains.append([a for a, _ in probabilities] if probabilities else legal)
        selected.append((state, legal, known))
    features = Features(instance)
    observation = features.observe([(s, eligible) for s, eligible, _ in selected], mode)
    desired = np.zeros_like(observation.legal, dtype=np.float32)
    domain = np.zeros_like(observation.legal)
    for index, (probabilities, actions) in enumerate(zip(targets, domains, strict=True)):
        domain[index, list(actions)] = True
        for action, weight in probabilities:
            desired[index, action] = weight
    if not np.allclose(desired.sum(axis=1), 1) or np.any((desired > 0) & ~domain) or np.any(domain & ~observation.legal):
        raise ValueError("Invalid target or supervision mask")
    out = {field: getattr(observation, field) for field in observation.__slots__}
    out["compatibility"] = out["compatibility"].astype(np.float16)
    return dict(out, static=features.static, kind=features.kind, desired=desired, domain=domain, n_warm=n_warm)


def cached_samples(path, instance, teacher, continuation, mode, seed, count):
    if not path.exists():
        arrays = pack(instance, teacher, continuation, mode, seed, count)
        path.parent.mkdir(exist_ok=True, parents=True)
        temporary = path.with_suffix(".tmp")
        with temporary.open("wb") as f:
            np.savez_compressed(f, **arrays)
        temporary.replace(path)
        return arrays
    with np.load(path, allow_pickle=False) as arrays:
        return dict(arrays)


def loss_case(model, arrays, device, continuation):
    n_warm = int(arrays["n_warm"])
    obs = [torch.as_tensor(arrays[f] if continuation else arrays[f][:n_warm], device=device)
           for f in Observation.__slots__]
    obs[-1] = obs[-1].float()
    hidden = model.encode(torch.as_tensor(arrays["static"], device=device), torch.as_tensor(arrays["kind"], device=device))
    logits = model(hidden, *obs)
    domain = torch.as_tensor(arrays["domain"][:len(logits)], device=device)
    target = torch.as_tensor(arrays["desired"][:len(logits)], device=device)
    masked = logits.masked_fill(~domain, -torch.inf).log_softmax(dim=1)
    per_state = -(target*masked.masked_fill(target == 0., 0.)).sum(dim=1)
    # During continuation give the counterfactual branch and the teacher branch equal weight.
    loss = per_state[:n_warm].mean()
    if len(per_state) > n_warm:
        loss = (loss+per_state[n_warm:].mean())/2
    return loss, (logits[:n_warm].argmax(dim=1)==target[:n_warm].argmax(dim=1)).float().mean().item()


def evaluate_case(instance, model, mode, conf, width, *, deadline_load_bound=False):
    search = conf["decoding"]
    result, _ = decode(instance, model, mode, width=width, expansion_cap=search["expansion_cap"],
                       wall_s=search["wall_s"][str(len(instance.customers))], deadline_load_bound=deadline_load_bound)
    return dict(id=instance.name, sha256=instance.fingerprint(), width=width, **result)


def selection_score(results):
    objectives = [r["result"]["objective_h"] for r in results if r["result"] is not None]
    return len(objectives), -mean(objectives) if objectives else None


def continuation_rows(root):
    by_id = {}
    for path in sorted([*root.glob("teacher_labels_*.jsonl"), *root.glob("aggregate_*.jsonl")]):
        for row in rows(path):
            by_id.setdefault(row["id"], []).extend(row["labels"])
    return by_id


def train(args, conf, instances, probes, teacher, labels, design, device):
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    opt = conf["optimizer"]
    seed = conf["seeds"][args.seed_index]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Policy(design).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=opt["adamw_lr"], weight_decay=opt["weight_decay"])
    start, start_cpu = perf_counter(), process_time()
    first_epoch = 1
    last_epoch = opt["warm_epochs"]
    best = (-1, None)
    if args.phase == "continuation":
        source = torch.load(args.resume, weights_only=True, map_location=device)
        model.load_state_dict(source["model"])
        optimizer.load_state_dict(source["optimizer"])
        best = tuple(source["score"])
        torch.save(source, out/"best.pt")
        first_epoch = opt["warm_epochs"]+1
        last_epoch = opt["warm_epochs"]+opt["continuation_epochs"]
    elif args.resume:
        raise ValueError("Warm training cannot resume from a learned checkpoint")
    if args.phase == "continuation" and set(labels) != {i.name for i in instances}:
        raise ValueError("Incomplete teacher continuation journals for selected training instances")
    trainable = [i for i in instances if teacher[i.name]["status"] == Status.FEASIBLE.value]
    permuted = list(trainable)
    rng.shuffle(permuted)
    order = permuted*2
    pointer = (first_epoch-1)*opt["cases_per_epoch"] % len(permuted)
    label_sha = sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest()
    cache = args.cache/args.phase/label_sha[:16]/args.mode/str(seed)
    count = conf["teacher"]["warm_states_per_case"]
    visited = Counter()
    with new(out, "training.jsonl") as log, new(out, "checkpoint_probes.jsonl") as journal:
        for epoch in range(first_epoch, last_epoch+1):
            model.train()
            losses, accuracies, gradients = [], [], []
            chosen = order[pointer:pointer+opt["cases_per_epoch"]]
            pointer = (pointer+opt["cases_per_epoch"]) % len(permuted)
            for offset in range(0, len(chosen), opt["cases_per_batch"]):
                batch = chosen[offset:offset+opt["cases_per_batch"]]
                optimizer.zero_grad(set_to_none=True)
                for i in batch:
                    visited[i.name] += 1
                    arrays = cached_samples(cache/f"{i.name}.npz", i, teacher[i.name], labels.get(i.name, ()),
                                            args.mode, seed+int(i.name.split("-")[-1]), count)
                    loss, accuracy = loss_case(model, arrays, device, args.phase == "continuation")
                    (loss/len(batch)).backward()
                    losses.append(loss.item())
                    accuracies.append(accuracy)
                gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), opt["gradient_clip"], error_if_nonfinite=True)
                gradients.append(float(gradient))
                optimizer.step()
            rate = dict(epoch=epoch, phase=args.phase, states_cases=len(chosen), unique_labelled_cases=len(visited),
                        training_loss=mean(losses), teacher_action_accuracy=mean(accuracies),
                        gradient_norm=mean(gradients), elapsed_s=perf_counter()-start, cpu_s=process_time()-start_cpu)
            if epoch % opt["validation_every_epochs"] == 0 or epoch == last_epoch:
                model.eval()
                width = max(conf["decoding"]["widths"])
                results = [evaluate_case(i, model, args.mode, conf, width) for i in probes]
                score = selection_score(results)
                for row in results:
                    write(journal, dict(epoch=epoch, **row))
                journal.flush()
                rate["probe_feasible"], rate["probe_neg_mean"] = score
                if score > best:
                    best = score
                    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch, score=score), out/"best.pt")
            write(log, rate)
            log.flush()
            print(rate, flush=True)
    torch.save(dict(model=model.state_dict(), epoch=last_epoch), out/"last.pt")
    with new(out, "fit.json") as f:
        json.dump(dict(mode=args.mode, phase=args.phase, seed=seed, device=str(device), torch=torch.__version__,
                       n_instances=len(instances), n_teacher=len(trainable), visited=dict(visited),
                       label_sha256=label_sha, score=best, parameters=sum(p.numel() for p in model.parameters()),
                       checkpoint_sha256=sha256((out/"best.pt").read_bytes()).hexdigest(),
                       wall_s=perf_counter()-start, cpu_s=process_time()-start_cpu), f, indent=2)
        f.write("\n")


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--scope", choices=("cpu", "gpu"), required=True)
    arg.add_argument("--mode", choices=MODES, required=True)
    arg.add_argument("--seed-index", type=int, choices=range(3), required=True)
    arg.add_argument("--phase", choices=("warm", "continuation"), required=True)
    arg.add_argument("--root", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    arg.add_argument("--resume", type=Path)
    arg.add_argument("--cache", type=Path, default=ROOT/".rf-nco-scratch/v4-fit-cache")
    args = arg.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    conf, protocol, foundation = read(LEARNING), read(PROTOCOL), read(FOUNDATION)
    design = conf["gpu_design" if args.scope == "gpu" else "cpu_fallback"]
    device = torch.device("cuda" if args.scope == "gpu" else "cpu")
    train_rows = cohort("training", args.scope, conf)
    validation = cohort("validation", args.scope, conf)
    probes = [row for size in design["sizes"]
              for row in [r for r in validation if r["size"] == size][:conf["checkpoint"]["validation_probe_per_size"]]]
    teacher = teachers(args.root, "training")
    labels = continuation_rows(args.root) if args.phase == "continuation" else {}
    labels = {r["id"]: labels[r["id"]] for r in train_rows if r["id"] in labels}
    train(args, conf, [restore(r, protocol, foundation) for r in train_rows],
          [restore(r, protocol, foundation) for r in probes], teacher, labels, design, device)


if __name__ == "__main__":
    main()
