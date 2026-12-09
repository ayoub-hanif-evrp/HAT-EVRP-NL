"""Commands for the verified Stage 1 input and fixed-order reference."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

from .charging import FixedOrderReference, Status
from .data import official_files, parse_montoya
from .frontier import FrontierEngine
from .instance import Curve, Euclidean, Instance, Kind, Node
from .validate import validate_solution


def smoke_instance():
    return Instance.from_points(
        "rf-stage1-closed-smoke",
        (Node(Kind.DEPOT, 0.0, 0.0),
         Node(Kind.CUSTOMER, 8.0, 0.0, 110.0, 0.08),
         Node(Kind.CUSTOMER, 9.0, 0.0, 70.0, 0.07),
         Node(Kind.STATION, 4.0, 0.0, curve=Curve((0.0, 6.0, 12.0), (0.0, 0.2, 0.8)))),
        physics=Euclidean(20.0, 1.0), battery_kwh=12.0, payload_kg=200.0, horizon_h=2.0,
    )


def smoke(learning):
    instance = smoke_instance()
    result = FixedOrderReference(instance).solve(instance.customers)
    if result.status != Status.FEASIBLE:
        raise RuntimeError(f"Closed-route reference smoke failed: {result.status}: {result.reason}")
    checked = validate_solution(instance, (result.stops,))
    if checked.charge_h <= 0:
        raise RuntimeError("The smoke case did not use nonlinear charging")
    output = dict(kind="stage1-fixed-order-reference", **asdict(checked),
                  plan=[asdict(stop) for stop in result.stops])
    if learning:
        import torch
        torch.set_num_threads(1)
        values = torch.tensor([[0.3, -0.2, 0.8]], dtype=torch.float64, requires_grad=True)
        target = torch.tensor([2])
        loss = torch.nn.functional.cross_entropy(values, target)
        loss.backward()
        if not torch.isfinite(values.grad).all() or torch.version.cuda is not None:
            raise RuntimeError("CPU learning dependency smoke failed")
        output["learning_dependency"] = dict(version=torch.__version__, loss=float(loss.detach()))
    return output


def frontier_smoke():
    instance = smoke_instance()
    engine = FrontierEngine(instance)
    frontier = engine.initial_frontier()
    for node in instance.customers:
        step = engine.extend(frontier, node)
        if step.status != Status.FEASIBLE:
            raise RuntimeError(f"Open frontier smoke failed: {step.status}: {step.reason}")
        frontier = step.frontier
    closed = engine.close(frontier)
    if closed.status != Status.FEASIBLE:
        raise RuntimeError(f"Frontier closure smoke failed: {closed.status}: {closed.reason}")
    checked = validate_solution(instance, (closed.stops,))
    return dict(kind="exact-open-frontier", open_piece_count=len(frontier.pieces), **asdict(checked),
                plan=[asdict(stop) for stop in closed.stops])


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    check = commands.add_parser("smoke", help="run a tiny checked capacitated closed-route example")
    check.add_argument("--learning-dependency", action="store_true")
    commands.add_parser("smoke-frontier", help="append two customers and independently verify exact closure")
    dataset = commands.add_parser("verify-montoya", help="parse the 120 original inputs without solving")
    dataset.add_argument("directory", type=Path)
    solve = commands.add_parser("solve-montoya", help="optimize one original Montoya instance")
    solve.add_argument("instance", type=Path)
    solve.add_argument("--seconds", type=float, default=10.)
    solve.add_argument("--seed", type=int, default=271828)
    args = cli.parse_args(argv)
    if args.command == "smoke":
        result = smoke(args.learning_dependency)
    elif args.command == "smoke-frontier":
        result = frontier_smoke()
    elif args.command == "solve-montoya":
        from .montoya_search import MontoyaSearch

        instance = parse_montoya(args.instance)
        plan = MontoyaSearch(instance,args.seed).solve((args.seconds,))
        result = dict(instance=instance.name,seed=args.seed,wall_s=plan.wall_s,objective_h=plan.objective_h,
                      history=plan.history,effort=plan.effort,
                      routes=[[asdict(stop) for stop in route.stops] for route in plan.routes])
    else:
        sizes = {}
        for path in official_files(args.directory):
            instance = parse_montoya(path)
            size = len(instance.customers)
            sizes[size] = sizes.get(size, 0) + 1
        if sizes != {n: 20 for n in (10, 20, 40, 80, 160, 320)}:
            raise ValueError(f"Incomplete Montoya source: {sizes}")
        result = dict(parsed=sum(sizes.values()), sizes=sizes, reference="travel plus charging hours")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
