"""Process-isolated archived H2 constructor, with the current instance builder."""

from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import sys
from time import perf_counter


def main():
    archive = Path(sys.argv[1]).resolve()
    sys.path[:0] = [str(archive), str(Path(__file__).resolve().parents[2])]
    import torch
    from charging import check_solution, literature_compatible_objective_hours
    from evrp_v2.instances import Case, materialize
    from train import decode, load_policy

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    case = Case(**json.loads(sys.argv[2]))
    instance, record, _ = materialize(case, int(sys.argv[4]))
    checkpoint = archive / "results/raw/bc_rl_full_v1/runs/H2_seed42/bc_best.pt"
    started = perf_counter()
    policy = load_policy(checkpoint)
    load_s = perf_counter() - started
    result = decode(policy, instance, sample=False, seed=int(sys.argv[3]), local_passes=0, local_budget=0)
    plans = result.get("plans", [])
    valid, reason = check_solution(instance, plans)
    value = fsum(plan.duration_hours for plan in plans) if valid else None
    print(json.dumps(dict(status="FEASIBLE" if valid else "NO_SOLUTION", validated=valid,
                          reason=reason, full_h=value, solver_wall_s=perf_counter() - started,
                          regenerated_instance_sha256=record["instance_sha256"],
                          load_s=load_s, literature_h=literature_compatible_objective_hours(instance, value)
                          if valid else None, oracle_solver_executions=result.get("oracle_calls"),
                          checkpoint=checkpoint.relative_to(archive).as_posix(),
                          checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest()), allow_nan=False))


if __name__ == "__main__":
    main()
