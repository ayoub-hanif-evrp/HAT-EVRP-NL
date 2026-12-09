"""Bounded set-partitioning calls for the Montoya route pool."""

from functools import cache
from multiprocessing import get_context
from time import perf_counter
from warnings import catch_warnings, filterwarnings


@cache
def optimization_dependencies():
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_array
    import numpy as np

    return Bounds, LinearConstraint, milp, csc_array, np


def solve_columns(n, costs, left, right, deadline):
    Bounds, LinearConstraint, milp, csc_array, np = optimization_dependencies()
    remaining = deadline - perf_counter()
    if remaining <= .003:
        return None
    matrix = csc_array((np.ones(len(left)),(left,right)),shape=(n,len(costs)))
    with catch_warnings():
        filterwarnings('ignore',message=r'Unrecognized options detected.*threads',category=RuntimeWarning)
        result = milp(costs,integrality=np.ones(len(costs)),bounds=Bounds(0.,1.),
                      constraints=LinearConstraint(matrix,1.,1.),
                      options={'time_limit':remaining-min(.12,.20*remaining),'threads':1})
    return None if result.x is None else np.flatnonzero(result.x > .5).tolist()


def assembly_loop(channel):
    optimization_dependencies()
    with channel:
        while True:
            try:
                payload = channel.recv()
            except EOFError:
                return
            result = solve_columns(*payload)
            channel.send(result)


class AssemblyWorker:
    """Run one native optimizer per trajectory and stop calls that exceed their slice."""

    def __init__(self):
        self.process = None
        self.channel = None
        self.timeouts = 0

    def start(self):
        context = get_context('spawn')
        local, remote = context.Pipe()
        worker = context.Process(target=assembly_loop,args=(remote,),daemon=True)
        try:
            worker.start()
        except BaseException:
            local.close()
            raise
        finally:
            remote.close()
        self.process,self.channel = worker,local

    def solve(self, n, costs, left, right, deadline):
        if deadline-perf_counter() <= (.10 if self.process is None else .005):
            return None
        if self.process is None:
            self.start()
        try:
            self.channel.send((n,costs,left,right,deadline))
            if self.channel.poll(max(0.,deadline-perf_counter())):
                result = self.channel.recv()
                if perf_counter()<deadline:
                    return result
        except (EOFError, OSError):
            self.close()
            return None
        self.timeouts += 1
        self.close()
        return None

    def close(self):
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.channel.close()
            self.process.join(.02)
            self.process,self.channel=None,None
