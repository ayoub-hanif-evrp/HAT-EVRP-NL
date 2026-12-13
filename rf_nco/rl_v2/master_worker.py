"""Dedicated HiGHS process for both optional LP and integer assembly."""

from multiprocessing import get_context
from time import perf_counter

from ..montoya_assembly import AssemblyWorker, optimization_dependencies, solve_columns
from ..montoya_pricing import Route


def master_loop(channel):
    from .dual import lp_duals

    optimization_dependencies()
    with channel:
        channel.send(('ready', None))
        while True:
            try:
                payload = channel.recv()
            except EOFError:
                return
            if payload[0] != 'lp':
                channel.send(('ok', solve_columns(*payload)))
                continue
            _, customers, orders, deadline = payload
            try:
                result = lp_duals(customers, tuple(Route(order, cost, ()) for order, cost in orders),
                                  deadline, threads=1)
                channel.send(('ok', result))
            except (RuntimeError, ValueError) as problem:
                channel.send(('error', str(problem)))


class InterventionWorker(AssemblyWorker):
    ready = False

    def start(self):
        context = get_context('spawn')
        local, remote = context.Pipe()
        worker = context.Process(target=master_loop, args=(remote,), daemon=True)
        try:
            worker.start()
        except BaseException:
            local.close()
            raise
        finally:
            remote.close()
        self.process, self.channel = worker, local
        self.ready = False

    def solve_master(self, customers, routes, deadline):
        payload = ('lp', customers, tuple((r.order, r.cost) for r in routes), deadline)
        return self._exchange(payload, deadline)

    def solve(self, n, costs, left, right, deadline):
        return self._exchange((n, costs, left, right, deadline), deadline)

    def _exchange(self, payload, deadline):
        if deadline - perf_counter() <= (.10 if self.process is None else .008):
            return None
        if self.process is None:
            self.start()
        try:
            if not self.ready:
                # Windows pipes can block on a large send while the child imports SciPy.
                if not self.channel.poll(min(.008, max(0., deadline - perf_counter()))):
                    return None
                if self.channel.recv() != ('ready', None):
                    raise RuntimeError('Invalid startup handshake from the assembly worker')
                self.ready = True
            if deadline - perf_counter() <= .004:
                return None
            self.channel.send(payload)
            if self.channel.poll(max(0., deadline - perf_counter())):
                status, payload = self.channel.recv()
                if status == 'error':
                    raise RuntimeError(payload)
                if perf_counter() < deadline:
                    return payload
        except (EOFError, OSError):
            self.close()
            return None
        self.timeouts += 1
        self.close()
        return None
