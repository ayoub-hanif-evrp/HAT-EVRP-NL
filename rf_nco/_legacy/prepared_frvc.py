"""Prepared graph adapter for the pinned frvcpy labeling algorithm."""

from functools import lru_cache
from time import perf_counter

import numpy as np
from frvcpy.algorithm import FrvcpAlgo
from frvcpy.core import FrvcpInstance, NodeType
from frvcpy.solver import Solver


class PreparedInstance(FrvcpInstance):
    def __init__(self, inputs, terminal):
        super().__init__(inputs)
        self.cs_details = [item for item in self.cs_details if item['node_id'] != terminal]
        self.n_cs = len(self.cs_details)
        self.nodes_g[terminal].type = NodeType.CUSTOMER
        self.departure_floor = tuple(super(PreparedInstance,self).get_min_energy_to_cs(j)
                                     for j in range(self.n_nodes_g))
        self.stations = tuple(item['node_id'] for item in self.cs_details)
        self.station_nodes = tuple(self.nodes_g[s] for s in self.stations)
        times = np.asarray(self.time_matrix)
        energy = np.asarray(self.energy_matrix)
        self.access = times[:,self.stations]
        self.egress = times[self.stations,:].T
        self.between = times[np.ix_(self.stations,self.stations)]
        self.fits = energy[np.ix_(self.stations,self.stations)] <= self.max_q
        np.fill_diagonal(self.fits,False)
        self.enter = self.max_q-energy[:,self.stations] >= 0.
        self.exit = self.max_q-energy[self.stations,:].T >= np.asarray(self.departure_floor)[:,None]
        self.pair = lru_cache(maxsize=1024)(self._pair)

    def get_min_energy_to_cs(self, node_id):
        return self.departure_floor[node_id]

    def _pair(self, first, second):
        direct = self.time_matrix[first][second]
        access,egress = self.access[first],self.egress[second]
        one = access + egress - direct
        two = (access[:,None]+self.between)+egress[None,:]-direct
        two[~self.fits] = np.inf
        return one,two


class DeadlineLabels(FrvcpAlgo):
    def _compute_supporting_points(self, label):
        self.remaining_labels -= 1
        if not self.remaining_labels:
            if perf_counter()>=self.deadline:
                raise TimeoutError('Fixed-order labeling exceeded its deadline')
            self.remaining_labels = 8
        return super()._compute_supporting_points(label)


class PreparedSolve(Solver):
    def __init__(self, graph, route, capacity):
        self.instance = graph
        self._route = route
        self._q_init = capacity

    def adjacencies(self, limit):
        graph=self.instance
        base=len(self._route)
        size=graph.n_cs
        result=[[] for _ in range(base + (base-1)*size)]
        for index,(a,b) in enumerate(zip(self._route,self._route[1:])):
            if graph.max_q-graph.energy_matrix[a][b]>=graph.departure_floor[b]:
                result[index].append(index+1)
            one,two=graph.pair(a,b)
            block=base+index*size
            result[index].extend(block+j for j in np.flatnonzero((one<=limit)&graph.enter[a]).tolist())
            for j in np.flatnonzero((one<=limit)&graph.exit[b]).tolist():
                result[block+j].append(index+1)
            left,right=np.nonzero(two<=limit)
            for j,k in zip(left.tolist(),right.tolist(),strict=True):
                result[block+j].append(block+k)
        return result

    def solve(self, deadline):
        graph=self.instance
        nodes=[graph.nodes_g[j] for j in self._route]+list(graph.station_nodes)*(len(self._route)-1)
        adjacency=self.adjacencies(self._compute_max_avail_time_detour_charge())
        travel,energy,combined,latest,minimum,maximum=self._compute_bounds(nodes)
        algorithm=DeadlineLabels(graph,self._q_init,nodes,adjacency,0,len(self._route)-1,
                                 graph.max_slope,energy,travel,combined,maximum,latest,minimum)
        algorithm.deadline=deadline
        algorithm.remaining_labels=1
        algorithm.run_algo()
        return algorithm.get_objective_value(),algorithm.get_optimized_route()
