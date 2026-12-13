"""Time-budgeted native Montoya search episodes and independent generated cases."""

from collections import Counter
from dataclasses import dataclass
from math import cos, hypot, pi, sin, sqrt
from random import Random
from time import perf_counter

import numpy as np

from .instance import Curve, Euclidean, Instance, Kind, Node
from .montoya_assembly import AssemblyWorker, optimization_dependencies
from .montoya_search import SearchResult
from .rl_group import GroupFeatures, GroupSearch, MAX_ROUTES, legal_group_cap, legal_next
from .validate import Stop, validate_solution


@dataclass(frozen=True,slots=True)
class NativeDraw:
    seed: int
    customers: int
    profile: str
    geometry: str
    shifted_curves: bool = False


def registry(spec, split):
    setting = spec['generator']
    seed = setting[f'{split}_namespace']
    sizes = (40,80,160,320,80,160,320) if split=='train' else (80,160,320)
    profiles = spec['profiles']
    for j in range(setting[f'{split}_count']):
        block = j//len(sizes)
        index = j%len(sizes)
        profile = profiles[(block+index)%len(profiles)]
        shifted = split=='test' and (block//len(profiles))%3==2
        geometric = ('uniform','clustered','mixed')[block//len(profiles)%3]
        geometry = 'corridor' if shifted and index%2==0 else geometric
        yield NativeDraw(seed+j,sizes[index],profile,geometry,shifted)


def generated(draw):
    """Sample native-scale instances with a deterministic feasible singleton cover."""
    rng = Random(draw.seed)
    if draw.profile not in ('ordinary','intensive','no_charge'):
        raise ValueError(f'Unknown charging profile {draw.profile}')
    if draw.geometry not in ('uniform','clustered','mixed','corridor'):
        raise ValueError(f'Unknown geometry family {draw.geometry}')
    speed,consumption,horizon = 40.,.125,10.
    battery = {'ordinary':16.,'intensive':14.,'no_charge':53.}[draw.profile]
    radius = {'ordinary':59.,'intensive':54.,'no_charge':60.}[draw.profile]
    physics = Euclidean(speed,consumption)

    def disk(scale):
        angle = rng.uniform(0,2*pi)
        r = scale*sqrt(rng.random())
        return r*cos(angle),r*sin(angle)

    centers = [disk(.78*radius) for _ in range(5)]
    nodes = [Node(Kind.DEPOT,0.,0.)]
    for j in range(draw.customers):
        if draw.geometry=='clustered' or (draw.geometry=='mixed' and j%3):
            u,v = rng.choice(centers)
            x,y = u+rng.gauss(0.,radius*.13),v+rng.gauss(0.,radius*.13)
            shrink = min(1.,radius/max(1e-10,hypot(x,y)))
            x,y = x*shrink,y*shrink
        elif draw.geometry=='corridor':
            x,y = rng.uniform(-.94,.94)*radius, rng.gauss(0.,.12)*radius
            shrink = min(1.,radius/max(1e-10,hypot(x,y)))
            x,y = x*shrink,y*shrink
        else:
            x,y = disk(radius)
        nodes.append(Node(Kind.CUSTOMER,x,y,service_h=rng.uniform(.4,.6)))
    density = .12 if draw.profile!='intensive' else .083
    stations = max(4,round(draw.customers*density*rng.uniform(.87,1.13)))
    for j in range(stations):
        x,y = disk(radius*1.04)
        full_h = (.51,1.01,2.04)[j%3] * rng.uniform(.93,1.07) * battery/16
        energy = (0.,.40*battery,.70*battery,battery) if draw.shifted_curves else (0.,.55*battery,.80*battery,battery)
        time = (0.,.20*full_h,.43*full_h,full_h) if draw.shifted_curves else (0.,.37*full_h,.62*full_h,full_h)
        nodes.append(Node(Kind.STATION,x,y,curve=Curve(energy,time)))
    instance = Instance.from_points(f'generated-{draw.seed}',nodes,physics=physics,battery_kwh=battery,
                                    payload_kg=1.,horizon_h=horizon,vehicle_cost_h=0.,mode='montoya')
    validate_solution(instance,((Stop(0),Stop(j),Stop(0)) for j in instance.customers))
    return instance


def classical_choice(observation, arm, rng, weights=(.55,.30,.15)):
    routes,edges,_,lengths = observation
    cap = legal_group_cap(lengths)
    chosen = []
    while len(chosen)<MAX_ROUTES:
        legal,stop = legal_next(lengths,cap,chosen)
        if not legal:
            break
        if arm=='B1':
            if stop and rng.random()<.5:
                break
            nxt = rng.choice(legal)
        elif arm in ('B2','B3'):
            # Geography plus scheduled exploration, with a resource and recent-return treatment for B3.
            if stop and rng.random()<(.55 if len(chosen)==3 else .15):
                break
            scores = routes[:,0]/np.maximum(.05,routes[:,4])-.085*routes[:,9]+.06*routes[:,10]
            if chosen:
                scores = scores-np.min(edges[:,chosen,0],axis=1)
            if arm=='B3':
                w_charge,w_gap,w_recent = weights
                scores = scores+w_charge*(routes[:,12]+routes[:,19]+.5*(1-routes[:,15]))+w_recent*routes[:,11]
                if chosen:
                    influence = edges[:,chosen]
                    interaction = influence[:,:,10]*(np.maximum(0.,-influence[:,:,7])-.20*influence[:,:,8])
                    scores = scores+w_gap*(influence[:,:,4]+interaction).mean(1)
            nxt = max(legal,key=lambda j: scores[j]+rng.uniform(-.07,.07))
        else:
            raise ValueError(f'Unknown analytical selector {arm}')
        chosen.append(nxt)
    return tuple(chosen)


class GroupSession:
    def __init__(self, instance, solver_seed, choice_seed, cuts, *, started=None, asset=None):
        self.started = perf_counter() if started is None else started
        self.cuts = cuts
        self.duration = cuts[-1]
        self.end = self.started+self.duration
        self.search = GroupSearch(instance,solver_seed)
        self.rng = Random(choice_seed)
        self.worker = asset if asset is not None else AssemblyWorker()
        self.owns_worker = asset is None
        self.choice_time = 0.
        self.feature_time = 0.
        self.first_cost = None
        self.result = None
        self.current = None
        self.features = None
        self.selected = Counter()
        self.last_selected = {}
        self.recent = Counter()
        self.decisions = 0
        self.shuffle = None
        self.selection_trace = []
        self.seen_delayed = set()
        if self.duration>=.5:
            optimization_dependencies()
        if self.duration>=2. and self.worker.process is None:
            self.worker.start()
        self.trajectory = self.search.trajectory(cuts,self.started,self.worker,regional_step=self.search.rebuild)

    def __enter__(self):
        self.advance(None)
        return self

    def __exit__(self,*exc):
        self.trajectory.close()
        if self.owns_worker:
            self.worker.close()

    def advance(self, selected):
        before = self.current[1] if self.current is not None else None
        route_names = ()
        mapped = None
        if selected is not None and len(selected):
            if self.shuffle is None:
                raise RuntimeError('An action must use its saved observation')
            mapped = tuple(self.shuffle[j] for j in selected)
            selected_routes = [self.current[0][j] for j in mapped]
            route_names = tuple(r.order for r in selected_routes)
            self.decisions += 1
            for order in route_names:
                self.selected[order] += 1
                self.last_selected[order] = self.decisions
        self.shuffle = None
        try:
            self.current = self.trajectory.send(mapped)
            routes,after = self.current
            if self.first_cost is None:
                self.first_cost = after
        except StopIteration as completed:
            self.result = completed.value
            self.current = None
            routes,after = self.result.routes,self.result.objective_h
        if before is None or not route_names:
            return 0.
        reward = 100*(before-after)/self.first_cost
        if reward<-1e-9:
            raise RuntimeError('The best validated objective increased')
        for order in route_names:
            self.recent[order] = .75*self.recent[order]+.25*reward
        action_index = len(self.search.attempts)-1
        self.seen_delayed.update(route for route in routes if self.search.column_origin.get(route,action_index)>=0
                                 and self.search.column_origin.get(route,action_index)<action_index)
        self.selection_trace.append((self.decisions,len(route_names),reward))
        return reward

    def observe(self):
        if self.current is None:
            return None
        began = perf_counter()
        if self.features is None:
            self.features = GroupFeatures(self.search)
        routes,cost = self.current
        self.shuffle = list(range(len(routes)))
        self.rng.shuffle(self.shuffle)
        arranged = tuple(routes[j] for j in self.shuffle)
        observation = self.features.build(arranged,self.selected,self.last_selected,self.recent,self.decisions,
                                          self.end-began,self.duration,cost,self.first_cost)
        self.feature_time += perf_counter()-began
        return observation

    def outcome(self):
        if self.result is None:
            raise RuntimeError('An unfinished trajectory has no final outcome')
        r = self.result
        return SearchResult(r.routes,r.objective_h,r.history,r.checkpoints,
                            r.effort|{'group_decisions':self.decisions,'feature_seconds':self.feature_time,
                                      'selector_seconds':self.choice_time,'delayed_columns_used':len(self.seen_delayed),
                                      'assembly_timeouts':self.worker.timeouts},perf_counter()-self.started)
