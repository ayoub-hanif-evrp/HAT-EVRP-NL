"""Iterated route search with exact nonlinear pricing and route-pool assembly."""

from collections import Counter
from dataclasses import dataclass
from heapq import nsmallest
from itertools import combinations
from math import atan2, fsum, inf
from random import Random
from time import perf_counter

from ._legacy.moves import moves as classical_moves
from .montoya_assembly import AssemblyWorker, optimization_dependencies
from .montoya_pricing import EPS, MontoyaPricing
from .validate import TIME_TOL_H, validate_solution


@dataclass(frozen=True, slots=True)
class SearchResult:
    routes: tuple
    objective_h: float | None
    history: tuple
    checkpoints: tuple
    effort: dict
    wall_s: float


class RoutePool:
    def __init__(self, customers):
        self.columns = {}
        self.customers = customers

    def add(self, route):
        key = sum(1 << j for j in route.order)
        current = self.columns.get(key)
        if current is None or current.cost > route.cost+EPS:
            self.columns[key] = route

    def assemble(self, incumbent, deadline, cap, worker, *, region=None):
        n = len(incumbent)
        if len(self.columns) <= n or deadline-perf_counter()<=.005:
            return None
        fixed = ()
        if region is not None:
            fixed = tuple(r for r in incumbent if not region.intersection(r.order))
            incumbent = tuple(r for r in incumbent if region.issuperset(r.order))
            if len(incumbent)+len(fixed)!=n:
                raise ValueError('Route assembly region must contain entire incumbent routes')
        membership = {j:r for r,route in enumerate(incumbent) for j in route.order}
        rank = {j:k for k,j in enumerate(self.customers if region is None else sorted(region))}
        if region is None:
            routes = list(self.columns.values())
        else:
            mask = sum(1<<j for j in region)
            routes = [r for key,r in self.columns.items() if key&mask==key]
        base = {j: route.cost/len(route.order) for route in incumbent for j in route.order}
        if len(routes) > cap:
            def merit(route):
                diversity = len({membership[j] for j in route.order})
                return (route.cost - sum(base[j] for j in route.order) - .03*diversity) / len(route.order)
            routes = list(dict.fromkeys((*incumbent,*nsmallest(cap,routes,key=merit))))
        left, right = [], []
        for col, route in enumerate(routes):
            left.extend(rank[j] for j in route.order)
            right.extend([col]*len(route.order))
        selected = worker.solve(len(rank),[r.cost for r in routes],left,right,deadline)
        if selected is None or perf_counter()>=deadline:
            return None
        return (*fixed,*(routes[j] for j in selected))


class MontoyaSearch:
    def __init__(self, instance, seed, *, resource=True, prepared=True, endpoint_access=True, regional=True):
        self.i=instance
        self.customers=instance.customers
        self.random=Random(seed)
        self.resource=resource
        self.prepared=prepared
        self.endpoint_access=endpoint_access
        self.regional=regional

    def initialize(self):
        i=self.i
        self.p=self.make_pricing()
        self.pool=RoutePool(i.customers)
        self.singletons={}
        self.counts=Counter()
        self.neighbors={j:tuple(sorted((k for k in i.customers if j!=k),key=i.travel_h[j].__getitem__)) for j in i.customers}
        self.angular=tuple(sorted(i.customers,key=lambda j:atan2(i.nodes[j].y_km-i.nodes[0].y_km,
                                                                i.nodes[j].x_km-i.nodes[0].x_km)))

    def make_pricing(self):
        return MontoyaPricing(self.i,resource=self.resource,prepared=self.prepared,endpoint_access=self.endpoint_access)

    def price(self, order, deadline, *, recover=False):
        route=self.p.price(order,deadline,recover=recover)
        if route is not None:
            self.pool.add(route)
        return route

    def greedy_split(self, giant, deadline):
        result=[]
        route=None
        for j in giant:
            if perf_counter()>=deadline:
                if route is not None:
                    result.append(route)
                result.extend(self.singletons[k] for k in giant[sum(len(r.order) for r in result):])
                return tuple(result)
            extension=(*route.order,j) if route else (j,)
            # Continue while adding the customer beats opening its own route.
            if route is None:
                route=self.singletons[j]
                continue
            candidate=None
            candidate=self.p.constructive(extension)
            if candidate is not None and candidate.cost<route.cost+self.singletons[j].cost-EPS:
                self.pool.add(candidate)
                route=candidate
            else:
                result.append(route)
                route=self.singletons[j]
        if route is not None:
            result.append(route)
        return tuple(result)

    def savings(self, deadline, *, randomized=False):
        matrix=self.i.travel_h
        neighbors=self.neighbors
        owner=self.singletons.copy()
        plans={r.order:r for r in owner.values()}
        edges=[]
        seen=set()
        for a in self.customers:
            for b in neighbors[a][:14]:
                edge=min(a,b),max(a,b)
                if edge in seen:
                    continue
                seen.add(edge)
                score=matrix[0][a]+matrix[0][b]-matrix[a][b]
                if randomized:
                    score*=self.random.uniform(.78,1.22)
                edges.append((-score,a,b))
        for _,a,b in sorted(edges):
            if perf_counter()>=deadline:
                break
            left,right=owner[a],owner[b]
            if left is right or a not in (left.order[0],left.order[-1]) or b not in (right.order[0],right.order[-1]):
                continue
            prefix=left.order if a==left.order[-1] else left.order[::-1]
            suffix=right.order if b==right.order[0] else right.order[::-1]
            order=prefix+suffix
            forward=self.p.constructive(order)
            backward=self.p.constructive(order[::-1]) if len(order)>2 else None
            best=min((r for r in (forward,backward) if r is not None),key=lambda r:r.cost,default=None)
            if best is None or best.cost>=left.cost+right.cost-EPS:
                continue
            del plans[left.order],plans[right.order]
            plans[best.order]=best
            for j in best.order:
                owner[j]=best
            self.pool.add(best)
        self.counts['savings_starts']+=1
        return tuple(plans.values())

    def split(self, giant, deadline):
        n=len(giant)
        best=[inf]*(n+1)
        links=[None]*(n+1)
        best[0]=0.
        last=0
        for start in range(n):
            if perf_counter()>=deadline:
                break
            if links[start+1] is None or best[start]+self.singletons[giant[start]].cost<best[start+1]:
                link=self.singletons[giant[start]]
                best[start+1]=best[start]+link.cost
                links[start+1]=start,link
            last=start+1
            limit=min(n,start+20)
            for end in range(start+2,limit+1):
                if perf_counter()>=deadline:
                    break
                order=giant[start:end]
                lower=self.p.lower(order)
                if lower==inf:
                    break
                if best[start]+lower>=best[end]-EPS:
                    continue
                route=self.price(order,deadline)
                if route is not None and best[start]+route.cost<best[end]-EPS:
                    best[end]=best[start]+route.cost
                    links[end]=start,route
        # Keep the prefix optimized so far. Prefer its cheapest already-linked extension.
        end=max(end for end in range(last,n+1) if end==0 or links[end] is not None)
        tail=giant[end:]
        plans=[]
        while end:
            end,route=links[end]
            plans.append(route)
        self.counts['splits']+=1
        return (*reversed(plans),*(self.singletons[j] for j in tail))

    def perturbed_tour(self, routes, trial):
        rng=self.random
        n=len(self.angular)
        if trial%5<2:
            start=rng.randrange(n) if trial else n//2
            tour=self.angular[start:]+self.angular[:start]
            return tour if trial%2==0 else tour[::-1]
        if trial%5==2:
            pending=set(self.customers)
            customer=rng.choice(self.angular)
            order=[]
            while pending:
                order.append(customer)
                pending.remove(customer)
                if pending:
                    choices=[]
                    for other in self.neighbors[customer]:
                        if other in pending:
                            choices.append(other)
                            if len(choices)==3:
                                break
                    customer=choices[0] if rng.random()<.85 else rng.choice(choices)
            return tuple(order)
        shuffled=list(routes)
        if trial%5==3:
            rng.shuffle(shuffled)
        tour=tuple(j for r in shuffled for j in (r.order if rng.random()<.85 else r.order[::-1]))
        a,b,c=sorted(rng.sample(range(1,n),3)) if n>=4 else (1,1,2)
        return (*tour[:a],*tour[b:c],*tour[a:b],*tour[c:])

    def insert(self, plans, customer, deadline, noise):
        best=self.singletons[customer]
        winner=len(plans)
        distance=self.i.travel_h[customer]
        shortlist=sorted(range(len(plans)),key=lambda r:min(distance[j] for j in plans[r].order))
        if len(self.customers)>40:
            shortlist=shortlist[:7]
        options=[]
        for r in shortlist:
            route=plans[r]
            for at in range(len(route.order)+1):
                order=(*route.order[:at],customer,*route.order[at:])
                lower=self.p.lower(order)-route.cost
                if lower<best.cost+noise:
                    options.append((lower,r,order))
        delta=best.cost
        for lower,r,order in sorted(options):
            if perf_counter()>=deadline or lower>=delta+noise-EPS:
                break
            value=self.price(order,deadline)
            if value is not None:
                gain=value.cost-plans[r].cost
                score=gain+noise*self.random.random() if noise else gain
                if score<delta-EPS:
                    best,winner,delta=value,r,score
        if winner==len(plans):
            plans.append(best)
        else:
            plans[winner]=best

    def ruin(self, solution, trial, deadline):
        rng=self.random
        n=len(self.customers)
        origin=rng.choice(self.angular)
        size=rng.randint(2,max(3,min(25,round(n*.2))))
        if trial%4==0:
            removed=set(rng.choice(solution).order)
            removed.update(self.neighbors[origin][:max(0,size-len(removed))])
        elif trial%4==1:
            removed={origin,*self.neighbors[origin][:size-1]}
        elif trial%4==2:
            removed=set(rng.sample(self.angular,size))
        else:
            matrix=self.i.travel_h
            score=[]
            for route in solution:
                walk=(0,*route.order,0)
                score.extend(((matrix[a][b]+matrix[b][c]-matrix[a][c])*rng.uniform(.7,1.3),b)
                             for a,b,c in zip(walk,walk[1:],walk[2:]))
            removed={j for _,j in sorted(score,reverse=True)[:size]}
        plans=[]
        for route in solution:
            if not removed.intersection(route.order):
                plans.append(route)
                continue
            kept=tuple(j for j in route.order if j not in removed)
            if kept:
                replacement=self.price(kept,deadline)
                if replacement is None:
                    plans.extend(self.singletons[j] for j in kept)
                else:
                    plans.append(replacement)
        pending=sorted(removed)
        rng.shuffle(pending)
        if trial%3==0:
            pending.sort(key=self.i.travel_h[0].__getitem__,reverse=True)
        for customer in pending:
            if perf_counter()>=deadline:
                return None
            self.insert(plans,customer,deadline,noise=.025 if trial%5==0 else 0.)
        self.counts['ruins']+=1
        return tuple(plans)

    def improve(self, current, deadline, rounds, *, previous=()):
        routes=list(current)
        focus = {r.order for r in current}-{r.order for r in previous}
        for _ in range(rounds):
            if perf_counter()>=deadline:
                break
            pairs=self.related_pairs(routes)
            if len(self.customers)>40:
                self.random.shuffle(pairs)
                if self.regional and len(self.customers)>=80:
                    pairs.sort(key=lambda ij: not any(routes[r].order in focus for r in ij))
            moves=[]
            enumeration_deadline=perf_counter()+.62*max(0.,deadline-perf_counter())
            if len(self.customers)<=20:
                for move in classical_moves(tuple(r.order for r in routes)):
                    if perf_counter()>=enumeration_deadline:
                        break
                    self.offer(moves,move.affected,sum(routes[r].cost for r in move.affected),
                               (move.routes,),enumeration_deadline)
            else:
                for r,route in enumerate(routes):
                    order=route.order
                    options=((order[:a]+order[a:b][::-1]+order[b:],) for a in range(len(order)-1)
                             for b in range(a+2,len(order)+1))
                    self.offer(moves,(r,),route.cost,options,enumeration_deadline)
                for r,s in pairs:
                    a,b=routes[r],routes[s]
                    self.offer(moves,(r,s),a.cost+b.cost,self.exchange(a.order,b.order),enumeration_deadline)
                    if perf_counter()>=enumeration_deadline:
                        break
            winner=None
            benefit=0.
            for lower,ids,orders in sorted(moves):
                if lower>=benefit-EPS or perf_counter()>=deadline:
                    break
                new=[]
                for order in orders:
                    priced=self.price(order,deadline)
                    if priced is None:
                        break
                    new.append(priced)
                if len(new)==len(orders):
                    gain=sum(r.cost for r in new)-sum(routes[r].cost for r in ids)
                    if gain<benefit-EPS:
                        winner=ids,new
                        benefit=gain
            if winner is None:
                break
            ids,new=winner
            routes=[r for index,r in enumerate(routes) if index not in ids]+new
            focus = {r.order for r in new}
            self.counts['local_moves']+=1
        return tuple(routes)

    def related_pairs(self, routes):
        if len(routes)<=6:
            return list(combinations(range(len(routes)),2))
        location={j:r for r,route in enumerate(routes) for j in route.order}
        pairs=set()
        for r,route in enumerate(routes):
            for j in route.order:
                for k in self.neighbors[j][:5]:
                    s=location[k]
                    if r!=s:
                        pairs.add((min(r,s),max(r,s)))
        return sorted(pairs)

    def region(self, routes):
        """Free a geographically related block of complete routes for recombination."""
        anchor=max(routes,key=lambda r:r.cost/len(r.order)*self.random.uniform(.65,1.55))
        distances = self.i.travel_h
        nearby=sorted((r for r in routes if r is not anchor),
                      key=lambda r:min(distances[a][b] for a in anchor.order for b in r.order))
        picked = list(anchor.order)
        for route in nearby[:5]:
            picked.extend(route.order)
            if len(picked)>=34:
                break
        return frozenset(picked)

    def offer(self, moves, ids, cost, options, deadline):
        seen=set()
        bound=self.p.lower
        for index, orders in enumerate(options):
            if index%64==0 and perf_counter()>=deadline:
                break
            key=tuple(sorted(order for order in orders if order))
            if key in seen:
                continue
            seen.add(key)
            if self.p.energy_screen and sum(self.p.energy_lower(order) for order in key)>=cost-EPS:
                self.counts['energy_screened']+=1
                continue
            lower=sum(bound(order) for order in key)-cost
            if lower< -EPS:
                moves.append((lower,ids,key))
        self.counts['local_candidates']+=len(seen)

    def exchange(self, a, b):
        yield a+b,
        yield b+a,
        yield a+b[::-1],
        yield b[::-1]+a,
        near_limit=len(self.customers)>40
        matrix=self.i.travel_h
        for i,j in enumerate(a):
            for k,q in enumerate(b):
                if near_limit and matrix[j][q] > .55:
                    continue
                yield (a[:i]+(q,)+a[i+1:], b[:k]+(j,)+b[k+1:])
                yield (a[:i]+b[k:], b[:k]+a[i:])
                yield (a[:i]+b[:k+1][::-1], a[i:][::-1]+b[k+1:])
                yield (a[:i]+a[i+1:], b[:k]+(j,)+b[k:])
                yield (a[:i]+a[i+1:], b[:k+1]+(j,)+b[k+1:])
                yield (a[:i]+(q,)+a[i:], b[:k]+b[k+1:])
                yield (a[:i+1]+(q,)+a[i+1:], b[:k]+b[k+1:])
                if i+1<len(a):
                    yield (a[:i]+a[i+2:],b[:k]+a[i:i+2]+b[k:])
                if k+1<len(b):
                    yield (a[:i]+b[k:k+2]+a[i:],b[:k]+b[k+2:])
                if self.regional and near_limit and i+1<len(a) and k+1<len(b):
                    yield (a[:i]+b[k:k+2]+a[i+2:],b[:k]+a[i:i+2]+b[k+2:])

    def solve(self, budgets, *, observe=None):
        cuts=tuple(sorted(set(budgets)))
        if not cuts or cuts[0]<=0:
            raise ValueError('Expected positive time cutoffs')
        if cuts[-1]>=.5:
            optimization_dependencies()
        worker = AssemblyWorker()
        started = perf_counter()
        try:
            if cuts[-1]>=2.:
                worker.start()
            result = self._solve(cuts,started,worker,observe)
        finally:
            worker.close()
        return SearchResult(result.routes,result.objective_h,result.history,result.checkpoints,
                            result.effort|{'assembly_timeouts':worker.timeouts},perf_counter()-started)

    def _solve(self, cuts, started, worker, observe):
        trajectory=self.trajectory(cuts,started,worker,observe)
        try:
            next(trajectory)
        except StopIteration as completed:
            return completed.value
        raise RuntimeError('The classical trajectory unexpectedly requested a route group')

    def trajectory(self, cuts, started, worker, observe=None, *, regional_step=None):
        deadline=started+cuts[-1]
        self.initialize()
        history=[]
        checkpoints=[]
        best=()
        value=inf

        def accept(routes):
            nonlocal best,value
            if routes is None or fsum(r.cost for r in routes)>=value-EPS:
                return
            verified=validate_solution(self.i,[r.stops for r in routes])
            elapsed=perf_counter()-started
            if elapsed>=cuts[-1]:
                return
            if abs(verified.literature_h-fsum(r.cost for r in routes))>TIME_TOL_H:
                raise ValueError('Search and independent native objective disagree')
            best=routes
            value=verified.literature_h
            history.append((elapsed,value))

        def checkpoint():
            while len(checkpoints)<len(cuts) and perf_counter()>=started+cuts[len(checkpoints)]:
                cut=cuts[len(checkpoints)]
                chosen=next((item for item in reversed(witnesses) if item[0]<cut),None)
                record=cut,chosen,self.p.statistics()|dict(self.counts)
                checkpoints.append(record)
                if observe is not None:
                    observe(*record)

        witnesses=[]

        def save(routes):
            count=len(history)
            accept(routes)
            if len(history)>count:
                witnesses.append((*history[-1],best))
            checkpoint()

        for j in self.i.customers:
            route=self.p.constructive((j,)) if perf_counter()<deadline else None
            if route is None:
                route=self.price((j,),deadline,recover=True)
            if route is None:
                break
            self.pool.add(route)
            self.singletons[j]=route
        if len(self.singletons)==len(self.i.customers):
            current=tuple(self.singletons.values())
            save(current)
            save(self.savings(min(deadline,perf_counter()+max(.13,.0018*len(self.angular)))))
            for giant in (self.perturbed_tour(current,2), self.angular, self.angular[::-1]):
                candidate=self.greedy_split(giant,min(deadline,perf_counter()+max(.1,.0015*len(self.angular))))
                save(candidate)
            current=best or current
            elite=[]
            trial=0
            next_assembly=started+min(1.,cuts[-1]/2)
            while perf_counter()<deadline:
                checkpoint()
                limit=min(deadline,perf_counter()+(.12 if not trial and len(current)<=40 else .6 if len(current)<=80 else 1.5))
                if trial>2 and trial%13==0:
                    candidate=self.savings(limit,randomized=True)
                elif trial<=2 or trial%7==0:
                    candidate=self.split(self.perturbed_tour(best or current,trial),limit)
                else:
                    base=self.random.choice(elite) if elite and trial%11==0 else current
                    candidate=self.ruin(base,trial,limit)
                if candidate is not None:
                    save(candidate)
                    limit=min(deadline,perf_counter()+(.15 if len(self.i.customers)<=40 else .6 if len(self.i.customers)<=80 else 1.3))
                    candidate=self.improve(candidate,limit,4 if len(self.i.customers)<=40 else 2,previous=current)
                    save(candidate)
                    attempted=fsum(r.cost for r in candidate)
                    if attempted<fsum(r.cost for r in current)+EPS or (trial%5==0 and attempted<=value*1.035):
                        current=candidate
                    if attempted<=value*1.04 and candidate not in elite:
                        elite=[*elite[-7:],candidate]
                now = perf_counter()
                if best and cuts[-1]>=.5 and next_assembly<=now<deadline-.022:
                    remaining=deadline-perf_counter()
                    slice_s=min(2.,max(.015,remaining*.04))
                    regional_slot = self.counts['assemblies']%3 != 0
                    if regional_step is not None and regional_slot and len(self.customers)>=40 and len(best)>=2:
                        group=yield best, value
                        candidate=regional_step(best,group,deadline,worker) if group else None
                        is_regional=bool(group)
                    else:
                        region = self.region(best) if regional_step is None and self.regional and len(self.customers)>=80 and regional_slot else None
                        candidate=self.pool.assemble(best,min(deadline,perf_counter()+slice_s),6000,worker,region=region)
                        is_regional=region is not None
                    self.counts['assemblies']+=1
                    self.counts['regional_assemblies']+=int(is_regional)
                    prior=value
                    save(candidate)
                    if value<prior-EPS:
                        current=best
                        self.counts['assembly_improvements']+=1
                        self.counts['regional_improvements']+=int(is_regional)
                    next_assembly=perf_counter()+min(6.,.45+.12*self.counts['assemblies'])
                trial+=1
        while len(checkpoints)<len(cuts):
            cut=cuts[len(checkpoints)]
            chosen=next((item for item in reversed(witnesses) if item[0]<cut),None)
            record=cut,chosen,self.p.statistics()|dict(self.counts)
            checkpoints.append(record)
            if observe is not None:
                observe(*record)
        return SearchResult(best,value if best else None,tuple(history),tuple(checkpoints),
                            self.p.statistics()|dict(self.counts)|{'columns':len(self.pool.columns)},perf_counter()-started)
