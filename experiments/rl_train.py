"""Actual on-policy PPO training on generated native E-VRP-NL episodes."""

from argparse import ArgumentParser, Namespace
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import numpy as np
import torch

from rf_nco.montoya_assembly import AssemblyWorker
from rf_nco.rl_env import GroupSession, generated, registry
from rf_nco.rl_policy import RoutePolicy, batch


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/hat_rl.json'
FIT = {'R':('resource',1.),'G':('blind',1.),'M':('resource',0.)}


def log(writer,record):
    writer.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
    writer.flush()


def generalized_advantage(rewards, values, next_values, done, gamma, lam):
    advantage = np.zeros(len(rewards),dtype=np.float32)
    carry = 0.
    for j in reversed(range(len(rewards))):
        live = not done[j]
        signed = rewards[j] + gamma*next_values[j]*live - values[j]
        carry = signed + gamma*lam*carry*live
        advantage[j] = carry
    return advantage


def episode(policy, instance, seed, horizon, rng, worker, *, training):
    transitions = []
    before = perf_counter()
    with GroupSession(instance,seed,seed+72891,(horizon,),asset=worker) as session:
        while session.current is not None:
            observation = session.observe()
            if perf_counter()>=session.end:
                session.advance(None)
                continue
            start = perf_counter()
            with torch.inference_mode():
                action,ll,_,value = policy(batch((observation,)),greedy=not training,generator=rng)
            session.choice_time += perf_counter()-start
            selected = tuple(int(x) for x in action[0] if x>=0)
            reward = session.advance(selected)
            if training:
                transitions.append((observation,action[0].numpy().copy(),float(ll[0]),float(value[0]),reward))
    result = session.outcome()
    if transitions and not np.isclose(sum(t[4] for t in transitions),100*(session.first_cost-result.objective_h)/session.first_cost,atol=1e-7):
        raise ValueError('Finite-episode rewards did not telescope to the final independently validated improvement')
    return transitions, result, session, perf_counter()-before


def update(model,optimizer,episodes,spec,gamma,rng):
    all_data = []
    all_a = []
    all_v = []
    for records in episodes:
        if not records:
            continue
        values = np.asarray([x[3] for x in records],dtype=np.float32)
        rewards = [x[4] for x in records]
        done = [False]*(len(values)-1)+[True]
        estimates = generalized_advantage(rewards,values,(*values[1:],0.),done,gamma,spec['gae_lambda'])
        all_data.extend(records)
        all_a.extend(estimates)
        all_v.extend(estimates+values)
    advantages = torch.as_tensor(all_a,dtype=torch.float32)
    targets = torch.as_tensor(all_v,dtype=torch.float32)
    norm = float(advantages.std(unbiased=False))
    advantages = (advantages-advantages.mean())/max(norm,1e-8)
    model.train()
    epoch_metrics = []
    for _ in range(spec['epochs']):
        order = torch.randperm(len(all_data),generator=rng)
        epoch_rows = []
        for index in order.split(spec['minibatch']):
            rows = [all_data[j] for j in index.tolist()]
            inputs = batch([r[0] for r in rows])
            actions = torch.as_tensor(np.stack([r[1] for r in rows]))
            old = torch.as_tensor([r[2] for r in rows])
            _,likelihood,entropy,value = model(inputs,actions)
            log_ratio = likelihood-old
            ratio = log_ratio.exp()
            clip = spec['clip']
            loss_actor = -torch.minimum(ratio*advantages[index],ratio.clamp(1-clip,1+clip)*advantages[index]).mean()
            loss_value = (value-targets[index]).square().mean()
            loss = loss_actor + spec['value_loss']*loss_value - spec['entropy']*entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(),spec['gradient_norm'],error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                epoch_rows.append((float(loss_actor),float(loss_value),float(entropy.mean()),
                                   float((ratio-1-log_ratio).mean()),float((abs(ratio-1)>clip).float().mean()),float(grad)))
        epoch_metrics.extend(epoch_rows)
        if mean(r[3] for r in epoch_rows)>spec['target_kl']:
            break
    names = ('actor_loss','critic_loss','entropy','approx_kl','clip_fraction','gradient_norm')
    return {**dict(zip(names,np.mean(epoch_metrics,axis=0).tolist(),strict=True)), 'advantage_sd':norm,
            'updates':len(epoch_metrics),'nonzero_reward_fraction':mean(r[4]>1e-8 for r in all_data),
            'mean_transition_reward':mean(r[4] for r in all_data)}


def weights_digest(policy):
    return sha256(b''.join(t.detach().numpy().tobytes() for t in policy.state_dict().values())).hexdigest()


def validate_checkpoint(model, spec, draws, anchor, worker, writer, decisions):
    model.eval()
    objectives = {}
    cover = 0
    for draw in draws:
        _,result,_,wall = episode(model,generated(draw),65717,spec['validation_seconds'],None,worker,training=False)
        cost = result.objective_h
        if cost is not None:
            cover += 1
            objectives[draw.seed] = cost
        log(writer,dict(kind='validation',decisions=decisions,draw=asdict(draw),wall_s=wall,
                        best_h=cost,effort=result.effort))
    if anchor is None:
        anchor = objectives
    relative = mean(cost/anchor[key] for key,cost in objectives.items() if key in anchor) if (objectives.keys() & anchor.keys()) else float('inf')
    return (cover,-relative), anchor


def run(args):
    spec = json.loads(CONFIG.read_text(encoding='utf-8'))
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model = RoutePolicy(FIT[args.arm][0])
    gamma = FIT[args.arm][1]
    optimizer = torch.optim.AdamW(model.parameters(),lr=spec['learning_rate'])
    rng = torch.Generator().manual_seed(args.seed+53507)
    selection = Random(args.seed+9773)
    generated_order = list(registry(spec,'train'))
    selection.shuffle(generated_order)
    dev = list(registry(spec,'development'))[:spec['validation_count']]
    output = args.output
    output.mkdir(parents=True,exist_ok=True)
    logfile = output/'training.jsonl'
    initial_hash = weights_digest(model)
    first_actor = model.key.weight.detach().clone()
    decisions = 0
    count_episodes = 0
    measured = 0.
    validation_wall = 0.
    optimizer_wall = 0.
    next_validation = spec['validation_every_decisions']
    episodes = []
    batch_n = 0
    best = None
    anchor = None
    last_validation = 0
    cap = 18 if args.smoke else round(spec['fit_decisions']*(1.25 if args.extend else 1.))
    batch_size = 18 if args.smoke else spec['rollout_size']
    learning_hours = spec['allocation']['learning_worker_hours']
    if args.extend:
        learning_hours += spec['allocation']['additional_learning_worker_hours_if_justified']
    time_limit = 150 if args.smoke else learning_hours*3600/(len(FIT)*len(spec['fit_seeds']))
    worker = AssemblyWorker()
    started = perf_counter()
    if args.resume:
        last = torch.load(output/'resume.pt',weights_only=False)
        model.load_state_dict(last['model'])
        optimizer.load_state_dict(last['optimizer'])
        rng.set_state(last['random'])
        selection.setstate(last['selection'])
        (decisions,count_episodes,measured,validation_wall,optimizer_wall,next_validation,last_validation,best,anchor,initial_hash,first_actor) = last['progress']
    try:
        with logfile.open('a' if args.resume else 'x',encoding='utf-8',newline='\n') as writer:
            if not args.resume:
                log(writer,dict(kind='initial',arm=args.arm,fit_seed=args.seed,parameter_sha256=initial_hash))
            while decisions<cap and measured+validation_wall+optimizer_wall<time_limit:
                draw = generated_order[count_episodes%len(generated_order)]
                budget = 8 if args.smoke else selection.choice(spec['training_budgets_s'])
                model.eval()
                records,result,session,wall = episode(model,generated(draw),selection.randrange(1,2**31),budget,rng,worker,training=True)
                measured += wall
                count_episodes += 1
                decisions += len(records)
                batch_n += len(records)
                episodes.append(records)
                log(writer,dict(kind='episode',episode=count_episodes,draw=asdict(draw),budget_s=budget,wall_s=wall,
                                decisions=len(records),first_h=session.first_cost,best_h=result.objective_h,
                                return_pct=sum(r[4] for r in records),effort=result.effort,
                                generations=session.search.attempts,actions=session.selection_trace))
                if batch_n and (batch_n>=batch_size or decisions>=cap or measured+validation_wall+optimizer_wall>=time_limit):
                    began = perf_counter()
                    metrics = update(model,optimizer,episodes,spec,gamma,rng)
                    optimizer_wall += perf_counter()-began
                    log(writer,dict(kind='ppo',decisions=decisions,batch=batch_n,**metrics))
                    episodes.clear()
                    batch_n = 0
                    if not args.smoke and (decisions>=next_validation or decisions>=cap):
                        began = perf_counter()
                        score,anchor = validate_checkpoint(model,spec,dev,anchor,worker,writer,decisions)
                        validation_wall += perf_counter()-began
                        last_validation = decisions
                        next_validation += spec['validation_every_decisions']
                        log(writer,dict(kind='checkpoint',decisions=decisions,coverage=score[0],score=score[1] if np.isfinite(score[1]) else None,
                                        parameter_sha256=weights_digest(model)))
                        if best is None or score>best:
                            best = score
                            torch.save(dict(arm=args.arm,seed=args.seed,decisions=decisions,model=model.state_dict()),output/'selected.pt')
                    if not args.smoke:
                        temporary = output/'resume.tmp'
                        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),random=rng.get_state(),selection=selection.getstate(),
                                        progress=(decisions,count_episodes,measured,validation_wall,optimizer_wall,next_validation,last_validation,
                                                  best,anchor,initial_hash,first_actor)),temporary)
                        temporary.replace(output/'resume.pt')
            actor_shift = float(torch.linalg.vector_norm(model.key.weight.detach()-first_actor))
            if args.smoke:
                torch.save(dict(arm=args.arm,seed=args.seed,decisions=decisions,model=model.state_dict()),output/'selected.pt')
            log(writer,dict(kind='finished',arm=args.arm,fit_seed=args.seed,episodes=count_episodes,
                            decisions=decisions,last_validation=last_validation,measured_environment_s=measured,validation_s=validation_wall,
                            optimizer_s=optimizer_wall,controller_wall_s=perf_counter()-started,
                            parameter_sha256=weights_digest(model),initial_parameter_sha256=initial_hash,actor_key_change_l2=actor_shift))
            if not actor_shift or (args.smoke and (not metrics['nonzero_reward_fraction'] or decisions<cap)):
                raise RuntimeError('PPO did not demonstrate actual on-policy learning in this smoke run')
    finally:
        worker.close()


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--arm',choices=FIT)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--extend',action='store_true')
    parser.add_argument('--all-fits',action='store_true')
    args = parser.parse_args()
    if args.extend and not args.resume:
        parser.error('--extend requires --resume')
    if args.all_fits:
        spec = json.loads(CONFIG.read_text(encoding='utf-8'))
        with ProcessPoolExecutor(spec['allocation']['initial_fit_workers']) as executor:
            jobs = {}
            for arm in FIT:
                for seed in spec['fit_seeds']:
                    task = Namespace(arm=arm,seed=seed,output=args.output/f'{arm}-{seed}',
                                     smoke=False,resume=args.resume,extend=args.extend)
                    jobs[executor.submit(run,task)] = (arm,seed)
            failed = []
            for future in as_completed(jobs):
                try:
                    future.result()
                except Exception as error:
                    failed.append((jobs[future],repr(error)))
                    print(f'Fit error: {jobs[future]} {error!r}',flush=True)
            if failed:
                raise RuntimeError(str(failed))
    else:
        if args.arm is None or args.seed is None:
            parser.error('Choose --all-fits or supply --arm and --seed')
        run(args)
