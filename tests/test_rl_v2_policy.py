from unittest import TestCase, skipUnless
from importlib.util import find_spec

import numpy as np


@skipUnless(find_spec('torch'), 'Install the rl extra to run the V2 policy tests')
class PolicyTests(TestCase):
    def test_joint_probability_replay_mask_padding_and_permutation(self):
        import torch
        from rf_nco.rl_v2.features import CONTEXT, EDGE_WIDTH, ROW_WIDTH, Menu
        from rf_nco.rl_v2.policy import EjectionActorCritic, pack_menus

        torch.manual_seed(42)
        generator = torch.Generator().manual_seed(19)
        rng = np.random.default_rng(41)
        f = lambda shape: rng.standard_normal(shape).astype(np.float32)
        menu = Menu(f((3, ROW_WIDTH)), f((3, 3, EDGE_WIDTH)), f((CONTEXT,)),
                    np.array([0, 2, 2]), np.array([[1, 0, 0], [1, 0, 1], [1, 1, 0]], dtype=bool),
                    ('continue', 'chain1', 'chain2'))
        forced = Menu(menu.rows[:1], menu.edges[:1, :1], menu.context, np.array([5]),
                      np.array([[True, False, False]]), (None,))
        model = EjectionActorCritic()
        batch = pack_menus((menu, forced))
        action, joint, entropy, value = model(batch, generator=generator)
        replay_action, replay_joint, *_ = model(batch, actions=action)
        torch.testing.assert_close(action, replay_action)
        torch.testing.assert_close(joint, replay_joint)
        self.assertEqual(action[1].tolist(), [5, 0, 0])
        self.assertEqual(joint[1].item(), 0.)
        self.assertEqual(entropy[1].item(), 0.)
        perm = np.asarray([2, 0, 1])
        permuted = Menu(menu.rows[perm], menu.edges[perm][:, perm], menu.context,
                        menu.operators[perm], menu.efforts[perm], tuple(menu.targets[j] for j in perm))
        chosen = action[0:1].clone()
        chosen[0, 1] = int(np.flatnonzero(perm == chosen[0, 1].item())[0])
        _, changed_joint, _, changed_value = model(pack_menus((permuted,)), actions=chosen)
        torch.testing.assert_close(joint[0], changed_joint[0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(value[0], changed_value[0], atol=1e-6, rtol=1e-6)
        invalid = action.clone()
        invalid[1, 2] = 1
        with self.assertRaises(ValueError):
            model(batch, actions=invalid)

    @skipUnless(find_spec('scipy'), 'Install the optimization extra for the native RL environment')
    def test_native_environment_reward_and_real_ppo_update(self):
        from math import fsum
        from pathlib import Path
        from unittest import mock

        import torch
        from experiments.rl_v2_train import model_digest, ppo
        from rf_nco.data import parse_montoya
        from rf_nco.rl_v2.environment import learned_selector, run_episode
        from rf_nco.rl_v2.policy import EjectionActorCritic

        torch.set_num_threads(1)
        torch.manual_seed(49)
        rng = torch.Generator().manual_seed(113)
        source = Path(__file__).resolve().parents[1] / 'dataset/montoya-et-al-2017/tc0c10s3cf1.xml'
        instance = parse_montoya(source)
        actor = EjectionActorCritic()
        settings = {'gae_lambda': .95, 'minibatch_transitions': 8, 'clip': .2, 'epochs': 2,
                    'gradient_norm': .5, 'target_kl': .02, 'value_weight': .5, 'entropy': .005}
        with mock.patch('rf_nco.rl_v2.environment.InterventionWorker.start'), \
             mock.patch('rf_nco.rl_v2.environment.InterventionWorker.solve', return_value=None):
            episode = run_episode(instance, 719, (1.6,), learned_selector(actor, rng),
                                  collect=True, allow_dual=False)
        self.assertGreater(len(episode.trace), 0)
        expected = 100 * (episode.initial_h - episode.result.objective_h) / episode.initial_h
        self.assertAlmostEqual(fsum(t.reward for t in episode.trace), expected, places=8)
        digest = model_digest(actor, actor=True)
        report = ppo(actor, torch.optim.AdamW(actor.parameters(), lr=.0003), [episode.trace], settings,
                     gamma=1., rng=rng)
        self.assertGreater(report['gradient_steps'], 0)
        self.assertLess(report['replay_max_logp_error'], 3e-5)
        self.assertNotEqual(digest, model_digest(actor, actor=True))

    def test_checkpoint_restores_optimizer_and_both_rng_streams(self):
        from pathlib import Path
        from random import Random
        from tempfile import TemporaryDirectory

        import torch
        from experiments.rl_v2_train import model_digest, save_checkpoint
        from rf_nco.rl_v2.policy import EjectionActorCritic

        torch.set_num_threads(1)
        model = EjectionActorCritic()
        optim = torch.optim.AdamW(model.parameters())
        sums = sum(weight.square().mean() for weight in model.parameters())
        sums.backward()
        optim.step()
        source, generator = Random(91), torch.Generator().manual_seed(99)
        with TemporaryDirectory() as temp:
            path = save_checkpoint(Path(temp), {'episodes': 2}, model, optim, source, generator)
            saved = torch.load(path, weights_only=True)
        restored = EjectionActorCritic()
        restored.load_state_dict(saved['model'])
        resumed_optimizer = torch.optim.AdamW(restored.parameters())
        resumed_optimizer.load_state_dict(saved['optimizer'])
        python_rng = Random()
        python_rng.setstate(saved['python_rng'])
        torch_rng = torch.Generator()
        torch_rng.set_state(saved['torch_rng'])
        self.assertEqual(saved['metadata']['episodes'], 2)
        self.assertEqual(model_digest(model), model_digest(restored))
        self.assertEqual(len(optim.state), len(resumed_optimizer.state))
        self.assertEqual(source.random(), python_rng.random())
        torch.testing.assert_close(torch.rand(4, generator=generator), torch.rand(4, generator=torch_rng))
