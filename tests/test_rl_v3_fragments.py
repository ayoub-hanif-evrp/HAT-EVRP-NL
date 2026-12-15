from importlib.util import find_spec
from unittest import TestCase, skipUnless


@skipUnless(find_spec('torch'), 'Install the research extra for the fragment policy')
class FragmentPolicyTests(TestCase):
    def test_sequential_decisions_replay_and_probability_mass(self):
        import torch
        from experiments.rl_v3_fit import Policy

        torch.manual_seed(19)
        model = Policy()
        x = torch.randn(1,3,13)
        destinations = torch.tensor([[[0,0,1],[0,1,2],[1,3,0]]])
        probabilities = []
        for k, path in enumerate(destinations[0]):
            action = torch.tensor([[1,*path.tolist()]])
            pick, _, logp, _ = model(x,destinations,actions=action)
            self.assertEqual(int(pick),k+1)
            probabilities.append(logp.sum().exp())
        stop = torch.tensor([[0,0,0,1]])
        pick, _, logp, _ = model(x,destinations,actions=stop)
        self.assertEqual(int(pick),0)
        self.assertEqual(logp[:,1:].abs().sum().item(),0.)
        torch.testing.assert_close(sum(probabilities)+logp.sum().exp(),torch.tensor(1.))
