import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("The insertion-policy tests use the CPU learning dependency") from error

from experiments.brf_ni_fit import loss
from rf_nco.insertion_policy import InsertionPolicy, InsertionProblem, MODES, construct
from rf_nco.instance import Euclidean, Instance, Kind, Node
from rf_nco.reconstruct import search


class InsertionPolicyTests(unittest.TestCase):
    def test_unknown_action_does_not_change_the_training_loss(self):
        y=torch.tensor([[.8,.2,0.,0.]])
        proof=torch.tensor([[False,False,True,False]])
        a=torch.tensor([[.2,.4,-.5,-10.]])
        b=torch.tensor([[.2,.4,-.5,100.]])
        self.assertEqual(loss(a,y,proof,.2).item(),loss(b,y,proof,.2).item())

    def test_each_view_executes_the_same_constrained_insertion(self):
        torch.set_num_threads(1)
        i=Instance.from_points("policy-early",(Node(Kind.DEPOT,0,0),
            Node(Kind.CUSTOMER,1,0,1,window_h=(0,.25)),Node(Kind.CUSTOMER,5,0,1,window_h=(0,.9))),
            physics=Euclidean(10,1),battery_kwh=15,payload_kg=5,horizon_h=2,fleet_limit=1)
        conf={"model":{"width":16,"heads":4,"layers":1,"ff_width":32,"tokens":5},
              "actions":{"gaps_per_customer":5,"prediction_menu":16,"attempts_per_decision":4}}
        model=InsertionPolicy(conf["model"]).eval()
        for mode in MODES:
            outcome=construct(InsertionProblem(i,conf),model,mode,wall_s=1,initial=((2,),))
            self.assertEqual(outcome["status"],"FEASIBLE")
            self.assertEqual(outcome["orders"],[(1,2)])

        settings=dict(rank_temperature=.12,rank_exploration=8,construction_starts=2,reconstruction_trials=1,
                      reconstruction_fraction=.18,reconstruction_limit=10)
        optimized=search(InsertionProblem(i,conf),model,"bidirectional",wall_s=1,seed=123,settings=settings)
        self.assertEqual(optimized["status"],"FEASIBLE")
        self.assertTrue(any(trial["operation"]=="reconstruction" for trial in optimized["attempts"]))
        self.assertAlmostEqual(optimized["objective_h"],min(a["objective_h"] for a in optimized["attempts"]
                                                          if a["status"]=="FEASIBLE"))
