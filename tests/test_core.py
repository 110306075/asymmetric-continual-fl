import copy
import unittest
import torch
from torch import nn
from continual_fl import Coordinator, assess_personalization
from continual_fl.aggregation import fedavg
from continual_fl.personalization import (parameter_aliases, apply_private,
    cpu_state, mix_private_after_aggregation, resolve_groups)


class CoreTests(unittest.TestCase):
    def test_aggregation(self):
        out = fedavg([{'w': torch.tensor([1.])}, {'w': torch.tensor([5.])}], [3,1], ['w'])
        self.assertEqual(out['w'].item(), 2.)

    def test_mixing_endpoints(self):
        g = {'a':torch.tensor([1.]), 'b':torch.tensor([2.])}
        p = {'a':torch.tensor([3.]), 'b':torch.tensor([4.])}
        out = mix_private_after_aggregation(g,p,{'S':['a'],'H':['b']},{'S':0.,'H':1.})
        self.assertTrue(torch.equal(out['a'],g['a']))
        self.assertTrue(torch.equal(out['b'],p['b']))

    def test_aliases(self):
        m = nn.Sequential(nn.Linear(2,2), nn.Linear(2,2), nn.Linear(2,1))
        m.add_module('alias', m[0])
        groups = resolve_groups(m, r'^0\.', r'^2\.')
        aliases = parameter_aliases(m)
        g = cpu_state(m)
        p = {k: g[k]+1 for keys in groups.values() for k in keys}
        full = apply_private(g,p,groups,aliases)
        self.assertTrue(torch.equal(full['0.weight'],full['alias.weight']))
        self.assertTrue(torch.equal(full['1.weight'],g['1.weight']))

    def test_selection(self):
        g = {'a':.5,'b':.5,'c':.5}
        self.assertEqual(assess_personalization(g, {'c':.625,'b':.625,'a':.625}, min_improvement=.01,confidence=.95).predictor,'personal')
        self.assertEqual(assess_personalization(g, {k:.625 for k in g}, min_improvement=.125,confidence=.95).predictor,'global')
        self.assertEqual(assess_personalization(g, {'a':.95,'b':.1,'c':.95}, min_improvement=.01,confidence=.95).predictor,'global')
        self.assertEqual(assess_personalization({'a':.5},{'a':.9},min_improvement=.01,confidence=.95).predictor,'global')
        with self.assertRaises(ValueError):
            assess_personalization(g,{'a':.8},min_improvement=.01,confidence=.95)

    def test_round_and_new_client(self):
        torch.manual_seed(4)
        m = nn.Sequential(nn.Linear(2,3), nn.Linear(3,3), nn.Linear(3,1))
        co = Coordinator(m, copy.deepcopy(m), device='cpu', shallow_regex=r'^0\.', head_regex=r'^2\.')
        co.register_client('a',alpha_init=.5)
        co.register_client('b',alpha_init=.5)
        x=torch.tensor([[1.,2.],[3.,4.]])
        loaders={'a':[(x,torch.ones(2,1))],'b':[(x,torch.zeros(2,1))]}
        result=co.run_round(loaders,{'a':2,'b':2},loss_fn=nn.MSELoss(),lr=.01,n_iters=2,weight_decay=0.,alpha_lr=.1,alpha_reg=0.,alpha_mode='learned',grad_norm='none',max_alpha_step=.02)
        self.assertEqual(co.round,1)
        self.assertEqual(result['a']['steps'],2)
        personal=co.predictor_state('a','personal')
        self.assertTrue(torch.equal(personal['1.weight'],co.global_state['1.weight']))
        self.assertFalse(co.personal_model[1].weight.requires_grad)
        co.register_client('new',alpha_init=.5)
        self.assertTrue(all(torch.equal(v,co.global_state[k]) for k,v in co.predictor_state('new','personal').items()))
        self.assertTrue(all(0 <= a <= 1 for s in co.clients.values() for a in s.alpha.values()))

    def test_newcomer_continuation_policy(self):
        torch.manual_seed(5)
        m = nn.Sequential(nn.Linear(2,3), nn.Linear(3,3), nn.Linear(3,1))
        co = Coordinator(m, copy.deepcopy(m), device='cpu',
                         shallow_regex=r'^0\.', head_regex=r'^2\.')
        for name in ('accept', 'reject'):
            co.register_client(name, alpha_init=.5, assess_on_arrival=True)
        x = torch.tensor([[1.,2.],[3.,4.]])
        loaders = {name: [(x, torch.ones(2,1))] for name in co.clients}
        counts = {name: 2 for name in co.clients}
        options = dict(loss_fn=nn.MSELoss(), lr=.01, n_iters=2,
                       weight_decay=0., alpha_lr=.1, alpha_reg=0.,
                       alpha_mode='learned', grad_norm='none', max_alpha_step=.02)
        g = {'a':.5,'b':.5,'c':.5}
        with self.assertRaises(ValueError):
            co.select_personalization('accept', g, g, min_improvement=.01, confidence=.95)
        co.run_round(loaders, counts, **options)
        with self.assertRaises(ValueError):
            co.run_round(loaders, counts, **options)
        self.assertEqual(co.select_personalization('accept', g, {k:.7 for k in g},
                         min_improvement=.01, confidence=.95).predictor, 'personal')
        self.assertEqual(co.select_personalization('reject', g, {'a':.95,'b':.1,'c':.95},
                         min_improvement=.01, confidence=.95).predictor, 'global')
        calls = []
        hook = co.personal_model.register_forward_hook(lambda *args: calls.append(1))
        result = co.run_round(loaders, counts, **options)
        hook.remove()
        self.assertEqual(len(calls), 2)  # only accepted client uses private path
        self.assertEqual(result['reject']['steps'], 2)
        self.assertIsNone(result['reject']['personal_loss'])
        self.assertEqual(co.clients['reject'].private, {})
        self.assertEqual(co.clients['reject'].alpha, {})
        self.assertTrue(all(torch.equal(v,co.global_state[k]) for k,v in co.predictor_state('reject').items()))
        with self.assertRaises(ValueError):
            co.predictor_state('reject', 'personal')
        self.assertTrue(co.clients['accept'].private)
        self.assertEqual(co.round, 2)

    def test_global_only_matches_dual_global_path(self):
        from continual_fl.client import train_client, train_global_client, _grad_scaler
        torch.manual_seed(9)
        m = nn.Sequential(nn.Linear(2,3), nn.Linear(3,3), nn.Linear(3,1))
        groups = resolve_groups(m, r'^0\.', r'^2\.')
        aliases = parameter_aliases(m)
        g = cpu_state(m)
        private = {k:g[k].clone() for keys in groups.values() for k in keys}
        alpha = {k:.5 for k in groups}
        data = [(torch.randn(2,2),torch.ones(2,1))]
        options = dict(loss_fn=nn.MSELoss(), amp=False, weight_decay=0.)
        dual = train_client(data,g,private,groups,aliases,alpha,'cpu',.01,2,
                            .1,0.,'learned','none',.02,copy.deepcopy(m),
                            copy.deepcopy(m),_grad_scaler(False),**options)
        single, loss, steps = train_global_client(data,g,aliases,'cpu',.01,2,
                            copy.deepcopy(m),_grad_scaler(False),**options)
        self.assertTrue(all(torch.equal(v, dual[0][k]) for k,v in single.items()))
        self.assertEqual(loss,dual[3])
        self.assertEqual(steps,dual[6])

if __name__ == '__main__':
    unittest.main()
