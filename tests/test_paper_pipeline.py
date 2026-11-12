"""Regression checks for configuration separation, FiberCount and pairing labels."""
import importlib.util
import json
from pathlib import Path
import unittest
import numpy as np
import torch

from cottoncross.config_c.inference import load_model as load_c, predict as predict_c
from cottoncross.config_c.models import FiberModel, activate
from cottoncross.config_c.losses import supervised_loss, TARGET_CHANNELS
from cottoncross.counting.api import analyse, calibration_for_image, load_ensemble
from cottoncross.graph_metrics import pair_accuracy
from cottoncross.labels import instance_lookup
from cottoncross.predict import load_model as load_s

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class PaperPipeline(unittest.TestCase):
    @unittest.skipUnless((ROOT/'runs/config_c/bcfxnet_s42/best.pt').exists(), 'Needs published configuration-C weights')
    def test_nine_counting_checkpoints_and_tiled_prediction(self):
        for arch in ('bcfxnet','resunet','cfxnet'):
            for seed in (42,43,44):
                model, device = load_c(ROOT/f'runs/config_c/{arch}_s{seed}/best.pt', 'cpu')
                self.assertEqual(model(torch.zeros(1,3,64,64)).shape,(1,19,64,64))
            result = predict_c(np.full((61,79),127,np.uint8),model,device,tile=64,stride=48,amp=False)
            self.assertEqual(result['endpoint'].shape,(61,79))
            self.assertEqual(result['embed'].shape,(8,61,79))
            np.testing.assert_allclose(result['multiplicity'].sum(0),1,atol=2e-6)
            self.assertTrue(all(np.isfinite(v).all() for v in result.values()))

    @unittest.skipUnless((ROOT/'runs/config_c/bcfxnet_s42/best.pt').exists(), 'Needs both configurations of weights')
    def test_configuration_mismatch_is_explicit(self):
        with self.assertRaisesRegex(ValueError,'configuration S'):
            load_s(ROOT/'runs/config_c/bcfxnet_s42/best.pt','cpu')
        with self.assertRaisesRegex(ValueError,'configuration C'):
            load_c(ROOT/'runs/bcfxnet_s42/best.pt','cpu')

    def test_counting_training_has_finite_gradients(self):
        model = FiberModel('bcfxnet',base=8,depth=3)
        target = torch.zeros(1,TARGET_CHANNELS,64,64)
        target[:,0:2,28:35,:] = 1
        target[:,8:9,28:35,:] = 1
        z, aux = model(torch.randn(1,3,64,64),want_aux=True)
        loss, _ = supervised_loss(z,target,aux=aux)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.head.weight.grad).all())
        self.assertEqual(activate(z)['endpoint'].shape,(1,1,64,64))

    def test_archived_counting_posteriors_and_excluded_batches(self):
        spec = importlib.util.spec_from_file_location('count_audit', ROOT/'scripts/08_verify_counting.py')
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        report = module.verify()
        self.assertEqual([s['correct'] for s in report['scores'].values()],[61,56,54])
        self.assertTrue(all(s['maximum_posterior_error'] < 1e-12 for s in report['scores'].values()))

    def test_missing_evidence_and_uncertainty_decomposition(self):
        models, _ = load_ensemble(ROOT/'results/counting/models/bcfxnet/nested_acq_A.json','bcfxnet')
        ev = [dict(length=0,mlength=0,junctions=0,rulers=[]) for _ in range(3)]
        missing = analyse(ev,models)
        self.assertIsNone(missing['count']); self.assertTrue(missing['review'])
        ev = [dict(length=3000+i*50,mlength=3500,junctions=8,rulers=[]) for i in range(3)]
        result = analyse(ev,models,tau=1)
        p = np.array(result['posterior']); counts=np.arange(1,16)
        direct = float((p*(counts-p@counts)**2).sum())
        self.assertAlmostEqual(direct,result['predictive_variance'],places=10)
        self.assertTrue(result['review'])
        self.assertGreaterEqual(sum(p[k-1] for k in result['set90']),.9-1e-9)
        with self.assertRaises(ValueError): analyse(ev,models,tau=1.1)
        ev[0]['length']=4000
        with self.assertRaises(ValueError): analyse(ev,models)

    def test_registered_photos_select_omitted_batch(self):
        directory=ROOT/'results/counting/models/bcfxnet'
        self.assertEqual(calibration_for_image(directory,dict(registered=True,group='acq_A')).name,'nested_acq_A.json')
        self.assertEqual(calibration_for_image(directory,dict(registered=False)).name,'deployment_all64.json')
        with self.assertRaises(FileNotFoundError):
            calibration_for_image(directory,dict(registered=True,group='missing'))

    def test_pairing_neighbourhood_never_wraps(self):
        labels=np.zeros((12,13),np.int32); labels[0,0]=7
        bounded=instance_lookup(labels)
        self.assertEqual(bounded[-1,-1],0)
        self.assertEqual(bounded[1,1],7)
        self.assertEqual(instance_lookup(labels,legacy_wrap=True)[-1,-1],7)
        rng=np.random.default_rng(4); labels=rng.integers(0,4,(15,16),dtype=np.int32)
        np.testing.assert_array_equal(instance_lookup(labels)[2:-2,2:-2],
                                      instance_lookup(labels,legacy_wrap=True)[2:-2,2:-2])

    def test_unlabelled_accepted_pairs_are_reported(self):
        labels=np.zeros((20,20),np.int32);labels[5,5]=1
        graph={'joints':[dict(ports=[{'point_yx':[5,5]},{'point_yx':[15,15]}],
                              accepted_pairs=[(0,1)],solution={'ambiguous':False})]}
        score=pair_accuracy(graph,labels)
        self.assertEqual(score['accepted_pairs'],1)
        self.assertEqual(score['unscored_pairs'],1)
        self.assertEqual(score['committed_pairs'],0)


if __name__=='__main__': unittest.main()
