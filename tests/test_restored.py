"""Check restored evidence, checkpoint compatibility and usable training/inference."""
import hashlib,importlib.util,json,unittest
from pathlib import Path
import numpy as np
import torch
from cottoncross.models import FiberModel,count_parameters,activate
from cottoncross.predict import load_model,classical,predict,postprocess
from cottoncross.losses import supervised_loss,TARGET_CHANNELS
from cottoncross.metrics import centerline_f1,cldice,overlap_scores
from cottoncross.artifacts import fresh_directory
ROOT=Path(__file__).resolve().parents[1]
torch.set_num_threads(2)

class RestoredVersion(unittest.TestCase):
    def test_all_original_weights_and_parameter_counts(self):
        expected={'bcfxnet':4965920,'resunet':4661970,'cfxnet':8578388}
        for arch,params in expected.items():
            for seed in (42,43,44):
                tag=f'{arch}_s{seed}'
                model,_=load_model(ROOT/'runs'/tag/'best.pt','cpu')
                self.assertEqual(count_parameters(model),params)
                self.assertEqual(model(torch.zeros(1,3,64,64)).shape,(1,18,64,64))
                state=torch.load(ROOT/'runs'/tag/'best.pt',map_location='cpu',weights_only=False)['teacher']
                h=hashlib.sha256()
                for key in sorted(state):
                    t=state[key].detach().cpu().contiguous()
                    h.update(key.encode());h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode())
                    h.update(t.float().numpy().tobytes() if t.dtype==torch.bfloat16 else t.numpy().tobytes())
                provenance=json.loads((ROOT/'results'/tag/'provenance.json').read_text())
                self.assertEqual(h.hexdigest(),provenance['weights_sha256'])

    def test_table_reproduces_all_archived_rows(self):
        spec=importlib.util.spec_from_file_location('report',ROOT/'scripts/04_report.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        rows,hashes=module.collect()
        self.assertEqual(len(rows),4);self.assertEqual(len(hashes),10)
        self.assertEqual([round(x,4) for x in rows[0]['mean']],[.9255,.9560,.9587])

    def test_backward_has_finite_gradients(self):
        model=FiberModel('bcfxnet',base=8,depth=3)
        x=torch.randn(1,3,64,64);target=torch.zeros(1,TARGET_CHANNELS,64,64)
        target[:,0:2,28:35,:]=1
        z,aux=model(x,want_aux=True);loss,_=supervised_loss(z,target,aux=aux)
        self.assertTrue(torch.isfinite(loss));loss.backward()
        self.assertTrue(torch.isfinite(model.head.weight.grad).all())

    def test_tiled_inference_and_classical(self):
        gray=np.zeros((70,90),dtype=np.uint8);gray[32:36,10:80]=220
        model,dev=load_model(ROOT/'runs/bcfxnet_s42/best.pt','cpu')
        result=predict(gray,model,dev,tile=64,stride=48,amp=False)
        self.assertEqual(result['mask'].shape,gray.shape)
        self.assertEqual(result['embed'].shape,(8,*gray.shape))
        self.assertTrue(all(np.isfinite(v).all() for v in result.values()))
        baseline,_=classical(gray);_,sk,graph=postprocess(baseline,gray)
        self.assertEqual(sk.shape,gray.shape);self.assertIn('fibers',graph)

    def test_evaluation_identity_and_distance_tolerance(self):
        a=np.zeros((32,32),bool);a[10,5:25]=1
        b=np.roll(a,2,axis=0)
        self.assertEqual(centerline_f1(a,b,2),1.0)
        self.assertEqual(overlap_scores(a,a)['dice'],1.0)
        self.assertEqual(cldice(a,a),1.0)

    def test_archived_output_cannot_be_overwritten(self):
        with self.assertRaises(FileExistsError):fresh_directory(ROOT/'runs/bcfxnet_s42')
        with self.assertRaises(ValueError):fresh_directory(ROOT/'data')

if __name__=='__main__':unittest.main()
