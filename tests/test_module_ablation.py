"""Check the actual module and supervision removals before running ablations."""
import unittest
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from cottoncross.models import FiberModel,count_parameters
from cottoncross.losses import supervised_loss,TARGET_CHANNELS

torch.set_num_threads(2)


class ModuleAblation(unittest.TestCase):
    def test_removed_modules_and_losses_have_finite_backward(self):
        for context,rejection in [(True,True),(False,True),(True,False)]:
            model=FiberModel('bcfxnet',base=8,depth=3,use_context=context,use_rejection=rejection)
            target=torch.zeros(1,TARGET_CHANNELS,64,64)
            target[:,0:2,25:35,:]=1
            z,aux=model(torch.randn(1,3,64,64),want_aux=True)
            loss,parts=supervised_loss(z,target,aux=aux)
            self.assertEqual('context' in aux,context)
            self.assertEqual('context' in parts,context)
            self.assertEqual('reject' in aux,rejection)
            self.assertEqual('rejection' in parts,rejection)
            self.assertEqual('hard_negative' in parts,rejection)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(torch.isfinite(model.head.weight.grad).all())

    def test_full_model_compatibility_and_parameter_counts(self):
        for context,rejection,expected in [(True,True,4965920),(False,True,4672459),(True,False,4965895)]:
            model=FiberModel('bcfxnet',use_context=context,use_rejection=rejection)
            self.assertEqual(count_parameters(model),expected)
            if context and rejection:
                model.load_state_dict(FiberModel('bcfxnet').state_dict(),strict=True)

    def test_independent_loader_generator_survives_architecture_rng_consumption(self):
        orders=[]
        for consumed in (1,10000):
            torch.manual_seed(42);torch.randn(consumed)
            loader=DataLoader(TensorDataset(torch.arange(32)),batch_size=8,shuffle=True,
                              generator=torch.Generator().manual_seed(42))
            orders.append(torch.cat([batch[0] for batch in loader]).numpy())
        np.testing.assert_array_equal(*orders)


if __name__=='__main__':unittest.main()
