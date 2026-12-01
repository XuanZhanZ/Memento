import importlib.util,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'models/sd3'))
try:
    import torch
except ImportError:
    torch=None

@unittest.skipIf(torch is None,'Optional CPU PyTorch dependency not installed')
class SD3BetaTests(unittest.TestCase):
    def test_data_loss_updates_beta_but_not_diagonal(self):
        from beta_core import BetaTable
        b=BetaTable(20,24,2,0,device='cpu')
        before=b.values().detach().clone()
        opt=torch.optim.Adam(b.parameters(),lr=.01)
        g=b.value(1,0,1)
        fresh,old,target=torch.tensor([2.,3.]),torch.tensor([.5,.4]),torch.tensor([1.8,2.9])
        loss=((g*fresh+(1-g)*old-target)**2).mean()
        loss.backward()
        self.assertGreater(b.logits.grad[1,0,1].abs(),0)
        self.assertEqual(float(b.logits.grad[1,0,0]),0)
        opt.step()
        self.assertFalse(torch.equal(before,b.values()))
        self.assertTrue((b.values()[0]==1).all())
        self.assertTrue((b.values()[:,:,0]==1).all())
if __name__=='__main__':unittest.main()
