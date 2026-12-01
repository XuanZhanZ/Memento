"""CPU checks for OTIL refresh scheduling and cache updates."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'models/sd3'))
from memento_runtime import otil_full_refresh

try:
    import torch
except ImportError:
    torch = None


class RefreshTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(
            [t for t in range(20) if otil_full_refresh(t,20,3,4,True)],
            [0,1,2,4,8,12,16,19],
        )
        self.assertEqual(
            [t for t in range(20) if otil_full_refresh(t,20,5,0)],
            [0,1,2,3,4],
        )


@unittest.skipIf(torch is None,'Optional CPU PyTorch dependency not installed')
class TransportTests(unittest.TestCase):
    def test_sd3_partial_and_periodic_full_refresh(self):
        from otil_spatial_sd3 import SpatialCoordinator
        for world in (4,8):
            spatial=world//2
            with patch('torch.distributed.new_group', return_value=object()):
                c=SpatialCoordinator(world,0,3,fraction=.25,prefix=1,refresh=2,tile_size=4)
            n=4096//spatial

            def gather(buffers, payload, **kw):
                for peer,out in enumerate(buffers):
                    out.copy_(payload if payload.dtype==torch.long else payload+peer*10)

            old=torch.arange(n*2,dtype=torch.float32).reshape(1,n,1,2)+1
            current=old*2+3
            latest=current+7
            with patch('torch.distributed.all_gather',side_effect=gather):
                c.reset_sample()
                for layer in (0,1):
                    c.exchange(layer,old)
                c.step=1
                for layer in (0,1):
                    output=c.exchange(layer,current)
                    ids=c._otil_local_indices
                    self.assertEqual(ids.numel(),n//4)
                    self.assertTrue(torch.equal(output[:,:n],current))
                    for peer in range(1,spatial):
                        want=old+peer*10
                        want.index_copy_(1,ids,current.index_select(1,ids)+peer*10)
                        self.assertTrue(torch.equal(output[:,peer*n:(peer+1)*n],want))
                self.assertEqual(c.otil_index_calls,1)
                self.assertEqual(c.calls,5)
                self.assertTrue(c._context_needs_sync)
                c.step=2
                for layer in (0,1):
                    output=c.exchange(layer,latest)
                    for peer in range(spatial):
                        self.assertTrue(torch.equal(output[:,peer*n:(peer+1)*n],latest+peer*10))
                self.assertFalse(c._context_needs_sync)
                self.assertEqual(c.calls,7)
                c.reset_sample()
                self.assertEqual(c.otil_index_calls,0)
                self.assertIsNone(c._otil_available)

    def test_unet_tile_polling(self):
        for model in ('sdxl','svd'):
            backend=ROOT/'models'/model/'infer'
            with patch.object(sys,'path',[str(backend),*sys.path]):
                spec=importlib.util.spec_from_file_location(f'{model}_otil',backend/'otil_transport.py')
                module=importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            cfg=SimpleNamespace(tile_size=2,fraction=.25)
            codec=module.TileCodec((1,1,4,4),'conv2d',cfg,'cpu')
            current=torch.arange(16,dtype=torch.float32).reshape(1,1,4,4)+1
            previous=torch.zeros_like(current)
            dest=previous.clone()
            ids=[]
            for _ in range(4):
                selected=codec.select(current,previous)
                ids.extend(selected.tolist())
                codec.scatter(dest,codec.tiles(current,selected).flatten(),selected)
            self.assertEqual(len(set(ids)),4)
            self.assertTrue(torch.equal(dest,current))
            codec.reset()
            self.assertEqual(codec.remaining,4)


if __name__=='__main__':
    unittest.main()
