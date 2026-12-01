"""CPU regression: transport slab reuse must not overwrite skipped layers."""
import torch
from spatial_sd3 import LayerState, PackedBatchState, SpatialCoordinator


class Completed:
    def wait(self):
        pass


def test_sparse_cache_survives_slab_reuse():
    coordinator = SpatialCoordinator.__new__(SpatialCoordinator)
    coordinator.layers = {
        layer: LayerState(buffers=[torch.zeros(3), torch.zeros(3)])
        for layer in range(4)
    }
    slabs = [torch.arange(12).reshape(4, 3).float() + 100 * rank for rank in range(2)]
    coordinator.packed_batches = {
        0: PackedBatchState((0, 1, 2, 3), slabs, torch.empty(0), Completed())
    }
    coordinator._complete_packed_batch(0)
    expected = [buf.clone() for buf in coordinator.layers[1].buffers]
    pointers = [buf.data_ptr() for buf in coordinator.layers[1].buffers]
    for rank, slab in enumerate(slabs):
        slab.fill_(1000 + rank)
    coordinator.packed_batches[0] = PackedBatchState(
        (0, 2), [x[:2] for x in slabs], torch.empty(0), Completed()
    )
    coordinator._complete_packed_batch(0)
    for rank in range(2):
        assert torch.equal(coordinator.layers[1].buffers[rank], expected[rank])
        assert coordinator.layers[1].buffers[rank].data_ptr() == pointers[rank]
        assert torch.all(coordinator.layers[2].buffers[rank] == 1000 + rank)
        assert coordinator.layers[2].buffers[rank].data_ptr() != slabs[rank].data_ptr()


if __name__ == '__main__':
    test_sparse_cache_survives_slab_reuse()
    print('CACHE_OWNERSHIP_PASS')
