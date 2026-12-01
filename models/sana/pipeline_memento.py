"""Manual stage-output reuse; preserve every native PP/CFG/ring operation.

Cache is sample-local and patch-specific. Warmup is never counted as async
patch zero. This is approximate inference, not learned teacher/student beta.
"""
from collections import defaultdict

class MementoPipelineTransport:
    def __init__(self, group, *, mode, pp_rank, pp_world, cfg_rank, plan=None):
        self.group, self.mode = group, mode
        self.pp_rank, self.cfg_rank = pp_rank, cfg_rank
        self.reuse = {tuple(x) for x in (plan or {}).get('reuse', [])}
        self.counts = defaultdict(int)
        self.cache, self.shapes = {}, {}
        self.audit = defaultdict(int)
        self.transformer = None

    def install(self):
        # Deliberately retain native send, receive, prefetch, and ring ordering.
        return self

    def install_compute_skip(self, transformer):
        from xfuser.core.distributed import get_runtime_state
        self.transformer, self.original = transformer, transformer.forward
        def forward(hidden_states, *args, **kwargs):
            state = get_runtime_state()
            if self.mode == 'control' or not state.patch_mode:
                self.audit['native_or_sync_forward'] += 1
                return self.original(hidden_states, *args, **kwargs)
            patch = int(state.pipeline_patch_idx)
            self.counts[patch] += 1
            step = self.counts[patch]
            key = (self.cfg_rank, self.pp_rank, step, patch)
            self.audit['async_slots'] += 1
            if key in self.reuse:
                if patch not in self.cache:
                    raise RuntimeError('reuse before refresh: '+str(key))
                sample = self.cache[patch]
                assert tuple(hidden_states.shape) == self.shapes[patch]
                self.audit['stage_compute_skip'] += 1
                if kwargs.get('return_dict', True):
                    from diffusers.models.transformers.transformer_2d import Transformer2DModelOutput
                    return Transformer2DModelOutput(sample=sample)
                return (sample,)
            output = self.original(hidden_states, *args, **kwargs)
            sample = output.sample if hasattr(output, 'sample') else output[0]
            self.cache[patch] = sample.detach().clone().contiguous()
            self.shapes[patch] = tuple(hidden_states.shape)
            self.audit['stage_compute_refresh'] += 1
            return output
        transformer.forward = forward
        return self

    def finalize(self):
        assert not self.group.recv_tasks_queue and not self.group.receiving_tasks
        self.audit['cache_bytes'] = sum(x.numel()*x.element_size() for x in self.cache.values())
        assert not self.counts or len(set(self.counts.values())) == 1
        return {'records': [], 'audit': dict(self.audit)}

    def restore(self):
        self.transformer.forward = self.original
        self.cache.clear()

def build_plans(*args, **kwargs):
    raise RuntimeError('manual diagnostic only')
