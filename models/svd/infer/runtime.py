"""Pinned upstream verification and dtype-separated communication managers."""
import hashlib
import json
from pathlib import Path
import shutil


def prepare_runtime(base, target):
    provenance = json.loads((base/'upstream.json').read_text())
    for name, digest in provenance['files'].items():
        assert hashlib.sha256((base/'vendor'/name).read_bytes()).hexdigest() == digest, name
    shutil.copytree(base/'vendor/distrifuser', target/'distrifuser')
    p = target/'distrifuser/utils.py'
    source = p.read_text()
    old = 'device = torch.device(f"cuda:{rank}")'
    assert source.count(old) == 1
    p.write_text(source.replace(old, 'device = torch.device("cuda:0")'))
    return provenance


def typed_manager_class(Base):
    class Handles:
        def __init__(self, owner):
            self.owner = owner
        def __len__(self):
            return len(self.owner.mapping)
        def __getitem__(self, idx):
            manager, inner = self.owner.mapping[idx]
            return manager.handles[inner]
        def __setitem__(self, idx, value):
            manager, inner = self.owner.mapping[idx]
            manager.handles[inner] = value

    class TypedManager:
        def __init__(self, cfg):
            self.cfg, self.managers, self.mapping = cfg, {}, []
            self.buffer_list, self.handles, self.numel = None, None, 0
        def register_tensor(self, shape, torch_dtype, layer_type=None):
            if torch_dtype not in self.managers:
                self.managers[torch_dtype] = Base(self.cfg)
            m = self.managers[torch_dtype]
            inner = m.register_tensor(shape, torch_dtype, layer_type)
            self.mapping.append((m, inner))
            self.numel = sum(q.numel for q in self.managers.values())
            return len(self.mapping)-1
        def create_buffer(self):
            for m in self.managers.values():m.create_buffer()
            self.buffer_list, self.handles = True, Handles(self)
        def get_buffer_list(self, idx):
            m, inner = self.mapping[idx]
            return m.get_buffer_list(inner)
        def enqueue(self, idx, tensor):
            m, inner = self.mapping[idx]
            m.enqueue(inner, tensor)
        def flush_tail(self):
            for m in self.managers.values():
                if getattr(m, 'queued', None) or getattr(m, 'segments', None):m.communicate()
        def clear(self):
            for m in self.managers.values():m.clear()
        def reset_polling(self):
            for m in self.managers.values():
                if hasattr(m, 'reset_polling'):m.reset_polling()
        def reset_stats(self):
            for m in self.managers.values():
                if hasattr(m, 'reset_stats'):m.reset_stats()
        def stats(self):
            return {str(dtype):m.stats.copy() for dtype,m in self.managers.items() if hasattr(m,'stats')}
    return TypedManager
