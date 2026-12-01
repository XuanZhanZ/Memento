"""Bind each one-GPU host to eight distinct physical cores near its GPU."""
import os
from pathlib import Path
import subprocess


def expand(value):
    result = set()
    for item in value.strip().split(','):
        ends = [int(v) for v in item.split('-')]
        result.update(range(ends[0], ends[-1]+1))
    return result


def bind_local_physical_cores(count):
    result = subprocess.run(['timeout', '-k', '2', '8', 'nvidia-smi',
                             '--query-gpu=pci.bus_id', '--format=csv,noheader'],
                            text=True, capture_output=True, timeout=12)
    result.check_returncode()
    bus = result.stdout.strip().lower()
    bus = '0000:' + bus.split(':', 1)[1]
    node = int((Path('/sys/bus/pci/devices')/bus/'numa_node').read_text())
    allowed = set(os.sched_getaffinity(0))
    candidates = allowed
    if node >= 0:
        candidates &= expand((Path('/sys/devices/system/node')/f'node{node}'/'cpulist').read_text())
    physical = {}
    for cpu in sorted(candidates):
        topo = Path('/sys/devices/system/cpu')/f'cpu{cpu}'/'topology'
        key = (int((topo/'physical_package_id').read_text()), int((topo/'core_id').read_text()))
        physical.setdefault(key, cpu)
    selected = list(physical.values())[:count]
    if len(selected) != count:
        raise RuntimeError('Insufficient distinct local physical cores')
    os.sched_setaffinity(0, selected)
    if set(os.sched_getaffinity(0)) != set(selected):
        raise RuntimeError('Affinity did not apply')
    return dict(gpu_pci=bus, gpu_numa_node=node, selected_cpus=selected,
                distinct_physical_cores=count, gpu_locality_known=node >= 0)
