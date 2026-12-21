"""Small, deterministic gates used by the multi-core KernelBench harness."""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import time


class EnvironmentNoisyError(RuntimeError):
    pass


def _cpu_stat(cpus: set[int]) -> dict[int, tuple[int, int]]:
    result = {}
    try:
        lines = Path('/proc/stat').read_text().splitlines()
    except OSError:
        return result
    wanted = {f'cpu{cpu}' for cpu in cpus}
    for line in lines:
        fields = line.split()
        if not fields or fields[0] not in wanted or len(fields) < 5:
            continue
        values = [int(value) for value in fields[1:]]
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        result[int(fields[0][3:])] = (sum(values), idle)
    return result


def sample_cpu_idle(cpus: set[int], interval: float = 1.0) -> dict:
    """Sample idle fractions for selected CPUs over a bounded interval."""
    before = _cpu_stat(set(cpus))
    time.sleep(interval)
    after = _cpu_stat(set(cpus))
    idle = {}
    for cpu in sorted(cpus):
        first, second = before.get(cpu), after.get(cpu)
        if not first or not second or second[0] <= first[0]:
            continue
        idle[cpu] = max(0.0, min(1.0, (second[1] - first[1]) / (second[0] - first[0])))
    if not idle:
        raise EnvironmentNoisyError('unable to sample selected CPU idle counters')
    values = list(idle.values())
    return {'per_cpu': {str(k): v for k, v in idle.items()},
            'min_idle': min(values), 'mean_idle': sum(values) / len(values)}


def parse_numactl_hardware(text: str) -> dict[int, int]:
    """Return NUMA node free memory in MiB from ``numactl --hardware`` output."""
    free = {}
    for line in text.splitlines():
        match = re.search(r'node\s+(\d+)\s+free:\s+(\d+)\s+MB', line, re.I)
        if match:
            free[int(match.group(1))] = int(match.group(2))
    return free


def _meminfo_fields(text: str) -> dict[int, dict[str, int]]:
    fields = {}
    for line in text.splitlines():
        match = re.match(r'\s*Node\s+(\d+)\s+([^:]+):\s+(\d+)(?:\s+(kB|MB|GB))?', line, re.I)
        if not match:
            continue
        unit = (match[4] or 'kB').lower()
        multiplier = {'kb': 1, 'mb': 1024, 'gb': 1024 * 1024}[unit]
        fields.setdefault(int(match[1]), {})[match[2].strip()] = int(match[3]) * multiplier
    return fields


def parse_node_meminfo(text: str) -> dict[int, int]:
    """Return per-node available MiB, discounting dirty/writeback file pages."""
    result = {}
    for node, values in _meminfo_fields(text).items():
        free = values.get('MemFree', 0)
        if 'FilePages' in values:
            reclaimable = max(0, values['FilePages'] - values.get('Dirty', 0) - values.get('Writeback', 0))
        else:
            reclaimable = values.get('Inactive(file)', 0) + values.get('Active(file)', 0)
        result[node] = int((free + reclaimable) / 1024)
    return result


def node_memory_mib(nodes: set[int]) -> tuple[dict[int, int], dict[int, int]]:
    """Return raw MemFree and calculated available MiB from node sysfs."""
    free, available = {}, {}
    for node in sorted(nodes):
        path = Path(f'/sys/devices/system/node/node{node}/meminfo')
        try:
            text = path.read_text()
        except OSError:
            continue
        fields = _meminfo_fields(text).get(node, {})
        if not fields:
            fields = _meminfo_fields(text).get(0, {})
        if fields:
            free[node] = int(fields.get('MemFree', 0) / 1024)
            parsed = parse_node_meminfo(text)
            available[node] = parsed.get(node, parsed.get(0, 0))
    if len(free) == len(nodes):
        return free, available
    fallback = numa_free_mib(nodes)
    return fallback, available


def numa_free_mib(nodes: set[int]) -> dict[int, int]:
    if not nodes or not shutil.which('numactl'):
        return {}
    result = subprocess.run(['numactl', '--hardware'], capture_output=True, text=True,
                            timeout=3, check=False)
    return {node: value for node, value in parse_numactl_hardware(result.stdout).items()
            if node in nodes}


def check_env_hygiene(cpus: set[int], nodes: set[int], *, min_core_idle: float = .80,
                      min_node_free_mib: int = 4096, sample_fn=sample_cpu_idle,
                      free_fn=None, memory_fn=node_memory_mib) -> dict:
    sample = sample_fn(set(cpus), 1.0)
    if free_fn is None:
        free, available = memory_fn(set(nodes))
    else:
        free, available = free_fn(set(nodes)), {}
    bad_cpus = [int(cpu) for cpu, value in sample.get('per_cpu', {}).items()
                if value < min_core_idle]
    measured = {node: available.get(node, free.get(node))
                for node in sorted(nodes) if node in available or node in free}
    bad_nodes = [node for node in sorted(nodes) if node in measured and measured[node] < min_node_free_mib]
    if bad_cpus or bad_nodes:
        details = []
        if bad_cpus:
            details.append(f'noisy_cpus={bad_cpus}')
        if bad_nodes:
            details.append('low_memory_nodes=' + str({node: measured[node] for node in bad_nodes}))
        raise EnvironmentNoisyError('; '.join(details))
    return {'cpus': sorted(cpus), 'nodes': sorted(nodes), 'min_idle': sample['min_idle'],
            'mean_idle': sample['mean_idle'], 'per_cpu_idle': sample['per_cpu'],
            'free_mib': {str(node): free[node] for node in sorted(free)},
            'available_mib': {str(node): available[node] for node in sorted(available)},
            'thresholds': {'min_core_idle': min_core_idle, 'min_node_free_mib': min_node_free_mib}}


def physical_core_key(cpu: int) -> tuple:
    topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
    try:
        package = int((topology / 'physical_package_id').read_text())
        core = int((topology / 'core_id').read_text())
        return package, core
    except (OSError, ValueError):
        return (cpu // 2,)


def validate_cpu_selection(selected: set[int], available: set[int], threads: int,
                           allow_smt: bool = False) -> None:
    if threads < 1:
        raise ValueError('threads must be positive')
    if len(selected) != threads:
        raise ValueError(f'selected CPU count {len(selected)} does not match threads={threads}')
    if not selected.issubset(available):
        raise ValueError('selected CPUs are outside the profiled available CPU set')
    if threads > 1 and not allow_smt:
        groups = {}
        for cpu in selected:
            groups.setdefault(physical_core_key(cpu), []).append(cpu)
        siblings = [sorted(cpus) for cpus in groups.values() if len(cpus) > 1]
        if siblings:
            raise ValueError(f'SMT sibling CPUs selected: {siblings}; pass --allow-smt to permit')


def involved_nodes(cpus: set[int]) -> set[int]:
    nodes = set()
    for cpu in cpus:
        for node_path in Path(f'/sys/devices/system/cpu/cpu{cpu}').glob('node[0-9]*'):
            try:
                nodes.add(int(node_path.name[4:]))
            except ValueError:
                pass
    return nodes or {0}


def numactl_command(command: list[str], cpus: set[int], placement: str, nodes: set[int],
                    *, numactl_path=None) -> tuple[list[str], bool]:
    if placement not in {'local', 'interleave', 'auto'}:
        raise ValueError('invalid NUMA placement')
    executable = numactl_path or shutil.which('numactl')
    if not executable:
        return list(command), False
    if placement == 'auto':
        placement = 'local' if len(nodes) <= 1 else 'interleave'
    prefix = [executable, f'--physcpubind={",".join(map(str, sorted(cpus)))}']
    node_text = ','.join(map(str, sorted(nodes)))
    if placement == 'local':
        prefix.append(f'--membind={node_text}')
    elif placement == 'interleave':
        prefix.append(f'--interleave={node_text}')
    return prefix + list(command), True
