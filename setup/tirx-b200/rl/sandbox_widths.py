"""Launch-time sandbox widths for a run's executor.json (cluster_rollout_bench.sh,
cluster_one_step_pithtrain.sh): TIRX_SANDBOX_CPUS sets sandbox_cpus, the CPUs of every tool sandbox
and judge build, and TIRX_GATE_CPUS sets gate_cpus, the CPU gate's (checked_evaluator.gate_cpus).
Unset, the validated executor's values stay; without gate_cpus the gate has sandbox_cpus. Only wall
time depends on them: limits, checks and verdicts do not (enroot_environment.EnrootEnvironment).

On the B200 nodes (2 hardware threads per core, Slurm allocating whole cores), a step gets an even
number of hardware threads, so odd counts are refused: a 3-CPU step holds 4."""

# enroot_environment.EnrootEnvironment's supported sandbox CPU counts.
WIDTHS = (2, 4, 6, 8)
VARIABLES = (('sandbox_cpus', 'TIRX_SANDBOX_CPUS'), ('gate_cpus', 'TIRX_GATE_CPUS'))


def apply(runtime, environ):
    """Set runtime's sandbox_cpus and gate_cpus from environ; return the widths the run will use."""
    for key, name in VARIABLES:
        value = environ.get(name, '')
        if not value:
            continue
        if not value.isdigit() or int(value) not in WIDTHS:
            raise RuntimeError(f'{name}={value!r}: supported sandbox CPU counts are {WIDTHS}')
        runtime[key] = int(value)
    return {'sandbox_cpus': runtime.get('sandbox_cpus'),
            'gate_cpus': runtime.get('gate_cpus', runtime.get('sandbox_cpus'))}
