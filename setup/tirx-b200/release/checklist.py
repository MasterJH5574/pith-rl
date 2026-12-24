"""checklist.py: of every task and size, what needs no image: a control, a calibration made with this timer, this control and this reference, the faster of the
recorded forms as the reference (references.json), its age, and how far the control is from what a B200 can do at best (told, not a rule). Reads files only.
The bound: the larger of the bytes of all buffers at 8 TB/s and, for a dense product, its operations at the peak of its number format (BF16 2.25, FP8 4.5,
FP4 9 PFLOP/s). It ignores caches, launch time and the parts of an operation it does not know, so it is a floor, and for short kernels a low one."""
import datetime, hashlib, importlib, json, math, time
from runtime import HERE, SETUP, finish
import visible
from examples.tirx_agent import task_registry as r

DAYS, FAR = 30, 3
BYTES = {'bfloat16': 2, 'float16': 2, 'uint16': 2, 'float32': 4, 'int32': 4, 'uint32': 4, 'int64': 8, 'uint8': 1, 'int8': 1}
PEAK = {'bfloat16': 2.25e15, 'fp8': 4.5e15, 'fp4': 9e15}
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
known = json.loads((HERE / 'references.json').read_text())['tasks']
calibration = json.loads((SETUP / 'harness-calibration.json').read_text())
bad, warn, rows, far, no_form = [], [], {}, [], []


def bound_ms(name, o):
    if known.get(name, {}).get('bytes'): size = known[name]['bytes']
    elif hasattr(o, 'BUFFERS'): size = sum(BYTES[kind] * math.prod(shape) for _, shape, kind, _ in o.BUFFERS)
    else: return None
    s, seconds = getattr(o, 'SHAPE', {}), size / 8e12
    if all(k in s for k in 'MNK'): seconds = max(seconds, 2 * s['M'] * s['N'] * s['K'] * s.get('groups', 1) / PEAK['fp4' if 'nvfp4' in name else 'fp8' if 'fp8' in name else 'bfloat16'])
    return seconds * 1e3


assert (SETUP / 'gpu_timing.py').is_file() and 'gpu_timing.py' in calibration['timing_sha256']
for file, digest in calibration['timing_sha256'].items():
    if not (SETUP / file).is_file(): print(file, 'is on the judge only: judge.py control compares the times'); continue
    if sha(SETUP / file) != digest: bad.append(f'{file} is not the timer that the recorded times were made with')
for module, name in visible.references().items():
    task, _, label = name.partition(':'); shape = r.get_task(task).shape(label or None)
    entry, own = calibration['tasks'].get(shape.task_id), known.get(name)
    control = SETUP / 'rl/controls' / f"{name.replace(':', '_')}.py"
    if not control.is_file(): bad.append(f'{name}: no control'); continue
    if not entry: bad.append(f'{name}: not calibrated'); continue
    if not own or not own.get('recorded'): bad.append(f'{name}: references.json does not say when its times were recorded'); continue
    if not own['control_sha256'] or not sha(control).startswith(own['control_sha256']): bad.append(f'{name}: its control changed since its time was recorded')
    if not own['timing_sha256'] or not sha(SETUP / 'gpu_timing.py').startswith(own['timing_sha256']): bad.append(f'{name}: the timer changed since its time was recorded')
    if 'reference_sha256' in entry and sha(SETUP / shape.reference) != entry['reference_sha256']: bad.append(f'{name}: {shape.reference} changed since its time was recorded')
    times = {'control': entry.get('control_ms'), 'pytorch': entry.get('pytorch_ms'), **{f: x['ms'] for f, x in own['library_forms'].items()}}
    times = {k: v for k, v in times.items() if v}
    best = min(times, key=times.get)
    if len(times) < 2: bad.append(f'{name}: only one form was timed: {times}')
    if entry['reference_ms'] > times[best] * 1.0001: bad.append(f"{name}: the reference is {entry['reference_ms'] * 1e3:.2f} us, and {best} takes {times[best] * 1e3:.2f} us")
    if not own['library_forms']: no_form.append(name)
    age = (datetime.date.fromtimestamp(time.time()) - datetime.date.fromisoformat(own['recorded'])).days
    if age > DAYS: warn.append(f'{name}: its times are {age} days old')
    bound = bound_ms(name, importlib.import_module(module)); ratio = bound and entry.get('control_ms') and entry['control_ms'] / bound
    rows[name] = {'control_us': round(entry['control_ms'] * 1e3, 2), 'reference': entry.get('reference_from'), 'bound_us': bound and round(bound * 1e3, 2), 'times_the_bound': ratio and round(ratio, 1), 'age_days': age}
    if ratio and ratio > FAR: far.append((ratio, f"{name} {ratio:.1f}x ({entry['control_ms'] * 1e3:.1f} us, bound {bound * 1e3:.2f})"))
if far: warn.append(f'the control is more than {FAR}x over the bound: ' + ', '.join(t for _, t in sorted(far, reverse=True)))
if no_form: warn.append(f'no library kernel was timed for {len(no_form)} of {len(rows)}: {" ".join(no_form)}')
finish(not bad, f'{len(bad)}: ' + ' | '.join(bad), warn, tasks=rows)
