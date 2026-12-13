"""An executor for another set of knowledge-base options, made from a validated and promoted one.

usage: repin_knowledge_base.py <executor.json> <options: comma-separated, or ''> <output executor.json>

Knowledge-base options change only documents under /opt/tirx-docs (task_registry.knowledge_base_mounts),
which no CPU-gate control reads. An executor promoted with one set (TIRX_KNOWLEDGE_BASE) can therefore
be re-pinned for another without running the gate again: this checkout must still give exactly the
executor's pins for its own set, the new pins may differ from them only at knowledge-base paths, and
every other field is copied. The output records knowledge_base and repinned_from. Check it in real
sandboxes with check_knowledge_base.py before an arm uses it.
"""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from examples.tirx_agent.task_registry import (LEGACY_TASKS, knowledge_base, knowledge_base_mounts,  # noqa: E402
                                               shape_file_pins, task_file_pins)


def repin(executor, options):
    """The executor re-pinned for these knowledge-base options: its task_files and, for the size
    variants, its shape_files (each shape mounts the overlay of its own guide)."""
    own = knowledge_base(executor.get('knowledge_base', []))
    options = knowledge_base(options)
    tasks = list(executor['task_files'])
    shaped = list(executor.get('shape_files', {}))
    if (task_file_pins(tasks, own) != executor['task_files']
            or shape_file_pins(shaped, own) != executor.get('shape_files', {})):
        raise RuntimeError(f'This checkout no longer gives the executor\'s pins for its options {list(own)}')
    pins = task_file_pins(tasks, options)
    shape_pins = shape_file_pins(shaped, options)
    checked = [(task, None, executor['task_files'][task], pins[task]) for task in tasks]
    checked += [(task, label, before, shape_pins[task][label])
                for task in shaped for label, before in executor['shape_files'][task].items()]
    for task, label, old, new in checked:
        if task in LEGACY_TASKS or not old:
            continue  # GEMM and attention: their guide only, which no option replaces
        documents = set(knowledge_base_mounts(task, own, label)) | set(knowledge_base_mounts(task, options, label))
        before = {path: pin for path, pin in old.items() if path not in documents}
        after = {path: pin for path, pin in new.items() if path not in documents}
        if before != after:
            raise RuntimeError(f'{task} {label or "default"}: re-pinning would change files other than '
                               'knowledge-base documents')
    result = {**executor, 'task_files': pins, 'knowledge_base': list(options),
              'repinned_from': {'knowledge_base': list(own)}}
    if 'shape_files' in executor:
        result['shape_files'] = shape_pins
    return result


def main():
    source, options, output = sys.argv[1:]
    executor = json.loads(Path(source).read_text())
    result = repin(executor, options)
    result['repinned_from']['executor'] = str(Path(source).resolve())
    Path(output).write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'output': output, 'knowledge_base': result['knowledge_base']}))


if __name__ == '__main__':
    main()
