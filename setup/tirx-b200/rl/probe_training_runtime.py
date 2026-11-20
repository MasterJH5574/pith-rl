"""Record actual training-runtime imports without loading a model or using a GPU."""
import importlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys

report = {'python': sys.version, 'executable': sys.executable, 'imports': {}}
for module, package in (
    ('torch', 'torch'), ('numpy', 'numpy'), ('transformers', 'transformers'),
    ('ray', 'ray'), ('sglang', 'sglang'),
    ('transformer_engine.pytorch', 'transformer-engine'), ('megatron.core', 'megatron-core'),
):
    try:
        imported = importlib.import_module(module)
        try:
            package_version = version(package)
        except PackageNotFoundError:
            package_version = getattr(imported, '__version__', None)
        report['imports'][module] = {'status': 'passed', 'version': package_version,
                                     'file': getattr(imported, '__file__', None)}
    except Exception as error:
        report['imports'][module] = {'status': 'failed', 'error': repr(error)}
report['status'] = 'passed' if all(item['status'] == 'passed' for item in report['imports'].values()) else 'failed'
output = Path(os.environ['TIRX_RUNTIME_PROBE_OUTPUT'])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
raise SystemExit(report['status'] != 'passed')
