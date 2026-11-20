"""localize_rootfs.verify_extraction: a node-local extraction must be the validated image."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    'localize_rootfs', Path(__file__).resolve().parents[1] / 'setup/tirx-b200/rl/localize_rootfs.py')
localize_rootfs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(localize_rootfs)


def _extraction(tmp_path, digest='ab' * 32):
    root = tmp_path / 'validated-abababababab'
    (root / 'opt').mkdir(parents=True)
    (root / 'opt/harness_check.py').write_text('checks')
    provenance = {'/opt/harness_check.py': hashlib.sha256(b'checks').hexdigest()}
    (root / 'opt/task-provenance.json').write_text(json.dumps(provenance))
    root.with_name(root.name + '.image-sha256').write_text(digest + '\n')
    return root


def test_verified_extraction_passes(tmp_path):
    localize_rootfs.verify_extraction(_extraction(tmp_path), 'sha256:' + 'ab' * 32)


def test_other_image_or_changed_file_is_rejected(tmp_path):
    root = _extraction(tmp_path)
    with pytest.raises(RuntimeError, match='not an extraction'):
        localize_rootfs.verify_extraction(root, 'sha256:' + 'cd' * 32)
    (root / 'opt/harness_check.py').write_text('changed')
    with pytest.raises(RuntimeError, match='provenance'):
        localize_rootfs.verify_extraction(root, 'sha256:' + 'ab' * 32)
