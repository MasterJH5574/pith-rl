import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import compare_image_trees

USERS = 'root:x:0:0:root:/root:/bin/bash\nirc:x:39:39:ircd:/run/ircd:/usr/sbin/nologin\n'


class AccountFilesTests(unittest.TestCase):
    def compare(self, passwd, mode=0o600, path='etc/passwd'):
        """The exit status and the summary for a candidate whose only change is the account file."""
        with tempfile.TemporaryDirectory() as directory:
            for name, text, bits in (('base', USERS, 0o600), ('candidate', passwd, mode)):
                root = Path(directory, name)
                for file, content in ((path, text), ('var/lib/dpkg/status', ''),
                                      ('opt/sandbox-additions.json', json.dumps({'removed': [], 'manuals': {}, 'repositories': {}}))):
                    (root / file).parent.mkdir(parents=True, exist_ok=True)
                    (root / file).write_text(content)
                (root / path).chmod(bits)
            with mock.patch('sys.argv', ['x', f'{directory}/base', f'{directory}/candidate', f'{directory}/out']), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as end:
                compare_image_trees.main()
            return end.exception.code, json.loads(Path(directory, 'out/diff-summary.json').read_text())['summary']

    def test_the_same_accounts_in_another_order_pass(self):
        other_order = ''.join(reversed(USERS.splitlines(keepends=True)))
        self.assertEqual(self.compare(other_order), (0, {'accounts-reordered/modified': 1}))
        self.assertEqual(self.compare(USERS), (0, {}))
        self.assertEqual(self.compare(other_order, path='etc/shadow'), (1, {'UNEXPECTED/modified': 1}))

    def test_any_other_change_of_an_account_file_fails(self):
        first, second = USERS.splitlines(keepends=True)
        for text in (second, second + first + 'eve:x:0:0::/:/bin/sh\n', second + first + first, second + first.replace('/bin/bash', '/bin/sh')):
            with self.subTest(text):
                self.assertEqual(self.compare(text), (1, {'UNEXPECTED/modified': 1}))
        self.assertEqual(self.compare(second + first, mode=0o644), (1, {'UNEXPECTED/modified': 1}))


if __name__ == '__main__':
    unittest.main()
