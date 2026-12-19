"""Build the sandbox notes of knowledge-base option sandbox_skill_notes in the debug and profile skills.

usage: python build_skill_notes.py --docs BASE/opt/tirx-docs --out DIR

The image's /opt/tirx-docs/tirx-debug-kernel/SKILL.md and tirx-profile-kernel/SKILL.md (refusing any
other bytes: BASE_SHA256) are written for a developer's machine: a local GPU with ncu and
compute-sanitizer, "the user's workflow Python environment", and a request to file tool bug reports
under the repository's bugs/. In the sandbox each gets, instead, one paragraph naming /workspace as
the environment and the remote B200 commands that take the place of ncu and compute-sanitizer, and
loses its "Report tool defects" section. Writes DIR/<skill>/SKILL.md. Deterministic.

The commands (/workspace/.tirx/kcoral_*.py) exist only where the episode provides them (the run tool
of v12k), so an arm turns this option on only together with that tool.
"""
import argparse
import hashlib
from pathlib import Path

BASE_SHA256 = {
    'tirx-debug-kernel': 'a12ff08ad5681a4f61ad27632174310a55c99d2a81d97167ff92d62030b36314',
    'tirx-profile-kernel': '717164c7f149c23108fb06ec1bbc047b9cad6972587f5fddce0971ec0bf8c337',
}
ENVIRONMENT = ("Use the user's workflow Python environment for imports, adapters, and tool\n"
               "execution. Resolve TIRx-lite documentation and examples through `$tirx-wiki` in that\n"
               "same environment; do not assume kernels live inside a skill directory.\n")
NOTES = {
    'tirx-debug-kernel': (
        "Sandbox note: the environment is `/workspace` with the sandbox's Python, which has the TIRx\n"
        "packages. Resolve TIRx-lite documentation and examples through `$tirx-wiki`; do not assume\n"
        "kernels live inside a skill directory. There is no local GPU and no `compute-sanitizer`:\n"
        "`/workspace/.tirx/kcoral_compute_sanitizer.py` takes its place and runs on the remote B200,\n"
        "with the tirx-harness CLI's arguments less `--remote`, and `/workspace/.tirx/kcoral_python.py`\n"
        "runs a Python script there.\n"),
    'tirx-profile-kernel': (
        "Sandbox note: the environment is `/workspace` with the sandbox's Python, which has the TIRx\n"
        "packages. Resolve TIRx-lite documentation and examples through `$tirx-wiki`; do not assume\n"
        "kernels live inside a skill directory. There is no local GPU and no `ncu`:\n"
        "`/workspace/.tirx/kcoral_ncu.py` takes its place and runs on the remote B200, with the\n"
        "tirx-harness CLI's arguments less `--remote`, and `/workspace/.tirx/kcoral_python.py` runs a\n"
        "Python script there. IKET annotations (`txl.cuda.iket.*`) are not accepted in kernel source:\n"
        "evaluate and the CPU checks refuse a kernel that uses them.\n"),
}


def patched(skill, text):
    head, rest = text.split(ENVIRONMENT, 1)
    before, after = rest.split('\n## Report tool defects\n', 1)
    after = after.split('\n## ', 1)[1]
    return head + NOTES[skill] + before + '\n## ' + after


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--docs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    for skill, digest in BASE_SHA256.items():
        data = (args.docs / skill / 'SKILL.md').read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f'{skill}/SKILL.md is not the image\'s (sha256 {digest})')
        out = args.out / skill / 'SKILL.md'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(patched(skill, data.decode()))
        print(hashlib.sha256(out.read_bytes()).hexdigest(), out)


if __name__ == '__main__':
    main()
