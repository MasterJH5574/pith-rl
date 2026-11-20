# Portable handoff

Start with [HANDOFF.md](HANDOFF.md). The user requested moving this work to
another machine; the branch is `codex/tirx-rl-integration` on `mlc-ai/pith-rl`.

The 12 `artifact-snapshot.tar.zst.part-*` files hold a lossless per-file snapshot
of 64,525 study artifact files: 5,051,299,541 bytes compressed to 566,496,455.
This includes old trajectory archives, raw traces, evaluations, kernels,
implementation snapshots and provenance. Cargo/vendor caches, Git internals,
Python caches and the bundle directory itself are excluded; see
`artifact-manifest.json` for every captured path/hash and exclusion.
The running pre-RL study can create newer files after this dated snapshot.

Verify and restore, using Python 3.12+ and zstd:

```bash
cd artifacts/tirx-b200/handoff-20261112
sha256sum -c SHA256SUMS
python restore_artifacts.py /absolute/path/to/empty-artifact-restore
```

Restore is intentionally directed into an empty folder, so it cannot overwrite
an active experiment. Copy selected restored paths into the checkout afterward.
Code, curated reports, the integration test results and PithTrain patch are
already directly tracked in Git and do not require artifact extraction.

To recover the separate PithTrain changes:

```bash
git clone https://github.com/mlc-ai/Pith-Train.git pith-train
git -C pith-train checkout -b codex/qwen38-27b-support "$(cat /path/to/pith-rl/artifacts/tirx-b200/rl-integration-20261112/pithtrain/base-commit.txt)"
git -C pith-train apply --check /path/to/pith-rl/artifacts/tirx-b200/rl-integration-20261112/pithtrain/qwen38-support.patch
git -C pith-train apply /path/to/pith-rl/artifacts/tirx-b200/rl-integration-20261112/pithtrain/qwen38-support.patch
```

Large model weights and installed environments are not included in the handoff
ZIP. `runtime/large-dependencies.json` records their source-host locations and
checksums where available. They must be copied or reconstructed separately.
No GPU compatibility test, RL update, or new GPU watcher was started before
transfer. The existing pre-RL queue remains on the original machine.
