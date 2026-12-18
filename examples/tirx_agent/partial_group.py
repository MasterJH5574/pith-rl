"""Admission of the missing siblings of a rollout-only arm run that a kill cut short.

An arm run (cluster_rollout_bench.sh) is one group of twenty siblings of one task. When its step is
killed, the siblings that had fully finished are kept (setup/tirx-b200/rl/arm_salvage.py) and the
requeued run generates only the rest: --n-samples-per-prompt K --global-batch-size K with this data
source. It admits one group of K siblings exactly as OneGroupDataSource admits twenty: one rollout of
one prompt, and no further group however often the fully-async worker asks. Nothing else differs, so
each of the K episodes runs as a sibling of a full group does.

It never trains: the training recipe normalizes over twenty siblings (training.post_process_rewards),
and a rollout-only run (--debug-rollout-only) never reaches it.
"""
from slime.data.data_source import RolloutDataSource

from .one_step import OneGroupDataSource


class RemainingSiblingsDataSource(OneGroupDataSource):
    """One group of 1 to 19 siblings of one prompt, for a rollout-only run."""

    def __init__(self, args):
        if (args.num_rollout, args.rollout_batch_size) != (1, 1) or not 1 <= args.n_samples_per_prompt < 20:
            raise ValueError('The remaining siblings of a group are one rollout of 1 to 19 siblings of one prompt')
        if not args.debug_rollout_only:
            raise ValueError('A partial group is never trained: run it with --debug-rollout-only')
        RolloutDataSource.__init__(self, args)
        if self.dataset is None or len(self.dataset) != 1:
            raise ValueError('The remaining siblings need exactly one task prompt')
