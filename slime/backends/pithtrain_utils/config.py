"""
The PithTrain configuration object that --pithtrain-config names.

A run is configured by building this object in a Python module rather than by a bash argument
list. It is the source of truth: where a field has a slime argument of the same meaning, the
argument is taken from here, and fields the rollout geometry decides are refused.
"""

from dataclasses import dataclass, field

from pithtrain.config import SlottedDefault
from pithtrain.modules.distributed import DistributedCfg
from pithtrain.modules.logging import LoggingCfg
from pithtrain.modules.training import TrainingCfg

__all__ = ["PithTrainActorCfg"]


@dataclass(init=False, slots=True)
class PithTrainActorCfg(SlottedDefault):
    """
    The PithTrain configuration one slime training actor runs under.
    """

    distributed: DistributedCfg = field(default_factory=DistributedCfg)
    """
    Parallelism and collectives configuration.
    """

    training: TrainingCfg = field(default_factory=TrainingCfg)
    """
    Model and optimization configuration.
    """

    logging: LoggingCfg = field(default_factory=LoggingCfg)
    """
    The stdout logger of PithTrain only. Experiment tracking stays with slime.
    """
