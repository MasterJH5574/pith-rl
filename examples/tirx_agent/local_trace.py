"""Inference-study record. No trainer, routing replay, or distributed dependencies."""
from dataclasses import dataclass, field

@dataclass
class LocalTrace:
    prompt: str
    metadata: dict = field(default_factory=dict)
    tokens: list = field(default_factory=list)
    loss_mask: list = field(default_factory=list)
    rollout_log_probs: list = field(default_factory=list)
    response: str = ''
    response_length: int = 0
    reward: float | None = None
    status: str = 'pending'

    class Status:
        PENDING, COMPLETED, TRUNCATED, ABORTED, FAILED = 'pending','completed','truncated','aborted','failed'

    def append_response_tokens(self, args, *, tokens, trainable, log_probs=None, meta_info=None):
        if (trainable and log_probs is None) or (not trainable and log_probs is not None):
            raise ValueError('Only sampled tokens have behavior probabilities')
        if log_probs is not None and len(log_probs)!=len(tokens):
            raise ValueError('Token/log probability length mismatch')
        self.tokens.extend(tokens)
        self.loss_mask.extend([int(trainable)]*len(tokens))
        self.rollout_log_probs.extend(log_probs if trainable else [0.]*len(tokens))
        self.response_length+=len(tokens)
        self._validate_response_metadata_lengths()

    def _validate_response_metadata_lengths(self):
        if not (len(self.loss_mask)==len(self.rollout_log_probs)==self.response_length<=len(self.tokens)):
            raise ValueError('Misaligned inference record')

    def to_dict(self):
        return vars(self).copy()

    @classmethod
    def from_dict(cls, record):
        trace=cls(prompt=record['prompt'])
        for name in ('response','response_length','tokens','status','reward','metadata','loss_mask','rollout_log_probs'):
            setattr(trace,name,record[name])
        trace._validate_response_metadata_lengths()
        return trace
