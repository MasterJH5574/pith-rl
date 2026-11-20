"""Constrain Harmony argument bodies while preserving free-form reasoning."""
import hashlib
import json


def harmony_structure(tools):
    tags = []
    for tool in tools:
        function = tool['function']
        schema = dict(function['parameters'], additionalProperties=False)
        for header in (f" to=functions.{function['name']}<|channel|>commentary<|message|>",
                       f" to=functions.{function['name']}<|channel|>commentary json<|message|>",
                       f" to=functions.{function['name']}<|channel|>commentary <|constrain|>json<|message|>",
                       f"<|channel|>commentary to=functions.{function['name']}<|message|>",
                       f"<|channel|>commentary to=functions.{function['name']} json<|message|>",
                       f"<|channel|>commentary to=functions.{function['name']} <|constrain|>json<|message|>",
                       f"<|channel|>commentary to=functions.{function['name']}<|constrain|>json<|message|>"):
            tags.append({'type':'tag', 'begin':header,
                         'content':{'type':'json_schema','json_schema':schema}, 'end':'<|call|>'})
    return {'type':'structural_tag','format':{'type':'triggered_tags',
            'triggers':[' to=functions.','<|channel|>commentary to=functions.'], 'tags':tags}}


class ArgumentGrammar:
    def __init__(self, tokenizer, vocab_size, tools):
        import xgrammar as xgr
        self.structure = harmony_structure(tools)
        serialized = json.dumps(self.structure, sort_keys=True)
        self.sha256 = hashlib.sha256(serialized.encode()).hexdigest()
        info = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=vocab_size)
        self.compiled = xgr.GrammarCompiler(info).compile_structural_tag(serialized)

    def processor(self, prompt_length):
        return ArgumentProcessor(self.compiled, prompt_length)


class ArgumentProcessor:
    """Keeps its matcher and prefix cursor across exact-prefix length continuations."""
    def __init__(self, compiled, prompt_length):
        import xgrammar as xgr
        self.matcher = xgr.GrammarMatcher(compiled)
        self.mask = xgr.allocate_token_bitmask(1, compiled.tokenizer_info.vocab_size)
        self.cursor = prompt_length

    def __call__(self, input_ids, scores):
        import xgrammar as xgr
        if input_ids.shape[0] != 1 or input_ids.shape[1] < self.cursor:
            raise ValueError('Argument grammar requires one monotonically growing sequence')
        for token in input_ids[0, self.cursor:].tolist():
            if not self.matcher.accept_token(token):
                raise RuntimeError('Sampled token violated the recorded argument grammar')
        self.cursor = input_ids.shape[1]
        self.matcher.fill_next_token_bitmask(self.mask)
        xgr.apply_token_bitmask_inplace(scores, self.mask.to(scores.device))
        return scores
