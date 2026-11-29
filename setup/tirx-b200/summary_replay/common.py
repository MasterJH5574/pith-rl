"""Shared pieces of the summary replay bench: the controller's own compaction module, the summary
request of a variant, and the token surgery that swaps one request for another.

A summary prompt in production (compaction.Checkpoint.after_exchange) is
    summary_base (system SUMMARY_SYSTEM + the task's user message, no tools)
    + window (the execution context being compacted, minus its assistant header)
    + ask (the native user turn holding the request, then the assistant header,
           with an empty <think></think> when the call does not think).
The bench keeps summary_base + window from the real episode and rebuilds only the ask, with the
controller's own ask rendering, so the baseline variant reproduces the production prompt byte for byte.
"""
from pathlib import Path
import importlib.util
import json

REPO = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CONTEXT_TOKENS = 32768


def load_compaction():
    """examples/tirx_agent/compaction.py, loaded by path (it imports only the standard library)."""
    spec = importlib.util.spec_from_file_location('tirx_compaction', REPO / 'examples/tirx_agent/compaction.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


C = load_compaction()


def checkpoint_for(config, attempts=0):
    """The Checkpoint an arm's RL config builds (generate.py), with `attempts` earlier compactions."""
    checkpoint = C.Checkpoint(
        prompt=config.get('compaction_prompt', 'v2'), edit_tool=config.get('edit_tool', False),
        max_compactions=config.get('max_compactions', 2), report_windows=config.get('report_windows', False),
        turn_tokens=config.get('turn_generation_tokens'),
        tail_bound=config.get('compaction_tail_bound', False), retry=config.get('summary_retry', False),
        state=config.get('state_block', False), truncation_note=config.get('truncation_note', 'v11'),
        summary_order=config.get('summary_order', 'v3'), summary_template=config.get('summary_template', 'v3'),
        resume_wording=config.get('resume_wording', 'episode'),
        summary_overflow=config.get('summary_overflow', 'truncate'),
        thinking=config.get('summary_thinking', False), ledger=config.get('fact_ledger', False),
        generated_total=config.get('episode_generated_tokens'))
    checkpoint.attempts = attempts
    return checkpoint


def ask_ids(tokenizer, request, thinking, template=None):
    """The controller's ask rendering (Checkpoint.after_exchange.ask_ids)."""
    template = dict(template or {})
    text = tokenizer.apply_chat_template([{'role': 'user', 'content': request}], tokenize=False,
                                         add_generation_prompt=True,
                                         **{**template, 'enable_thinking': bool(thinking)})
    start = text.rfind('<|im_start|>user\n')
    if start < 0:
        raise ValueError('Expected native Qwen user header')
    return tokenizer.encode(text[start:], add_special_tokens=False)


def base_length(tokenizer, prompt):
    """Length of summary_base in a summary prompt: through the second <|im_end|> and its newline."""
    end = tokenizer.convert_tokens_to_ids('<|im_end|>')
    seen = 0
    for i, token in enumerate(prompt):
        if token == end:
            seen += 1
            if seen == 2:
                return i + 2  # <|im_end|> then '\n'
    raise ValueError('summary prompt without a system and user message')


# --- variants ---------------------------------------------------------------------------------

def load_variants(path=None):
    return json.loads(Path(path or HERE / 'variants.json').read_text())


def variant_request(variant, point):
    """The request text of a variant for one compaction point.

    variant keys: "base" (an RL config file name under setup/tirx-b200/rl/ whose Checkpoint builds the
    request, default the fixes config), "prompt_file" (a file under summary_replay/prompts/ that
    replaces the template text; the base config's edit-tool and window lines are still appended),
    "append" (text added after the request), "summary_tokens", "thinking", "think_tokens", "delta".
    """
    config = json.loads((REPO / 'setup/tirx-b200/rl' / variant.get('base', DEFAULT_BASE)).read_text())
    checkpoint = checkpoint_for(config, point['attempt_index'])
    text = checkpoint.request()
    if variant.get('prompt_file'):
        # The replacement template, with the lines Checkpoint.request appends to its own.
        text = (HERE / 'prompts' / variant['prompt_file']).read_text()
        if checkpoint.prompt != 'v2' and checkpoint.edit_tool:
            text = text.rstrip('\n') + '\n\n' + C.EDIT_TOOL_NOTE + '\n'
        if checkpoint.resume_wording == 'window':
            text = text.rstrip('\n') + '\n\n' + C.WINDOW_REQUEST.format(n=checkpoint.attempts + 1) + '\n'
    if variant.get('append'):
        text = text.rstrip('\n') + '\n\n' + variant['append'].strip() + '\n'
    return text


def variant_settings(variant):
    """(summary_tokens, thinking, think_tokens, marker) of a variant, defaulting to its base config."""
    config = json.loads((REPO / 'setup/tirx-b200/rl' / variant.get('base', DEFAULT_BASE)).read_text())
    checkpoint = checkpoint_for(config)
    tokens = variant.get('summary_tokens', checkpoint.summary_tokens)
    thinking = variant.get('thinking', checkpoint.thinking)
    return tokens, thinking, variant.get('think_tokens', checkpoint.think_tokens), checkpoint.marker


DEFAULT_BASE = 'v11-edit-compaction-fixes-config.json'
