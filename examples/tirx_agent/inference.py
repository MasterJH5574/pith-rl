"""Recorded local-model inference for the B200 GEMM agent.

This is Transformers/PyTorch, not SGLang. It exposes the controller's existing
SGLang-shaped infer seam, with original sampled IDs and actual behavior logps.
"""
import asyncio
import json
from pathlib import Path
import time
import os
import importlib.metadata

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, set_seed

TOOLS = [
    {"type": "function", "function": {"name": "run_command",
     "description": ("Execute a shell command in the persistent isolated /workspace environment; inspect and edit "
                     "files here. Background processes (also nohup) end when the command ends; files in "
                    "/workspace stay."),
     "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "evaluate",
     "description": "Check /workspace/kernel.py on the CPU safety checkers and the GPU, and time it if it passes. Every evaluation is kept.",
     "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "submit",
     "description": "End the episode. The fastest kernel that passed evaluate is graded; a kernel.py changed since its last evaluation is evaluated once first.",
     "parameters": {"type": "object", "properties": {}}}},
]


class TransformersInference:
    def __init__(self, output_dir, *, device="cuda:1", seed=42, max_new_tokens=1024,
                 model, revision=None, temperature=0.2, top_p=1.0, top_k=0,
                 device_map=None, prefill_chunk_size=None, constrain_arguments=False,
                 expert_chunk_size=None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if prefill_chunk_size is not None and prefill_chunk_size < 1:
            raise ValueError('prefill_chunk_size must be positive')
        self.max_new_tokens = max_new_tokens
        self.prefill_chunk_size = prefill_chunk_size
        self.count = 0
        self.seed = seed
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        set_seed(seed)
        torch.set_num_threads(4)
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        config = AutoConfig.from_pretrained(model, revision=revision)
        if expert_chunk_size is not None and (expert_chunk_size < 1 or config.model_type != 'qwen3_next'):
            raise ValueError('Expert chunking requires Qwen3Next and a positive token chunk size')
        if prefill_chunk_size is not None and config.model_type == 'qwen3_next':
            raise ValueError('This Qwen3Next backend resets recurrent state across prefill chunks; use unchunked prefill')
        if constrain_arguments and config.model_type != 'gpt_oss':
            raise ValueError('Argument constraints currently support only the verified Harmony protocol')
        self.argument_grammar = None
        self.argument_processor = None
        self.continuation_prefix = None
        if constrain_arguments:
            from .tool_grammar import ArgumentGrammar
            self.argument_grammar = ArgumentGrammar(self.tokenizer, config.vocab_size, TOOLS)
            (self.output_dir/'argument-grammar.json').write_text(json.dumps(self.argument_grammar.structure, indent=2))
        if config.model_type == 'glm5_next':
            # This checkpoint stores these gates in BF16. Transformers 5.20
            # renamed their modules, but its skip-list remapper misses names
            # ending at f_a_proj/f_b_proj (the regex expects a trailing dot).
            # Preserve the on-disk precision instead of initializing FP8 scales.
            config.quantization_config['modules_to_not_convert'] += [
                'forget_gate.f_a_proj', 'forget_gate.f_b_proj']
        model_class = AutoModelForCausalLM
        if hasattr(config, 'vision_config'):
            from transformers import AutoModelForImageTextToText
            model_class = AutoModelForImageTextToText
        load_options = {'torch_dtype': torch.bfloat16, 'attn_implementation': 'sdpa'}
        if config.model_type == 'gpt_oss':
            load_options['attn_implementation'] = 'flex_attention'
        if device_map is not None:
            load_options['device_map'] = device_map
            load_options['max_memory'] = {i: '160GiB' for i in range(torch.cuda.device_count())}
            load_options['max_memory']['cpu'] = '0GiB'
        if getattr(config, 'quantization_config', {}).get('quant_method') == 'mxfp4':
            # Packed experts must load/swizzle on the target accelerator. A
            # CPU load followed by .to() can dequantize or misplace the weights.
            from transformers.utils import is_kernels_available
            if not is_kernels_available():
                raise RuntimeError('MXFP4 inference requires the kernels package; refusing BF16 fallback')
            load_options.setdefault('device_map', {'': device})
        self.model, loading_info = model_class.from_pretrained(model, revision=revision,
            config=config, output_loading_info=True, **load_options)
        (self.output_dir / 'loading_info.json').write_text(json.dumps(loading_info, indent=2,
            default=lambda value: sorted(value, key=str) if isinstance(value, set) else str(value)))
        if any(loading_info.get(key) for key in ('missing_keys', 'mismatched_keys', 'error_msgs')):
            raise RuntimeError('Checkpoint did not load completely; see inference/loading_info.json')
        if 'device_map' not in load_options:
            self.model = self.model.to(device)
        self.model.eval()
        self.device = device
        self.settings = {"backend": "transformers", "model": model, "revision": revision,
            "device": device, "dtype": "bfloat16", "attention": load_options['attn_implementation'], "seed": seed,
            "temperature": temperature, "top_p": top_p, "top_k": top_k,
            "max_new_tokens": max_new_tokens,
            "prefill_chunk_size": prefill_chunk_size,
            "expert_chunk_size": expert_chunk_size,
            "logprob_semantics": "normalized sampling scores after temperature, top-k and top-p warpers"}
        self.settings['argument_constraints'] = ({'sha256':self.argument_grammar.sha256,
            'xgrammar':importlib.metadata.version('xgrammar'),
            'semantics':'Grammar-masked sampling; output_scores include the mask before log-softmax. Trainer must replay constraints before using these trajectories.'}
            if self.argument_grammar else None)
        props = torch.cuda.get_device_properties(self.device)
        self.settings['runtime'] = {'torch':torch.__version__, 'cuda':torch.version.cuda,
            'transformers':importlib.metadata.version('transformers'), 'device_name':props.name,
            'device_uuid':str(getattr(props, 'uuid', 'unavailable')),  'compute_capability':[props.major,props.minor],
            'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'model_commit':getattr(self.model.config, '_commit_hash', None)}
        self.settings['runtime']['linear_attention_functions'] = sorted({
            getattr(module.chunk_gated_delta_rule, '__module__', str(type(module.chunk_gated_delta_rule)))
            for module in self.model.modules() if hasattr(module, 'chunk_gated_delta_rule')})
        self.settings['runtime']['triton_cache_dir'] = os.environ.get('TRITON_CACHE_DIR')
        self.settings['runtime']['allocator_config'] = os.environ.get('PYTORCH_ALLOC_CONF')
        self.settings['runtime']['deactivate_async_load'] = os.environ.get('HF_DEACTIVATE_ASYNC_LOAD')
        self.settings['runtime']['device_map'] = getattr(self.model, 'hf_device_map', None)
        self.settings['runtime']['generation_config'] = self.model.generation_config.to_dict()
        quantization = getattr(self.model.config, 'quantization_config', None)
        self.settings['runtime']['quantization'] = quantization.to_dict() if hasattr(quantization, 'to_dict') else quantization
        if quantization is not None:
            self.settings['runtime']['kernels_version'] = importlib.metadata.version('kernels')
            self.settings['runtime']['hf_hub_cache'] = os.environ.get('HF_HUB_CACHE')
        (self.output_dir / "settings.json").write_text(json.dumps(self.settings, indent=2))
        if expert_chunk_size is not None:
            self.verify_expert_chunking(expert_chunk_size)
        if prefill_chunk_size is not None:
            self.verify_chunked_prefill()

    @torch.inference_mode()
    def verify_expert_chunking(self, size):
        """Bound token-independent MoE temporaries; compare complete model logits."""
        from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextExperts
        phrase = self.tokenizer.encode('def add(a, b):\n    return a + b\n# Check the dimensions before matrix multiplication.\n', add_special_tokens=False)
        length = 2 * size + 17
        ids = (phrase * (length // len(phrase) + 1))[:length]
        inputs = torch.tensor([ids], device=self.device)
        scores = []
        for bounded in (False, True):
            if bounded:
                for module in self.model.modules():
                    if not isinstance(module, Qwen3NextExperts):
                        continue
                    original = module.forward
                    def forward(hidden_states, top_k_index, top_k_weights, _original=original):
                        if hidden_states.shape[0] <= size:
                            return _original(hidden_states, top_k_index, top_k_weights)
                        return torch.cat([_original(hidden_states[start:start+size],
                            top_k_index[start:start+size], top_k_weights[start:start+size])
                            for start in range(0, hidden_states.shape[0], size)], dim=0)
                    module.forward = forward
            output = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                max_new_tokens=1, do_sample=False, temperature=None, top_p=None, top_k=None,
                return_dict_in_generate=True, output_scores=True, pad_token_id=self.tokenizer.eos_token_id)
            scores.append(output.scores[0][0].float().cpu())
            del output
            torch.cuda.empty_cache()
        reference, bounded = scores
        logp, logq = reference.log_softmax(-1), bounded.log_softmax(-1)
        kl = float((logp.exp() * (logp - logq)).sum())
        report = {'input_tokens': ids, 'expert_chunk_size': size,
            'reference_top_token': int(reference.argmax()), 'bounded_top_token': int(bounded.argmax()),
            'max_absolute_logit_difference': float((reference-bounded).abs().max()),
            'kl_reference_to_bounded': kl}
        report['passed'] = report['reference_top_token'] == report['bounded_top_token'] and abs(kl) < 0.001
        (self.output_dir/'expert-chunk-probe.json').write_text(json.dumps(report, indent=2))
        if not report['passed']:
            raise RuntimeError('Bounded expert computation did not match the full inference sanity check')

    @torch.inference_mode()
    def verify_chunked_prefill(self):
        """Check the public generation path across more than two prompt chunks."""
        phrase = self.tokenizer.encode('The quick brown fox jumps over the lazy dog. ', add_special_tokens=False)
        length = 2 * self.prefill_chunk_size + 17
        ids = (phrase * (length // len(phrase) + 1))[:length]
        inputs = torch.tensor([ids], device=self.device)
        scores = []
        for chunk in (None, self.prefill_chunk_size):
            output = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                max_new_tokens=1, do_sample=False, temperature=None, top_p=None, top_k=None,
                prefill_chunk_size=chunk, return_dict_in_generate=True, output_scores=True,
                pad_token_id=self.tokenizer.eos_token_id)
            scores.append(output.scores[0][0].float().cpu())
            del output
            torch.cuda.empty_cache()
        reference, chunked = scores
        logp, logq = reference.log_softmax(-1), chunked.log_softmax(-1)
        kl = float((logp.exp() * (logp - logq)).sum())
        report = {'input_tokens': ids, 'chunk_size': self.prefill_chunk_size,
            'reference_top_token': int(reference.argmax()), 'chunked_top_token': int(chunked.argmax()),
            'max_absolute_logit_difference': float((reference - chunked).abs().max()),
            'mean_absolute_logit_difference': float((reference - chunked).abs().mean()),
            'kl_reference_to_chunked': kl}
        report['passed'] = report['reference_top_token'] == report['chunked_top_token'] and abs(kl) < 0.001
        (self.output_dir / 'chunked-prefill-probe.json').write_text(json.dumps(report, indent=2))
        if not report['passed']:
            raise RuntimeError('Chunked prefill did not match the unchunked inference sanity check')

    @torch.inference_mode()
    def verify_context(self, context_tokens):
        """Exercise prefill plus one decoded token at the requested active limit."""
        config = getattr(self.model.config, 'text_config', self.model.config)
        declared = config.max_position_embeddings
        if context_tokens > declared:
            raise ValueError(f'Requested context {context_tokens} exceeds checkpoint limit {declared}')
        phrase = self.tokenizer.encode('A numerical kernel uses matrix inputs and writes an output. ', add_special_tokens=False)
        ids = (phrase * ((context_tokens - 1) // len(phrase) + 1))[:context_tokens - 1]
        inputs = torch.tensor([ids], device=self.device)
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats(self.device)
        output = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
            max_new_tokens=1, do_sample=False, temperature=None, top_p=None, top_k=None,
            return_dict_in_generate=True, output_scores=True, pad_token_id=self.tokenizer.eos_token_id,
            **({'prefill_chunk_size': self.prefill_chunk_size} if self.prefill_chunk_size is not None else {}))
        report = {'requested_context_tokens': context_tokens, 'input_tokens': len(ids),
            'checkpoint_context_limit': declared, 'output_token': int(output.sequences[0, -1]),
            'finite_scores': bool(torch.isfinite(output.scores[0]).all()),
            'elapsed_seconds': time.monotonic() - start,
            'peak_vram_bytes': torch.cuda.max_memory_allocated(self.device)}
        report['passed'] = report['finite_scores'] and output.sequences.shape[-1] == context_tokens
        (self.output_dir / 'context-probe.json').write_text(json.dumps(report, indent=2))
        del output, inputs
        torch.cuda.empty_cache()
        if not report['passed']:
            raise RuntimeError('Actual backend context probe failed')
        return report

    async def __call__(self, input_ids, remaining_tokens):
        return await asyncio.to_thread(self.generate, input_ids, remaining_tokens)

    @torch.inference_mode()
    def generate(self, input_ids, remaining_tokens):
        self.count += 1
        limit = min(self.max_new_tokens, remaining_tokens)
        inputs = torch.tensor([input_ids], device=self.device)
        start = time.monotonic()
        if self.argument_grammar:
            if self.continuation_prefix is None:
                self.argument_processor = self.argument_grammar.processor(len(input_ids))
            elif input_ids != self.continuation_prefix:
                raise RuntimeError('Length continuation changed the grammar prefix')
        output = self.model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
            max_new_tokens=limit, do_sample=True, temperature=self.temperature, top_p=self.top_p, top_k=self.top_k,
            pad_token_id=self.tokenizer.eos_token_id,
            return_dict_in_generate=True, output_scores=True,
            logits_processor=[self.argument_processor] if self.argument_grammar else None,
            **({'prefill_chunk_size': self.prefill_chunk_size} if self.prefill_chunk_size is not None else {}))
        ids = output.sequences[0, len(input_ids):].tolist()
        # Do not re-tokenize decoded text. These are precisely the sampled IDs.
        logps = [float(torch.log_softmax(scores[0].float(), dim=-1)[tid].item())
                 for scores, tid in zip(output.scores, ids, strict=True)]
        eos = self.model.generation_config.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        reason = "stop" if ids[-1] in eos_ids else "length"
        if self.argument_grammar:
            self.continuation_prefix = input_ids + ids if reason == 'length' else None
        result = {"text": self.tokenizer.decode(ids, skip_special_tokens=True),
                  "meta_info": {"output_token_logprobs": [[lp, tid, None] for lp, tid in zip(logps, ids)],
                                "finish_reason": {"type": reason}, "completion_tokens": len(ids)}}
        record = {"input_ids": input_ids, "output": result,
                  "argument_grammar_sha256":self.argument_grammar.sha256 if self.argument_grammar else None,
                  "raw_text": self.tokenizer.decode(ids, skip_special_tokens=False),
                  "elapsed_seconds": time.monotonic()-start,
                  "peak_vram_bytes": torch.cuda.max_memory_allocated(self.device)}
        (self.output_dir / f"generation-{self.count:03d}.json").write_text(json.dumps(record, indent=2))
        print(f"generation {self.count}: {len(ids)} tokens in {record['elapsed_seconds']:.2f}s: {result['text'][:240]}", flush=True)
        # Release generation scores/KV storage before a separate process uses
        # this same GPU for evaluation; retain only the model's resident weights.
        del output, inputs
        torch.cuda.empty_cache()
        return result
