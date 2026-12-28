"""Drive the real engine with fixed token histories, observing rank-zero logits."""
from copy import copy
from unittest.mock import patch

from nanovllm import LLM, SamplingParams

from .cases import Case, check_case
from .logits import compare_logits, load_logits


class Replay:
    """Record reservations before the engine commits them. Never change the model."""

    def __init__(self, engine, case, capture, graph):
        self.engine = engine
        self.case = case
        self.capture = capture
        self.graph = graph
        self.ids = {}
        self.steps = []
        self.logits = [[] for _ in case.prompts]

    def dispatch(self, method, seqs):
        bm = self.engine.scheduler.block_manager
        rows, selected, forced = [], [], []
        for i, seq in enumerate(seqs):
            request = self.ids[seq.seq_id]
            sample = seq.num_context_tokens == len(seq)
            rows.append(dict(request=request, cached=seq.num_cached_tokens, new=seq.num_new_tokens,
                             table=list(seq.block_table), refs=[bm.blocks[b].ref_count for b in seq.block_table],
                             sample=sample))
            if sample:
                selected.append(i)
                forced.append(self.case.outputs[request][seq.num_completion_tokens])
        step = dict(rows=rows, graph_enabled=self.graph, graph_bucket=None)
        self.steps.append(step)
        if not self.capture:
            # CPU control path, including generated tokens that complete a prefix.
            return forced, selected

        import torch

        def sample(logits, temperatures):
            if not selected or logits.ndim != 2 or logits.shape[0] != len(selected):
                raise AssertionError("Unexpected LM head rows")
            expected = temperatures.new_tensor([seqs[i].temperature for i in selected])
            torch.testing.assert_close(temperatures, expected)
            batch = logits.detach().float().cpu()
            if not torch.isfinite(batch).all():
                raise ValueError("Non-finite logits")
            for i, row in zip(selected, batch, strict=True):
                self.logits[rows[i]["request"]].append(row)
            return torch.tensor(forced, dtype=torch.long, device="cpu")

        runner = self.engine.model_runner
        with patch.object(runner, "sampler", sample):
            tokens, indices = self.original_call(method, seqs)
        step["graph_bucket"] = runner.last_bucket
        if tokens != forced or indices != selected:
            raise AssertionError("Incorrect output IDs or sampled row order")
        return tokens, indices

    def run(self):
        engine, case = self.engine, self.case
        if not engine.is_finished():
            raise RuntimeError("Previous workload is still active")
        # Limit the logical scheduler only. Keep the profiled KV tensors and graph buffers.
        cfg = copy(engine._scheduler_config)
        if case.logical_blocks is not None:
            if case.logical_blocks > cfg.num_kvcache_blocks:
                raise ValueError("Insufficient physical blocks for pressure case")
            cfg.num_kvcache_blocks = case.logical_blocks
        if case.max_seqs > cfg.max_num_seqs or case.budget > cfg.max_num_batched_tokens:
            raise ValueError("Case exceeds the profiled engine limits")
        cfg.max_num_seqs, cfg.max_num_batched_tokens = case.max_seqs, case.budget
        cfg.chunked_prefill = case.chunked
        if not case.chunked:
            cfg.max_model_len = min(cfg.max_model_len, case.budget)
        capacity = cfg.num_kvcache_blocks * cfg.kvcache_block_size
        for prompt, output in zip(case.prompts, case.outputs, strict=True):
            total = len(prompt) + len(output)
            if total > cfg.max_model_len:
                raise ValueError(f"{case.name} needs {total} tokens but max_model_len is {cfg.max_model_len}")
            if total - 1 > capacity:
                raise ValueError(f"{case.name} needs {total - 1} KV slots but the KV cache holds {capacity}")
        original = engine._scheduler_config
        engine._init_scheduler(cfg, engine._clock)
        engine._scheduler_config = original
        completed = {}
        self.original_call = engine.model_runner.call
        with patch.object(engine.model_runner, "call", self.dispatch):
            for turn in range(256):
                for i, arrival in enumerate(case.arrivals):
                    if turn == arrival:
                        params = SamplingParams(max_tokens=len(case.outputs[i]), ignore_eos=True,
                                                temperature=0.5 + 0.01 * i)
                        self.ids[engine.add_request(case.prompts[i], params)] = i
                if engine.is_finished():
                    if len(self.ids) == len(case.prompts):
                        break
                    continue
                finished, _ = engine.step()
                for request, tokens in finished:
                    if request in completed or tokens != case.outputs[self.ids[request]]:
                        raise AssertionError(f"Lost, duplicated or misrouted output for request {request}")
                    completed[request] = tokens
            else:
                raise RuntimeError(f"{case.name} exceeded 256 steps")
        if completed.keys() != self.ids.keys():
            raise AssertionError("Not all requests completed")
        bm = engine.scheduler.block_manager
        if bm.pending_block_ids or any(b.ref_count for b in bm.blocks):
            raise AssertionError("Outstanding KV references or pending writes")
        metrics = engine.get_metrics()
        check_case(case, self.steps, metrics)
        if self.capture:
            for rows, output in zip(self.logits, case.outputs, strict=True):
                if len(rows) != len(output):
                    raise AssertionError("Missing pre-sampling logits")
        return metrics


def check_cpu(cases):
    """Check fixture expectations using actual scheduling and no model execution."""
    engine = LLM.simulated(clock=lambda: 0., advance=lambda _: None,
                           max_num_batched_tokens=16384, max_num_seqs=64, max_model_len=8192)
    try:
        results = {}
        for case in cases:
            replay = Replay(engine, case, capture=False, graph=False)
            metrics = replay.run()
            results[case.name] = dict(steps=metrics["steps"], samples=metrics["output_tokens"],
                                      prefill=metrics["scheduled_prefill_tokens"],
                                      decode=metrics["scheduled_decode_tokens"],
                                      preemptions=metrics["preemptions"], cache=metrics["cache"])
        return results
    finally:
        engine.exit()


def compare_rows(case: Case, tensors, baseline, source="reference"):
    """Score exactly the observed next token at each fixed-history position."""
    result = []
    pairs = zip(baseline, tensors, case.prompts, case.outputs, strict=True)
    for i, (ref, got, prompt, targets) in enumerate(pairs):
        for pos, (a, b, target) in enumerate(zip(ref, got, targets, strict=True)):
            result.append(dict(source=source, request=i, position=pos, context_tokens=len(prompt) + pos,
                               **compare_logits(a, b, target_id=target)))
    return result


def comparisons(case: Case, tensors, reference, cold):
    """Compare all sampled positions, including a separate cold run for each shared row."""
    result = []
    if reference is not None:
        result.extend(compare_rows(case, tensors, load_logits(reference, case)))
    if case.name.startswith("shared-"):
        result.extend(compare_rows(case, tensors, [cold[i] for i in range(len(tensors))], "cold"))
    return result
