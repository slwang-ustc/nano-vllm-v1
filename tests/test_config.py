"""Scheduling limits at construction, simulation and idle policy changes."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from nanovllm import LLM, SamplingParams
from nanovllm.config import Config
from nanovllm.engine.scheduler import Scheduler


class SchedulerLimitTests(unittest.TestCase):
    def config(self, **settings):
        return Config(None, num_kvcache_blocks=2, **settings)

    def test_omitted_budget_tracks_effective_limits(self):
        for flags, expected in [
            ({}, 40960), (dict(max_model_len=1024), 16384),
            (dict(chunked_prefill=True), 16384), (dict(dynamic_chunked_prefill=True), 16384),
            (dict(chunked_prefill=True, max_num_seqs=17000), 17000),
            (dict(max_num_seqs=45000), 45000),
        ]:
            with self.subTest(flags=flags):
                self.assertEqual(self.config(**flags).max_num_batched_tokens, expected)

    def test_explicit_budget_must_cover_sequences_in_every_mode(self):
        for flags in [{}, dict(chunked_prefill=True), dict(dynamic_chunked_prefill=True),
                      dict(adaptive_batching=True)]:
            with self.subTest(flags=flags):
                options = dict(max_model_len=4, max_num_seqs=8, **flags)
                with self.assertRaisesRegex(ValueError, "max_num_batched_tokens.*max_num_seqs"):
                    self.config(max_num_batched_tokens=7, **options)
                for budget in (8, 9):
                    cfg = self.config(max_num_batched_tokens=budget, **options)
                    self.assertEqual(cfg.max_num_batched_tokens, budget)

    def test_only_chunking_relaxes_model_length(self):
        for flags in [{}, dict(adaptive_batching=True)]:
            with self.subTest(flags=flags):
                options = dict(max_model_len=9, max_num_seqs=8, **flags)
                with self.assertRaisesRegex(ValueError, "max_num_batched_tokens.*max_model_len"):
                    self.config(max_num_batched_tokens=8, **options)
                for budget in (9, 10):
                    cfg = self.config(max_num_batched_tokens=budget, **options)
                    self.assertEqual(cfg.max_num_batched_tokens, budget)
                for flag in ("chunked_prefill", "dynamic_chunked_prefill"):
                    cfg = self.config(max_num_batched_tokens=8, **options, **{flag: True})
                    self.assertTrue(cfg.chunked_prefill)
                    self.assertEqual(cfg.max_num_batched_tokens, 8)

    def test_real_model_limit_is_resolved_before_budget(self):
        hf = Mock()
        hf.AutoConfig.from_pretrained.return_value.max_position_embeddings = 1024
        with patch.dict("sys.modules", {"transformers": hf}):
            self.assertEqual(Config(".").max_num_batched_tokens, 16384)
            self.assertEqual(Config(".", max_num_batched_tokens=1024).max_model_len, 1024)
            with self.assertRaisesRegex(ValueError, "max_model_len.*1024"):
                Config(".", max_num_batched_tokens=1023)
            self.assertEqual(Config(".", max_model_len=800, max_num_batched_tokens=800).max_model_len, 800)

    def test_direct_scheduler_construction_checks_limits(self):
        cfg = SimpleNamespace(max_num_batched_tokens=4, max_num_seqs=4, max_model_len=5,
                              kvcache_block_size=256, num_kvcache_blocks=1, eos=-1)
        with self.assertRaisesRegex(ValueError, "max_model_len"):
            Scheduler(cfg)
        cfg.dynamic_chunked_prefill = True
        self.assertTrue(Scheduler(cfg).enable_chunked)
        cfg.max_num_seqs = 5
        with self.assertRaisesRegex(ValueError, "max_num_seqs"):
            Scheduler(cfg)

    def test_failed_policy_change_preserves_cache_metrics_and_configuration(self):
        engine = LLM.simulated(clock=lambda: 0, advance=lambda dt: None, chunked_prefill=True,
                               max_model_len=512, max_num_seqs=2, max_num_batched_tokens=128,
                               num_kvcache_blocks=2)
        prompt, params = [3] * 257, SamplingParams(max_tokens=1)
        engine.generate([prompt], params, False)
        scheduler, config, stats = engine.scheduler, engine._scheduler_config, engine.get_metrics()
        with self.assertRaisesRegex(ValueError, "max_model_len"):
            engine.reset_scheduler(chunked_prefill=False)
        self.assertIs(engine.scheduler, scheduler)
        self.assertIs(engine._scheduler_config, config)
        self.assertTrue(config.chunked_prefill)
        self.assertEqual(engine.get_metrics(), stats)
        engine.generate([prompt], params, False)
        self.assertEqual(engine.get_metrics()["cache"]["cached_tokens"], 256)
        engine.reset_scheduler(chunked_prefill=False, dynamic_chunked_prefill=True)
        self.assertTrue(engine.scheduler.enable_chunked)
        self.assertEqual(engine.get_metrics()["accepted_requests"], 0)
