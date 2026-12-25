"""CPU tests for text targets, diagnostic summaries and observed query shapes."""
from contextlib import redirect_stdout
import csv
from io import StringIO
import json
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tests.gpu.__main__ import main
from tests.gpu.cases import Case, cases_for
from tests.gpu.numerics import controls, protocol, text_cases
from tests.gpu.plan import inputs, offline_check
from tests.gpu.report import annotate_shapes, summarize, write_comparison


class NumericsTests(unittest.TestCase):
    def test_legacy_defaults_and_cold_control_inputs(self):
        self.assertEqual(protocol("chunk")["reference"], "bulk")
        self.assertEqual(protocol("prefix")["arithmetic"], "native")
        self.assertEqual(protocol("tp")["reference"], "single")
        self.assertEqual(protocol("graph")["reference"], "eager")
        for group in ("prefix", "chunk", "pressure", "large"):
            for case in cases_for(group):
                isolated = list(controls(case))
                self.assertEqual([c.prompts[0] for c in isolated], case.prompts)
                self.assertEqual([c.outputs[0] for c in isolated], case.outputs)
                for single in isolated:
                    self.assertFalse(single.chunked)
                    self.assertIsNone(single.logical_blocks)
                    self.assertEqual(single.max_seqs, 1)
                    self.assertEqual(single.budget, len(single.prompts[0]) + len(single.outputs[0]))
            cpu = offline_check(group, isolated=True)
            self.assertEqual(cpu["steps"], cpu["positions"])
            for stats in cpu["cases"].values():
                self.assertEqual((stats["cache"]["cached_tokens"], stats["preemptions"]), (0, 0))

    def test_text_keeps_whitespace_and_scores_only_held_out_tokens(self):
        with TemporaryDirectory() as tmp, patch("tests.gpu.execute.select_devices", side_effect=AssertionError):
            source = Path(tmp) / "input.txt"
            source.write_text("  输入代码\n\nxy\n")
            tokenizer = Mock()
            tokenizer.encode.side_effect = lambda s, add_special_tokens: SimpleNamespace(ids=list(map(ord, s)))
            stub = SimpleNamespace(Tokenizer=SimpleNamespace(from_file=lambda name: tokenizer))
            with patch.dict("sys.modules", tokenizers=stub, torch=None), \
                    patch("tests.gpu.preflight.inspect_model", return_value={}), redirect_stdout(StringIO()) as log:
                cases = inputs("text", model=tmp, text_file=source, target_tokens=2)
                self.assertEqual(cases[0]["prompts"], [list(map(ord, "  输入"))])
                self.assertEqual(cases[0]["outputs"], [list(map(ord, "代码"))])
                self.assertEqual(cases[1]["outputs"], [[ord("y")]])
                main(["check", "--model", tmp, "--group", "text", "--text-file", str(source), "--target-tokens", "2"])
                self.assertEqual(json.loads(log.getvalue())["positions"], 3)
                for text in ("  \n", "x", "y" * 2051):
                    source.write_text(text)
                    with self.assertRaises(ValueError):
                        text_cases(tmp, source, 2)
                for count in (0, 256):
                    with self.assertRaises(ValueError):
                        text_cases(tmp, source, count)

    def test_reference_row_counts_include_graph_padding_and_decode(self):
        case = Case("demo", [[3, 5, 7]], [[2, 9]])
        for mode, expected in (("bulk", [(4, 2), (4, 2)]), ("incremental", [(3, 1), (1, 1)]),
                               ("prefix", [(3, 1), (4, 1)]), ("engine", [(3, 1), (1, 1)])):
            rows = [dict(source="reference", request=0, position=i, context_tokens=i+3,
                         batch_tokens=n, graph_bucket=None, head_rows=1) for i, n in enumerate((3, 1))]
            annotate_shapes([case], [dict(comparisons=rows)], mode)
            self.assertEqual([(r["reference_tokens"], r["reference_head_rows"]) for r in rows], expected)
            self.assertEqual(rows[1]["same_row_counts"], mode in ("incremental", "engine"))
        rows[1].update(batch_tokens=3, head_rows=3, graph_bucket=4)
        annotate_shapes([case], [dict(comparisons=rows)], "eager")
        self.assertEqual((rows[1]["executed_tokens"], rows[1]["reference_tokens"]), (4, 3))
        self.assertFalse(rows[1]["same_row_counts"])

    def test_ppl_is_token_weighted_and_never_reported_for_synthetic_inputs(self):
        def sample(pos, p, source="reference"):
            return dict(source=source, position=pos, reference_logprob=log(p), actual_logprob=log(p / 2),
                        logprob_delta=-log(2), total_variation=.1, kl_ref_actual=.2, top1_match=True,
                        cosine=1., max_abs=0., relative_l2=0., passed=True, review_reasons=[])

        rows = [dict(case="a", comparisons=[sample(0, .5), sample(1, .25)]),
                dict(case="b", comparisons=[sample(0, .125), sample(0, .1, "cold")])]
        self.assertNotIn("actual_conditional_ppl", summarize(rows)["reference"])
        stats = summarize(rows, text=True)
        self.assertEqual(stats["reference"]["first"]["positions"], 2)
        self.assertEqual(stats["reference"]["subsequent"]["positions"], 1)
        self.assertAlmostEqual(stats["reference"]["reference_conditional_ppl"], 4.)
        self.assertAlmostEqual(stats["reference"]["actual_conditional_ppl"], 8.)
        self.assertNotIn("actual_conditional_ppl", stats["cold"])
        with TemporaryDirectory() as tmp:
            report = write_comparison(Path(tmp), rows, {"text": True})
            self.assertEqual(report["by_source"], stats)
            with (Path(tmp) / "positions.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 4)
