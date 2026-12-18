import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.beam_search.batch_tail import BeamTail, BeamTailEntry
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _req(beam: bool):
    return SimpleNamespace(beam_group=SimpleNamespace() if beam else None)


def _decode_batch(reqs, members=2):
    entries, start = [], 0
    for i, req in enumerate(reqs):
        if req.beam_group is not None:
            entries.append(BeamTailEntry(req.beam_group, i, start, start + members))
            start += members
    tail = BeamTail(num_base_rows=len(reqs), entries=entries) if entries else None
    batch = SimpleNamespace(beam_tail=tail, forward_mode=ForwardMode.DECODE, reqs=reqs)
    return batch, start


class TestLogitsCapture(CustomTestCase):
    def test_beam_only_batches_preserve_tile_stats_until_fallback(self):
        for leaders, trie in [
            ([True], True),
            ([True, True], False),
            ([False, True], True),
        ]:
            with self.subTest(leaders=leaders, trie=trie):
                batch, tail = _decode_batch([_req(x) for x in leaders])
                n = len(leaders)
                rows = n + tail
                stats = torch.zeros((rows, 3), dtype=torch.int64)
                logits = torch.randn((rows, 8))
                output = LogitsProcessorOutput(
                    next_token_logits=logits, beam_tile_stats=stats
                )
                forward = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    positions=torch.zeros(rows),
                    beam=SimpleNamespace(
                        trie_levels=torch.ones(rows) if trie else None
                    ),
                )
                norm = torch.randn((rows, 2 if trie else 5))
                merge = Mock(return_value=norm)
                module = "sglang.kernels.ops.gemm.trie_head_projection"
                with patch.dict(
                    "sys.modules", {module: SimpleNamespace(merge_tile_stats=merge)}
                ):
                    capture_pre_sample_logits(batch, forward, output)
                    capture = output.beam
                    self.assertIsNone(output.beam_tile_stats)
                    if all(leaders):
                        self.assertIs(capture.projection_tile_stats, stats)
                        self.assertIsNone(capture.leader_normalizer)
                        merge.assert_not_called()
                        capture.ensure_normalizers(pack_tile_max=not trie)
                    self.assertIsNone(capture.projection_tile_stats)
                    self.assertTrue(
                        torch.equal(capture.leader_normalizer, norm[:n][leaders])
                    )
                    self.assertTrue(torch.equal(capture.tail_normalizer, norm[n:]))
                    capture.ensure_normalizers(pack_tile_max=not trie)
                    merge.assert_called_once_with(stats, pack_tile_max=not trie)

    def test_mixed_decode_capture_survives_in_place_sampling(self):
        batch, num_tail = _decode_batch([_req(False), _req(True)])
        logits = torch.randn((2 + num_tail, 4))
        leader_row = logits[1].clone()
        output = LogitsProcessorOutput(
            next_token_logits=logits, beam_normalizer=torch.randn((2 + num_tail, 2))
        )
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, positions=torch.zeros(2 + num_tail)
        )
        capture_pre_sample_logits(batch, forward_batch, output)
        output.next_token_logits.mul_(0)
        self.assertTrue(torch.equal(output.beam.leader_logits[0], leader_row))

    def test_beam_only_capture_shares_leader_and_tail_storage(self):
        batch, num_tail = _decode_batch([_req(True), _req(True)])
        n = len(batch.reqs)
        logits = torch.randn((n + num_tail, 4))
        norm = torch.randn((n + num_tail, 2))
        output = LogitsProcessorOutput(next_token_logits=logits, beam_normalizer=norm)
        forward = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, positions=torch.zeros(n + num_tail)
        )
        capture_pre_sample_logits(batch, forward, output)
        capture = output.beam
        self.assertEqual(capture.leader_logits.data_ptr(), logits.data_ptr())
        self.assertEqual(capture.tail_logits.data_ptr(), logits[n:].data_ptr())
        self.assertEqual(capture.leader_normalizer.data_ptr(), norm.data_ptr())
        self.assertEqual(capture.tail_normalizer.data_ptr(), norm[n:].data_ptr())


if __name__ == "__main__":
    unittest.main()
