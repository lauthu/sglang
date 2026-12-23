import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.beam_search.batch_tail import BeamTail, BeamTailEntry
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_output_head import (
    BeamTrieOutputHead,
    _fused_projection,
)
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
    def test_full_k1_replay_trims_tile_stats_or_chunked_normalizer(self):
        from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
            BeamDecodeCudaGraphRunner,
        )

        config = TrieOutputHeadConfig("", 1, 2, 3)
        processor = SimpleNamespace(
            beam_trie_output_head=BeamTrieOutputHead(
                config, vocab_size=8, chunk_size=3
            ),
            use_fp32_lm_head=True,
            final_logit_softcapping=None,
            logit_scale=None,
        )
        hidden, depths = torch.ones(2, 1), torch.tensor([1, 2])
        weight = torch.arange(8, dtype=torch.float32).view(-1, 1)
        logits, stats = weight[3:7].view(2, 2), torch.arange(2).view(2, 1)
        module = "sglang.kernels.ops.gemm.beam.trie_head_projection"
        full = Mock(return_value=(logits, stats))

        def replay():
            head = _fused_projection(processor, hidden, weight, depths)
            torch.testing.assert_close(head.logits, logits)
            output = LogitsProcessorOutput(
                next_token_logits=head.logits[:1],
                beam_normalizer=head.normalizer,
                beam_tile_stats=head.tile_stats,
            )
            return BeamDecodeCudaGraphRunner._process_output_after_replay(
                SimpleNamespace(raw_num_token=1), output, None
            )

        with patch.dict(
            "sys.modules", {module: SimpleNamespace(fused_trie_head_project=full)}
        ):
            out = replay()
            full.assert_called_once_with(
                hidden,
                weight,
                depths,
                vocab_size=8,
                token_start=1,
                codebook_size=2,
                num_codebooks=3,
                logit_scale=None,
                defer_merge=True,
            )
            torch.testing.assert_close(out.beam_tile_stats, stats[:1])
            self.assertIsNone(out.beam_normalizer)
            full.side_effect = torch.cuda.OutOfMemoryError
            out = replay()
            self.assertIsNone(out.beam_tile_stats)
            torch.testing.assert_close(out.beam_normalizer.sum(1), weight.logsumexp(0))

    def test_beam_only_batches_preserve_tile_stats_until_fallback(self):
        for leaders in ([True], [True, True], [False, True, False, True]):
            with self.subTest(leaders=leaders):
                batch, tail = _decode_batch([_req(x) for x in leaders])
                n = len(leaders)
                rows = n + tail
                stats = torch.zeros((rows, 3), dtype=torch.int64)
                norm = torch.arange(2 * rows, dtype=torch.float32).view(rows, 2)
                output = LogitsProcessorOutput(
                    next_token_logits=torch.randn(rows, 8), beam_tile_stats=stats
                )
                forward = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE, positions=torch.zeros(rows)
                )
                # Stub only the CUDA merge on CPU. Verify actual leader and tail
                # indices, including disjoint leader rows in the mixed case.
                merge = Mock(return_value=norm)
                module = "sglang.kernels.ops.gemm.beam.trie_head_projection"
                with patch.dict(
                    "sys.modules", {module: SimpleNamespace(merge_tile_stats=merge)}
                ):
                    capture_pre_sample_logits(batch, forward, output)
                    capture = output.beam
                    self.assertIsNone(output.beam_tile_stats)
                    if all(leaders):
                        self.assertIs(capture.tile_stats, stats)
                        self.assertIsNone(capture.leader_normalizer)
                        self.assertIsNone(capture.tail_normalizer)
                        merge.assert_not_called()
                        capture.ensure_normalizers()
                    self.assertIsNone(capture.tile_stats)
                    torch.testing.assert_close(
                        capture.leader_normalizer, norm[:n][leaders], atol=0, rtol=0
                    )
                    torch.testing.assert_close(
                        capture.tail_normalizer, norm[n:], atol=0, rtol=0
                    )
                    capture.ensure_normalizers()
                    merge.assert_called_once_with(stats, pack_tile_max=False)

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
