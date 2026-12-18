import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.beam_search.batch_tail import BeamTail, BeamTailEntry
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.beam_search.trie_output_head import normalize_trie_logits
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
    def test_beam_only_batches_preserve_vocab_logits_until_fallback(self):
        for leaders in ([True], [True, True], [False, True]):
            with self.subTest(leaders=leaders):
                batch, tail = _decode_batch([_req(x) for x in leaders])
                n = len(leaders)
                rows = n + tail
                # Row i has i+1 equal maxima at i. Both columns of the
                # normalizer distinguish a misplaced leader or tail row.
                peak = torch.arange(rows, dtype=torch.float32)
                vocab_logits = torch.where(
                    torch.arange(16) <= peak[:, None], peak[:, None], -torch.inf
                ).bfloat16()
                norm = torch.stack((peak, torch.log(peak + 1)), dim=1)
                output = LogitsProcessorOutput(
                    next_token_logits=vocab_logits[:, :8].float().contiguous(),
                    beam_vocab_logits=vocab_logits,
                )
                forward = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    positions=torch.zeros(rows),
                    beam=SimpleNamespace(trie_levels=torch.ones(rows)),
                )
                with patch(
                    "sglang.srt.beam_search.trie_output_head.normalize_trie_logits",
                    wraps=normalize_trie_logits,
                ) as normalize:
                    capture_pre_sample_logits(batch, forward, output)
                    capture = output.beam
                    self.assertIsNone(output.beam_vocab_logits)
                    if all(leaders):
                        self.assertIs(capture.vocab_logits, vocab_logits)
                        self.assertIsNone(capture.leader_normalizer)
                        self.assertIsNone(capture.tail_normalizer)
                        normalize.assert_not_called()
                        capture.ensure_normalizers()
                    self.assertIsNone(capture.vocab_logits)
                    torch.testing.assert_close(
                        capture.leader_normalizer, norm[:n][leaders], atol=0, rtol=0
                    )
                    torch.testing.assert_close(
                        capture.tail_normalizer, norm[n:], atol=0, rtol=0
                    )
                    capture.ensure_normalizers()
                    normalize.assert_called_once_with(vocab_logits)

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
