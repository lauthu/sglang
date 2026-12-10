# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Out-of-tree SGLang scheduler plugin (`sglang.srt.plugins`) for GR/SID beam search."""

from sglang_sid_scheduler_plugin.hooks import (
    around_calc_priority,
    around_get_internal_state,
    around_get_new_batch_prefill,
    around_get_num_allocatable_reqs,
    around_process_batch_result,
    around_run_batch,
    around_shortest_prefill_chunk_limit,
    around_should_defer_prefill,
    register_plugin,
)
from sglang_sid_scheduler_plugin.policy import (
    RunningSidSnapshot,
    WaitingHeadSnapshot,
    compute_mid_chunk_short_reservation,
    compute_sid_adaptive_chunk_size,
    compute_wave_prefill_token_cap,
    inspect_running_sid,
    inspect_waiting_head,
)
from sglang_sid_scheduler_plugin.state import STATE, SidSchedulerState

__all__ = [
    "RunningSidSnapshot",
    "STATE",
    "SidSchedulerState",
    "WaitingHeadSnapshot",
    "around_calc_priority",
    "around_get_internal_state",
    "around_get_new_batch_prefill",
    "around_get_num_allocatable_reqs",
    "around_process_batch_result",
    "around_run_batch",
    "around_shortest_prefill_chunk_limit",
    "around_should_defer_prefill",
    "compute_mid_chunk_short_reservation",
    "compute_sid_adaptive_chunk_size",
    "compute_wave_prefill_token_cap",
    "inspect_running_sid",
    "inspect_waiting_head",
    "register_plugin",
]
