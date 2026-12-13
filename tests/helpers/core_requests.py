# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Submit complete GR sessions through bare CPU Core fixtures."""

from typing import Any

from vllm_gr.v1.engine.core import _handle_submit_gr_session


def submit_gr_batch(core: Any, batch: Any) -> None:
    _handle_submit_gr_session(core, batch)
