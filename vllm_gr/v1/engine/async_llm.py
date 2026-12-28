# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compatibility import for :mod:`vllm_gr.v1.engine.compat.frontend`."""

import sys

from vllm_gr.v1.engine.compat import frontend as _impl

sys.modules[__name__] = _impl
