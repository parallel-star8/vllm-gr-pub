# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Host and disabled loading do not require either built-in accelerator backend."""

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_cpu_and_disabled_loader_without_accelerator_dependencies(tmp_path: Path) -> None:
    code = r"""
import importlib.abc
import sys
from pathlib import Path
import torch
import vllm.logger

blocked = ("vllm_gr.constraints.cuda_backend", "vllm_gr.constraints.npu_backend",
           "vllm_gr.constraints.npu_tables", "vllm_gr.ops.cuda", "vllm_gr.ops.npu")
class BlockAccelerators(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + ".") for name in blocked):
            raise ImportError("unselected accelerator dependency: " + fullname)
sys.meta_path.insert(0, BlockAccelerators())
from vllm_gr.config import ConstraintBackendKind, ConstraintTableSpec
from vllm_gr.constraints import load_constraint_backend
from vllm_gr.constraints.artifact import save_constraint_table_artifact
from tests.constraints.test_table import make_table

assert load_constraint_backend(ConstraintTableSpec(enabled=False), device=None,
                               vocab_size=0, dtype=None, max_rows=0) is None
assert "vllm_gr.constraints.cpu_backend" not in sys.modules
artifact = make_table()
path = Path(sys.argv[1])
digest = save_constraint_table_artifact(artifact, path)
config = ConstraintTableSpec(enabled=True, backend=ConstraintBackendKind.CPU, path=str(path),
                            artifact_digest=digest, tokenizer_digest=artifact.metadata.tokenizer_digest,
                            max_top_k=2)
backend = load_constraint_backend(config, device=torch.device("cpu"), vocab_size=6,
                                  dtype=torch.float32, max_rows=2)
assert backend.info.backend is ConstraintBackendKind.CPU
backend.close()
assert not any(name == prefix or name.startswith(prefix + ".")
               for name in sys.modules for prefix in blocked)
"""
    subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "table.safetensors")], check=True, timeout=60
    )
