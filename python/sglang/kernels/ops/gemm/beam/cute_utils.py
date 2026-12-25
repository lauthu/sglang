# SPDX-License-Identifier: Apache-2.0
"""Inline PTX shared by the beam projection and selection kernels."""

from cutlass._mlir.dialects import llvm


def _asm(res_ty, ptx, constraints, operands, *, side_effects=False, loc=None, ip=None):
    return llvm.inline_asm(
        res_ty,
        operands,
        ptx,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
