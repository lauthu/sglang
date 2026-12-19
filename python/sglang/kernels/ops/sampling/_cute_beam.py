# SPDX-License-Identifier: Apache-2.0
"""Shared CuTe DSL arithmetic and cooperative launches for beam selection."""

import ctypes
import logging
import math
import struct
import threading
from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings import driver
from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.base_dsl.common import DSLBaseError
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.sampling._single_beam import MAX_GROUPS

logger = logging.getLogger(__name__)
_THREADS = 256


def _asm(
    res_ty,
    ptx: str,
    constraints: str,
    operands,
    *,
    side_effects=False,
    loc=None,
    ip=None,
):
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


@cute.jit
def view(addr: Int64, dtype: cutlass.Constexpr):
    ptr = cute.make_ptr(dtype, addr, cute.AddressSpace.gmem)
    return cute.make_tensor(ptr, cute.make_layout(2147483647))


@cute.jit
def group_arg(
    params: tuple, base: cutlass.Constexpr, stride: cutlass.Constexpr, group: Int32
):
    value = params[base]
    for i in cutlass.range_constexpr(1, MAX_GROUPS):
        value = params[base + i * stride] if group == i else value
    return value


# Keep the rounding boundaries of the original projection even if the
# compiler contracts multiply/add pairs differently between architectures.
@dsl_user_op
def _rn(op, *values, loc=None, ip=None):
    args = [Float32(x).ir_value(loc=loc, ip=ip) for x in values]
    source = ", ".join(f"${i + 1}" for i in range(len(args)))
    return Float32(
        _asm(
            T.f32(),
            f"{op} $0, {source};",
            "=f" + ",f" * len(args),
            args,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def add_rn(a, b):
    return _rn("add.rn.f32", a, b)


@cute.jit
def sub_rn(a, b):
    return _rn("sub.rn.f32", a, b)


@cute.jit
def mul_rn(a, b):
    return _rn("mul.rn.f32", a, b)


@cute.jit
def fma_rn(a, b, c):
    return _rn("fma.rn.f32", a, b, c)


@cute.jit
def exp_fast(x):
    return _rn("ex2.approx.ftz.f32", mul_rn(x, Float32(1.4426950408889634)))


@cute.jit
def log_fast(x):
    return mul_rn(_rn("lg2.approx.ftz.f32", x), Float32(0.6931471805599453))


@cute.jit
def merge_pair(mx, sx, my, sy, mode):
    m = cute.arch.fmax(mx, my)
    scale = Float32(0.0) if m == Float32(-math.inf) else m
    a = exp_fast(sub_rn(mx, scale))
    b = exp_fast(sub_rn(my, scale))
    x = mul_rn(sx, a)
    y = mul_rn(sy, b)
    s = add_rn(x, y)
    if mode == 0:
        s = fma_rn(sx, a, y)
    elif mode == 1:
        s = fma_rn(sy, b, x)
    return m, s


@cute.jit
def butterfly(m, s, mode, levels: cutlass.Constexpr):
    for k in cutlass.range_constexpr(levels):
        mx = cute.arch.shuffle_sync_bfly(m, offset=1 << k)
        sx = cute.arch.shuffle_sync_bfly(s, offset=1 << k)
        m, s = merge_pair(m, s, mx, sx, mode)
    return m, s


@cute.jit
def reduce_row(stats, offset, warp, mode, tiles):
    """Reduce interleaved (max, shifted sum) pairs. The offset counts pairs."""
    t = cute.arch.thread_idx()[0]
    m = Float32(-math.inf)
    s = Float32(0.0)
    i = t
    while i < tiles:
        j = Int64(offset + i) * Int64(2)
        m, s = merge_pair(m, s, stats[j], stats[j + 1], mode % 3)
        i += _THREADS
    m, s = butterfly(m, s, mode // 3 % 3, 5)
    if t % 32 == 0:
        warp[(t // 32) * 2] = m
        warp[(t // 32) * 2 + 1] = s
    cute.arch.sync_threads()
    if t < 32:
        m = Float32(-math.inf)
        s = Float32(0.0)
        if t < 8:
            m = warp[2 * t]
            s = warp[2 * t + 1]
        m, s = butterfly(m, s, mode // 9, 3)
        if t == 0:
            warp[0] = m
            warp[1] = Float32(0.0) if m == Float32(-math.inf) else log_fast(s)
    cute.arch.sync_threads()
    m = warp[0]
    s = warp[1]
    cute.arch.sync_threads()
    return m, s


@dsl_user_op
def _grid_barrier_address(*, loc=None, ip=None) -> Int64:
    # CUDA cooperative_groups/details/driver_abi.h defines the grid workspace
    # as {size, barrier}, with its address in envreg1 (high) and envreg2 (low).
    return Int64(
        _asm(
            T.i64(),
            "{ .reg .u32 lo, hi; mov.u32 lo, %envreg2; mov.u32 hi, %envreg1; "
            "mov.b64 $0, {lo, hi}; add.u64 $0, $0, 4; }",
            "=l",
            [],
            loc=loc,
            ip=ip,
        )
    )


class _GridWorkspaceProbe:
    @cute.kernel
    def addresses(self, params: tuple):
        if cute.arch.thread_idx()[0] == 0:
            x, y, _ = cute.arch.block_idx()
            out = view(params[0], Int64)
            out[x + y * 2] = _grid_barrier_address()


class ReductionProbe:
    @cute.kernel
    def reduction_modes(self, params: tuple):
        row, mode, _ = cute.arch.block_idx()
        n = cute.arch.grid_dim()[0]
        stats = view(params[0], Float32)
        out = view(params[1], Float32)
        tiles = Int32(params[2])
        smem = cutlass.memory.SmemAllocator()
        warp = smem.allocate_tensor(Float32, cute.make_layout(16), byte_alignment=8)
        m, s = reduce_row(stats, Int64(row) * Int64(tiles), warp, mode, tiles)
        if cute.arch.thread_idx()[0] == 0:
            index = (mode * n + row) * 2
            out[index] = m
            out[index + 1] = s

    def probe(self, stats, out):
        fn = compile_beam(self.reduction_modes, 3, stats.device)
        if fn is None:
            raise RuntimeError("Cannot compile the CuTe row reduction")
        fn.launch(
            [stats.data_ptr(), out.data_ptr(), stats.shape[1]],
            (len(stats), 27),
            cooperative=False,
        )


class _Entry:
    """Describe one CuTe kernel with a uniform by-value Int64 argument layout."""

    def __init__(self, kernel, smem, min_blocks):
        self.kernel = kernel
        self.smem = smem
        self.min_blocks = min_blocks

    @cute.jit
    def __call__(self, params: tuple, blocks: Int32, groups: Int32):
        self.kernel(params).launch(
            grid=[blocks, groups, 1],
            block=[_THREADS, 1, 1],
            smem=self.smem,
            cooperative=True,
            min_blocks_per_mp=self.min_blocks,
        )


def _check(result):
    status, *values = result
    if status != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"Beam CUDA driver failed: {status}")
    return values[0] if len(values) == 1 else values


class _LaunchArgs(threading.local):
    """Reuse the host argument array. CUDA copies all values at launch."""

    def __init__(self, count, offsets):
        self.pack = struct.Struct(f"={count}q")
        self.words = ctypes.create_string_buffer(self.pack.size)
        base = ctypes.addressof(self.words)
        self.pointers = (ctypes.c_void_p * len(offsets))(
            *(base + offset for offset in offsets)
        )

    def bind(self, params):
        self.pack.pack_into(self.words, 0, *params)
        return ctypes.addressof(self.pointers)


class _BeamKernel:
    """Compile with CuTe and submit that same kernel through CUDA Python.

    One request can have several device pointers and row offsets. Passing the
    tuple through the scalar adapter on every call is expensive. Resolve the
    function and its exact argument layout once, then use by-value arguments
    without a device-side metadata tensor or an extra launch.
    """

    # Fits the largest union of histogram/order storage, reduction scratch
    # and warp state. Use the same byte count for compilation and occupancy.
    _smem = 18 * 1024

    def __init__(self, kernel, count, device, min_blocks):
        self.device = device
        props = torch.cuda.get_device_properties(device)
        if not _check(
            driver.cuDeviceGetAttribute(
                driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH,
                device.index,
            )
        ):
            raise RuntimeError("Device does not support cooperative launches")
        module = cute.compile(
            _Entry(kernel, self._smem, min_blocks),
            tuple(Int64(0) for _ in range(count)),
            Int32(1),
            Int32(1),
        )
        # Keep the library alive through every captured graph replay.
        self.executor = module.to(device.index)
        libraries = self.executor.jit_module.cuda_library
        if len(libraries) != 1:
            raise RuntimeError("Expected one CuTe beam library")
        library = driver.CUlibrary(int(libraries[0]))
        if _check(driver.cuLibraryGetKernelCount(library)) != 1:
            raise RuntimeError("Expected one kernel in the CuTe beam library")
        (handle,) = _check(driver.cuLibraryEnumerateKernels(1, library))
        self.function = _check(driver.cuKernelGetFunction(handle))
        resident = _check(
            driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                self.function, _THREADS, self._smem
            )
        )
        self.capacity = resident * props.multi_processor_count
        offsets = []
        size = 0
        while size < count * 8:
            offset, nbytes = _check(
                driver.cuFuncGetParamInfo(self.function, len(offsets))
            )
            if offset != size or nbytes not in (8, count * 8):
                raise RuntimeError("Unexpected CuTe beam kernel argument layout")
            offsets.append(offset)
            size += nbytes
        if size != count * 8:
            raise RuntimeError("Incorrect size of CuTe beam kernel arguments")
        self._args = _LaunchArgs(count, offsets)

    def launch(self, params, grid, cooperative=True):
        stream = driver.CUstream(torch.cuda.current_stream(self.device).cuda_stream)
        cfg = (
            self.function,
            *grid,
            1,
            _THREADS,
            1,
            1,
            self._smem,
            stream,
            self._args.bind(params),
        )
        if cooperative:
            _check(driver.cuLaunchCooperativeKernel(*cfg))
        else:
            # Calibration uses independent rows without any grid rendezvous.
            _check(driver.cuLaunchKernel(*cfg, 0))


@cache
def _check_grid_workspace(device):
    """Check the cooperative launch ABI once, before dereferencing the barrier.

    All CTAs must see the same non-null, word-aligned workspace. This checks
    the register convention without reading an untrusted device address.
    """
    # Establish the CUDA context even if calibration is the first GPU operation.
    addresses = torch.empty(4, dtype=torch.int64, device=device)
    probe = _BeamKernel(_GridWorkspaceProbe().addresses, 1, device, 0)
    probe.launch([addresses.data_ptr()], (2, 2))
    values = addresses.tolist()
    return values[0] > 4 and values[0] % 4 == 0 and len(set(values)) == 1


@cache
def compile_beam(kernel, count, device, min_blocks_per_mp=0):
    """Only a pre-launch rejection is safe to retry with the original selector."""
    try:
        with torch.cuda.device(device):
            if not _check_grid_workspace(device):
                raise RuntimeError("Incompatible CUDA cooperative grid workspace")
            return _BeamKernel(kernel, count, device, min_blocks_per_mp)
    except (
        DSLBaseError,
        RuntimeError,
        OSError,
        AttributeError,
        ValueError,
        TypeError,
    ) as exc:
        logger.warning(
            "Failed to compile CuTe beam selector %s: %s", kernel, exc, exc_info=True
        )
        return None
