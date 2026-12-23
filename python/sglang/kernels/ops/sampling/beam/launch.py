# SPDX-License-Identifier: Apache-2.0
"""Shared CuTe DSL arithmetic and cooperative launches for beam selection."""

import ctypes
import logging
import struct
import threading
from functools import cache, partial

import cutlass
import torch
from cuda.bindings import driver
from cutlass import Float32, Int32, Int64, cute
from cutlass.base_dsl.common import DSLBaseError
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op

from sglang.kernels.ops.gemm.beam.cute_utils import _asm as _asm
from sglang.kernels.ops.sampling.beam.common import BLOCK, INLINE_GROUPS

logger = logging.getLogger(__name__)


class _RowKernel:
    """Independent CTAs with fixed tensor arguments, bound before graph capture."""

    def __init__(self, kernel, blocks, threads):
        self.kernel = kernel
        self.blocks = blocks
        self.threads = threads

    @cute.jit
    def __call__(self, tensors: tuple, stream: driver.CUstream):
        self.kernel(*tensors).launch(
            grid=[self.blocks, 1, 1], block=[self.threads, 1, 1], stream=stream
        )


def bind_row_kernel(kernel, blocks, *tensors, threads=BLOCK):
    """Keep the compiled executor and its borrowed buffers alive together."""
    compiled = cute.compile(
        _RowKernel(kernel, blocks, threads),
        tuple(from_dlpack(t, enable_tvm_ffi=True) for t in tensors),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
    return partial(compiled, tensors)


@cute.jit
def view(addr: Int64, dtype: cutlass.Constexpr):
    ptr = cute.make_ptr(dtype, addr, cute.AddressSpace.gmem)
    return cute.make_tensor(ptr, cute.make_layout(2**31 - 1))


@cute.jit
def group_arg(
    params: tuple, base: cutlass.Constexpr, stride: cutlass.Constexpr, group: Int32
):
    # With a table, the last parameter is the address of the first record.
    # Otherwise every record is inline and all parameter offsets are static.
    header = len(params) - 1
    if cutlass.const_expr(base >= header):
        records = view(params[header], Int64)
        value = records[group * stride + (base - header)]
    else:
        value = params[base]
        for i in cutlass.range_constexpr(1, INLINE_GROUPS):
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
            block=[BLOCK, 1, 1],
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


# Keep launch and occupancy on the same validated grid for each specialization.
_BEAM_SMEM_BYTES = 18 * 1024


class BeamSmem(cutlass.memory.SmemAllocator):
    """Check the raw driver launch budget while tracing each cooperative kernel."""

    def __init__(self):
        super().__init__()
        self.used = 0

    @dsl_user_op
    def allocate_tensor(self, dtype, layout, byte_alignment, *, loc=None, ip=None):
        # All beam allocations are static. CuTe's generated host launcher infers
        # this size automatically, but the cooperative driver launch bypasses it.
        align = max(byte_alignment, dtype.width // 8)
        self.used = (self.used + align - 1) // align * align
        self.used += cute.size_in_bytes(dtype, layout, loc=loc, ip=ip)
        if self.used > _BEAM_SMEM_BYTES:
            raise ValueError(f"Beam kernel requires {self.used} shared memory bytes")
        return super().allocate_tensor(dtype, layout, byte_alignment, loc=loc, ip=ip)


class _BeamKernel:
    """Compile with CuTe and submit that same kernel through CUDA Python.

    One request can have several device pointers and row offsets. Passing the
    tuple through the scalar adapter on every call is expensive. Resolve the
    function and its exact argument layout once. The launch accepts either
    inline records or a pointer to the device descriptor table.
    """

    _smem = _BEAM_SMEM_BYTES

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
                self.function, BLOCK, self._smem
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

    def launch(self, params, grid):
        stream = driver.CUstream(torch._C._cuda_getCurrentRawStream(self.device.index))
        cfg = (
            self.function,
            *grid,
            1,
            BLOCK,
            1,
            1,
            self._smem,
            stream,
            self._args.bind(params),
        )
        _check(driver.cuLaunchCooperativeKernel(*cfg))


@cache
def _check_grid_workspace(device):
    """Check the cooperative launch ABI once, before dereferencing the barrier.

    All CTAs must see the same non-null, word-aligned workspace. This checks
    the register convention without reading an untrusted device address.
    """
    # Create the CUDA context before probing the cooperative grid ABI.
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
