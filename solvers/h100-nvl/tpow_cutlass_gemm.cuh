// CUTLASS 3.9.2 Hopper (sm_90a) TMA + wgmma INT8 GEMM with fused TPoW-v1 q(c, b) EVT epilogue.
// Eliminates the int32 C HBM write-back and reload completely: int32 accumulators stay in registers,
// add per-channel bias[j] via zero-SMEM Sm90ColBroadcast (or Sm90RowBroadcast), apply exact
// q(c, b) = int8(((uint32_t(c) + b) * 0x9E3779B1u) >> 24), and TMA-store int8 D directly.
#pragma once

#ifndef NDEBUG
#define NDEBUG
#endif

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

#include "cutlass/cutlass.h"
#include "cutlass/array.h"
#include "cutlass/numeric_types.h"
#include "cutlass/numeric_conversion.h"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/kernel_hardware_info.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler_params.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_load_tma_warpspecialized.hpp"
#include "cutlass/epilogue/fusion/sm90_visitor_compute_tma_warpspecialized.hpp"
#include "cute/tensor.hpp"

#include "tpow_device.cuh"

namespace tpow_cutlass {

// Bit-exact TPoW-v1 requantization compute functor for CUTLASS Sm90Compute EVT node.
// Inputs are Array<int32_t, N> (identity conversion from int32 accumulator and int32-aliased uint32 bias).
// Output is Array<int8_t, N> (identity conversion to int8_t output, no clamping or float rounding).
template <class T>
struct TpowRequantOp;

template <int N>
struct TpowRequantOp<cutlass::Array<int32_t, N>> {
    CUTLASS_HOST_DEVICE
    cutlass::Array<int8_t, N> operator()(
        cutlass::Array<int32_t, N> const& acc,
        cutlass::Array<int32_t, N> const& bias) const {
        cutlass::Array<int8_t, N> out;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) {
            uint32_t v = static_cast<uint32_t>(acc[i]) * tpow::Q_MUL + static_cast<uint32_t>(bias[i]);
            out[i] = static_cast<int8_t>(static_cast<uint8_t>(v >> 24));
        }
        return out;
    }
};

// Column-major D orientation:
//   D^T (M=out x N=rows, ColMajor) = W (M=out x K=in, RowMajor) * X^T (K=in x N=rows, ColMajor)
//   Since X and D are stored row-major [rows, dim], viewing them as ColMajor [dim, rows] requires
//   ZERO transposes, and bias[m] uses zero-SMEM Sm90ColBroadcast along M!
template <
    class TileShape,
    class ClusterShape,
    class MainloopSchedule,
    class EpilogueSchedule,
    class TileScheduler = cutlass::gemm::PersistentScheduler,
    class ElemB = int8_t,
    class EpilogueTileType = cutlass::epilogue::collective::EpilogueTileAuto
>
struct FusedGemmColMajor {
    using ElementA = int8_t;
    using LayoutA  = cutlass::layout::RowMajor;
    static constexpr int AlignmentA = 16;

    using ElementB = ElemB;
    using LayoutB  = cutlass::layout::ColumnMajor;
    static constexpr int AlignmentB = 16;

    using ElementAccumulator = int32_t;
    using ElementCompute     = int32_t;
    using ElementC           = void;
    using LayoutC            = cutlass::layout::ColumnMajor;
    static constexpr int AlignmentC = 16;

    using ElementD = int8_t;
    using LayoutD  = cutlass::layout::ColumnMajor;
    static constexpr int AlignmentD = 16;

    using BiasBroadcast = cutlass::epilogue::fusion::Sm90ColBroadcast<
        0,
        TileShape,
        int32_t,
        int32_t,
        cute::Stride<cute::_1, cute::_0, cute::_0>
    >;

    using FusionEvt = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<
            TpowRequantOp,
            ElementD,
            ElementCompute,
            cutlass::FloatRoundStyle::round_to_nearest
        >,
        cutlass::epilogue::fusion::Sm90AccFetch,
        BiasBroadcast
    >;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
        TileShape, ClusterShape,
        EpilogueTileType,
        ElementAccumulator, ElementCompute,
        ElementC, LayoutC, AlignmentC,
        ElementD, LayoutD, AlignmentD,
        EpilogueSchedule,
        FusionEvt
    >::CollectiveOp;

    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
        ElementA, LayoutA, AlignmentA,
        ElementB, LayoutB, AlignmentB,
        ElementAccumulator,
        TileShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<
            static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        MainloopSchedule
    >::CollectiveOp;

    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
        cute::Shape<int, int, int, int>,
        CollectiveMainloop,
        CollectiveEpilogue,
        TileScheduler
    >;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
    using StrideA = typename Gemm::GemmKernel::StrideA;
    using StrideB = typename Gemm::GemmKernel::StrideB;
    using StrideC = typename Gemm::GemmKernel::StrideC;
    using StrideD = typename Gemm::GemmKernel::StrideD;
    using RasterOrderOptions = typename cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90Params::RasterOrderOptions;

    static typename Gemm::Arguments make_args(
        int out_dim, int rows, int in_dim,
        const int8_t* w, const int8_t* x, const uint32_t* bias, int8_t* d,
        const cutlass::KernelHardwareInfo& hw_info,
        int max_swizzle = 1,
        RasterOrderOptions raster = RasterOrderOptions::Heuristic) {

        auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(out_dim, in_dim, 1));
        auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(rows, in_dim, 1));
        auto stride_C = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(out_dim, rows, 1));
        auto stride_D = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(out_dim, rows, 1));

        typename FusionEvt::Arguments evt_args{
            {},  // Sm90AccFetch
            { reinterpret_cast<const int32_t*>(bias), int32_t(0), {cute::_1{}, cute::_0{}, cute::_0{}} },
            {}   // Sm90Compute
        };

        typename Gemm::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {out_dim, rows, in_dim, 1},
            { w, stride_A, reinterpret_cast<const ElementB*>(x), stride_B },
            { evt_args, nullptr, stride_C, d, stride_D },
            hw_info
        };
        args.scheduler.max_swizzle_size = max_swizzle;
        args.scheduler.raster_order = raster;
        return args;
    }

    static size_t workspace_size(
        int out_dim, int rows, int in_dim,
        const int8_t* w, const int8_t* x, const uint32_t* bias, int8_t* d,
        const cutlass::KernelHardwareInfo& hw_info) {
        auto args = make_args(out_dim, rows, in_dim, w, x, bias, d, hw_info);
        return Gemm::get_workspace_size(args);
    }

    struct CachedOp {
        Gemm op{};
        bool ready = false;
        bool needs_reinit = false;
        typename Gemm::Arguments args{};
        void* workspace = nullptr;

        int init(int out_dim, int rows, int in_dim,
                 const int8_t* w, const int8_t* x, const uint32_t* bias, int8_t* d,
                 void* ws, const cutlass::KernelHardwareInfo& hw_info,
                 cudaStream_t stream,
                 int max_swizzle = 1,
                 RasterOrderOptions raster = RasterOrderOptions::Heuristic) {
            args = make_args(out_dim, rows, in_dim, w, x, bias, d, hw_info, max_swizzle, raster);
            workspace = ws;
            needs_reinit = (Gemm::get_workspace_size(args) > 0);
            cutlass::Status st = op.can_implement(args);
            if (st != cutlass::Status::kSuccess) {
                std::fprintf(stderr, "cutlass can_implement failed: %d\n", int(st));
                return -1;
            }
            st = op.initialize(args, ws, stream);
            if (st != cutlass::Status::kSuccess) {
                std::fprintf(stderr, "cutlass initialize failed: %d\n", int(st));
                return -1;
            }
            ready = true;
            return 0;
        }

        int run(cudaStream_t stream) {
            if (needs_reinit) {
                cutlass::Status st = op.initialize(args, workspace, stream);
                if (st != cutlass::Status::kSuccess) return -1;
            }
            cutlass::Status st = op.run(stream);
            if (st != cutlass::Status::kSuccess) {
                std::fprintf(stderr, "cutlass run failed: %d\n", int(st));
                return -1;
            }
            return 0;
        }
    };

    static int run(
        int out_dim, int rows, int in_dim,
        const int8_t* w, const int8_t* x, const uint32_t* bias, int8_t* d,
        void* workspace, const cutlass::KernelHardwareInfo& hw_info,
        cudaStream_t stream,
        int max_swizzle = 1,
        RasterOrderOptions raster = RasterOrderOptions::Heuristic) {
        Gemm gemm_op;
        auto args = make_args(out_dim, rows, in_dim, w, x, bias, d, hw_info, max_swizzle, raster);
        cutlass::Status st = gemm_op.initialize(args, workspace, stream);
        if (st != cutlass::Status::kSuccess) {
            std::fprintf(stderr, "cutlass initialize failed: %d\n", int(st));
            return -1;
        }
        st = gemm_op.run(stream);
        if (st != cutlass::Status::kSuccess) {
            std::fprintf(stderr, "cutlass run failed: %d\n", int(st));
            return -1;
        }
        return 0;
    }
};

// Row-major D orientation (ideal for Layer 5 Head where out_dim = 32 < 64):
//   D (M=rows x N=out, RowMajor) = X (M=rows x K=in, RowMajor) * W^T (K=in x N=out, ColMajor)
//   Uses Sm90RowBroadcast along M to broadcast per-output bias[n] (0..31) across all rows!
template <
    class TileShape,
    class ClusterShape,
    class MainloopSchedule,
    class EpilogueSchedule,
    class TileScheduler = cutlass::gemm::PersistentScheduler,
    class ElemA = int8_t,
    class EpilogueTileType = cutlass::epilogue::collective::EpilogueTileAuto
>
struct FusedGemmRowMajor {
    using ElementA = ElemA;
    using LayoutA  = cutlass::layout::RowMajor;
    static constexpr int AlignmentA = 16;

    using ElementB = int8_t;
    using LayoutB  = cutlass::layout::ColumnMajor;
    static constexpr int AlignmentB = 16;

    using ElementAccumulator = int32_t;
    using ElementCompute     = int32_t;
    using ElementC           = void;
    using LayoutC            = cutlass::layout::RowMajor;
    static constexpr int AlignmentC = 16;

    using ElementD = int8_t;
    using LayoutD  = cutlass::layout::RowMajor;
    static constexpr int AlignmentD = 16;

    using BiasBroadcast = cutlass::epilogue::fusion::Sm90RowBroadcast<
        0,
        TileShape,
        int32_t,
        int32_t,
        cute::Stride<cute::_0, cute::_1, cute::_0>
    >;

    using FusionEvt = cutlass::epilogue::fusion::Sm90EVT<
        cutlass::epilogue::fusion::Sm90Compute<
            TpowRequantOp,
            ElementD,
            ElementCompute,
            cutlass::FloatRoundStyle::round_to_nearest
        >,
        cutlass::epilogue::fusion::Sm90AccFetch,
        BiasBroadcast
    >;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
        TileShape, ClusterShape,
        EpilogueTileType,
        ElementAccumulator, ElementCompute,
        ElementC, LayoutC, AlignmentC,
        ElementD, LayoutD, AlignmentD,
        EpilogueSchedule,
        FusionEvt
    >::CollectiveOp;

    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp,
        ElementA, LayoutA, AlignmentA,
        ElementB, LayoutB, AlignmentB,
        ElementAccumulator,
        TileShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<
            static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>,
        MainloopSchedule
    >::CollectiveOp;

    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
        cute::Shape<int, int, int, int>,
        CollectiveMainloop,
        CollectiveEpilogue,
        TileScheduler
    >;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
    using StrideA = typename Gemm::GemmKernel::StrideA;
    using StrideB = typename Gemm::GemmKernel::StrideB;
    using StrideC = typename Gemm::GemmKernel::StrideC;
    using StrideD = typename Gemm::GemmKernel::StrideD;
    using RasterOrderOptions = typename cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90Params::RasterOrderOptions;

    static typename Gemm::Arguments make_args(
        int rows, int out_dim, int in_dim,
        const int8_t* x, const int8_t* w, const uint32_t* bias, int8_t* d,
        const cutlass::KernelHardwareInfo& hw_info,
        int max_swizzle = 1,
        RasterOrderOptions raster = RasterOrderOptions::Heuristic) {

        auto stride_A = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(rows, in_dim, 1));
        auto stride_B = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(out_dim, in_dim, 1));
        auto stride_C = cutlass::make_cute_packed_stride(StrideC{}, cute::make_shape(rows, out_dim, 1));
        auto stride_D = cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(rows, out_dim, 1));

        typename FusionEvt::Arguments evt_args{
            {},
            { reinterpret_cast<const int32_t*>(bias), int32_t(0), {cute::_0{}, cute::_1{}, cute::_0{}} },
            {}
        };

        typename Gemm::Arguments args{
            cutlass::gemm::GemmUniversalMode::kGemm,
            {rows, out_dim, in_dim, 1},
            { reinterpret_cast<const ElementA*>(x), stride_A, w, stride_B },
            { evt_args, nullptr, stride_C, d, stride_D },
            hw_info
        };
        args.scheduler.max_swizzle_size = max_swizzle;
        args.scheduler.raster_order = raster;
        return args;
    }

    struct CachedOp {
        Gemm op{};
        bool ready = false;
        bool needs_reinit = false;
        typename Gemm::Arguments args{};
        void* workspace = nullptr;

        int init(int rows, int out_dim, int in_dim,
                 const int8_t* x, const int8_t* w, const uint32_t* bias, int8_t* d,
                 void* ws, const cutlass::KernelHardwareInfo& hw_info,
                 cudaStream_t stream,
                 int max_swizzle = 1,
                 RasterOrderOptions raster = RasterOrderOptions::Heuristic) {
            args = make_args(rows, out_dim, in_dim, x, w, bias, d, hw_info, max_swizzle, raster);
            workspace = ws;
            needs_reinit = (Gemm::get_workspace_size(args) > 0);
            cutlass::Status st = op.can_implement(args);
            if (st != cutlass::Status::kSuccess) {
                std::fprintf(stderr, "cutlass RM can_implement failed: %d\n", int(st));
                return -1;
            }
            st = op.initialize(args, ws, stream);
            if (st != cutlass::Status::kSuccess) {
                std::fprintf(stderr, "cutlass RM initialize failed: %d\n", int(st));
                return -1;
            }
            ready = true;
            return 0;
        }

        int run(cudaStream_t stream) {
            if (needs_reinit) {
                cutlass::Status st = op.initialize(args, workspace, stream);
                if (st != cutlass::Status::kSuccess) return -1;
            }
            cutlass::Status st = op.run(stream);
            if (st != cutlass::Status::kSuccess) {
                std::fprintf(stderr, "cutlass RM run failed: %d\n", int(st));
                return -1;
            }
            return 0;
        }
    };
};

}  // namespace tpow_cutlass
