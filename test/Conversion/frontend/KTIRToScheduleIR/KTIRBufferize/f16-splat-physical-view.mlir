// SPDX-License-Identifier: Apache-2.0
// RUN: dataflow-scheduler-opt %s --ktir-bufferize | FileCheck %s
// Preserve the known contiguous extent without imposing a dtype restriction.
// Splat legalization determines the required load width from the architecture.

// CHECK-LABEL: func.func @f16_splat_view(
// CHECK: memref.reinterpret_cast {{.*}}sizes: [4, 64], strides: [64, 1]
// CHECK: ktdp_lowering.load {{.*}} [1, 64] [1, 0]
// CHECK-SAME: memref<4x64xf16, strided<[64, 1], offset: ?>, "L1">

#memory = affine_set<(r, l) : (r >= 0, 7 - r >= 0, l >= 0, 63 - l >= 0)>
#scalar = affine_set<(r, l) : (r >= 0, 3 - r >= 0, l == 0)>
#identity = affine_map<(r, l) -> (r, l)>

module {
  ktdf_arch.device @sample_device attributes {
    mem_space_mapping = #ktdf_arch.map<#ktdp.memory_space<ct_local> = "L1">
  } import("../../../../Dialect/KTDFArch/sample_device.mlir")

  func.func @f16_splat_view() -> tensor<1x64xf16> {
    %zero = arith.constant 0 : index
    %row = arith.constant 4 : index
    %src = ktdp.construct_memory_view %zero,
        sizes: [8, 64], strides: [64, 1] {
      coordinate_set = #memory, memory_space = #ktdp.memory_space<ct_local>
    } : memref<8x64xf16>
    %tile = ktdp.construct_access_tile %src[%row, %zero] {
      access_tile_set = #scalar, access_tile_order = #identity
    } : memref<8x64xf16> -> !ktdp.access_tile<4x1xindex>
    %value = ktdp_lowering.load %tile[0, 0] [1, 64] [1, 0]
        : !ktdp.access_tile<4x1xindex> -> tensor<1x64xf16>
    return %value : tensor<1x64xf16>
  }
}
