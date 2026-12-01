// SPDX-License-Identifier: Apache-2.0
// RUN: dataflow-scheduler-opt %s --apply-device-patterns=groups=post_scheduling --custom-linalg-bufferization | FileCheck %s
// RUN: dataflow-scheduler-opt %s --pass-pipeline='builtin.module(func.func(apply-device-patterns{groups=post_scheduling}),custom-linalg-bufferization,func.func(apply-device-patterns{groups=post_scheduling}),custom-linalg-bufferization)' | FileCheck %s
// RUN: dataflow-scheduler-opt %s --apply-device-patterns=groups=post_scheduling --custom-linalg-bufferization | FileCheck %s --check-prefix=COUNT

// A compute-side splat must end in a register before arithmetic reads it.
// Preserve FIFO order and materialize every splat, including a second operand.
// Reapplying the passes is harmless and never duplicates FIFO reads.
#id = affine_map<(d0) -> (d0)>

module {
  ktdf_arch.device @sample_device import("../../Dialect/KTDFArch/sample_device.mlir")

  // CHECK-LABEL: func.func @splat_second_operand
  // COUNT-LABEL: func.func @splat_second_operand
  // COUNT-COUNT-2: ktdf.read_from_fifo
  // COUNT-NOT: ktdf.read_from_fifo
  func.func @splat_second_operand() {
    %slots:3 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>, !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>, !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf32>
    ktdf.pipeline {
      ktdf.stage depends_in(none) depends_out(none) {
        // CHECK: %[[PLAIN:.*]] = ktdf.read_from_fifo %{{.*}}#0
        // CHECK-SAME: -> memref<32xf32>
        // CHECK-NEXT: %[[SPLAT:.*]] = ktdf.read_from_fifo %{{.*}}#1 {splat
        // CHECK-SAME: -> memref<32xf32>
        // CHECK-NEXT: %[[REG:.*]] = memref.alloc() : memref<32xf32, "SFU_REG">
        // CHECK-NEXT: memref.copy %[[SPLAT]], %[[REG]]
        %plain = ktdf.read_from_fifo %slots#0 : <"L1LU" -> "SFU", 32xf32> -> tensor<32xf32>
        %splat = ktdf.read_from_fifo %slots#1 {splat = #ktdf.splat<first_subsimd_lane_to_each_subsimd>} : <"L1LU" -> "SFU", 32xf32> -> tensor<32xf32>
        %init = tensor.empty() : tensor<32xf32>
        // CHECK: %[[OUT:.*]] = memref.alloc() : memref<32xf32, "SFU_REG">
        // CHECK: linalg.generic
        // CHECK-SAME: ins(%[[PLAIN]], %[[REG]] : memref<32xf32>, memref<32xf32, "SFU_REG">)
        // CHECK-SAME: outs(%[[OUT]] : memref<32xf32, "SFU_REG">)
        // CHECK: arith.subf
        %result = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]}
            ins(%plain, %splat : tensor<32xf32>, tensor<32xf32>) outs(%init : tensor<32xf32>) {
          ^bb0(%a: f32, %b: f32, %out: f32):
            %diff = arith.subf %a, %b : f32
            linalg.yield %diff : f32
        } -> tensor<32xf32>
        // CHECK: ktdf.write_to_fifo %[[OUT]], %{{.*}}#2
        ktdf.write_to_fifo %result, %slots#2 : tensor<32xf32>, <"SFU" -> "L1SU", 32xf32>
      } {applicable_units = ["SFU"]}
    }
    // CHECK-NOT: bufferization.to_tensor
    return
  }

  // CHECK-LABEL: func.func @two_splat_operands
  // COUNT-LABEL: func.func @two_splat_operands
  // COUNT-COUNT-2: ktdf.read_from_fifo
  // COUNT-NOT: ktdf.read_from_fifo
  func.func @two_splat_operands() {
    %slots:3 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>, !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>, !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf32>
    ktdf.pipeline {
      ktdf.stage depends_in(none) depends_out(none) {
        // CHECK: %[[READ0:.*]] = ktdf.read_from_fifo %{{.*}}#0 {splat
        // CHECK-SAME: -> memref<32xf32>
        // CHECK-NEXT: %[[REG0:.*]] = memref.alloc() : memref<32xf32, "SFU_REG">
        // CHECK-NEXT: memref.copy %[[READ0]], %[[REG0]]
        // CHECK-NEXT: %[[READ1:.*]] = ktdf.read_from_fifo %{{.*}}#1 {splat
        // CHECK-SAME: -> memref<32xf32>
        // CHECK-NEXT: %[[REG1:.*]] = memref.alloc() : memref<32xf32, "SFU_REG">
        // CHECK-NEXT: memref.copy %[[READ1]], %[[REG1]]
        %lhs = ktdf.read_from_fifo %slots#0 {splat = #ktdf.splat<first_subsimd_lane_to_each_subsimd>} : <"L1LU" -> "SFU", 32xf32> -> tensor<32xf32>
        %rhs = ktdf.read_from_fifo %slots#1 {splat = #ktdf.splat<first_subsimd_lane_to_each_subsimd>} : <"L1LU" -> "SFU", 32xf32> -> tensor<32xf32>
        %init = tensor.empty() : tensor<32xf32>
        // CHECK: linalg.generic
        // CHECK-SAME: ins(%[[REG0]], %[[REG1]] : memref<32xf32, "SFU_REG">, memref<32xf32, "SFU_REG">)
        %result = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]}
            ins(%lhs, %rhs : tensor<32xf32>, tensor<32xf32>) outs(%init : tensor<32xf32>) {
          ^bb0(%a: f32, %b: f32, %out: f32):
            %sum = arith.addf %a, %b : f32
            linalg.yield %sum : f32
        } -> tensor<32xf32>
        ktdf.write_to_fifo %result, %slots#2 : tensor<32xf32>, <"SFU" -> "L1SU", 32xf32>
      } {applicable_units = ["SFU"]}
    }
    // CHECK-NOT: bufferization.to_tensor
    return
  }

  // A sibling used twice is still one FIFO read after bufferization.
  // CHECK-LABEL: func.func @repeated_sibling_input
  // COUNT-LABEL: func.func @repeated_sibling_input
  // COUNT-COUNT-2: ktdf.read_from_fifo
  // COUNT-NOT: ktdf.read_from_fifo
  func.func @repeated_sibling_input() {
    %slots:3 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>, !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>, !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf32>
    ktdf.pipeline {
      ktdf.stage depends_in(none) depends_out(none) {
        // CHECK: %[[REPEATED_SPLAT:.*]] = ktdf.read_from_fifo %{{.*}}#0 {splat
        // CHECK-SAME: -> memref<32xf32>
        // CHECK-NEXT: %[[REPEATED_REG:.*]] = memref.alloc() : memref<32xf32, "SFU_REG">
        // CHECK-NEXT: memref.copy %[[REPEATED_SPLAT]], %[[REPEATED_REG]]
        // CHECK-NEXT: %[[REPEATED_PLAIN:.*]] = ktdf.read_from_fifo %{{.*}}#1
        // CHECK-SAME: -> memref<32xf32>
        %splat = ktdf.read_from_fifo %slots#0 {splat = #ktdf.splat<first_subsimd_lane_to_each_subsimd>} : <"L1LU" -> "SFU", 32xf32> -> tensor<32xf32>
        %plain = ktdf.read_from_fifo %slots#1 : <"L1LU" -> "SFU", 32xf32> -> tensor<32xf32>
        %init = tensor.empty() : tensor<32xf32>
        // CHECK: linalg.generic
        // CHECK-SAME: ins(%[[REPEATED_REG]], %[[REPEATED_PLAIN]], %[[REPEATED_PLAIN]] : memref<32xf32, "SFU_REG">, memref<32xf32>, memref<32xf32>)
        %result = linalg.generic {indexing_maps = [#id, #id, #id, #id], iterator_types = ["parallel"]}
            ins(%splat, %plain, %plain : tensor<32xf32>, tensor<32xf32>, tensor<32xf32>) outs(%init : tensor<32xf32>) {
          ^bb0(%a: f32, %b: f32, %c: f32, %out: f32):
            %sum = arith.addf %b, %c : f32
            %diff = arith.subf %a, %sum : f32
            linalg.yield %diff : f32
        } -> tensor<32xf32>
        ktdf.write_to_fifo %result, %slots#2 : tensor<32xf32>, <"SFU" -> "L1SU", 32xf32>
      } {applicable_units = ["SFU"]}
    }
    return
  }

  // An already bufferized generic must receive the same materialization.
  // CHECK-LABEL: func.func @memref_splat
  // COUNT-LABEL: func.func @memref_splat
  // COUNT-COUNT-1: ktdf.read_from_fifo
  // COUNT-NOT: ktdf.read_from_fifo
  func.func @memref_splat(%other: memref<32xf32, "SFU_REG">, %out: memref<32xf32, "SFU_REG">) {
    %slot = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>
    ktdf.pipeline {
      ktdf.stage depends_in(none) depends_out(none) {
        // CHECK: %[[READ:.*]] = ktdf.read_from_fifo
        // CHECK-NEXT: %[[BUF:.*]] = memref.alloc() : memref<32xf32, "SFU_REG">
        // CHECK-NEXT: memref.copy %[[READ]], %[[BUF]]
        %read = ktdf.read_from_fifo %slot {splat = #ktdf.splat<first_subsimd_lane_to_each_subsimd>} : <"L1LU" -> "SFU", 32xf32> -> memref<32xf32>
        // CHECK: linalg.generic
        // CHECK-SAME: ins(%[[BUF]], %{{.*}} : memref<32xf32, "SFU_REG">, memref<32xf32, "SFU_REG">)
        linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]}
            ins(%read, %other : memref<32xf32>, memref<32xf32, "SFU_REG">) outs(%out : memref<32xf32, "SFU_REG">) {
          ^bb0(%a: f32, %b: f32, %o: f32):
            %sum = arith.addf %a, %b : f32
            linalg.yield %sum : f32
        }
      } {applicable_units = ["SFU"]}
    }
    return
  }

  // A read already ending in a copy does not need another register or copy.
  // CHECK-LABEL: func.func @already_materialized
  // CHECK-NOT: memref.alloc
  // COUNT-LABEL: func.func @already_materialized
  // COUNT-COUNT-1: ktdf.read_from_fifo
  // COUNT-NOT: ktdf.read_from_fifo
  func.func @already_materialized(%reg: memref<32xf32, "SFU_REG">, %other: memref<32xf32, "SFU_REG">, %out: memref<32xf32, "SFU_REG">) {
    %slot = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>
    ktdf.pipeline {
      ktdf.stage depends_in(none) depends_out(none) {
        // CHECK: %[[KEPT_READ:.*]] = ktdf.read_from_fifo
        // CHECK-NEXT: memref.copy %[[KEPT_READ]], %{{.*}}
        // CHECK-NOT: memref.alloc
        // CHECK-NOT: memref.copy
        %read = ktdf.read_from_fifo %slot {splat = #ktdf.splat<first_subsimd_lane_to_each_subsimd>} : <"L1LU" -> "SFU", 32xf32> -> memref<32xf32>
        memref.copy %read, %reg : memref<32xf32> to memref<32xf32, "SFU_REG">
        linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]}
            ins(%reg, %other : memref<32xf32, "SFU_REG">, memref<32xf32, "SFU_REG">) outs(%out : memref<32xf32, "SFU_REG">) {
          ^bb0(%a: f32, %b: f32, %o: f32):
            %sum = arith.addf %a, %b : f32
            linalg.yield %sum : f32
        }
      } {applicable_units = ["SFU"]}
    }
    // CHECK: return
    return
  }

  // CHECK-LABEL: func.func @ordinary_reads
  // COUNT-LABEL: func.func @ordinary_reads
  // COUNT-COUNT-2: ktdf.read_from_fifo
  // COUNT-NOT: ktdf.read_from_fifo
  // CHECK-NOT: memref.alloc
  func.func @ordinary_reads() {
    %slots:3 = ktdf.fifo.allocate() -> !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>, !ktdf.fifo.slot<"L1LU" -> "SFU", 32xf32>, !ktdf.fifo.slot<"SFU" -> "L1SU", 32xf32>
    ktdf.pipeline {
      ktdf.stage depends_in(none) depends_out(none) {
        %lhs = ktdf.read_from_fifo %slots#0 : <"L1LU" -> "SFU", 32xf32> -> tensor<32xf32>
        %rhs = ktdf.read_from_fifo %slots#1 : <"L1LU" -> "SFU", 32xf32> -> tensor<32xf32>
        %init = tensor.empty() : tensor<32xf32>
        // CHECK: linalg.generic
        // CHECK-SAME: ins(%{{.*}}, %{{.*}} : tensor<32xf32>, tensor<32xf32>)
        // CHECK-NOT: memref.alloc
        %result = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]}
            ins(%lhs, %rhs : tensor<32xf32>, tensor<32xf32>) outs(%init : tensor<32xf32>) {
          ^bb0(%a: f32, %b: f32, %out: f32):
            %sum = arith.addf %a, %b : f32
            linalg.yield %sum : f32
        } -> tensor<32xf32>
        ktdf.write_to_fifo %result, %slots#2 : tensor<32xf32>, <"SFU" -> "L1SU", 32xf32>
      } {applicable_units = ["SFU"]}
    }
    // CHECK: return
    return
  }
}
