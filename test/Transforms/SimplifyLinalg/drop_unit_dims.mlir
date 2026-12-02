// RUN: dataflow-scheduler-opt --simplify-linalg %s | FileCheck %s

// Tests that unit dimensions of `linalg.generic` ops are dropped, preserving
// discardable attributes.

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#broadcast = affine_map<(d0, d1) -> (d0, 0)>

// CHECK-DAG: #[[$ID2:.+]] = affine_map<(d0, d1) -> (d0, d1)>
// CHECK-DAG: #[[$BCAST:.+]] = affine_map<(d0, d1) -> (d0, 0)>

// CHECK-LABEL: func.func @unit_dim
// CHECK-SAME:    %[[A:.+]]: tensor<1x8xf32>
// CHECK:         %[[C:.+]] = tensor.collapse_shape %[[A]]
// CHECK:         %[[R:.+]] = linalg.generic
// CHECK-SAME:      iterator_types = ["parallel"]
// CHECK-SAME:      ins(%[[C]] : tensor<8xf32>)
// CHECK-SAME:      ktdf_arch.maps_to = "SFU"} {
// CHECK:         }
// CHECK:         %[[E:.+]] = tensor.expand_shape %[[R]]
// CHECK:         return %[[E]]
func.func @unit_dim(%a: tensor<1x8xf32>) -> tensor<1x8xf32> {
  %e = tensor.empty() : tensor<1x8xf32>
  %0 = linalg.generic {indexing_maps = [#id2, #id2],
                       iterator_types = ["parallel", "parallel"]}
       ins(%a : tensor<1x8xf32>) outs(%e : tensor<1x8xf32>)
       attrs = {ktdf_arch.maps_to = "SFU"} {
  ^bb0(%x: f32, %o: f32):
    %n = arith.negf %x : f32
    linalg.yield %n : f32
  } -> tensor<1x8xf32>
  return %0 : tensor<1x8xf32>
}

// Keep the source's unit dimension when it identifies the broadcast direction.
// CHECK-LABEL: func.func @broadcast_unit_dim
// CHECK-SAME:    %[[A:.+]]: tensor<4x1xf32>
// CHECK-NOT:     tensor.collapse_shape
// CHECK:         %[[R:.+]] = linalg.generic
// CHECK-SAME:      indexing_maps = [#[[$BCAST]], #[[$ID2]]]
// CHECK-SAME:      iterator_types = ["parallel", "parallel"]
// CHECK-SAME:      ins(%[[A]] : tensor<4x1xf32>)
// CHECK-NOT:     tensor.expand_shape
// CHECK:         return %[[R]]
func.func @broadcast_unit_dim(%a: tensor<4x1xf32>) -> tensor<4x32xf32> {
  %e = tensor.empty() : tensor<4x32xf32>
  %0 = linalg.generic {indexing_maps = [#broadcast, #id2],
                       iterator_types = ["parallel", "parallel"]}
       ins(%a : tensor<4x1xf32>) outs(%e : tensor<4x32xf32>) {
  ^bb0(%x: f32, %o: f32):
    %n = arith.negf %x : f32
    linalg.yield %n : f32
  } -> tensor<4x32xf32>
  return %0 : tensor<4x32xf32>
}

// A dynamic parallel dimension can also repeat the scalar source.
// CHECK-LABEL: func.func @dynamic_broadcast_unit_dim
// CHECK-SAME:    %[[A:.+]]: tensor<4x1xf32>
// CHECK-NOT:     tensor.collapse_shape
// CHECK:         %[[R:.+]] = linalg.generic
// CHECK-SAME:      indexing_maps = [#[[$BCAST]], #[[$ID2]]]
// CHECK-SAME:      ins(%[[A]] : tensor<4x1xf32>)
// CHECK-NOT:     tensor.expand_shape
// CHECK:         return %[[R]]
func.func @dynamic_broadcast_unit_dim(%a: tensor<4x1xf32>, %e: tensor<4x?xf32>) -> tensor<4x?xf32> {
  %0 = linalg.generic {indexing_maps = [#broadcast, #id2],
                       iterator_types = ["parallel", "parallel"]}
       ins(%a : tensor<4x1xf32>) outs(%e : tensor<4x?xf32>) {
  ^bb0(%x: f32, %o: f32):
    %n = arith.negf %x : f32
    linalg.yield %n : f32
  } -> tensor<4x?xf32>
  return %0 : tensor<4x?xf32>
}

// Constant zero alone is not a broadcast when the omitted loop runs once.
// CHECK-LABEL: func.func @single_iteration_unit_dim
// CHECK-SAME:    %[[A:.+]]: tensor<4x1xf32>
// CHECK:         %[[C:.+]] = tensor.collapse_shape %[[A]]
// CHECK:         %[[R:.+]] = linalg.generic
// CHECK-SAME:      iterator_types = ["parallel"]
// CHECK-SAME:      ins(%[[C]] : tensor<4xf32>)
// CHECK:         %[[E:.+]] = tensor.expand_shape %[[R]]
// CHECK:         return %[[E]]
func.func @single_iteration_unit_dim(%a: tensor<4x1xf32>) -> tensor<4x1xf32> {
  %e = tensor.empty() : tensor<4x1xf32>
  %0 = linalg.generic {indexing_maps = [#broadcast, #id2],
                       iterator_types = ["parallel", "parallel"]}
       ins(%a : tensor<4x1xf32>) outs(%e : tensor<4x1xf32>) {
  ^bb0(%x: f32, %o: f32):
    %n = arith.negf %x : f32
    linalg.yield %n : f32
  } -> tensor<4x1xf32>
  return %0 : tensor<4x1xf32>
}
