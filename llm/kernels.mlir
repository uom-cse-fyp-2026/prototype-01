module {
  func.func @nm_p01_guard(%peak: f64, %residual: f64, %peak_limit: f64, %residual_limit: f64) -> i32 {
    %a = arith.cmpf ole, %peak, %peak_limit : f64
    %b = arith.cmpf ole, %residual, %residual_limit : f64
    %both = arith.andi %a, %b : i1
    %ok = arith.extui %both : i1 to i32
    return %ok : i32
  }

  // Score of the 8-bit path: fast * (1 - error)^k, compared with the FP32 path's score.
  func.func @nm_p01_score(%fast: f64, %slow: f64, %error: f64, %k: index) -> i32 {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %unit = arith.constant 1.0 : f64
    %keep = arith.subf %unit, %error : f64
    %accuracy = scf.for %i = %zero to %k step %one iter_args(%acc = %unit) -> f64 {
      %next = arith.mulf %acc, %keep : f64
      scf.yield %next : f64
    }
    %score = arith.mulf %fast, %accuracy : f64
    %better = arith.cmpf ogt, %score, %slow : f64
    %result = arith.extui %better : i1 to i32
    return %result : i32
  }

  func.func @nm_p01_dot(%x: memref<?xf32>, %w: memref<?xf32>, %width: index) -> f32
      attributes { llvm.emit_c_interface } {
    %zero = arith.constant 0 : index
    %stride = arith.constant 8 : index
    %initial = arith.constant dense<0.0> : vector<8xf32>
    %vec = scf.for %i = %zero to %width step %stride iter_args(%sum = %initial) -> vector<8xf32> {
      %a = vector.load %x[%i] : memref<?xf32>, vector<8xf32>
      %b = vector.load %w[%i] : memref<?xf32>, vector<8xf32>
      %prod = arith.mulf %a, %b : vector<8xf32>
      %next = arith.addf %sum, %prod : vector<8xf32>
      scf.yield %next : vector<8xf32>
    }
    %value = vector.reduction <add>, %vec : vector<8xf32> into f32
    return %value : f32
  }
}
