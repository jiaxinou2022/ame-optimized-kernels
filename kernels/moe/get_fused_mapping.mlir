// Linear histogram, AME row-prefix scan, and exact TileKernels single-block
// route ordering. Random global histogram updates use scalar indexed stores;
// AME handles 16-element initialization and the regular prefix-scan work.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>

module attributes {llvm.target_triple = "riscv64-unknown-elf", llvm.data_layout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"} {
  func.func @ame_get_fused_mapping(
      %routes: !llvm.ptr, %pe: !llvm.ptr, %pt: !llvm.ptr,
      %pr: !llvm.ptr, %inverse: !llvm.ptr, %starts: !llvm.ptr,
      %ends: !llvm.ptr, %sizes: !llvm.ptr,
      %n: i64, %k: i64, %experts: i64, %capacity: i64,
      %alignment: i64) -> i32 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c3 = arith.constant 3 : i64
    %c4 = arith.constant 4 : i64
    %c15 = arith.constant 15 : i64
    %c16 = arith.constant 16 : i64
    %c31 = arith.constant 31 : i64
    %c32 = arith.constant 32 : i64
    %c256 = arith.constant 256 : i64
    %c512 = arith.constant 512 : i64
    %c1024 = arith.constant 1024 : i64
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %minus1 = arith.constant -1 : i32
    %bad_capacity = arith.constant 2 : i32
    %unsupported = arith.constant 78 : i32
    %unavailable = arith.constant 77 : i32
    %dtype = arith.constant 1073741856 : i64
    %length = arith.muli %n, %k : i64
    %e_round = arith.addi %experts, %c15 : i64
    %e_blocks = arith.divui %e_round, %c16 : i64
    %padded_experts = arith.muli %e_blocks, %c16 : i64
    %m_blocks = arith.divui %capacity, %c16 : i64
    %m_full = arith.muli %m_blocks, %c16 : i64
    %l_blocks = arith.divui %length, %c16 : i64
    %l_full = arith.muli %l_blocks, %c16 : i64
    %counts = llvm.alloca %padded_experts x i32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
    %prefix_buffer = llvm.alloca %c16 x i32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
    %cursors = llvm.alloca %experts x i32 {alignment = 64 : i64} : (i64) -> !llvm.ptr
    %ownership = ame.acquire %c0 : (i64) -> i64
    %bit = arith.andi %ownership, %c1 : i64
    %owned = arith.cmpi ne, %bit, %c0 : i64
    %result = scf.if %owned -> (i32) {
      llvm.inline_asm has_side_effects "csrw amestatus, zero", "~{memory}" : () -> ()
      %seed = llvm.mlir.undef : !m
      %config = ame.msettyp %seed, %dtype : (!m, i64) -> !m
      %ones = ame.mornot.ew %config, %config, %config : (!m, !m, !m) -> !m
      scf.for %p = %c0 to %m_full step %c16 : i64 {
        %ep = llvm.getelementptr %pe[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %tp = llvm.getelementptr %pt[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %rp = llvm.getelementptr %pr[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        ame.mss.rm %ones, %ep : (!m, !llvm.ptr) -> ()
        ame.mss.rm %ones, %tp : (!m, !llvm.ptr) -> ()
        ame.mss.rm %ones, %rp : (!m, !llvm.ptr) -> ()
      }
      scf.for %p = %m_full to %capacity step %c1 : i64 {
        %ep = llvm.getelementptr %pe[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %tp = llvm.getelementptr %pt[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %rp = llvm.getelementptr %pr[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %minus1, %ep : i32, !llvm.ptr
        llvm.store %minus1, %tp : i32, !llvm.ptr
        llvm.store %minus1, %rp : i32, !llvm.ptr
      }
      scf.for %i = %c0 to %l_full step %c16 : i64 {
        %ip = llvm.getelementptr %inverse[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        ame.mss.rm %ones, %ip : (!m, !llvm.ptr) -> ()
      }
      scf.for %i = %l_full to %length step %c1 : i64 {
        %ip = llvm.getelementptr %inverse[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %minus1, %ip : i32, !llvm.ptr
      }
      // Destructively reuse the matrix state after its last use. Keeping a
      // separate immutable passthrough alive forces descriptor-aware COPYs.
      %zeros = ame.mzero.2d.m %ones : (!m) -> !m
      scf.for %e = %c0 to %padded_experts step %c16 : i64 {
        %cp = llvm.getelementptr %counts[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        ame.mss.rm %zeros, %cp : (!m, !llvm.ptr) -> ()
      }
      scf.for %i = %c0 to %length step %c1 : i64 {
        %rp = llvm.getelementptr %routes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
        %e = llvm.load %rp <{alignment = 8 : i64}> : !llvm.ptr -> i64
        %valid = arith.cmpi sge, %e, %c0 : i64
        scf.if %valid {
          %cp = llvm.getelementptr %counts[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %old = llvm.load %cp : !llvm.ptr -> i32
          %next = arith.addi %old, %one : i32
          llvm.store %next, %cp : i32, !llvm.ptr
        }
      }
      %total = scf.for %e = %c0 to %experts step %c1
          iter_args(%prefix = %c0) -> (i64) : i64 {
        %cp = llvm.getelementptr %counts[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %raw32 = llvm.load %cp : !llvm.ptr -> i32
        %raw = arith.extui %raw32 : i32 to i64
        %a_minus1 = arith.subi %alignment, %c1 : i64
        %rounded = arith.addi %raw, %a_minus1 : i64
        %blocks = arith.divui %rounded, %alignment : i64
        %aligned = arith.muli %blocks, %alignment : i64
        %aligned32 = arith.trunci %aligned : i64 to i32
        llvm.store %aligned32, %cp : i32, !llvm.ptr
        %sizep = llvm.getelementptr %sizes[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        llvm.store %aligned32, %sizep : i32, !llvm.ptr
        %next = arith.addi %prefix, %aligned : i64
        scf.yield %next : i64
      }
      %fits = arith.cmpi ule, %total, %capacity : i64
      scf.if %fits {
        // All accepted prefixes fit int32. Each AME row scan computes four
        // inclusive sums; four scalar row carries join the rows and tiles.
        %scan:2 = scf.for %base = %c0 to %experts step %c16
            iter_args(%carry = %c0, %matrix = %zeros) -> (i64, !m) : i64 {
          %cp = llvm.getelementptr %counts[%base] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          %loaded = ame.mls.rm %matrix, %cp : (!m, !llvm.ptr) -> !m
          %prefixes = ame.mprefixadd.row %loaded, %loaded : (!m, !m) -> !m
          ame.mss.rm %prefixes, %prefix_buffer : (!m, !llvm.ptr) -> ()
          %rows = scf.for %row = %c0 to %c4 step %c1
              iter_args(%row_carry = %carry) -> (i64) : i64 {
            %row_base = arith.muli %row, %c4 : i64
            scf.for %col = %c0 to %c4 step %c1 : i64 {
              %j = arith.addi %row_base, %col : i64
              %e = arith.addi %base, %j : i64
              %valid = arith.cmpi ult, %e, %experts : i64
              scf.if %valid {
                %pp = llvm.getelementptr %prefix_buffer[%j] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %local32 = llvm.load %pp : !llvm.ptr -> i32
                %local = arith.extui %local32 : i32 to i64
                %end = arith.addi %row_carry, %local : i64
                %ap = llvm.getelementptr %counts[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %aligned32 = llvm.load %ap : !llvm.ptr -> i32
                %aligned = arith.extui %aligned32 : i32 to i64
                %start = arith.subi %end, %aligned : i64
                %start32 = arith.trunci %start : i64 to i32
                %end32 = arith.trunci %end : i64 to i32
                %sp = llvm.getelementptr %starts[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ep = llvm.getelementptr %ends[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %cursor = llvm.getelementptr %cursors[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %start32, %sp : i32, !llvm.ptr
                llvm.store %end32, %ep : i32, !llvm.ptr
                llvm.store %start32, %cursor : i32, !llvm.ptr
              }
            }
            %last = arith.addi %row_base, %c3 : i64
            %lp = llvm.getelementptr %prefix_buffer[%last] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %sum32 = llvm.load %lp : !llvm.ptr -> i32
            %sum = arith.extui %sum32 : i32 to i64
            %next_carry = arith.addi %row_carry, %sum : i64
            scf.yield %next_carry : i64
          }
          scf.yield %rows, %prefixes : i64, !m
        }
        %large = arith.cmpi ugt, %experts, %c256 : i64
        %very_large = arith.cmpi ugt, %experts, %c512 : i64
        %small_threads = arith.select %large, %c512, %c256 : i64
        %threads = arith.select %very_large, %c1024, %small_threads : i64
        %warps = arith.divui %threads, %c32 : i64
        %wm1 = arith.subi %warps, %c1 : i64
        %numerator = arith.addi %length, %wm1 : i64
        %per_warp = arith.divui %numerator, %warps : i64
        %chunk_round = arith.addi %per_warp, %c31 : i64
        %chunk_blocks = arith.divui %chunk_round, %c32 : i64
        %chunk = arith.muli %chunk_blocks, %c32 : i64
        scf.for %w = %c0 to %warps step %c1 : i64 {
          %begin = arith.muli %w, %chunk : i64
          %raw_end = arith.addi %begin, %chunk : i64
          %end = arith.minui %raw_end, %length : i64
          %has_work = arith.cmpi ult, %begin, %end : i64
          scf.if %has_work {
            %work = arith.subi %end, %begin : i64
            scf.for %j = %c0 to %work step %c1 : i64 {
              %last = arith.subi %end, %c1 : i64
              %i = arith.subi %last, %j : i64
              %rp = llvm.getelementptr %routes[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i64
              %e = llvm.load %rp <{alignment = 8 : i64}> : !llvm.ptr -> i64
              %valid = arith.cmpi sge, %e, %c0 : i64
              scf.if %valid {
                %cursor = llvm.getelementptr %cursors[%e] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %p32 = llvm.load %cursor : !llvm.ptr -> i32
                %p = arith.extui %p32 : i32 to i64
                %token = arith.divui %i, %k : i64
                %t32 = arith.trunci %token : i64 to i32
                %i32 = arith.trunci %i : i64 to i32
                %e32 = arith.trunci %e : i64 to i32
                %ep = llvm.getelementptr %pe[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %tp = llvm.getelementptr %pt[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %pp = llvm.getelementptr %pr[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %ip = llvm.getelementptr %inverse[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %e32, %ep : i32, !llvm.ptr
                llvm.store %t32, %tp : i32, !llvm.ptr
                llvm.store %i32, %pp : i32, !llvm.ptr
                llvm.store %p32, %ip : i32, !llvm.ptr
                %next = arith.addi %p32, %one : i32
                llvm.store %next, %cursor : i32, !llvm.ptr
              }
            }
          }
        }
      }
      %status = llvm.inline_asm has_side_effects "csrr $0, amestatus", "=r,~{memory}" : () -> i64
      ame.release : () -> ()
      %unsupported_bit = arith.andi %status, %c1 : i64
      %supported = arith.cmpi eq, %unsupported_bit, %c0 : i64
      %capacity_status = arith.select %fits, %zero, %bad_capacity : i32
      %checked = arith.select %supported, %capacity_status, %unsupported : i32
      scf.yield %checked : i32
    } else {
      scf.yield %unavailable : i32
    }
    func.return %result : i32
  }
}
