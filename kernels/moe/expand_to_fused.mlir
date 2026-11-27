// Raw storage transfer preserves FP32/FP16/BF16/FP8 encodings, including NaNs.
// Each full 64-byte block uses four packed 4x4 i8 squares in one physical M
// register (32-bit unit). Byte element accesses accept unaligned row starts.
// Byte tails never read or write beyond a logical row. Mapping and padding
// follow transplant/moe_cpu.py, including invalid routes and repeated tokens.
!m = !llvm.target<"riscv.ztt.matrix", i32, 4, 4>
!bytes = !llvm.target<"riscv.ztt.matrix", i8, 4, 4>

module attributes {llvm.target_triple = "riscv64-unknown-elf", llvm.data_layout = "e-m:e-p:64:64-i64:64-i128:128-n32:64-S128"} {
  func.func @ame_expand_to_fused(
      %x: !llvm.ptr, %mapping: !llvm.ptr, %experts: !llvm.ptr,
      %out: !llvm.ptr, %n: i64, %k: i64, %m: i64,
      %row_bytes: i64) -> i32 {
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %many = arith.cmpi ugt, %k, %c1 : i64
    %bounded = arith.cmpi ule, %k, %c8 : i64
    %bulk = arith.cmpi uge, %row_bytes, %c64 : i64
    %bounded_k = arith.andi %many, %bounded : i1
    %fast = arith.andi %bounded_k, %bulk : i1
    %result = scf.if %fast -> (i32) {
      %status = func.call @ame_expand_fast(%x, %mapping, %experts, %out, %n, %k, %m, %row_bytes) :
          (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i32
      scf.yield %status : i32
    } else {
      %status = func.call @ame_expand_generic(%x, %mapping, %experts, %out, %n, %k, %m, %row_bytes) :
          (!llvm.ptr, !llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64) -> i32
      scf.yield %status : i32
    }
    func.return %result : i32
  }

  func.func private @ame_expand_generic(
      %x: !llvm.ptr, %mapping: !llvm.ptr, %experts: !llvm.ptr,
      %out: !llvm.ptr, %n: i64, %k: i64, %m: i64,
      %row_bytes: i64) -> i32 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %false = arith.constant false
    %zero8 = arith.constant 0 : i8
    %zero32 = arith.constant 0 : i32
    %unavailable = arith.constant 77 : i32
    %unsupported = arith.constant 78 : i32
    %dtype = arith.constant 8 : i64
    %blocks = arith.divui %row_bytes, %c64 : i64
    %full_bytes = arith.muli %blocks, %c64 : i64
    %rem8 = arith.andi %row_bytes, %c7 : i64
    %aligned8 = arith.cmpi eq, %rem8, %c0 : i64
    %rem4 = arith.remui %row_bytes, %c4 : i64
    %aligned4 = arith.cmpi eq, %rem4, %c0 : i64
    %ownership = ame.acquire %c0 : (i64) -> i64
    %owned_bit = arith.andi %ownership, %c1 : i64
    %owned = arith.cmpi ne, %owned_bit, %c0 : i64
    %result = scf.if %owned -> (i32) {
      llvm.inline_asm has_side_effects "csrw amestatus, zero", "~{memory}" : () -> ()
      %seed = llvm.mlir.undef : !bytes
      %config = ame.msettyp %seed, %dtype : (!bytes, i64) -> !bytes
      %zero_matrix = ame.mzero.2d.m %config : (!bytes) -> !bytes
      scf.for %p = %c0 to %m step %c1 : i64 {
        %ep = llvm.getelementptr %experts[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %e = llvm.load %ep : !llvm.ptr -> i32
        %padding = arith.cmpi slt, %e, %zero32 : i32
        scf.if %padding {
          %row = arith.muli %p, %row_bytes : i64
          scf.for %b = %c0 to %full_bytes step %c64 : i64 {
            %offset = arith.addi %row, %b : i64
            %dst = llvm.getelementptr %out[%offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            ame.mss.rm %zero_matrix, %dst : (!bytes, !llvm.ptr) -> ()
          }
          scf.for %b = %full_bytes to %row_bytes step %c1 : i64 {
            %offset = arith.addi %row, %b : i64
            %dst = llvm.getelementptr %out[%offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            llvm.store %zero8, %dst : i8, !llvm.ptr
          }
        }
      }

        %tokens_state = scf.for %t = %c0 to %n step %c1
            iter_args(%token_state = %zero_matrix) -> (!bytes) : i64 {
          %routes_state = scf.for %slot = %c0 to %k step %c1
              iter_args(%route_state = %token_state) -> (!bytes) : i64 {
            %tk = arith.muli %t, %k : i64
            %i = arith.addi %tk, %slot : i64
            %mp = llvm.getelementptr %mapping[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %p32 = llvm.load %mp : !llvm.ptr -> i32
            %valid = arith.cmpi sge, %p32, %zero32 : i32
            %next_state = scf.if %valid -> (!bytes) {
              %p = arith.extui %p32 : i32 to i64
              %src_row = arith.muli %t, %row_bytes : i64
              %dst_row = arith.muli %p, %row_bytes : i64
              %blocks_state = scf.for %b = %c0 to %full_bytes step %c64
                  iter_args(%block_state = %route_state) -> (!bytes) : i64 {
                %src_offset = arith.addi %src_row, %b : i64
                %dst_offset = arith.addi %dst_row, %b : i64
                %src = llvm.getelementptr %x[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %dst = llvm.getelementptr %out[%dst_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                %tile = ame.mls.rm %block_state, %src : (!bytes, !llvm.ptr) -> !bytes
                ame.mss.rm %tile, %dst : (!bytes, !llvm.ptr) -> ()
                scf.yield %tile : !bytes
              }
              scf.if %aligned8 {
                scf.for %b = %full_bytes to %row_bytes step %c8 : i64 {
                  %src_offset = arith.addi %src_row, %b : i64
                  %dst_offset = arith.addi %dst_row, %b : i64
                  %src = llvm.getelementptr %x[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %dst = llvm.getelementptr %out[%dst_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                  %value = llvm.load %src <{alignment = 8 : i64}> : !llvm.ptr -> i64
                  llvm.store %value, %dst <{alignment = 8 : i64}> : i64, !llvm.ptr
                }
              } else {
                scf.if %aligned4 {
                  scf.for %b = %full_bytes to %row_bytes step %c4 : i64 {
                    %src_offset = arith.addi %src_row, %b : i64
                    %dst_offset = arith.addi %dst_row, %b : i64
                    %src = llvm.getelementptr %x[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                    %dst = llvm.getelementptr %out[%dst_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                    %value = llvm.load %src <{alignment = 4 : i64}> : !llvm.ptr -> i32
                    llvm.store %value, %dst <{alignment = 4 : i64}> : i32, !llvm.ptr
                  }
                } else {
                  scf.for %b = %full_bytes to %row_bytes step %c1 : i64 {
                    %src_offset = arith.addi %src_row, %b : i64
                    %dst_offset = arith.addi %dst_row, %b : i64
                    %src = llvm.getelementptr %x[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                    %dst = llvm.getelementptr %out[%dst_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                    %value = llvm.load %src <{alignment = 1 : i64}> : !llvm.ptr -> i8
                    llvm.store %value, %dst <{alignment = 1 : i64}> : i8, !llvm.ptr
                  }
                }
              }
              scf.yield %blocks_state : !bytes
            } else {
              scf.yield %route_state : !bytes
            }
            scf.yield %next_state : !bytes
          }
          scf.yield %routes_state : !bytes
        }
      %status = llvm.inline_asm has_side_effects "csrr $0, amestatus", "=r,~{memory}" : () -> i64
      ame.release : () -> ()
      %bad_bit = arith.andi %status, %c1 : i64
      %supported = arith.cmpi eq, %bad_bit, %c0 : i64
      %checked = arith.select %supported, %zero32, %unsupported : i32
      scf.yield %checked : i32
    } else {
      scf.yield %unavailable : i32
    }
    func.return %result : i32
  }

  func.func private @ame_expand_fast(
      %x: !llvm.ptr, %mapping: !llvm.ptr, %experts: !llvm.ptr,
      %out: !llvm.ptr, %n: i64, %k: i64, %m: i64,
      %row_bytes: i64) -> i32 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c7 = arith.constant 7 : i64
    %c8 = arith.constant 8 : i64
    %c64 = arith.constant 64 : i64
    %false = arith.constant false
    %zero8 = arith.constant 0 : i8
    %zero32 = arith.constant 0 : i32
    %unavailable = arith.constant 77 : i32
    %unsupported = arith.constant 78 : i32
    %dtype = arith.constant 8 : i64
    %blocks = arith.divui %row_bytes, %c64 : i64
    %full_bytes = arith.muli %blocks, %c64 : i64
    %rem8 = arith.andi %row_bytes, %c7 : i64
    %aligned8 = arith.cmpi eq, %rem8, %c0 : i64
    %rem4 = arith.remui %row_bytes, %c4 : i64
    %aligned4 = arith.cmpi eq, %rem4, %c0 : i64
    %ownership = ame.acquire %c0 : (i64) -> i64
    %owned_bit = arith.andi %ownership, %c1 : i64
    %owned = arith.cmpi ne, %owned_bit, %c0 : i64
    %result = scf.if %owned -> (i32) {
      llvm.inline_asm has_side_effects "csrw amestatus, zero", "~{memory}" : () -> ()
      %seed = llvm.mlir.undef : !bytes
      %config = ame.msettyp %seed, %dtype : (!bytes, i64) -> !bytes
      %zero_matrix = ame.mzero.2d.m %config : (!bytes) -> !bytes
      scf.for %p = %c0 to %m step %c1 : i64 {
        %ep = llvm.getelementptr %experts[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %e = llvm.load %ep : !llvm.ptr -> i32
        %padding = arith.cmpi slt, %e, %zero32 : i32
        scf.if %padding {
          %row = arith.muli %p, %row_bytes : i64
          scf.for %b = %c0 to %full_bytes step %c64 : i64 {
            %offset = arith.addi %row, %b : i64
            %dst = llvm.getelementptr %out[%offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            ame.mss.rm %zero_matrix, %dst : (!bytes, !llvm.ptr) -> ()
          }
          scf.for %b = %full_bytes to %row_bytes step %c1 : i64 {
            %offset = arith.addi %row, %b : i64
            %dst = llvm.getelementptr %out[%offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
            llvm.store %zero8, %dst : i8, !llvm.ptr
          }
        }
      }
      %out_integer = llvm.ptrtoint %out : !llvm.ptr to i64

        %reused = scf.for %t = %c0 to %n step %c1
            iter_args(%token_state = %zero_matrix) -> (!bytes) : i64 {
          %tk = arith.muli %t, %k : i64
          %slot0 = arith.constant 0 : i64
          %in0 = arith.cmpi ult, %slot0, %k : i64
          %target0 = scf.if %in0 -> (i64) {
            %i = arith.addi %tk, %slot0 : i64
            %mp = llvm.getelementptr %mapping[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %p32 = llvm.load %mp : !llvm.ptr -> i32
            %valid = arith.cmpi sge, %p32, %zero32 : i32
            %p = arith.extui %p32 : i32 to i64
            %offset = arith.muli %p, %row_bytes : i64
            %base = arith.addi %out_integer, %offset : i64
            %selected = arith.select %valid, %base, %c0 : i64
            scf.yield %selected : i64
          } else {
            scf.yield %c0 : i64
          }
          %slot1 = arith.constant 1 : i64
          %in1 = arith.cmpi ult, %slot1, %k : i64
          %target1 = scf.if %in1 -> (i64) {
            %i = arith.addi %tk, %slot1 : i64
            %mp = llvm.getelementptr %mapping[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %p32 = llvm.load %mp : !llvm.ptr -> i32
            %valid = arith.cmpi sge, %p32, %zero32 : i32
            %p = arith.extui %p32 : i32 to i64
            %offset = arith.muli %p, %row_bytes : i64
            %base = arith.addi %out_integer, %offset : i64
            %selected = arith.select %valid, %base, %c0 : i64
            scf.yield %selected : i64
          } else {
            scf.yield %c0 : i64
          }
          %slot2 = arith.constant 2 : i64
          %in2 = arith.cmpi ult, %slot2, %k : i64
          %target2 = scf.if %in2 -> (i64) {
            %i = arith.addi %tk, %slot2 : i64
            %mp = llvm.getelementptr %mapping[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %p32 = llvm.load %mp : !llvm.ptr -> i32
            %valid = arith.cmpi sge, %p32, %zero32 : i32
            %p = arith.extui %p32 : i32 to i64
            %offset = arith.muli %p, %row_bytes : i64
            %base = arith.addi %out_integer, %offset : i64
            %selected = arith.select %valid, %base, %c0 : i64
            scf.yield %selected : i64
          } else {
            scf.yield %c0 : i64
          }
          %slot3 = arith.constant 3 : i64
          %in3 = arith.cmpi ult, %slot3, %k : i64
          %target3 = scf.if %in3 -> (i64) {
            %i = arith.addi %tk, %slot3 : i64
            %mp = llvm.getelementptr %mapping[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %p32 = llvm.load %mp : !llvm.ptr -> i32
            %valid = arith.cmpi sge, %p32, %zero32 : i32
            %p = arith.extui %p32 : i32 to i64
            %offset = arith.muli %p, %row_bytes : i64
            %base = arith.addi %out_integer, %offset : i64
            %selected = arith.select %valid, %base, %c0 : i64
            scf.yield %selected : i64
          } else {
            scf.yield %c0 : i64
          }
          %slot4 = arith.constant 4 : i64
          %in4 = arith.cmpi ult, %slot4, %k : i64
          %target4 = scf.if %in4 -> (i64) {
            %i = arith.addi %tk, %slot4 : i64
            %mp = llvm.getelementptr %mapping[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %p32 = llvm.load %mp : !llvm.ptr -> i32
            %valid = arith.cmpi sge, %p32, %zero32 : i32
            %p = arith.extui %p32 : i32 to i64
            %offset = arith.muli %p, %row_bytes : i64
            %base = arith.addi %out_integer, %offset : i64
            %selected = arith.select %valid, %base, %c0 : i64
            scf.yield %selected : i64
          } else {
            scf.yield %c0 : i64
          }
          %slot5 = arith.constant 5 : i64
          %in5 = arith.cmpi ult, %slot5, %k : i64
          %target5 = scf.if %in5 -> (i64) {
            %i = arith.addi %tk, %slot5 : i64
            %mp = llvm.getelementptr %mapping[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %p32 = llvm.load %mp : !llvm.ptr -> i32
            %valid = arith.cmpi sge, %p32, %zero32 : i32
            %p = arith.extui %p32 : i32 to i64
            %offset = arith.muli %p, %row_bytes : i64
            %base = arith.addi %out_integer, %offset : i64
            %selected = arith.select %valid, %base, %c0 : i64
            scf.yield %selected : i64
          } else {
            scf.yield %c0 : i64
          }
          %slot6 = arith.constant 6 : i64
          %in6 = arith.cmpi ult, %slot6, %k : i64
          %target6 = scf.if %in6 -> (i64) {
            %i = arith.addi %tk, %slot6 : i64
            %mp = llvm.getelementptr %mapping[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %p32 = llvm.load %mp : !llvm.ptr -> i32
            %valid = arith.cmpi sge, %p32, %zero32 : i32
            %p = arith.extui %p32 : i32 to i64
            %offset = arith.muli %p, %row_bytes : i64
            %base = arith.addi %out_integer, %offset : i64
            %selected = arith.select %valid, %base, %c0 : i64
            scf.yield %selected : i64
          } else {
            scf.yield %c0 : i64
          }
          %slot7 = arith.constant 7 : i64
          %in7 = arith.cmpi ult, %slot7, %k : i64
          %target7 = scf.if %in7 -> (i64) {
            %i = arith.addi %tk, %slot7 : i64
            %mp = llvm.getelementptr %mapping[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %p32 = llvm.load %mp : !llvm.ptr -> i32
            %valid = arith.cmpi sge, %p32, %zero32 : i32
            %p = arith.extui %p32 : i32 to i64
            %offset = arith.muli %p, %row_bytes : i64
            %base = arith.addi %out_integer, %offset : i64
            %selected = arith.select %valid, %base, %c0 : i64
            scf.yield %selected : i64
          } else {
            scf.yield %c0 : i64
          }
          %any0 = arith.ori %target0, %target1 : i64
          %any1 = arith.ori %any0, %target2 : i64
          %any2 = arith.ori %any1, %target3 : i64
          %any3 = arith.ori %any2, %target4 : i64
          %any4 = arith.ori %any3, %target5 : i64
          %any5 = arith.ori %any4, %target6 : i64
          %any6 = arith.ori %any5, %target7 : i64
          %has_route = arith.cmpi ne, %any6, %c0 : i64
          %next_state = scf.if %has_route -> (!bytes) {
            %src_row = arith.muli %t, %row_bytes : i64
            %blocks_state = scf.for %b = %c0 to %full_bytes step %c64
                iter_args(%block_state = %token_state) -> (!bytes) : i64 {
              %src_offset = arith.addi %src_row, %b : i64
              %src = llvm.getelementptr %x[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
              %tile = ame.mls.rm %block_state, %src : (!bytes, !llvm.ptr) -> !bytes
              %present0 = arith.cmpi ne, %target0, %c0 : i64
              scf.if %present0 {
                %address = arith.addi %target0, %b : i64
                %dst = llvm.inttoptr %address : i64 to !llvm.ptr
                ame.mss.rm %tile, %dst : (!bytes, !llvm.ptr) -> ()
              }
              %present1 = arith.cmpi ne, %target1, %c0 : i64
              scf.if %present1 {
                %address = arith.addi %target1, %b : i64
                %dst = llvm.inttoptr %address : i64 to !llvm.ptr
                ame.mss.rm %tile, %dst : (!bytes, !llvm.ptr) -> ()
              }
              %present2 = arith.cmpi ne, %target2, %c0 : i64
              scf.if %present2 {
                %address = arith.addi %target2, %b : i64
                %dst = llvm.inttoptr %address : i64 to !llvm.ptr
                ame.mss.rm %tile, %dst : (!bytes, !llvm.ptr) -> ()
              }
              %present3 = arith.cmpi ne, %target3, %c0 : i64
              scf.if %present3 {
                %address = arith.addi %target3, %b : i64
                %dst = llvm.inttoptr %address : i64 to !llvm.ptr
                ame.mss.rm %tile, %dst : (!bytes, !llvm.ptr) -> ()
              }
              %present4 = arith.cmpi ne, %target4, %c0 : i64
              scf.if %present4 {
                %address = arith.addi %target4, %b : i64
                %dst = llvm.inttoptr %address : i64 to !llvm.ptr
                ame.mss.rm %tile, %dst : (!bytes, !llvm.ptr) -> ()
              }
              %present5 = arith.cmpi ne, %target5, %c0 : i64
              scf.if %present5 {
                %address = arith.addi %target5, %b : i64
                %dst = llvm.inttoptr %address : i64 to !llvm.ptr
                ame.mss.rm %tile, %dst : (!bytes, !llvm.ptr) -> ()
              }
              %present6 = arith.cmpi ne, %target6, %c0 : i64
              scf.if %present6 {
                %address = arith.addi %target6, %b : i64
                %dst = llvm.inttoptr %address : i64 to !llvm.ptr
                ame.mss.rm %tile, %dst : (!bytes, !llvm.ptr) -> ()
              }
              %present7 = arith.cmpi ne, %target7, %c0 : i64
              scf.if %present7 {
                %address = arith.addi %target7, %b : i64
                %dst = llvm.inttoptr %address : i64 to !llvm.ptr
                ame.mss.rm %tile, %dst : (!bytes, !llvm.ptr) -> ()
              }
              scf.yield %tile : !bytes
            }
            scf.for %slot = %c0 to %k step %c1 : i64 {
              %i = arith.addi %tk, %slot : i64
              %mp = llvm.getelementptr %mapping[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
              %p32 = llvm.load %mp : !llvm.ptr -> i32
              %valid = arith.cmpi sge, %p32, %zero32 : i32
              scf.if %valid {
                %p = arith.extui %p32 : i32 to i64
                %dst_row = arith.muli %p, %row_bytes : i64
                scf.if %aligned8 {
                  scf.for %b = %full_bytes to %row_bytes step %c8 : i64 {
                    %src_offset = arith.addi %src_row, %b : i64
                    %dst_offset = arith.addi %dst_row, %b : i64
                    %src = llvm.getelementptr %x[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                    %dst = llvm.getelementptr %out[%dst_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                    %value = llvm.load %src <{alignment = 8 : i64}> : !llvm.ptr -> i64
                    llvm.store %value, %dst <{alignment = 8 : i64}> : i64, !llvm.ptr
                  }
                } else {
                  scf.if %aligned4 {
                    scf.for %b = %full_bytes to %row_bytes step %c4 : i64 {
                      %src_offset = arith.addi %src_row, %b : i64
                      %dst_offset = arith.addi %dst_row, %b : i64
                      %src = llvm.getelementptr %x[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                      %dst = llvm.getelementptr %out[%dst_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                      %value = llvm.load %src <{alignment = 4 : i64}> : !llvm.ptr -> i32
                      llvm.store %value, %dst <{alignment = 4 : i64}> : i32, !llvm.ptr
                    }
                  } else {
                    scf.for %b = %full_bytes to %row_bytes step %c1 : i64 {
                      %src_offset = arith.addi %src_row, %b : i64
                      %dst_offset = arith.addi %dst_row, %b : i64
                      %src = llvm.getelementptr %x[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                      %dst = llvm.getelementptr %out[%dst_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i8
                      %value = llvm.load %src <{alignment = 1 : i64}> : !llvm.ptr -> i8
                      llvm.store %value, %dst <{alignment = 1 : i64}> : i8, !llvm.ptr
                    }
                  }
                }
              }
            }

            scf.yield %blocks_state : !bytes
          } else {
            scf.yield %token_state : !bytes
          }
          scf.yield %next_state : !bytes
        }
      %status = llvm.inline_asm has_side_effects "csrr $0, amestatus", "=r,~{memory}" : () -> i64
      ame.release : () -> ()
      %bad_bit = arith.andi %status, %c1 : i64
      %supported = arith.cmpi eq, %bad_bit, %c0 : i64
      %checked = arith.select %supported, %zero32, %unsupported : i32
      scf.yield %checked : i32
    } else {
      scf.yield %unavailable : i32
    }
    func.return %result : i32
  }

  // Fast SF path for 2 <= k <= 8: resolve each token's destinations once,
  // then load every input element/block once and scatter it to all targets.
  func.func private @ame_expand_sf_fast(
      %sf: !llvm.ptr, %mapping: !llvm.ptr, %out: !llvm.ptr,
      %n: i64, %k: i64, %columns: i64,
      %stride0: i64, %stride1: i64, %row_major: i1) {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c4 = arith.constant 4 : i64
    %c16 = arith.constant 16 : i64
    %zero32 = arith.constant 0 : i32
    %dtype = arith.constant 1073741856 : i64
    %out_integer = llvm.ptrtoint %out : !llvm.ptr to i64
    %seed = llvm.mlir.undef : !m
    %config = ame.msettyp %seed, %dtype : (!m, i64) -> !m
    %zeros = ame.mzero.2d.m %config : (!m) -> !m
    %token_state = scf.for %t = %c0 to %n step %c1
        iter_args(%token_state = %zeros) -> (!m) : i64 {
      %tk = arith.muli %t, %k : i64
      %slot0 = arith.constant 0 : i64
      %in0 = arith.cmpi ult, %slot0, %k : i64
      %target0 = scf.if %in0 -> (i64) {
        %i0 = arith.addi %tk, %slot0 : i64
        %mp0 = llvm.getelementptr %mapping[%i0] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p32_0 = llvm.load %mp0 : !llvm.ptr -> i32
        %valid0 = arith.cmpi sge, %p32_0, %zero32 : i32
        %p0 = arith.extui %p32_0 : i32 to i64
        %offset0 = arith.muli %p0, %stride0 : i64
        %offset_bytes0 = arith.muli %offset0, %c4 : i64
        %base0 = arith.addi %out_integer, %offset_bytes0 : i64
        %selected0 = arith.select %valid0, %base0, %c0 : i64
        scf.yield %selected0 : i64
      } else {
        scf.yield %c0 : i64
      }
      %slot1 = arith.constant 1 : i64
      %in1 = arith.cmpi ult, %slot1, %k : i64
      %target1 = scf.if %in1 -> (i64) {
        %i1 = arith.addi %tk, %slot1 : i64
        %mp1 = llvm.getelementptr %mapping[%i1] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p32_1 = llvm.load %mp1 : !llvm.ptr -> i32
        %valid1 = arith.cmpi sge, %p32_1, %zero32 : i32
        %p1 = arith.extui %p32_1 : i32 to i64
        %offset1 = arith.muli %p1, %stride0 : i64
        %offset_bytes1 = arith.muli %offset1, %c4 : i64
        %base1 = arith.addi %out_integer, %offset_bytes1 : i64
        %selected1 = arith.select %valid1, %base1, %c0 : i64
        scf.yield %selected1 : i64
      } else {
        scf.yield %c0 : i64
      }
      %slot2 = arith.constant 2 : i64
      %in2 = arith.cmpi ult, %slot2, %k : i64
      %target2 = scf.if %in2 -> (i64) {
        %i2 = arith.addi %tk, %slot2 : i64
        %mp2 = llvm.getelementptr %mapping[%i2] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p32_2 = llvm.load %mp2 : !llvm.ptr -> i32
        %valid2 = arith.cmpi sge, %p32_2, %zero32 : i32
        %p2 = arith.extui %p32_2 : i32 to i64
        %offset2 = arith.muli %p2, %stride0 : i64
        %offset_bytes2 = arith.muli %offset2, %c4 : i64
        %base2 = arith.addi %out_integer, %offset_bytes2 : i64
        %selected2 = arith.select %valid2, %base2, %c0 : i64
        scf.yield %selected2 : i64
      } else {
        scf.yield %c0 : i64
      }
      %slot3 = arith.constant 3 : i64
      %in3 = arith.cmpi ult, %slot3, %k : i64
      %target3 = scf.if %in3 -> (i64) {
        %i3 = arith.addi %tk, %slot3 : i64
        %mp3 = llvm.getelementptr %mapping[%i3] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p32_3 = llvm.load %mp3 : !llvm.ptr -> i32
        %valid3 = arith.cmpi sge, %p32_3, %zero32 : i32
        %p3 = arith.extui %p32_3 : i32 to i64
        %offset3 = arith.muli %p3, %stride0 : i64
        %offset_bytes3 = arith.muli %offset3, %c4 : i64
        %base3 = arith.addi %out_integer, %offset_bytes3 : i64
        %selected3 = arith.select %valid3, %base3, %c0 : i64
        scf.yield %selected3 : i64
      } else {
        scf.yield %c0 : i64
      }
      %slot4 = arith.constant 4 : i64
      %in4 = arith.cmpi ult, %slot4, %k : i64
      %target4 = scf.if %in4 -> (i64) {
        %i4 = arith.addi %tk, %slot4 : i64
        %mp4 = llvm.getelementptr %mapping[%i4] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p32_4 = llvm.load %mp4 : !llvm.ptr -> i32
        %valid4 = arith.cmpi sge, %p32_4, %zero32 : i32
        %p4 = arith.extui %p32_4 : i32 to i64
        %offset4 = arith.muli %p4, %stride0 : i64
        %offset_bytes4 = arith.muli %offset4, %c4 : i64
        %base4 = arith.addi %out_integer, %offset_bytes4 : i64
        %selected4 = arith.select %valid4, %base4, %c0 : i64
        scf.yield %selected4 : i64
      } else {
        scf.yield %c0 : i64
      }
      %slot5 = arith.constant 5 : i64
      %in5 = arith.cmpi ult, %slot5, %k : i64
      %target5 = scf.if %in5 -> (i64) {
        %i5 = arith.addi %tk, %slot5 : i64
        %mp5 = llvm.getelementptr %mapping[%i5] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p32_5 = llvm.load %mp5 : !llvm.ptr -> i32
        %valid5 = arith.cmpi sge, %p32_5, %zero32 : i32
        %p5 = arith.extui %p32_5 : i32 to i64
        %offset5 = arith.muli %p5, %stride0 : i64
        %offset_bytes5 = arith.muli %offset5, %c4 : i64
        %base5 = arith.addi %out_integer, %offset_bytes5 : i64
        %selected5 = arith.select %valid5, %base5, %c0 : i64
        scf.yield %selected5 : i64
      } else {
        scf.yield %c0 : i64
      }
      %slot6 = arith.constant 6 : i64
      %in6 = arith.cmpi ult, %slot6, %k : i64
      %target6 = scf.if %in6 -> (i64) {
        %i6 = arith.addi %tk, %slot6 : i64
        %mp6 = llvm.getelementptr %mapping[%i6] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p32_6 = llvm.load %mp6 : !llvm.ptr -> i32
        %valid6 = arith.cmpi sge, %p32_6, %zero32 : i32
        %p6 = arith.extui %p32_6 : i32 to i64
        %offset6 = arith.muli %p6, %stride0 : i64
        %offset_bytes6 = arith.muli %offset6, %c4 : i64
        %base6 = arith.addi %out_integer, %offset_bytes6 : i64
        %selected6 = arith.select %valid6, %base6, %c0 : i64
        scf.yield %selected6 : i64
      } else {
        scf.yield %c0 : i64
      }
      %slot7 = arith.constant 7 : i64
      %in7 = arith.cmpi ult, %slot7, %k : i64
      %target7 = scf.if %in7 -> (i64) {
        %i7 = arith.addi %tk, %slot7 : i64
        %mp7 = llvm.getelementptr %mapping[%i7] : (!llvm.ptr, i64) -> !llvm.ptr, i32
        %p32_7 = llvm.load %mp7 : !llvm.ptr -> i32
        %valid7 = arith.cmpi sge, %p32_7, %zero32 : i32
        %p7 = arith.extui %p32_7 : i32 to i64
        %offset7 = arith.muli %p7, %stride0 : i64
        %offset_bytes7 = arith.muli %offset7, %c4 : i64
        %base7 = arith.addi %out_integer, %offset_bytes7 : i64
        %selected7 = arith.select %valid7, %base7, %c0 : i64
        scf.yield %selected7 : i64
      } else {
        scf.yield %c0 : i64
      }
      %any0 = arith.ori %target0, %target1 : i64
      %any1 = arith.ori %any0, %target2 : i64
      %any2 = arith.ori %any1, %target3 : i64
      %any3 = arith.ori %any2, %target4 : i64
      %any4 = arith.ori %any3, %target5 : i64
      %any5 = arith.ori %any4, %target6 : i64
      %any6 = arith.ori %any5, %target7 : i64
      %has_route = arith.cmpi ne, %any6, %c0 : i64
      %next_state = scf.if %has_route -> (!m) {
        %src_row = arith.muli %t, %columns : i64
        %layout_state = scf.if %row_major -> (!m) {
          %column_blocks = arith.divui %columns, %c16 : i64
          %full_columns = arith.muli %column_blocks, %c16 : i64
          %block_state = scf.for %h = %c0 to %full_columns step %c16
              iter_args(%block_state = %token_state) -> (!m) : i64 {
            %src_offset = arith.addi %src_row, %h : i64
            %src = llvm.getelementptr %sf[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %tile = ame.mls.rm %block_state, %src : (!m, !llvm.ptr) -> !m
            %present0 = arith.cmpi ne, %target0, %c0 : i64
            scf.if %present0 {
              %h_bytes0 = arith.muli %h, %c4 : i64
              %address0 = arith.addi %target0, %h_bytes0 : i64
              %dst0 = llvm.inttoptr %address0 : i64 to !llvm.ptr
              ame.mss.rm %tile, %dst0 : (!m, !llvm.ptr) -> ()
            }
            %present1 = arith.cmpi ne, %target1, %c0 : i64
            scf.if %present1 {
              %h_bytes1 = arith.muli %h, %c4 : i64
              %address1 = arith.addi %target1, %h_bytes1 : i64
              %dst1 = llvm.inttoptr %address1 : i64 to !llvm.ptr
              ame.mss.rm %tile, %dst1 : (!m, !llvm.ptr) -> ()
            }
            %present2 = arith.cmpi ne, %target2, %c0 : i64
            scf.if %present2 {
              %h_bytes2 = arith.muli %h, %c4 : i64
              %address2 = arith.addi %target2, %h_bytes2 : i64
              %dst2 = llvm.inttoptr %address2 : i64 to !llvm.ptr
              ame.mss.rm %tile, %dst2 : (!m, !llvm.ptr) -> ()
            }
            %present3 = arith.cmpi ne, %target3, %c0 : i64
            scf.if %present3 {
              %h_bytes3 = arith.muli %h, %c4 : i64
              %address3 = arith.addi %target3, %h_bytes3 : i64
              %dst3 = llvm.inttoptr %address3 : i64 to !llvm.ptr
              ame.mss.rm %tile, %dst3 : (!m, !llvm.ptr) -> ()
            }
            %present4 = arith.cmpi ne, %target4, %c0 : i64
            scf.if %present4 {
              %h_bytes4 = arith.muli %h, %c4 : i64
              %address4 = arith.addi %target4, %h_bytes4 : i64
              %dst4 = llvm.inttoptr %address4 : i64 to !llvm.ptr
              ame.mss.rm %tile, %dst4 : (!m, !llvm.ptr) -> ()
            }
            %present5 = arith.cmpi ne, %target5, %c0 : i64
            scf.if %present5 {
              %h_bytes5 = arith.muli %h, %c4 : i64
              %address5 = arith.addi %target5, %h_bytes5 : i64
              %dst5 = llvm.inttoptr %address5 : i64 to !llvm.ptr
              ame.mss.rm %tile, %dst5 : (!m, !llvm.ptr) -> ()
            }
            %present6 = arith.cmpi ne, %target6, %c0 : i64
            scf.if %present6 {
              %h_bytes6 = arith.muli %h, %c4 : i64
              %address6 = arith.addi %target6, %h_bytes6 : i64
              %dst6 = llvm.inttoptr %address6 : i64 to !llvm.ptr
              ame.mss.rm %tile, %dst6 : (!m, !llvm.ptr) -> ()
            }
            %present7 = arith.cmpi ne, %target7, %c0 : i64
            scf.if %present7 {
              %h_bytes7 = arith.muli %h, %c4 : i64
              %address7 = arith.addi %target7, %h_bytes7 : i64
              %dst7 = llvm.inttoptr %address7 : i64 to !llvm.ptr
              ame.mss.rm %tile, %dst7 : (!m, !llvm.ptr) -> ()
            }
            scf.yield %tile : !m
          }
          scf.for %h = %full_columns to %columns step %c1 : i64 {
            %src_offset = arith.addi %src_row, %h : i64
            %src = llvm.getelementptr %sf[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %bits = llvm.load %src : !llvm.ptr -> i32
            %present0 = arith.cmpi ne, %target0, %c0 : i64
            scf.if %present0 {
              %h_bytes0 = arith.muli %h, %c4 : i64
              %address0 = arith.addi %target0, %h_bytes0 : i64
              %dst0 = llvm.inttoptr %address0 : i64 to !llvm.ptr
              llvm.store %bits, %dst0 : i32, !llvm.ptr
            }
            %present1 = arith.cmpi ne, %target1, %c0 : i64
            scf.if %present1 {
              %h_bytes1 = arith.muli %h, %c4 : i64
              %address1 = arith.addi %target1, %h_bytes1 : i64
              %dst1 = llvm.inttoptr %address1 : i64 to !llvm.ptr
              llvm.store %bits, %dst1 : i32, !llvm.ptr
            }
            %present2 = arith.cmpi ne, %target2, %c0 : i64
            scf.if %present2 {
              %h_bytes2 = arith.muli %h, %c4 : i64
              %address2 = arith.addi %target2, %h_bytes2 : i64
              %dst2 = llvm.inttoptr %address2 : i64 to !llvm.ptr
              llvm.store %bits, %dst2 : i32, !llvm.ptr
            }
            %present3 = arith.cmpi ne, %target3, %c0 : i64
            scf.if %present3 {
              %h_bytes3 = arith.muli %h, %c4 : i64
              %address3 = arith.addi %target3, %h_bytes3 : i64
              %dst3 = llvm.inttoptr %address3 : i64 to !llvm.ptr
              llvm.store %bits, %dst3 : i32, !llvm.ptr
            }
            %present4 = arith.cmpi ne, %target4, %c0 : i64
            scf.if %present4 {
              %h_bytes4 = arith.muli %h, %c4 : i64
              %address4 = arith.addi %target4, %h_bytes4 : i64
              %dst4 = llvm.inttoptr %address4 : i64 to !llvm.ptr
              llvm.store %bits, %dst4 : i32, !llvm.ptr
            }
            %present5 = arith.cmpi ne, %target5, %c0 : i64
            scf.if %present5 {
              %h_bytes5 = arith.muli %h, %c4 : i64
              %address5 = arith.addi %target5, %h_bytes5 : i64
              %dst5 = llvm.inttoptr %address5 : i64 to !llvm.ptr
              llvm.store %bits, %dst5 : i32, !llvm.ptr
            }
            %present6 = arith.cmpi ne, %target6, %c0 : i64
            scf.if %present6 {
              %h_bytes6 = arith.muli %h, %c4 : i64
              %address6 = arith.addi %target6, %h_bytes6 : i64
              %dst6 = llvm.inttoptr %address6 : i64 to !llvm.ptr
              llvm.store %bits, %dst6 : i32, !llvm.ptr
            }
            %present7 = arith.cmpi ne, %target7, %c0 : i64
            scf.if %present7 {
              %h_bytes7 = arith.muli %h, %c4 : i64
              %address7 = arith.addi %target7, %h_bytes7 : i64
              %dst7 = llvm.inttoptr %address7 : i64 to !llvm.ptr
              llvm.store %bits, %dst7 : i32, !llvm.ptr
            }
          }
          scf.yield %block_state : !m
        } else {
          scf.for %h = %c0 to %columns step %c1 : i64 {
            %src_offset = arith.addi %src_row, %h : i64
            %src = llvm.getelementptr %sf[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %bits = llvm.load %src : !llvm.ptr -> i32
            %column = arith.muli %h, %stride1 : i64
            %column_bytes = arith.muli %column, %c4 : i64
            %present0 = arith.cmpi ne, %target0, %c0 : i64
            scf.if %present0 {
              %address0 = arith.addi %target0, %column_bytes : i64
              %dst0 = llvm.inttoptr %address0 : i64 to !llvm.ptr
              llvm.store %bits, %dst0 : i32, !llvm.ptr
            }
            %present1 = arith.cmpi ne, %target1, %c0 : i64
            scf.if %present1 {
              %address1 = arith.addi %target1, %column_bytes : i64
              %dst1 = llvm.inttoptr %address1 : i64 to !llvm.ptr
              llvm.store %bits, %dst1 : i32, !llvm.ptr
            }
            %present2 = arith.cmpi ne, %target2, %c0 : i64
            scf.if %present2 {
              %address2 = arith.addi %target2, %column_bytes : i64
              %dst2 = llvm.inttoptr %address2 : i64 to !llvm.ptr
              llvm.store %bits, %dst2 : i32, !llvm.ptr
            }
            %present3 = arith.cmpi ne, %target3, %c0 : i64
            scf.if %present3 {
              %address3 = arith.addi %target3, %column_bytes : i64
              %dst3 = llvm.inttoptr %address3 : i64 to !llvm.ptr
              llvm.store %bits, %dst3 : i32, !llvm.ptr
            }
            %present4 = arith.cmpi ne, %target4, %c0 : i64
            scf.if %present4 {
              %address4 = arith.addi %target4, %column_bytes : i64
              %dst4 = llvm.inttoptr %address4 : i64 to !llvm.ptr
              llvm.store %bits, %dst4 : i32, !llvm.ptr
            }
            %present5 = arith.cmpi ne, %target5, %c0 : i64
            scf.if %present5 {
              %address5 = arith.addi %target5, %column_bytes : i64
              %dst5 = llvm.inttoptr %address5 : i64 to !llvm.ptr
              llvm.store %bits, %dst5 : i32, !llvm.ptr
            }
            %present6 = arith.cmpi ne, %target6, %c0 : i64
            scf.if %present6 {
              %address6 = arith.addi %target6, %column_bytes : i64
              %dst6 = llvm.inttoptr %address6 : i64 to !llvm.ptr
              llvm.store %bits, %dst6 : i32, !llvm.ptr
            }
            %present7 = arith.cmpi ne, %target7, %c0 : i64
            scf.if %present7 {
              %address7 = arith.addi %target7, %column_bytes : i64
              %dst7 = llvm.inttoptr %address7 : i64 to !llvm.ptr
              llvm.store %bits, %dst7 : i32, !llvm.ptr
            }
          }
          scf.yield %token_state : !m
        }
        scf.yield %layout_state : !m
      } else {
        scf.yield %token_state : !m
      }
      scf.yield %next_state : !m
    }
    func.return
  }

  // SF uses four-byte storage for both FP32 and packed UE8M0. Output strides
  // are passed explicitly, so the column-major layout needs no host copy.
  func.func @ame_expand_sf(
      %sf: !llvm.ptr, %mapping: !llvm.ptr, %experts: !llvm.ptr,
      %out: !llvm.ptr, %n: i64, %k: i64, %m: i64,
      %columns: i64, %physical_elements: i64,
      %stride0: i64, %stride1: i64,
      %enable_fast: i32, %selective_zero: i32) -> i32 {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c8 = arith.constant 8 : i64
    %c16 = arith.constant 16 : i64
    %zero = arith.constant 0 : i32
    %true = arith.constant true
    %false = arith.constant false
    %unavailable = arith.constant 77 : i32
    %unsupported = arith.constant 78 : i32
    %dtype = arith.constant 1073741856 : i64
    %column_blocks = arith.divui %columns, %c16 : i64
    %full_columns = arith.muli %column_blocks, %c16 : i64
    %blocks = arith.divui %physical_elements, %c16 : i64
    %full = arith.muli %blocks, %c16 : i64
    %rows = arith.divui %physical_elements, %columns : i64
    %row_major = arith.cmpi eq, %stride1, %c1 : i64
    %many = arith.cmpi ugt, %k, %c1 : i64
    %bounded = arith.cmpi ule, %k, %c8 : i64
    %fast_k = arith.andi %many, %bounded : i1
    %fast_enabled = arith.cmpi ne, %enable_fast, %zero : i32
    %fast_layout = arith.andi %fast_k, %row_major : i1
    %fast = arith.andi %fast_layout, %fast_enabled : i1
    %selective = arith.cmpi ne, %selective_zero, %zero : i32
    %ownership = ame.acquire %c0 : (i64) -> i64
    %owned_bit = arith.andi %ownership, %c1 : i64
    %owned = arith.cmpi ne, %owned_bit, %c0 : i64
    %result = scf.if %owned -> (i32) {
      llvm.inline_asm has_side_effects "csrw amestatus, zero", "~{memory}" : () -> ()
      %seed = llvm.mlir.undef : !m
      %config = ame.msettyp %seed, %dtype : (!m, i64) -> !m
      %zeros = ame.mzero.2d.m %config : (!m) -> !m
      // Selective mode clears only rows without a valid mapping.  The
      // non-selective control keeps the original contiguous whole-output
      // clear, so both modes have the same ABI and nearly identical layout.
      scf.if %selective {
        scf.for %p = %c0 to %rows step %c1 : i64 {
          %in_logical = arith.cmpi ult, %p, %m : i64
          %valid = scf.if %in_logical -> (i1) {
            %ep = llvm.getelementptr %experts[%p] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %e = llvm.load %ep : !llvm.ptr -> i32
            %nonnegative = arith.cmpi sge, %e, %zero : i32
            scf.yield %nonnegative : i1
          } else {
            scf.yield %false : i1
          }
          %padding = arith.xori %valid, %true : i1
          scf.if %padding {
            scf.if %row_major {
              %row = arith.muli %p, %columns : i64
              scf.for %h = %c0 to %full_columns step %c16 : i64 {
                %offset = arith.addi %row, %h : i64
                %ptr = llvm.getelementptr %out[%offset] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                ame.mss.rm %zeros, %ptr : (!m, !llvm.ptr) -> ()
              }
              scf.for %h = %full_columns to %columns step %c1 : i64 {
                %offset = arith.addi %row, %h : i64
                %ptr = llvm.getelementptr %out[%offset] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %zero, %ptr : i32, !llvm.ptr
              }
            } else {
              scf.for %h = %c0 to %columns step %c1 : i64 {
                %column = arith.muli %h, %stride1 : i64
                %offset = arith.addi %p, %column : i64
                %ptr = llvm.getelementptr %out[%offset] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                llvm.store %zero, %ptr : i32, !llvm.ptr
              }
            }
          }
        }
      } else {
        scf.for %i = %c0 to %full step %c16 : i64 {
          %ptr = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          ame.mss.rm %zeros, %ptr : (!m, !llvm.ptr) -> ()
        }
        scf.for %i = %full to %physical_elements step %c1 : i64 {
          %ptr = llvm.getelementptr %out[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
          llvm.store %zero, %ptr : i32, !llvm.ptr
        }
      }
      scf.if %fast {
        func.call @ame_expand_sf_fast(%sf, %mapping, %out, %n, %k, %columns, %stride0, %stride1, %row_major) : (!llvm.ptr, !llvm.ptr, !llvm.ptr, i64, i64, i64, i64, i64, i1) -> ()
      } else {
      scf.if %row_major {
        %row_state = scf.for %t = %c0 to %n step %c1
            iter_args(%token_state = %zeros) -> (!m) : i64 {
          %routes_state = scf.for %slot = %c0 to %k step %c1
              iter_args(%route_state = %token_state) -> (!m) : i64 {
            %tk = arith.muli %t, %k : i64
            %i = arith.addi %tk, %slot : i64
            %mp = llvm.getelementptr %mapping[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %p32 = llvm.load %mp : !llvm.ptr -> i32
            %valid = arith.cmpi sge, %p32, %zero : i32
            %next_state = scf.if %valid -> (!m) {
              %p = arith.extui %p32 : i32 to i64
              %src_row = arith.muli %t, %columns : i64
              %dst_row = arith.muli %p, %stride0 : i64
              %blocks_state = scf.for %h = %c0 to %full_columns step %c16
                  iter_args(%block_state = %route_state) -> (!m) : i64 {
                %src_offset = arith.addi %src_row, %h : i64
                %dst_offset = arith.addi %dst_row, %h : i64
                %src = llvm.getelementptr %sf[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %dst = llvm.getelementptr %out[%dst_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %tile = ame.mls.rm %block_state, %src : (!m, !llvm.ptr) -> !m
                ame.mss.rm %tile, %dst : (!m, !llvm.ptr) -> ()
                scf.yield %tile : !m
              }
              scf.for %h = %full_columns to %columns step %c1 : i64 {
                %src_offset = arith.addi %src_row, %h : i64
                %dst_offset = arith.addi %dst_row, %h : i64
                %src = llvm.getelementptr %sf[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %dst = llvm.getelementptr %out[%dst_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bits = llvm.load %src : !llvm.ptr -> i32
                llvm.store %bits, %dst : i32, !llvm.ptr
              }
              scf.yield %blocks_state : !m
            } else {
              scf.yield %route_state : !m
            }
            scf.yield %next_state : !m
          }
          scf.yield %routes_state : !m
        }
      } else {
        scf.for %t = %c0 to %n step %c1 : i64 {
          scf.for %slot = %c0 to %k step %c1 : i64 {
            %tk = arith.muli %t, %k : i64
            %i = arith.addi %tk, %slot : i64
            %mp = llvm.getelementptr %mapping[%i] : (!llvm.ptr, i64) -> !llvm.ptr, i32
            %p32 = llvm.load %mp : !llvm.ptr -> i32
            %valid = arith.cmpi sge, %p32, %zero : i32
            scf.if %valid {
              %p = arith.extui %p32 : i32 to i64
              scf.for %h = %c0 to %columns step %c1 : i64 {
                %input_row = arith.muli %t, %columns : i64
                %src_offset = arith.addi %input_row, %h : i64
                %output_row = arith.muli %p, %stride0 : i64
                %output_col = arith.muli %h, %stride1 : i64
                %dst_offset = arith.addi %output_row, %output_col : i64
                %src = llvm.getelementptr %sf[%src_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %dst = llvm.getelementptr %out[%dst_offset] : (!llvm.ptr, i64) -> !llvm.ptr, i32
                %bits = llvm.load %src : !llvm.ptr -> i32
                llvm.store %bits, %dst : i32, !llvm.ptr
              }
            }
          }
        }
      }
      }
      %status = llvm.inline_asm has_side_effects "csrr $0, amestatus", "=r,~{memory}" : () -> i64
      ame.release : () -> ()
      %bad_bit = arith.andi %status, %c1 : i64
      %supported = arith.cmpi eq, %bad_bit, %c0 : i64
      %checked = arith.select %supported, %zero, %unsupported : i32
      scf.yield %checked : i32
    } else {
      scf.yield %unavailable : i32
    }
    func.return %result : i32
  }
}
