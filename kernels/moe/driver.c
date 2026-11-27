// Bare-metal transport only. Both operator algorithms live in the MLIR files.
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef AME_SF_FAST
#define AME_SF_FAST 1
#endif
#ifndef AME_SF_SELECTIVE_ZERO
#define AME_SF_SELECTIVE_ZERO 1
#endif

#define MAGIC UINT64_C(0x414d454d4f453031)
#define HEAP_BYTES (32u * 1024u * 1024u)
static unsigned char arena[HEAP_BYTES]
    __attribute__((section(".noinit"), aligned(64)));
static size_t used;
static volatile uint64_t roi_fence;

struct measurement {
  uint64_t cycles;
  uint64_t instructions;
};

static struct measurement begin_measurement(void) {
  struct measurement value;
  __asm__ volatile("fence rw, rw\namoadd.d.aqrl zero, zero, (%0)"
                   :
                   : "r"(&roi_fence)
                   : "memory");
  __asm__ volatile("rdcycle %0\nrdinstret %1"
                   : "=r"(value.cycles), "=r"(value.instructions)
                   :
                   : "memory");
  return value;
}

static struct measurement end_measurement(struct measurement begin) {
  struct measurement end = begin_measurement();
  end.cycles -= begin.cycles;
  end.instructions -= begin.instructions;
  return end;
}

extern int32_t ame_get_fused_mapping(const int64_t *, int32_t *, int32_t *,
                                     int32_t *, int32_t *, int32_t *, int32_t *,
                                     int32_t *, int64_t, int64_t, int64_t,
                                     int64_t, int64_t);
extern int32_t ame_expand_to_fused(const void *, const int32_t *,
                                   const int32_t *, void *, int64_t, int64_t,
                                   int64_t, int64_t);
extern int32_t ame_expand_sf(const void *, const int32_t *, const int32_t *,
                             void *, int64_t, int64_t, int64_t, int64_t,
                             int64_t, int64_t, int64_t, int32_t, int32_t);

static long semi(long operation, void *arguments) {
  register long a0 __asm__("a0") = operation;
  register void *a1 __asm__("a1") = arguments;
  // The host-side semihosting implementation reads guest memory directly.
  // An ordered atomic read-modify-write of the argument block publishes its
  // stores before the non-memory ebreak (adding zero leaves it unchanged).
  __asm__ volatile("fence rw, rw\namoadd.d.aqrl zero, zero, (a1)\n"
                   ".option push\n.option norvc\n"
                   ".balign 16\n"
                   "slli zero, zero, 0x1f\nebreak\nsrai zero, zero, 7\n"
                   ".option pop\nfence rw, rw"
                   : "+r"(a0)
                   : "r"(a1)
                   : "memory");
  return a0;
}

static long open_file(const char *path, long mode) {
  uintptr_t args[] = {(uintptr_t)path, (uintptr_t)mode, strlen(path)};
  return semi(1, args);
}

static int transfer(long op, long fd, void *buffer, size_t size) {
  if (!size)
    return 0;
  uintptr_t args[] = {(uintptr_t)fd, (uintptr_t)buffer, size};
  return semi(op, args) == 0 ? 0 : -1;
}

static void close_file(long fd) {
  uintptr_t args[] = {(uintptr_t)fd};
  (void)semi(2, args);
}

static size_t product(uint64_t a, uint64_t b) {
  if (a > HEAP_BYTES || b > HEAP_BYTES || (a && b > HEAP_BYTES / a))
    return SIZE_MAX;
  return (size_t)(a * b);
}

static void *allocate(size_t size) {
  used = (used + 63u) & ~(size_t)63u;
  if (size > HEAP_BYTES - used)
    return NULL;
  void *result = arena + used;
  used += size;
  return result;
}

static void *read_buffer(long fd, size_t size) {
  void *result = allocate(size);
  if (!result || transfer(6, fd, result, size))
    return NULL;
  return result;
}

static void *output_buffer(size_t size) {
  void *result = allocate(size);
  if (result)
    memset(result, 0xa5, size); // Missing writes must fail bitwise comparisons.
  return result;
}

int main(int argc, char **argv) {
  if (argc != 3)
    return 10;
  long input = open_file(argv[1], 1); // binary read
  if (input < 0)
    return 11;
  uint64_t h[12];
  if (transfer(6, input, h, sizeof(h)) || h[0] != MAGIC)
    return 12;
  uint64_t mode = h[1], n = h[2], k = h[3], e = h[4], m = h[5];
  uint64_t alignment = h[6], hidden = h[7], item_size = h[8];
  uint64_t sf_cols = h[9], col_major = h[10];
  if (n > INT32_MAX || m > INT32_MAX || !k || product(n, k) > INT32_MAX)
    return 13;

  void *buffers[7] = {0};
  size_t sizes[7] = {0};
  unsigned count = 0;
  int32_t status;
  struct measurement measured[2] = {{0, 0}, {0, 0}};
  if (mode == 1) {
    if (!e || e > 1024 || !alignment || alignment > INT32_MAX)
      return 14;
    const int64_t *routes = read_buffer(input, product(product(n, k), 8));
    if (!routes)
      return 15;
    for (uint64_t i = 0; i < n * k; ++i)
      if (routes[i] < -1 || routes[i] >= (int64_t)e)
        return 16;
    sizes[0] = sizes[1] = sizes[2] = product(m, 4);
    sizes[3] = product(product(n, k), 4);
    sizes[4] = sizes[5] = sizes[6] = product(e, 4);
    count = 7;
    for (unsigned i = 0; i < count; ++i) {
      buffers[i] = output_buffer(sizes[i]);
      if (!buffers[i])
        return 17;
    }
    struct measurement begin = begin_measurement();
    status = ame_get_fused_mapping(routes, buffers[0], buffers[1], buffers[2],
                                   buffers[3], buffers[4], buffers[5],
                                   buffers[6], n, k, e, m, alignment);
    measured[0] = end_measurement(begin);
  } else if (mode == 2 || mode == 3) {
    if (!hidden || (item_size != 1 && item_size != 2 && item_size != 4) ||
        col_major > 1 || (mode == 3 && !sf_cols))
      return 18;
    size_t row_bytes = product(hidden, item_size);
    void *x = read_buffer(input, product(n, row_bytes));
    int32_t *mapping = read_buffer(input, product(product(n, k), 4));
    int32_t *pe = read_buffer(input, product(m, 4));
    void *sf =
        mode == 3 ? read_buffer(input, product(product(n, sf_cols), 4)) : NULL;
    if (!x || !mapping || !pe || (mode == 3 && !sf))
      return 19;
    // Validate the mapping before native pointer arithmetic. Python
    // additionally checks uniqueness and agreement with the padding mask.
    for (uint64_t i = 0; i < n * k; ++i)
      if (mapping[i] < -1 || mapping[i] >= (int64_t)m)
        return 20;
    sizes[0] = product(m, row_bytes);
    buffers[0] = output_buffer(sizes[0]);
    if (!buffers[0])
      return 21;
    struct measurement begin = begin_measurement();
    status =
        ame_expand_to_fused(x, mapping, pe, buffers[0], n, k, m, row_bytes);
    measured[0] = end_measurement(begin);
    count = 1;
    if (!status && mode == 3) {
      uint64_t padded_m = (m + 3) / 4 * 4;
      uint64_t sf_elements = product(col_major ? padded_m : m, sf_cols);
      sizes[1] = product(sf_elements, 4);
      buffers[1] = output_buffer(sizes[1]);
      if (!buffers[1])
        return 22;
      begin = begin_measurement();
      status =
          ame_expand_sf(sf, mapping, pe, buffers[1], n, k, m, sf_cols,
                        sf_elements, col_major ? 1 : sf_cols,
                        col_major ? padded_m : 1,
                        AME_SF_FAST, AME_SF_SELECTIVE_ZERO);
      measured[1] = end_measurement(begin);
      count = 2;
    }
  } else {
    return 23;
  }
  close_file(input);
  long output = open_file(argv[2], 5); // binary write/truncate
  if (output < 0)
    return 24;
  uint64_t payload_size = 0;
  for (unsigned i = 0; i < count; ++i)
    payload_size += sizes[i];
  uint64_t result[] = {MAGIC, (uint64_t)status, mode, payload_size};
  if (transfer(5, output, result, sizeof(result)))
    return 25;
  for (unsigned i = 0; i < count; ++i)
    if (transfer(5, output, buffers[i], sizes[i]))
      return 26;
  close_file(output);
  fprintf(stderr, "AME_ROI name=%s cycles=%llu instructions=%llu\n",
          mode == 1 ? "mapping" : "expand",
          (unsigned long long)measured[0].cycles,
          (unsigned long long)measured[0].instructions);
  if (mode == 3)
    fprintf(stderr, "AME_ROI name=sf cycles=%llu instructions=%llu\n",
            (unsigned long long)measured[1].cycles,
            (unsigned long long)measured[1].instructions);
  fprintf(stderr, "AME_MOE status=%d mode=%llu bytes=%llu\n", status,
          (unsigned long long)mode, (unsigned long long)payload_size);
  return status ? 1 : 0;
}
