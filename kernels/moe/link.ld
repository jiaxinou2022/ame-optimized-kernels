OUTPUT_ARCH(riscv)
ENTRY(_start)
MEMORY { ram (rwx) : ORIGIN = 0x80000000, LENGTH = 128M }
SECTIONS {
  . = ORIGIN(ram);
  .text : ALIGN(16) { KEEP(*(.text.init)) *(.text .text.*) } > ram
  .rodata : ALIGN(16) { *(.rodata .rodata.*) *(.srodata .srodata.*) } > ram
  .data : ALIGN(16) {
    PROVIDE(__global_pointer$ = . + 0x800);
    *(.data .data.*) *(.sdata .sdata.*)
  } > ram
  .bss (NOLOAD) : ALIGN(16) {
    __bss_start = .;
    *(.bss .bss.*) *(.sbss .sbss.*) *(COMMON)
    . = ALIGN(16);
    __bss_end = .;
  } > ram
  /* Scratch buffers are initialized on demand, outside CRT's BSS clearing. */
  /* Keep input/output and stack addresses identical across A/B code layouts. */
  ASSERT(__bss_end <= 0x81000000, "image overlaps the fixed scratch arena")
  .noinit 0x81000000 (NOLOAD) : ALIGN(64) { *(.noinit) } > ram
  .stack (NOLOAD) : ALIGN(16) {
    __stack_bottom = .;
    . += 4M;
    __stack_top = .;
  } > ram
  /DISCARD/ : { *(.comment) *(.note .note.*) *(.eh_frame .eh_frame.*) }
}
