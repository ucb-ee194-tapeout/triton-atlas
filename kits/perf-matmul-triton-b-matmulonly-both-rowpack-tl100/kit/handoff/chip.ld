OUTPUT_ARCH("riscv")
ENTRY(_start)
PHDRS { host PT_LOAD FLAGS(7); window PT_LOAD FLAGS(6); parameters PT_LOAD FLAGS(4); }
MEMORY { HOST (rwx) : ORIGIN  =  2147483648, LENGTH  =  268435456
 WINDOW (rw) : ORIGIN  =  2415919104, LENGTH  =  1879048192 }
EXTERN(__end __heap_start __heap_end __stack_start __stack_end __sp __stack_shift)
SECTIONS {
 __boot_hart  =  0; __stack_size  =  8192; __heap_size  =  0;
 .text : ALIGN(16) { __text_start = .; *(.text.init) *(.text.trap_vector) *(.text .text.*) __text_end = .; } >HOST :host
 __text_load_start = LOADADDR(.text);
 .rodata : ALIGN(16) { *(.rodata .rodata.* .srodata .srodata.*) } >HOST :host
 .data : ALIGN(16) { __data_start = .; *(.data .data.*) __global_pointer$ = .+0x800; *(.sdata .sdata.*) *(.htif) } >HOST :host
 .tdata : ALIGN(16) { __tdata_start = .; *(.tdata .tdata.*) __tdata_end = .; __data_end = .; } >HOST :host
 __data_load_start = LOADADDR(.data); __tdata_size = SIZEOF(.tdata);
 .bss (NOLOAD) : ALIGN(16) { __bss_start = .; __tbss_start = .; *(.tbss .tbss.*) __tbss_end = .; *(.sbss .sbss.* .bss .bss.*) *(COMMON) .  =  ALIGN(16); __bss_end = .; } >HOST :host
 __tbss_size = __tbss_end-__tbss_start; __tbss_offset = 0;
 PROVIDE(__heap_start  =  ABSOLUTE(ALIGN(__bss_end, 16)));
 PROVIDE(__end  =  __heap_start);
 PROVIDE(__heap_end  =  __heap_start + __heap_size);
 PROVIDE(__stack_start  =  ALIGN(__heap_end, 16));
 PROVIDE(__stack_end  =  __stack_start + __stack_size);
 PROVIDE(__sp  =  __stack_end);
 PROVIDE(__stack_shift  =  LOG2CEIL(__stack_size));
 ASSERT(__end == __heap_start, "deployment allocator origin differs")
 ASSERT(__heap_start >= ORIGIN(HOST) && __heap_start >= __bss_end, "deployment heap overlaps linked storage")
 ASSERT(__heap_end >= __heap_start && __heap_end - __heap_start == __heap_size, "deployment heap range differs")
 ASSERT(__stack_start >= __heap_end, "deployment stack overlaps heap")
 ASSERT(__stack_end >= __stack_start && __stack_end - __stack_start == __stack_size, "deployment stack range differs")
 ASSERT((__stack_start & 15) == 0 && (__stack_end & 15) == 0 && __sp == __stack_end, "deployment stack alignment differs")
 ASSERT(__stack_start >= ORIGIN(HOST) && __stack_end <= 0x90000000, "deployment host budget exceeded")
 ASSERT(ORIGIN(HOST)+LENGTH(HOST) <= ORIGIN(WINDOW) || ORIGIN(WINDOW)+LENGTH(WINDOW) <= ORIGIN(HOST), "deployment host and window overlap")
 .window : { KEEP(*(.atlas_window)) } >WINDOW :window
 .atlas_parameters : { KEEP(*(.atlas_parameters)) } >WINDOW :parameters
 .atlas_images : ALIGN(16) { __atlas_images_start = .; *(.atlas_images) __atlas_images_end = .; } >WINDOW :parameters
 /DISCARD/ : { *(.eh_frame .eh_frame.* .comment) }
}
