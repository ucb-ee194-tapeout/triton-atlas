.section .atlas_window,"aw",@progbits
.global atlas_window_start,atlas_window_end
atlas_window_start:
.incbin "window.bin",0,837696
.section .atlas_parameters,"a",@progbits
.incbin "window.bin",837696,1443328
atlas_window_end:
