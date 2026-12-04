.section .atlas_window,"aw",@progbits
.global atlas_window_start,atlas_window_end
atlas_window_start:
.incbin "window.bin",0,4753472
.section .atlas_parameters,"a",@progbits
.incbin "window.bin",4753472,44128256
atlas_window_end:
