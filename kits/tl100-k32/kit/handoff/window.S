.section .atlas_window,"aw",@progbits
.global atlas_window_start,atlas_window_end
atlas_window_start:
.incbin "window.bin",0,15424
.section .atlas_parameters,"a",@progbits
.incbin "window.bin",15424,1216
atlas_window_end:
