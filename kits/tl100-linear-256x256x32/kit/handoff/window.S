.section .atlas_window,"aw",@progbits
.global atlas_window_start,atlas_window_end
atlas_window_start:
.incbin "window.bin",0,424000
.section .atlas_parameters,"a",@progbits
.incbin "window.bin",424000,9728
atlas_window_end:
