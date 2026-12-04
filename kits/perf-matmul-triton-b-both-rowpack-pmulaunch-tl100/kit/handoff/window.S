.section .atlas_window,"aw",@progbits
.global atlas_window_start,atlas_window_end
atlas_window_start:
.incbin "window.bin",0,393280
.section .atlas_parameters,"a",@progbits
.incbin "window.bin",393280,133120
atlas_window_end:
