.section .atlas_window,"aw",@progbits
.global atlas_window_start,atlas_window_end
atlas_window_start:
.incbin "window.bin",0,395392
.section .atlas_parameters,"a",@progbits
.incbin "window.bin",395392,308480
atlas_window_end:
