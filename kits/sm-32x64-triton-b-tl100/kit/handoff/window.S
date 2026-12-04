.section .atlas_window,"aw",@progbits
.global atlas_window_start,atlas_window_end
atlas_window_start:
.incbin "window.bin",0,23616
.section .atlas_parameters,"a",@progbits
.incbin "window.bin",23616,2304
atlas_window_end:
