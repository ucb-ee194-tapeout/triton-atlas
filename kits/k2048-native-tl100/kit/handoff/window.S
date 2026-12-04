.section .atlas_window,"aw",@progbits
.global atlas_window_start,atlas_window_end
atlas_window_start:
.incbin "window.bin",0,493632
.section .atlas_parameters,"a",@progbits
.incbin "window.bin",493632,525824
atlas_window_end:
