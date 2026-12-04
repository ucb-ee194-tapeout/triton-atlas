.section .atlas_window,"aw",@progbits
.global atlas_window_start,atlas_window_end
atlas_window_start:
.incbin "window.bin",0,1306688
.section .atlas_parameters,"a",@progbits
.incbin "window.bin",1306688,2780672
atlas_window_end:
