# Target first: the dialect's .cpp includes the numerics tables it generates.
add_subdirectory(triton-atlas/Target/Numerics)
add_subdirectory(triton-atlas/Dialect/TTAtlas/IR)
add_subdirectory(triton-atlas/Conversion/TritonToAtlasVirtual)
