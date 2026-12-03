# Generate the ttatlas dialect's C++ from its TableGen files (same pattern as
# include/TritonToAtlasVirtual/CMakeLists.txt; mlir_tablegen as in triton v3.9.0
# include/triton/Dialect/TritonGPU/IR/CMakeLists.txt).
set(LLVM_TARGET_DEFINITIONS TTAtlasAttrs.td)
mlir_tablegen(TTAtlasDialect.h.inc -gen-dialect-decls -dialect=ttatlas)
mlir_tablegen(TTAtlasDialect.cpp.inc -gen-dialect-defs -dialect=ttatlas)
mlir_tablegen(TTAtlasAttrs.h.inc -gen-attrdef-decls -attrdefs-dialect=ttatlas)
mlir_tablegen(TTAtlasAttrs.cpp.inc -gen-attrdef-defs -attrdefs-dialect=ttatlas)
mlir_tablegen(TTAtlasEnums.h.inc -gen-enum-decls)
mlir_tablegen(TTAtlasEnums.cpp.inc -gen-enum-defs)
add_public_tablegen_target(TTAtlasIncGen)

# The numerics spec (TTAtlasNumerics.td, which includes its sources, TTAtlasNumericsSources.td): our own TableGen
# backend, tools/numerics-tblgen, checks it and writes the files below (its header says what each holds and which
# checks fail the build). It links LLVM's TableGen library from the same install, so no llvm-tblgen binary is needed.
# It rewrites a file only when its content changed, so a prose edit rebuilds nothing that includes them.
llvm_map_components_to_libnames(_numerics_tblgen_libs tablegen support)
add_executable(numerics-tblgen ${PROJECT_SOURCE_DIR}/tools/numerics-tblgen/numerics-tblgen.cpp)
target_compile_options(numerics-tblgen PRIVATE -fno-rtti -fno-exceptions)
target_link_libraries(numerics-tblgen PRIVATE ${_numerics_tblgen_libs})
set_target_properties(numerics-tblgen PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(_numerics_out "${CMAKE_CURRENT_BINARY_DIR}")
set(_numerics_outputs
    "${_numerics_out}/TTAtlasNumerics.inc"
    "${_numerics_out}/numerics_options.inc"
    "${_numerics_out}/numerics.json"
    "${_numerics_out}/numerics.md"
)
add_custom_command(
    OUTPUT ${_numerics_outputs}
    COMMAND
        numerics-tblgen "${CMAKE_CURRENT_SOURCE_DIR}/TTAtlasNumerics.td" -I "${PROJECT_SOURCE_DIR}/include"
        -write-if-changed -o "${_numerics_out}/TTAtlasNumerics.inc" --options-inc
        "${_numerics_out}/numerics_options.inc" --json "${_numerics_out}/numerics.json" --table
        "${_numerics_out}/numerics.md"
    DEPENDS
        numerics-tblgen
        "${CMAKE_CURRENT_SOURCE_DIR}/TTAtlasNumerics.td"
        "${CMAKE_CURRENT_SOURCE_DIR}/TTAtlasNumericsSources.td"
    COMMENT "numerics-tblgen: checking the numerics spec and its sources"
    VERBATIM
)
add_custom_target(NumericsGen DEPENDS ${_numerics_outputs})
