# Keep the registry source untouched. Only patch the reviewed 8x8 kernel.
function(livetrans_ruy)
    if(NOT TARGET ruy_kernel_avx2_fma OR NOT MSVC OR MSVC_VERSION LESS 1938
       OR NOT CMAKE_VS_PLATFORM_NAME STREQUAL "x64")
        return()
    endif()
    get_target_property(dir ruy_kernel_avx2_fma SOURCE_DIR)
    set(kernel "${dir}/kernel_avx2_fma.cc")
    file(SHA256 "${kernel}" hash)
    if(NOT hash STREQUAL "d3da43478d4bff82e80ca7f82d797766358e6364f24e7b2e2e547942dba09ac7")
        message(WARNING "Unrecognised Ruy kernel, retaining upstream implementation")
        return()
    endif()
    file(READ "${kernel}" code)
    set(header "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/ct2-vnni.h")
    string(REPLACE "#include <immintrin.h>" "#include <immintrin.h>
#include \"${header}\"" code "${code}")
    set(anchor "      const void* rhs_ptr = rhs_col_ptr;
      for (int d = 0; d < params.depth; d += kAvx8bitInnerSize) {")
    string(FIND "${code}" "${anchor}" pos)
    if(pos LESS 0)
        message(FATAL_ERROR "Ruy 8x8 accumulation loop missing")
    endif()
    string(REPLACE "${anchor}" [=[      const void* rhs_ptr = rhs_col_ptr;
      if (params.rhs_scalar_size == 1 && livetrans::has_avx_vnni()) {
        livetrans::dot8x8(lhs_ptr, rhs_ptr, params.depth,
            accum_data_v0, accum_data_v1, accum_data_v2, accum_data_v3,
            accum_data_v4, accum_data_v5, accum_data_v6, accum_data_v7);
      } else for (int d = 0; d < params.depth; d += kAvx8bitInnerSize) {]=] code "${code}")
    set(output "${CMAKE_CURRENT_BINARY_DIR}/kernel_avx2_fma_livetrans.cc")
    file(WRITE "${output}" "${code}")
    get_target_property(sources ruy_kernel_avx2_fma SOURCES)
    list(FILTER sources EXCLUDE REGEX "kernel_avx2_fma[.]cc$")
    set_property(TARGET ruy_kernel_avx2_fma PROPERTY SOURCES "${sources};${output}")
    message(STATUS "LiveTrans Ruy AVX-VNNI runtime dispatch enabled")
endfunction()
cmake_language(DEFER CALL livetrans_ruy)
