cmake_minimum_required(VERSION 3.16)
project(rawops_910c LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    option(RAWOPS_BUILD_BENCH "Build benchmark/comparison shared library (requires opapi)" ON)
else()
    option(RAWOPS_BUILD_BENCH "Build benchmark/comparison shared library (requires opapi)" OFF)
endif()

set(SOC_VERSION "Ascend910_9392" CACHE STRING "Ascend SoC version")
set(RUN_MODE "npu" CACHE STRING "Ascend C run mode")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root")
set(ASCEND_PYTHON_EXECUTABLE "python3" CACHE FILEPATH "Python executable")

# Derive SoC kind & physical AIC/AIV core counts from SOC_VERSION (supports 910C & 910B1/B2/B3/B4)
set(RAWOPS_BUILD_IS_910B 0)
set(RAWOPS_BUILD_AIC_CORES 24)
set(RAWOPS_BUILD_AIV_CORES 48)
if(SOC_VERSION MATCHES "^Ascend910B")
    set(RAWOPS_BUILD_IS_910B 1)
    if(SOC_VERSION MATCHES "^Ascend910B[34]")
        set(RAWOPS_BUILD_AIC_CORES 20)
        set(RAWOPS_BUILD_AIV_CORES 40)
    endif()
endif()
set(RAWOPS_SOC_DEFS
    RAWOPS_BUILD_SOC_NAME="${SOC_VERSION}"
    RAWOPS_BUILD_IS_910B=${RAWOPS_BUILD_IS_910B}
    RAWOPS_BUILD_AIC_CORES=${RAWOPS_BUILD_AIC_CORES}
    RAWOPS_BUILD_AIV_CORES=${RAWOPS_BUILD_AIV_CORES}
)

if(NOT ASCEND_CANN_PACKAGE_PATH)
    if(EXISTS "/usr/local/Ascend/cann")
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann")
    elseif(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

if(NOT COMMAND ascendc_library)
    if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
        set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake")
    elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
        set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake")
    else()
        message(FATAL_ERROR "Could not locate ascendc.cmake under ${ASCEND_CANN_PACKAGE_PATH}")
    endif()
    include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)
endif()

# Core production Ascend C kernels (zero aclnn, zero PyTorch)
ascendc_library(rawops_910c_kernels STATIC
    src/raw_cube_gemm.cpp
    src/raw_aiv_hc.cpp
    src/raw_cube_moe.cpp
    src/raw_aiv_moe.cpp
    src/raw_cube_moe_pf.cpp
    src/raw_aiv_moe_pf.cpp
    src/raw_cube_moe_w4a8.cpp
    src/raw_aiv_moe_w4a8.cpp
    src/raw_910c_probe.cpp
    src/raw_910c_p2p.cpp
)

# Reusable static C-ABI library (for embedding directly into parent libs like libxengine_ascend_ops.so)
add_library(rawops_910c_static STATIC
    src/rawops_910c_api.cpp
)
target_include_directories(rawops_910c_static
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
    PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}/include/rawops_910c_kernels
        ${CMAKE_BINARY_DIR}/include/rawops_910c_kernels
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
)
target_link_libraries(rawops_910c_static PUBLIC rawops_910c_kernels)
target_compile_definitions(rawops_910c_static PRIVATE ${RAWOPS_SOC_DEFS})
target_compile_options(rawops_910c_static PRIVATE -O3 -fPIC)

# Standalone C-ABI shared library (for dlopen / ctypes loading; EXCLUDE_FROM_ALL when embedded)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    option(RAWOPS_BUILD_QWEN4 "Build full Qwen4 native C-ABI shared library (librawops_qwen4_910c.so)" ON)
    add_library(rawops_910c SHARED src/rawops_910c_api.cpp)
else()
    option(RAWOPS_BUILD_QWEN4 "Build full Qwen4 native C-ABI shared library (librawops_qwen4_910c.so)" OFF)
    add_library(rawops_910c SHARED EXCLUDE_FROM_ALL src/rawops_910c_api.cpp)
endif()
target_include_directories(rawops_910c
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
    PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}/include/rawops_910c_kernels
        ${CMAKE_BINARY_DIR}/include/rawops_910c_kernels
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
)
target_link_directories(rawops_910c PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
)
target_link_libraries(rawops_910c PRIVATE
    rawops_910c_kernels
    ascendcl
    runtime
    ${CMAKE_DL_LIBS}
)
target_compile_definitions(rawops_910c PRIVATE ${RAWOPS_SOC_DEFS})
target_compile_options(rawops_910c PRIVATE -O3 -fPIC)

# Reusable static Cube Qwen4 library (GDN prefill, Indexer scoring, Paged GQA/Sparse)
# with zero symbol overlap against external runtimes' AIV epilogue/reduce kernels.
option(RAWOPS_BUILD_Q4_CUBE_STATIC "Build reusable static Cube GDN/Indexer/QSA library" ON)
if(RAWOPS_BUILD_Q4_CUBE_STATIC OR RAWOPS_BUILD_QWEN4)
    ascendc_library(rawops_910c_q4_cube_kernels STATIC
        src/raw_cube_qsa.cpp
        src/raw_cube_idx.cpp
        src/raw_cube_gdn.cpp
    )
    add_library(rawops_910c_q4_cube_static STATIC
        src/rawops_910c_q4_cube_api.cpp
    )
    target_include_directories(rawops_910c_q4_cube_static
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/../include
        PRIVATE
            ${CMAKE_CURRENT_BINARY_DIR}/include/rawops_910c_q4_cube_kernels
            ${CMAKE_BINARY_DIR}/include/rawops_910c_q4_cube_kernels
            ${ASCEND_CANN_PACKAGE_PATH}/include
            ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
    )
    target_link_libraries(rawops_910c_q4_cube_static PUBLIC rawops_910c_q4_cube_kernels)
    target_compile_definitions(rawops_910c_q4_cube_static PRIVATE ${RAWOPS_SOC_DEFS})
    target_compile_options(rawops_910c_q4_cube_static PRIVATE -O3 -fPIC)
endif()

if(RAWOPS_BUILD_QWEN4)
    ascendc_library(rawops_qwen4_910c_kernels STATIC
        src/raw_910c_qwen4_util.cpp
        src/qwen4_ascend_kernels.cpp
    )
    add_library(rawops_qwen4_910c SHARED
        src/rawops_910c_api.cpp
        src/rawops_qwen4_910c_api.cpp
    )
    target_include_directories(rawops_qwen4_910c
        PUBLIC
            ${CMAKE_CURRENT_SOURCE_DIR}/../include
        PRIVATE
            ${CMAKE_CURRENT_BINARY_DIR}/include/rawops_910c_kernels
            ${CMAKE_CURRENT_BINARY_DIR}/include/rawops_910c_q4_cube_kernels
            ${CMAKE_CURRENT_BINARY_DIR}/include/rawops_qwen4_910c_kernels
            ${CMAKE_BINARY_DIR}/include/rawops_910c_kernels
            ${CMAKE_BINARY_DIR}/include/rawops_910c_q4_cube_kernels
            ${CMAKE_BINARY_DIR}/include/rawops_qwen4_910c_kernels
            ${ASCEND_CANN_PACKAGE_PATH}/include
            ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
    )
    target_link_directories(rawops_qwen4_910c PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
    )
    target_link_libraries(rawops_qwen4_910c PRIVATE
        rawops_910c_kernels
        rawops_910c_q4_cube_kernels
        rawops_qwen4_910c_kernels
        ascendcl
        runtime
        ${CMAKE_DL_LIBS}
    )
    target_compile_definitions(rawops_qwen4_910c PRIVATE ${RAWOPS_SOC_DEFS})
    target_compile_options(rawops_qwen4_910c PRIVATE -O3 -fPIC)

    add_executable(rawops_910c_test_qsa_cube src/test_qsa_cube_910c.cpp)
    target_include_directories(rawops_910c_test_qsa_cube PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
    )
    target_link_directories(rawops_910c_test_qsa_cube PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
    )
    target_link_libraries(rawops_910c_test_qsa_cube PRIVATE
        rawops_qwen4_910c
        ascendcl
        runtime
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(rawops_910c_test_qsa_cube PRIVATE -O3)

    add_executable(rawops_910c_test_moe_pf src/test_moe_prefill_910c.cpp)
    target_include_directories(rawops_910c_test_moe_pf PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
    )
    target_link_directories(rawops_910c_test_moe_pf PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
    )
    target_link_libraries(rawops_910c_test_moe_pf PRIVATE
        rawops_910c
        ascendcl
        runtime
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(rawops_910c_test_moe_pf PRIVATE -O3)

    add_executable(rawops_910c_test_moe_w4a8 src/test_moe_w4a8_910c.cpp)
    target_include_directories(rawops_910c_test_moe_w4a8 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
    )
    target_link_directories(rawops_910c_test_moe_w4a8 PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
    )
    target_link_libraries(rawops_910c_test_moe_w4a8 PRIVATE
        rawops_910c
        ascendcl
        runtime
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(rawops_910c_test_moe_w4a8 PRIVATE -O3)

    add_executable(rawops_910c_test_idx_cube src/test_idx_cube_910c.cpp)
    target_include_directories(rawops_910c_test_idx_cube PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
    )
    target_link_directories(rawops_910c_test_idx_cube PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
    )
    target_link_libraries(rawops_910c_test_idx_cube PRIVATE
        rawops_qwen4_910c
        ascendcl
        runtime
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(rawops_910c_test_idx_cube PRIVATE -O3)

    add_executable(rawops_910c_test_gdn_cube src/test_gdn_cube_910c.cpp)
    target_include_directories(rawops_910c_test_gdn_cube PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
    )
    target_link_directories(rawops_910c_test_gdn_cube PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
    )
    target_link_libraries(rawops_910c_test_gdn_cube PRIVATE
        rawops_qwen4_910c
        ascendcl
        runtime
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(rawops_910c_test_gdn_cube PRIVATE -O3)

    add_executable(rawops_910c_test_mtp src/test_mtp_910c.cpp)
    target_include_directories(rawops_910c_test_mtp PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
    )
    target_link_directories(rawops_910c_test_mtp PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
    )
    target_link_libraries(rawops_910c_test_mtp PRIVATE
        rawops_qwen4_910c
        ascendcl
        runtime
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(rawops_910c_test_mtp PRIVATE -O3)
endif()

# Optional benchmark library (includes baseline + high-level tuned + aclnnMm ref)
if(RAWOPS_BUILD_BENCH)
    ascendc_library(rawops_910c_bench_kernels STATIC
        src/baseline_cube_gemm.cpp
        src/new_cube_gemm.cpp
    )
    add_library(rawops_910c_bench SHARED
        src/ops_bridge.cpp
    )
    target_include_directories(rawops_910c_bench PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}/include/rawops_910c_kernels
        ${CMAKE_CURRENT_BINARY_DIR}/include/rawops_910c_bench_kernels
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
    )
    target_link_directories(rawops_910c_bench PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
    )
    target_link_libraries(rawops_910c_bench PRIVATE
        rawops_910c_kernels
        rawops_910c_bench_kernels
        ascendcl
        opapi
        runtime
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(rawops_910c_bench PRIVATE -O3 -fPIC)

    add_executable(rawops_910c_test_hc_down src/test_hc_down_splitk_910c.cpp)
    target_include_directories(rawops_910c_test_hc_down PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
    )
    target_link_directories(rawops_910c_test_hc_down PRIVATE
        ${ASCEND_CANN_PACKAGE_PATH}/lib64
        ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
    )
    target_link_libraries(rawops_910c_test_hc_down PRIVATE
        rawops_910c
        ascendcl
        runtime
        pthread
        ${CMAKE_DL_LIBS}
    )
    target_compile_options(rawops_910c_test_hc_down PRIVATE -O3)
endif()
