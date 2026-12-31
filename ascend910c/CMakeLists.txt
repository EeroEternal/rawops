cmake_minimum_required(VERSION 3.16)
project(ftlc_910c_gemm LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(SOC_VERSION "Ascend910_9392" CACHE STRING "Ascend SoC version")
set(RUN_MODE "npu" CACHE STRING "Ascend C run mode")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root")
set(ASCEND_PYTHON_EXECUTABLE "python3" CACHE FILEPATH "Python executable")

if(NOT ASCEND_CANN_PACKAGE_PATH)
    if(EXISTS "/usr/local/Ascend/cann")
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann")
    elseif(EXISTS "/usr/local/Ascend/ascend-toolkit/latest")
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest")
    endif()
endif()

if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake")
elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/tikcpp/ascendc_kernel_cmake")
else()
    message(FATAL_ERROR "Could not locate ascendc.cmake under ${ASCEND_CANN_PACKAGE_PATH}")
endif()

include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

ascendc_library(ftlc_910c_kernels STATIC
    src/baseline_cube_gemm.cpp
    src/new_cube_gemm.cpp
    src/raw_cube_gemm.cpp
)

add_library(ftlc_910c_gemm SHARED
    src/ops_bridge.cpp
)

target_include_directories(ftlc_910c_gemm PRIVATE
    ${CMAKE_BINARY_DIR}/include/ftlc_910c_kernels
    ${ASCEND_CANN_PACKAGE_PATH}/include
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/include
)
target_link_directories(ftlc_910c_gemm PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/lib64
)
target_link_libraries(ftlc_910c_gemm PRIVATE
    ftlc_910c_kernels
    ascendcl
    opapi
    runtime
    ${CMAKE_DL_LIBS}
)
target_compile_options(ftlc_910c_gemm PRIVATE -O3 -fPIC)
