cmake_minimum_required(VERSION 3.16)
project(rawops_950 LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(SOC_VERSION "Ascend950PR_957c" CACHE STRING "Ascend 950 SoC version")
set(RUN_MODE "npu" CACHE STRING "Ascend C run mode")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root")
set(ASCEND_PYTHON_EXECUTABLE "python3" CACHE FILEPATH "Python executable")

if(NOT ASCEND_CANN_PACKAGE_PATH)
    if(EXISTS "/usr/local/Ascend/cann")
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann")
    elseif(EXISTS "/usr/local/Ascend/cann-9.3.0")
        set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/cann-9.3.0")
    endif()
endif()

if(NOT COMMAND ascendc_library)
    if(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
        set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake")
    elseif(EXISTS "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
        set(ASCENDC_CMAKE_DIR "${ASCEND_CANN_PACKAGE_PATH}/x86_64-linux/tikcpp/ascendc_kernel_cmake")
    else()
        message(FATAL_ERROR "Could not locate ascendc.cmake under ${ASCEND_CANN_PACKAGE_PATH}")
    endif()
    include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)
endif()

ascendc_library(rawops_950_kernels STATIC
    src/raw_950_probe.cpp
    src/raw_950_cube_gemm.cpp
    src/raw_950_p2p.cpp
)

add_library(rawops_950 SHARED
    src/rawops_950_api.cpp
)
target_include_directories(rawops_950
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../include
    PRIVATE
        ${CMAKE_CURRENT_BINARY_DIR}/include/rawops_950_kernels
        ${CMAKE_BINARY_DIR}/include/rawops_950_kernels
        ${ASCEND_CANN_PACKAGE_PATH}/include
        ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include
)
target_link_directories(rawops_950 PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/lib64
    ${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/lib64
)
target_link_libraries(rawops_950 PRIVATE
    rawops_950_kernels
    ascendcl
    runtime
    ${CMAKE_DL_LIBS}
)
target_compile_options(rawops_950 PRIVATE -O3 -fPIC)
