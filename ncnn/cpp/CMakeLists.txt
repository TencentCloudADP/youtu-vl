cmake_minimum_required(VERSION 3.16)
project(youtu_ncnn_runner VERSION 0.1.0 LANGUAGES CXX)

include(CTest)
include(GNUInstallDirs)

option(YOUTU_USE_NCNN_SOURCE "Build ncnn from a source checkout" ON)
get_filename_component(YOUTU_DEFAULT_NCNN_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/ncnn" ABSOLUTE)
set(NCNN_SOURCE_DIR "${YOUTU_DEFAULT_NCNN_SOURCE_DIR}" CACHE PATH "Path to an ncnn source tree")
set(YOUTU_STB_IMAGE_INCLUDE_DIR "" CACHE PATH "Directory containing stb_image.h; inferred from NCNN_SOURCE_DIR when possible")

if(YOUTU_USE_NCNN_SOURCE)
    if(NOT EXISTS "${NCNN_SOURCE_DIR}/CMakeLists.txt")
        message(FATAL_ERROR "NCNN_SOURCE_DIR does not point to ncnn source: ${NCNN_SOURCE_DIR}")
    endif()
    set(NCNN_VULKAN OFF CACHE BOOL "" FORCE)
    set(NCNN_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(NCNN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(NCNN_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
    set(NCNN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(NCNN_BUILD_PYTHON OFF CACHE BOOL "" FORCE)
    add_subdirectory("${NCNN_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/ncnn" EXCLUDE_FROM_ALL)
else()
    find_package(ncnn REQUIRED)
endif()

find_package(ZLIB REQUIRED)

if(NOT YOUTU_STB_IMAGE_INCLUDE_DIR)
    if(EXISTS "${NCNN_SOURCE_DIR}/src/stb_image.h")
        set(YOUTU_STB_IMAGE_INCLUDE_DIR "${NCNN_SOURCE_DIR}/src")
    else()
        find_path(YOUTU_STB_IMAGE_INCLUDE_DIR stb_image.h)
    endif()
endif()
if(NOT YOUTU_STB_IMAGE_INCLUDE_DIR OR NOT EXISTS "${YOUTU_STB_IMAGE_INCLUDE_DIR}/stb_image.h")
    message(FATAL_ERROR
        "stb_image.h was not found. Set YOUTU_STB_IMAGE_INCLUDE_DIR to the directory "
        "containing stb_image.h (the ncnn source tree provides it under src/).")
endif()

add_executable(youtu_ncnn_decode_runner
    youtu_ncnn_decode_runner.cpp
    youtu_app.cpp
    youtu_cli.cpp
    youtu_generation.cpp
    youtu_model_paths.cpp
    youtu_runner_common.cpp
    youtu_tokenizer.cpp
    youtu_vision.cpp
)
target_compile_features(youtu_ncnn_decode_runner PRIVATE cxx_std_17)
target_link_libraries(youtu_ncnn_decode_runner PRIVATE ncnn ZLIB::ZLIB)
target_include_directories(youtu_ncnn_decode_runner PRIVATE "${YOUTU_STB_IMAGE_INCLUDE_DIR}")

install(TARGETS youtu_ncnn_decode_runner
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)

if(BUILD_TESTING)
    add_test(NAME youtu_ncnn_runner_help COMMAND youtu_ncnn_decode_runner --help)
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(
            NAME youtu_utf8_subprocess_py
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/../export/test_subprocess_utils.py
        )
    endif()
endif()
