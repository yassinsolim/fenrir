cmake_minimum_required(VERSION 3.22)

project(fenrir VERSION 0.1.0 DESCRIPTION "LLM inference engine for Qualcomm Snapdragon (Adreno OpenCL + ARM64 NEON)"
        LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(FENRIR_BUILD_TESTS "Build the unit and parity tests" ON)
option(FENRIR_WERROR "Treat compiler warnings as errors" OFF)

find_package(Threads REQUIRED)

add_library(fenrir_core STATIC
    src/basalt/basalt_file.cpp
    src/basalt/bpe_tokenizer.cpp
    src/basalt/expert_cache.cpp
    src/basalt/qwen4_engine.cpp
    src/basalt/stq_kernels.cpp
    src/common/cpu_info.cpp
    src/common/log.cpp
    src/common/memory.cpp
    src/common/thread_pool.cpp
    src/model/gguf.cpp
    src/model/model.cpp
    src/model/quant.cpp
    src/model/tokenizer.cpp
    src/model/unicode.cpp
    src/cpu/cpu_backend.cpp
    src/cpu/cpu_kernels.cpp
    src/opencl/cl_loader.cpp
    src/opencl/opencl_backend.cpp
    src/opencl/opencl_context.cpp
    src/opencl/repack.cpp
    src/engine/backend.cpp
    src/engine/chat.cpp
    src/engine/sampler.cpp
    src/engine/transformer.cpp
    src/server/http.cpp
    src/server/json.cpp
    src/server/openai.cpp
    src/server/web_ui.cpp
)
target_include_directories(fenrir_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(fenrir_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
target_compile_options(fenrir_core PRIVATE -Wall -Wextra -Wshadow)
if(FENRIR_WERROR)
    target_compile_options(fenrir_core PRIVATE -Werror)
endif()

if(ANDROID)
    # Portable Android ARM64 baseline: Snapdragon 865 (Cortex-A77) and newer all
    # have dotprod and fp16; i8mm is not assumed.
    target_compile_options(fenrir_core PUBLIC -march=armv8.2-a+dotprod+fp16)
endif()

function(fenrir_executable name source)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE fenrir_core)
    target_compile_options(${name} PRIVATE -Wall -Wextra -Wshadow)
    if(FENRIR_WERROR)
        target_compile_options(${name} PRIVATE -Werror)
    endif()
    if(ANDROID)
        target_link_options(${name} PRIVATE -static-libstdc++)
    endif()
endfunction()

fenrir_executable(fenrir-run tools/fenrir_run.cpp)
fenrir_executable(fenrir-bench tools/fenrir_bench.cpp)
fenrir_executable(fenrir-serve tools/fenrir_serve.cpp)

install(TARGETS fenrir-run fenrir-bench fenrir-serve RUNTIME DESTINATION bin)

# The tests also cross-compile, so test_parity can check the Adreno kernels on
# the device itself; CTest only runs them on the host.
if(FENRIR_BUILD_TESTS)
    if(NOT CMAKE_CROSSCOMPILING)
        enable_testing()
    endif()
    foreach(test_name test_chat test_gguf_tokenizer test_parity test_stq)
        fenrir_executable(${test_name} tests/${test_name}.cpp)
        if(NOT CMAKE_CROSSCOMPILING)
            add_test(NAME ${test_name} COMMAND ${test_name})
        endif()
    endforeach()
endif()
