# The small engine: two models as libraries (LFM3 1.7B and Dory 2.0 4B) and a small service, doryd, in front of each.
#   cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
# gives build/doryd-lfm, build/doryd-dory and the tests.
cmake_minimum_required(VERSION 3.16)
if(APPLE AND NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET)
    set(CMAKE_OSX_DEPLOYMENT_TARGET 14.0 CACHE STRING "")
endif()
project(tetnic_small C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

# Only the library itself is needed, not its development package
find_library(ZMQ_SO NAMES zmq libzmq.so.5 HINTS /opt/homebrew/lib /usr/local/lib)
if(NOT ZMQ_SO)
    message(FATAL_ERROR "ZeroMQ not found. Ubuntu, Debian: sudo apt install libzmq5. Mac: brew install zeromq. Or -DZMQ_SO=<file>")
endif()

# The same settings as in our measurements: the Metal kernels are built into the library, and ggml's own matrix code is used
set(GGML_BLAS OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
if(APPLE)
    set(GGML_METAL ON CACHE BOOL "")
    set(GGML_METAL_EMBED_LIBRARY ON CACHE BOOL "")
endif()

add_subdirectory(dory)
add_subdirectory(jag)

set(SERVICE main.cpp engine.cpp sampling.cpp door.cpp tokenizer.cpp gguf_meta.cpp template.cpp msgpack.cpp)
list(TRANSFORM SERVICE PREPEND doryd/)
foreach(pair "lfm;tetnic_jag" "dory;tetnic_dory")
    list(GET pair 0 name)
    list(GET pair 1 engine)
    add_executable(doryd-${name} ${SERVICE})
    target_include_directories(doryd-${name} PRIVATE doryd)
    target_link_libraries(doryd-${name} PRIVATE ${engine} ${ZMQ_SO} Threads::Threads)
endforeach()

add_executable(door_test tests/door_test.cpp doryd/msgpack.cpp)
target_include_directories(door_test PRIVATE doryd)
target_link_libraries(door_test PRIVATE ${ZMQ_SO} Threads::Threads)
add_executable(unit_test tests/unit_test.cpp doryd/sampling.cpp doryd/tokenizer.cpp doryd/gguf_meta.cpp doryd/template.cpp doryd/msgpack.cpp)
target_include_directories(unit_test PRIVATE doryd dory)
