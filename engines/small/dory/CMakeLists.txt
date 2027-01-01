# libtetnic_dory: a Dory 2.0 runner behind the plain C door in td_api.h.
# Builds the vendored ggml (see ggml/VENDORED.md) and the library on top of it.
cmake_minimum_required(VERSION 3.14)
project(tetnic_dory CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory(ggml)

add_library(tetnic_dory SHARED td_api.cpp)
target_include_directories(tetnic_dory PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tetnic_dory PRIVATE ggml)
