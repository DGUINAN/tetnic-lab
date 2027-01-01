# libtetnic_jag: a Jag (LFM3) runner behind the plain C door in td_api.h.
# The door is the same contract as the Dory runner (engine/dory); this
# library implements it for LFM3 models. It reuses the vendored ggml copy
# under engine/dory (see engine/dory/ggml/VENDORED.md) so the two runners
# always build against one ggml.
cmake_minimum_required(VERSION 3.14)
project(tetnic_jag CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Build against a prebuilt ggml when TETNIC_JAG_GGML_DIR points at a
# cmake build tree holding ggml (used on macOS, where Homebrew ggml is
# forbidden and the vendored copy is built separately with Metal flags).
# Otherwise build the vendored ggml in-tree, as before.
if(TETNIC_JAG_GGML_DIR)
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../dory/ggml/include)
    find_library(GGML_LIB NAMES ggml HINTS ${TETNIC_JAG_GGML_DIR}/lib
                 ${TETNIC_JAG_GGML_DIR}/src)
    find_library(GGML_CPU_LIB NAMES ggml-cpu HINTS ${TETNIC_JAG_GGML_DIR}/lib
                 ${TETNIC_JAG_GGML_DIR}/src)
    find_library(GGML_METAL_LIB NAMES ggml-metal HINTS ${TETNIC_JAG_GGML_DIR}/lib
                 ${TETNIC_JAG_GGML_DIR}/src)
    find_library(GGML_BASE_LIB NAMES ggml-base HINTS ${TETNIC_JAG_GGML_DIR}/lib
                 ${TETNIC_JAG_GGML_DIR}/src)
    add_library(ggml IMPORTED INTERFACE)
    set_target_properties(ggml PROPERTIES
        INTERFACE_LINK_LIBRARIES "${GGML_LIB} ${GGML_CPU_LIB} ${GGML_BASE_LIB} ${GGML_METAL_LIB}")
elseif(NOT TARGET ggml)
    add_subdirectory(../dory/ggml ggml)
endif()

add_library(tetnic_jag SHARED td_api.cpp)
target_include_directories(tetnic_jag PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(tetnic_jag PRIVATE ggml)
