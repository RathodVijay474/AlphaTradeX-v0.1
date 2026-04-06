cmake_minimum_required(VERSION 3.22)
project(neural_alpha_execution
    VERSION 1.0.0
    DESCRIPTION "Neural-Alpha HFT Execution Engine — C++20"
    LANGUAGES CXX
)

# ─────────────────────────────────────────────────────────────────────────────
# Compiler requirements
# ─────────────────────────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ─────────────────────────────────────────────────────────────────────────────
# Build type defaults
# ─────────────────────────────────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# ─────────────────────────────────────────────────────────────────────────────
# Compiler flags
# ─────────────────────────────────────────────────────────────────────────────
set(NA_COMMON_FLAGS
    -Wall -Wextra -Wpedantic
    -Wno-unused-parameter
    -fno-rtti
    -fno-exceptions
)

set(NA_RELEASE_FLAGS
    -O3
    -march=native
    -funroll-loops
    -ffast-math
    -DNDEBUG
    # Link-time optimisation
    -flto=thin
)

set(NA_DEBUG_FLAGS
    -O0 -g3
    -fsanitize=address,undefined
    -fno-omit-frame-pointer
)

# ─────────────────────────────────────────────────────────────────────────────
# Header-only interface library (pool_allocator + spsc_queue + order_manager)
# ─────────────────────────────────────────────────────────────────────────────
add_library(na_headers INTERFACE)
target_include_directories(na_headers INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(na_headers INTERFACE ${NA_COMMON_FLAGS})

# ─────────────────────────────────────────────────────────────────────────────
# Main execution engine binary
# ─────────────────────────────────────────────────────────────────────────────
add_executable(neural_alpha_engine
    neural_alpha_engine.cpp
    order_manager.cpp
    signal_processor.cpp
)

target_link_libraries(neural_alpha_engine PRIVATE na_headers)

target_compile_options(neural_alpha_engine PRIVATE
    ${NA_COMMON_FLAGS}
    $<$<CONFIG:Release>:${NA_RELEASE_FLAGS}>
    $<$<CONFIG:Debug>:${NA_DEBUG_FLAGS}>
)

target_link_options(neural_alpha_engine PRIVATE
    $<$<CONFIG:Release>:-flto=thin>
    $<$<CONFIG:Debug>:-fsanitize=address,undefined>
)

# Threads required for log writer and IPC reader threads
find_package(Threads REQUIRED)
target_link_libraries(neural_alpha_engine PRIVATE Threads::Threads)

# ─────────────────────────────────────────────────────────────────────────────
# Unit / smoke test binary
# ─────────────────────────────────────────────────────────────────────────────
add_executable(om_test
    order_manager.cpp
)

target_compile_definitions(om_test PRIVATE TEST)
target_link_libraries(om_test PRIVATE na_headers Threads::Threads)
target_compile_options(om_test PRIVATE
    ${NA_COMMON_FLAGS}
    -O2 -g
)

# ─────────────────────────────────────────────────────────────────────────────
# Install rules
# ─────────────────────────────────────────────────────────────────────────────
install(TARGETS neural_alpha_engine
    RUNTIME DESTINATION bin
)

install(FILES
    order_manager.hpp
    pool_allocator.hpp
    spsc_queue.hpp
    DESTINATION include/neural_alpha
)

# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────
message(STATUS "──────────────────────────────────────────────")
message(STATUS "  Neural-Alpha Execution Engine")
message(STATUS "  Build type   : ${CMAKE_BUILD_TYPE}")
message(STATUS "  C++ standard : ${CMAKE_CXX_STANDARD}")
message(STATUS "  Compiler     : ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
message(STATUS "──────────────────────────────────────────────")
