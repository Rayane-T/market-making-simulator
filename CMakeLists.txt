cmake_minimum_required(VERSION 3.25)
project(market_making_simulator VERSION 0.1.0 LANGUAGES CXX)

option(MMS_BUILD_TESTS "Build the unit tests" ${PROJECT_IS_TOP_LEVEL})
option(MMS_BUILD_BENCHMARKS "Build the benchmark" OFF)
option(MMS_BUILD_PYTHON "Build the Python bindings" OFF)
option(MMS_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(MMS_SANITIZE "Build with address and undefined-behaviour sanitizers" OFF)

set(CMAKE_CXX_EXTENSIONS OFF)

# Flags for this project's own code, kept off dependencies.
add_library(mms_build_flags INTERFACE)
target_compile_options(mms_build_flags INTERFACE
  -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
  $<$<BOOL:${MMS_WARNINGS_AS_ERRORS}>:-Werror>)

if(MMS_SANITIZE)
  target_compile_options(mms_build_flags INTERFACE
    -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
  target_link_options(mms_build_flags INTERFACE -fsanitize=address,undefined)
endif()

add_library(mms_engine STATIC src/order_book.cpp)
add_library(mms::engine ALIAS mms_engine)
target_include_directories(mms_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_compile_features(mms_engine PUBLIC cxx_std_20)
target_link_libraries(mms_engine PRIVATE mms_build_flags)
set_target_properties(mms_engine PROPERTIES POSITION_INDEPENDENT_CODE ${MMS_BUILD_PYTHON})

if(MMS_BUILD_PYTHON)
  add_subdirectory(python)
endif()

if(MMS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(MMS_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()
