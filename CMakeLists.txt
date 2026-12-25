cmake_minimum_required(VERSION 3.25)
project(market_making_simulator VERSION 0.1.0 LANGUAGES CXX)

option(MMS_BUILD_TESTS "Build the unit tests" ${PROJECT_IS_TOP_LEVEL})
option(MMS_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" OFF)
option(MMS_SANITIZE "Build with address and undefined-behaviour sanitizers" OFF)

set(CMAKE_CXX_EXTENSIONS OFF)

# Header-only until the order book adds its first source file.
add_library(mms_engine INTERFACE)
add_library(mms::engine ALIAS mms_engine)
target_include_directories(mms_engine INTERFACE ${PROJECT_SOURCE_DIR}/include)
target_compile_features(mms_engine INTERFACE cxx_std_20)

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

if(MMS_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()
