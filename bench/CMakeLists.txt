add_executable(mms_benchmark benchmark.cpp)
target_link_libraries(mms_benchmark PRIVATE mms::engine mms_build_flags)

if(MMS_BUILD_TESTS)
  # Only checks that the benchmark still runs. The numbers are not judged.
  add_test(NAME benchmark_runs COMMAND mms_benchmark 1000)
endif()
