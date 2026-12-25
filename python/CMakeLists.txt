set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_core bindings.cpp)
target_link_libraries(_core PRIVATE mms::engine mms_build_flags)
install(TARGETS _core DESTINATION mms)
