# The Python module simopt._simopt (nanobind). nanobind is taken from the Python environment
# (pip install nanobind), from nanobind_DIR, or fetched from GitHub.
# On Windows FindPython looks in the registry first; prefer the interpreter on PATH (the one the
# module is built for, e.g. MSYS2's), unless the caller chose otherwise
if(NOT DEFINED Python_FIND_REGISTRY)
  set(Python_FIND_REGISTRY LAST)
endif()
find_package(Python 3.9 REQUIRED COMPONENTS Interpreter Development.Module)

if(NOT nanobind_DIR AND NOT nanobind_ROOT)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                  OUTPUT_VARIABLE _nb_dir OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _nb_res ERROR_QUIET)
  if(_nb_res EQUAL 0)
    set(nanobind_ROOT "${_nb_dir}")
  endif()
endif()
find_package(nanobind CONFIG QUIET)
if(NOT nanobind_FOUND)
  FetchContent_Declare(nanobind GIT_REPOSITORY https://github.com/wjakob/nanobind.git GIT_TAG v2.15.0
                       GIT_SHALLOW TRUE GIT_SUBMODULES_RECURSE TRUE)
  FetchContent_MakeAvailable(nanobind)
endif()

# NOMINSIZE: the gallery problems are compiled into the module; their solvers need -O3, not -Os
nanobind_add_module(_simopt NB_STATIC NOMINSIZE module.cpp ${PROJECT_SOURCE_DIR}/apps/simopt/gallery.cpp)
target_link_libraries(_simopt PRIVATE simopt_app simopt_gallery simopt_options)
# GCC 16 (MinGW-w64) fails with an internal error in LTO of the module; the libraries keep their
# ordinary code (fat LTO objects), so the module links without it
set_target_properties(_simopt PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)

# In the build tree: <build>/python/simopt/{__init__.py, _simopt.*}, importable with
# PYTHONPATH=<build>/python.
set(SIMOPT_PYTHON_DIR ${PROJECT_BINARY_DIR}/python/simopt)
set_target_properties(_simopt PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${SIMOPT_PYTHON_DIR}
                                         LIBRARY_OUTPUT_DIRECTORY_RELEASE ${SIMOPT_PYTHON_DIR}
                                         RUNTIME_OUTPUT_DIRECTORY ${SIMOPT_PYTHON_DIR})
add_custom_command(TARGET _simopt POST_BUILD
                   COMMAND ${CMAKE_COMMAND} -E copy_if_different ${PROJECT_SOURCE_DIR}/python/simopt/__init__.py
                           ${SIMOPT_PYTHON_DIR}/__init__.py
                   COMMAND ${CMAKE_COMMAND} -E copy_if_different ${PROJECT_SOURCE_DIR}/python/simopt/py.typed
                           ${SIMOPT_PYTHON_DIR}/py.typed)

# Type stubs (_simopt.pyi): completion and signatures in editors
nanobind_add_stub(_simopt_stub MODULE _simopt OUTPUT ${SIMOPT_PYTHON_DIR}/_simopt.pyi
                  PYTHON_PATH ${SIMOPT_PYTHON_DIR} DEPENDS _simopt)

# pip install . (scikit-build-core): the module goes next to the package's Python files
if(SKBUILD)
  install(TARGETS _simopt LIBRARY DESTINATION simopt)
  install(FILES ${SIMOPT_PYTHON_DIR}/_simopt.pyi DESTINATION simopt)
endif()

if(SIMOPT_BUILD_TESTS)
  add_test(NAME python_bindings COMMAND Python::Interpreter ${PROJECT_SOURCE_DIR}/tests/python/test_bindings.py)
  set_tests_properties(python_bindings PROPERTIES ENVIRONMENT "PYTHONPATH=${PROJECT_BINARY_DIR}/python")
endif()
