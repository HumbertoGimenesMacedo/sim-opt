cmake_minimum_required(VERSION 3.20)
project(SimOpt VERSION 3.0.0 LANGUAGES CXX
        DESCRIPTION "Inexact first-order methods for PDE/ODE-constrained optimization (ARTEA + IGDM-D)")

# SimOpt is used as the main project, or by another one through add_subdirectory / FetchContent
# (then only the library is built unless asked otherwise).
string(COMPARE EQUAL "${CMAKE_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}" SIMOPT_TOP_LEVEL)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(SIMOPT_TOP_LEVEL)
  set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
endif()

option(SIMOPT_BUILD_TESTS "Build the test suite" ${SIMOPT_TOP_LEVEL})
option(SIMOPT_BUILD_APP "Build the simopt command-line program (needs nlohmann_json)" ${SIMOPT_TOP_LEVEL})
option(SIMOPT_BUILD_BENCH "Build the solver micro-benchmark" ${SIMOPT_TOP_LEVEL})
option(SIMOPT_BUILD_EXAMPLES "Build the examples" ${SIMOPT_TOP_LEVEL})
option(SIMOPT_BUILD_PYTHON "Build the Python module (nanobind; found through Python or fetched)" OFF)
option(SIMOPT_INSTALL "Generate the install rules (library, headers, CMake package, program)" ${SIMOPT_TOP_LEVEL})
option(SIMOPT_NATIVE "Optimize for the build machine (-march=native); never for distributed binaries" OFF)
set(SIMOPT_ARCH "" CACHE STRING
    "Target ISA for binaries run on other machines, e.g. x86-64-v3 (AVX2 + FMA); empty = compiler default")
option(SIMOPT_LTO "Link-time optimization" ON)
option(SIMOPT_SANITIZE "AddressSanitizer + UBSan (debug builds)" OFF)

# ---- dependencies: header-only, found on the system or fetched ----
include(FetchContent)
if(SIMOPT_BUILD_APP OR SIMOPT_BUILD_PYTHON)
  find_package(nlohmann_json 3.10 QUIET)
  if(NOT nlohmann_json_FOUND)
    FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz)
    FetchContent_MakeAvailable(json)
  endif()
endif()

# ---- version / build information recorded in every run.json ----
find_package(Git QUIET)
set(SIMOPT_GIT_COMMIT "unknown")
if(GIT_FOUND)
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short=12 HEAD
                  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
                  OUTPUT_VARIABLE SIMOPT_GIT_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  execute_process(COMMAND ${GIT_EXECUTABLE} diff --quiet HEAD -- src include apps
                  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} RESULT_VARIABLE _dirty ERROR_QUIET)
  if(_dirty)
    set(SIMOPT_GIT_COMMIT "${SIMOPT_GIT_COMMIT}-dirty")
  endif()
endif()
string(TOUPPER "${CMAKE_BUILD_TYPE}" _bt)
set(SIMOPT_CXX_FLAGS_ALL "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_bt}}")
configure_file(cmake/version.hpp.in ${CMAKE_CURRENT_BINARY_DIR}/generated/simopt/version.hpp @ONLY)

if(SIMOPT_LTO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT _ipo OUTPUT _ipo_msg LANGUAGES CXX)
  if(_ipo)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
  endif()
endif()

# ---- flags for SimOpt's own targets (never passed on to projects that use the library) ----
add_library(simopt_options INTERFACE)
target_compile_features(simopt_options INTERFACE cxx_std_23)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(simopt_options INTERFACE -Wall -Wextra -Wpedantic -Wshadow -fno-math-errno)
  # never -ffast-math: it breaks NaN/Inf handling and bitwise reproducibility
  if(SIMOPT_NATIVE)
    target_compile_options(simopt_options INTERFACE -march=native)
  elseif(SIMOPT_ARCH)
    target_compile_options(simopt_options INTERFACE -march=${SIMOPT_ARCH})
  endif()
  if(SIMOPT_SANITIZE)
    target_compile_options(simopt_options INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
    target_link_options(simopt_options INTERFACE -fsanitize=address,undefined)
  endif()
  # LTO objects in an installed static library also carry ordinary code, so that projects
  # built without LTO (or with another compiler version) can link it. Clang supports fat LTO
  # objects from version 17 (ELF); where it does not, the library itself is built without LTO
  # (see simopt_core), since its bitcode-only objects cannot be read by a plain linker.
  if(CMAKE_INTERPROCEDURAL_OPTIMIZATION AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    target_compile_options(simopt_options INTERFACE -ffat-lto-objects)
  elseif(CMAKE_INTERPROCEDURAL_OPTIMIZATION AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-flto=thin -ffat-lto-objects" SIMOPT_FAT_LTO)
    if(SIMOPT_FAT_LTO)
      target_compile_options(simopt_options INTERFACE -ffat-lto-objects)
    else()
      set(SIMOPT_CORE_NO_LTO ON)
    endif()
  endif()
elseif(MSVC)
  target_compile_options(simopt_options INTERFACE /W4 /permissive- /fp:precise)
endif()
if(WIN32)
  target_compile_definitions(simopt_options INTERFACE _USE_MATH_DEFINES NOMINMAX)
endif()

# std::print: some libstdc++ builds (MinGW-w64) keep its terminal support in libstdc++exp
include(CheckCXXSourceCompiles)
set(_print_src "#include <print>\nint main() { std::println(\"{}\", 1); }")
set(CMAKE_REQUIRED_FLAGS "${CMAKE_CXX${CMAKE_CXX_STANDARD}_STANDARD_COMPILE_OPTION}")
check_cxx_source_compiles("${_print_src}" SIMOPT_PRINT_LINKS)
set(SIMOPT_PRINT_LIBS "")
if(NOT SIMOPT_PRINT_LINKS)
  set(CMAKE_REQUIRED_LIBRARIES stdc++exp)
  check_cxx_source_compiles("${_print_src}" SIMOPT_PRINT_NEEDS_STDCXXEXP)
  unset(CMAKE_REQUIRED_LIBRARIES)
  if(SIMOPT_PRINT_NEEDS_STDCXXEXP)
    set(SIMOPT_PRINT_LIBS stdc++exp)
  else()
    message(FATAL_ERROR "SimOpt needs a C++23 standard library with std::print (GCC >= 14, Clang >= 18, MSVC >= 19.37)")
  endif()
endif()
unset(CMAKE_REQUIRED_FLAGS)
target_link_libraries(simopt_options INTERFACE ${SIMOPT_PRINT_LIBS})

# ---- numerical core and public API: no third-party dependency ----
add_library(simopt_core
  src/core/clock.cpp
  src/linalg/thomas.cpp
  src/linalg/sor.cpp
  src/problems/second_order_ode.cpp
  src/problems/laplace2d.cpp
  src/problems/tikhonov.cpp
  src/oracle/artea.cpp
  src/oracle/calibrated_gamma.cpp
  src/oracle/certified_gamma.cpp
  src/oracle/curvature.cpp
  src/optim/direction.cpp
  src/optim/igdmd.cpp
  src/api/minimize.cpp
  src/api/inverse.cpp)
add_library(SimOpt::core ALIAS simopt_core)
set_target_properties(simopt_core PROPERTIES EXPORT_NAME core OUTPUT_NAME simopt)
if(SIMOPT_CORE_NO_LTO)
  set_target_properties(simopt_core PROPERTIES INTERPROCEDURAL_OPTIMIZATION OFF)
endif()
target_compile_features(simopt_core PUBLIC cxx_std_23)
target_include_directories(simopt_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(simopt_core PRIVATE $<BUILD_INTERFACE:simopt_options>)

# ---- the gallery of inverse problems (header-only, examples/gallery): used by the program and tests
add_library(simopt_gallery INTERFACE)
target_include_directories(simopt_gallery INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/examples/gallery)
target_link_libraries(simopt_gallery INTERFACE simopt_core)

# ---- application layer: JSON configuration, presets, output ----
if(SIMOPT_BUILD_APP OR SIMOPT_BUILD_PYTHON)
  add_library(simopt_app src/app/presets.cpp src/app/config.cpp src/app/builder.cpp src/app/runner.cpp)
  add_library(SimOpt::app ALIAS simopt_app)
  target_link_libraries(simopt_app PUBLIC simopt_core nlohmann_json::nlohmann_json simopt_options)
endif()
if(SIMOPT_BUILD_APP)
  add_executable(simopt apps/simopt/main.cpp apps/simopt/gallery.cpp)
  target_link_libraries(simopt PRIVATE simopt_app simopt_gallery)
endif()

if(SIMOPT_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(SIMOPT_BUILD_BENCH)
  add_executable(simopt_bench bench/bench_solvers.cpp)
  target_link_libraries(simopt_bench PRIVATE simopt_core simopt_options)
  add_executable(simopt_omega_check bench/omega_check.cpp)
  target_link_libraries(simopt_omega_check PRIVATE simopt_core simopt_options)
endif()

if(SIMOPT_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

# ---- Python module (python/simopt): the static libraries go into a shared module ----
if(SIMOPT_BUILD_PYTHON)
  set_target_properties(simopt_core simopt_app PROPERTIES POSITION_INDEPENDENT_CODE ON)
  add_subdirectory(python/bindings)
endif()

# ---- install: library + headers + CMake package (find_package(SimOpt)), and the program ----
if(SIMOPT_INSTALL)
  include(CMakePackageConfigHelpers)
  install(TARGETS simopt_core EXPORT SimOptTargets
          ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
          LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
          RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  # the JSON application layer (include/simopt/app) belongs to the program, not to the library
  install(DIRECTORY include/simopt DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} PATTERN "app" EXCLUDE)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/generated/simopt/version.hpp
          DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/simopt)
  set(SIMOPT_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/SimOpt)
  install(EXPORT SimOptTargets NAMESPACE SimOpt:: DESTINATION ${SIMOPT_CMAKE_DIR})
  configure_package_config_file(cmake/SimOptConfig.cmake.in ${CMAKE_CURRENT_BINARY_DIR}/SimOptConfig.cmake
                                INSTALL_DESTINATION ${SIMOPT_CMAKE_DIR})
  write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/SimOptConfigVersion.cmake
                                   COMPATIBILITY SameMajorVersion)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/SimOptConfig.cmake ${CMAKE_CURRENT_BINARY_DIR}/SimOptConfigVersion.cmake
          DESTINATION ${SIMOPT_CMAKE_DIR})
  if(SIMOPT_BUILD_APP)
    install(TARGETS simopt RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  endif()
endif()
