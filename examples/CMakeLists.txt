# The examples build inside SimOpt's tree or on their own against an installed SimOpt:
#
#   cmake -S examples -B build-examples -DCMAKE_PREFIX_PATH=<SimOpt install prefix>
cmake_minimum_required(VERSION 3.20)
project(SimOptExamples LANGUAGES CXX)

if(NOT TARGET SimOpt::core)
  find_package(SimOpt 3 REQUIRED)
endif()

# std::print on some libstdc++ builds (MinGW-w64) needs libstdc++exp; SimOpt's own build knows
if(DEFINED SIMOPT_PRINT_LIBS)
  set(_print_libs ${SIMOPT_PRINT_LIBS})
elseif(MINGW)
  set(_print_libs stdc++exp)
endif()

foreach(example quickstart options_tour noisy_data)
  add_executable(simopt_example_${example} ${example}.cpp)
  target_link_libraries(simopt_example_${example} PRIVATE SimOpt::core ${_print_libs})
endforeach()
