find_package(Catch2 3 QUIET)
if(NOT Catch2_FOUND)
  FetchContent_Declare(Catch2 GIT_REPOSITORY https://github.com/catchorg/Catch2.git GIT_TAG v3.5.4)
  FetchContent_MakeAvailable(Catch2)
endif()
include(Catch)

add_executable(simopt_tests
  test_linalg.cpp
  test_problems.cpp
  test_oracle.cpp
  test_optim.cpp
  test_api.cpp
  test_gallery.cpp
  test_gallery_exact.cpp
  test_inverse.cpp)
target_link_libraries(simopt_tests PRIVATE simopt_core simopt_gallery simopt_options Catch2::Catch2WithMain)
if(SIMOPT_BUILD_APP)
  target_sources(simopt_tests PRIVATE test_app.cpp)
  target_link_libraries(simopt_tests PRIVATE simopt_app)
endif()
catch_discover_tests(simopt_tests)
