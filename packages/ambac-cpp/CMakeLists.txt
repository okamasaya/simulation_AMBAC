cmake_minimum_required(VERSION 3.20)
project(ambac_core VERSION 0.0.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(AMBAC_BUILD_TESTS "Build tests" ON)

# Core library: C++ implementation behind a C ABI (include/ambac/ambac.h).
# The same shared library is loaded by the Python binding (nanobind, M3),
# the MuJoCo plugin (M3), the ROS2 node (M4), Unity via P/Invoke (M5) and UE5.
set(AMBAC_SOURCES src/limits.cpp src/c_api.cpp)
add_library(ambac_core SHARED ${AMBAC_SOURCES})
target_include_directories(ambac_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_compile_definitions(ambac_core PRIVATE AMBAC_BUILDING_DLL)
set_target_properties(ambac_core PROPERTIES
  VERSION ${PROJECT_VERSION}
  C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
if(MSVC)
  target_compile_options(ambac_core PRIVATE /W4)
else()
  target_compile_options(ambac_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(AMBAC_BUILD_TESTS)
  enable_testing()
  # C++ internals are hidden in the shared library, so the C++ unit test
  # compiles the sources directly; the C ABI test uses the shared library.
  add_executable(test_limits tests/test_limits.cpp ${AMBAC_SOURCES})
  target_include_directories(test_limits PRIVATE include)
  target_compile_definitions(test_limits PRIVATE AMBAC_BUILDING_DLL)
  add_test(NAME limits COMMAND test_limits)

  # Pure C consumer: proves the header is a usable C ABI (what C#, UE5 and
  # MuJoCo plugins see).
  add_executable(test_c_abi tests/test_c_abi.c)
  target_link_libraries(test_c_abi PRIVATE ambac_core)
  add_test(NAME c_abi COMMAND test_c_abi)
endif()

include(GNUInstallDirs)
install(TARGETS ambac_core)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
