cmake_minimum_required(VERSION 3.24)
project(dicomnode_c LANGUAGES CXX)

message("Building with ${CMAKE_VERSION} - ${CMAKE_BUILD_TYPE}")

# This is kinda sketch but w/e
set(CMAKE_MODULE_PATH "${CMAKE_ROOT}/../venv/lib/python3.12/site-packages/pybind11/share/cmake")

find_package(TBB REQUIRED)

set(VERSION_INFO 0.0.1)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Python COMPONENTS Interpreter Development REQUIRED)
include(FetchContent)
FetchContent_Declare(
        pybind11
        GIT_REPOSITORY https://github.com/pybind/pybind11.git
        GIT_TAG        v3.0.3
)
FetchContent_MakeAvailable(pybind11)

function(add_cpp_library name source)
  add_library(${name} OBJECT ${source})
  target_link_libraries(${name} PRIVATE pybind11::module Python::Python TBB::tbb)
  target_precompile_headers(
    ${name}
    PRIVATE
    <pybind11/pybind11.h>
    <pybind11/numpy.h>
  )
  target_include_directories(${name} PRIVATE ${pybind11_INCLUDE_DIRS} ${Python_INCLUDE_DIRS})
  target_compile_options(${name} PRIVATE -O3 -Wall -Wextra)
  set_property(TARGET ${name} PROPERTY POSITION_INDEPENDENT_CODE ON)
endfunction()

set(CPP_LIBRARIES
  cpp_interpolation python_interpolation.cpp
  cpp_registration python_registration.cpp
)

set(CPP_OBJECT_TARGETS)
list(LENGTH CPP_LIBRARIES CPP_LIBRARY_COUNT)
math(EXPR CPP_LIBRARY_COUNT "${CPP_LIBRARY_COUNT} - 1")

foreach(INDEX RANGE 0 ${CPP_LIBRARY_COUNT} 2)
  math(EXPR SOURCE_INDEX "${INDEX} + 1")
  list(GET CPP_LIBRARIES ${INDEX} LIBRARY_NAME)
  list(GET CPP_LIBRARIES ${SOURCE_INDEX} SOURCE_FILE)
  add_cpp_library(${LIBRARY_NAME} ${SOURCE_FILE})
  list(APPEND CPP_OBJECT_TARGETS $<TARGET_OBJECTS:${LIBRARY_NAME}>)
endforeach()

pybind11_add_module(
  _cpp
  SHARED
  python_entry_point.cpp
  ${CPP_OBJECT_TARGETS}
)
target_link_libraries(_cpp PRIVATE TBB::tbb)

target_compile_options(_cpp PRIVATE -Wall -Wextra)

target_precompile_headers(
    _cpp
    PRIVATE
    <pybind11/pybind11.h>
    <pybind11/numpy.h>
  )

if (NOT DEFINED NO_TESTING)
  add_subdirectory(tests)
endif()
