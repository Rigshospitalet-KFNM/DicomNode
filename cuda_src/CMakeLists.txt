cmake_minimum_required(VERSION 3.24)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${CMAKE_CURRENT_SOURCE_DIR}/cmake )
include(FindCudaCompatibleGCC)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(dicomnode_c LANGUAGES CUDA CXX)

message("Building with ${CMAKE_VERSION} - ${CMAKE_BUILD_TYPE}")

find_package(Python COMPONENTS Interpreter Development REQUIRED)

include(FetchContent)
FetchContent_Declare(
  pybind11
  GIT_REPOSITORY https://github.com/pybind/pybind11.git
  GIT_TAG        v3.0.3
)
FetchContent_MakeAvailable(pybind11)

# Create object libraries for each source file
function(add_cuda_library name source)
  add_library(${name} OBJECT ${source})
  target_link_libraries(${name} PRIVATE pybind11::module Python::Python utilities)
  target_include_directories(${name} PRIVATE ${pybind11_INCLUDE_DIRS} ${Python_INCLUDE_DIRS})
  target_compile_options(${name} PRIVATE $<$<CONFIG:Release>:-O3>)
  target_compile_options(${name} PRIVATE -Wno-deprecated-gpu-targets)
  target_compile_options(${name} PRIVATE -Xcompiler=-Wall,-Wextra,-Wno-unknown-pragmas)
  set_property(TARGET ${name} PROPERTY POSITION_INDEPENDENT_CODE ON)
endfunction()

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

add_library(utilities OBJECT python/utilities.cu)
target_link_libraries(utilities PRIVATE pybind11::module Python::Python)
target_include_directories(utilities PRIVATE ${pybind11_INCLUDE_DIRS} ${Python_INCLUDE_DIRS})
target_compile_options(utilities PRIVATE $<$<CONFIG:Release>:-O3>)
target_compile_options(utilities PRIVATE -Wno-deprecated-gpu-targets)
target_compile_options(utilities PRIVATE -Xcompiler=-Wall,-Wextra,-Wno-unknown-pragmas)
set_property(TARGET utilities PROPERTY POSITION_INDEPENDENT_CODE ON)

set(CUDA_LIBRARIES
  bounding_box python/python_bounding_box.cu
  cuda_management python/python_cuda_management.cu
  mirror python/python_mirror.cu
  interpolation python/python_interpolation.cu
  labeling python/python_labeling.cu
  registration python/python_registration.cu
  center_of_gravity python/python_center_of_gravity.cu
)

set(CUDA_OBJECT_TARGETS)
list(LENGTH CUDA_LIBRARIES LIBRARY_COUNT)
math(EXPR LIBRARY_COUNT "${LIBRARY_COUNT} - 1")
foreach(INDEX RANGE 0 ${LIBRARY_COUNT} 2)
  math(EXPR SOURCE_INDEX "${INDEX} + 1")
  list(GET CUDA_LIBRARIES ${INDEX} LIBRARY_NAME)
  list(GET CUDA_LIBRARIES ${SOURCE_INDEX} SOURCE_FILE)
  add_cuda_library(${LIBRARY_NAME} ${SOURCE_FILE})
  list(APPEND CUDA_OBJECT_TARGETS $<TARGET_OBJECTS:${LIBRARY_NAME}>)
endforeach()

pybind11_add_module(_cuda SHARED
                    python_entry_point.cu
                    $<TARGET_OBJECTS:utilities>
                    ${CUDA_OBJECT_TARGETS}
)
set_property(TARGET _cuda PROPERTY CUDA_ARCHITECTURES native)
target_compile_options(_cuda PRIVATE -Xcompiler=-Wall,-Wextra,-Wno-unknown-pragmas)
target_compile_options(_cuda PRIVATE -Wno-deprecated-gpu-targets)

# In debug create tests:
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  add_subdirectory(tests)
endif()
