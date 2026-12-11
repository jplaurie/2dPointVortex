cmake_minimum_required(VERSION 3.20)
project(PointVortex VERSION 0.7.0 LANGUAGES CXX)
option(POINT_VORTEX_OPENMP "Enable OpenMP acceleration" ON)
option(POINT_VORTEX_MPI "Build the MPI backend" ON)
option(POINT_VORTEX_MPI_TESTS "Run two-rank MPI tests with CTest" OFF)
option(POINT_VORTEX_CUDA "Build the CUDA backend" ON)
option(POINT_VORTEX_CUDA_TESTS "Run GPU-backed CUDA tests with CTest" OFF)
set(POINT_VORTEX_CUDA_ARCHITECTURES "all" CACHE STRING
    "CUDA target architectures: all, all-major, native, a semicolon-separated list, or empty")
set(POINT_VORTEX_LIBRARY_SOURCES
    src/compute.cpp src/timestep.cpp src/read.cpp src/checkpoint.cpp src/dipole.cpp
    src/backend_common.cpp initial_conditions/initial_condition.cpp)

function(add_point_vortex_library target)
  add_library(${target} ${POINT_VORTEX_LIBRARY_SOURCES})
  target_include_directories(${target} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
                                               ${CMAKE_CURRENT_SOURCE_DIR}/initial_conditions)
  target_compile_features(${target} PUBLIC cxx_std_20)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endfunction()

add_point_vortex_library(point_vortex_lib)
if(POINT_VORTEX_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(point_vortex_lib PUBLIC OpenMP::OpenMP_CXX)
  endif()
endif()

add_library(point_vortex_app OBJECT src/main.cpp src/simulation.cpp src/print.cpp src/run_output.cpp)
target_link_libraries(point_vortex_app PRIVATE point_vortex_lib)

function(add_point_vortex_backend name source library)
  set(backend point_vortex_backend_${name})
  add_library(${backend} OBJECT ${source})
  target_link_libraries(${backend} PUBLIC ${library} ${ARGN})

  add_executable(point_vortex_backend_benchmark_${name} src/backend_benchmark.cpp)
  target_link_libraries(point_vortex_backend_benchmark_${name} PRIVATE ${backend})

  if(NOT name STREQUAL "serial")
    add_executable(point_vortex_${name})
    target_link_libraries(point_vortex_${name} PRIVATE point_vortex_app ${backend})
  endif()
endfunction()

add_point_vortex_backend(cpu src/backend_cpu.cpp point_vortex_lib)
# Preserve the original CPU executable name.
add_executable(point_vortex)
target_link_libraries(point_vortex PRIVATE point_vortex_app point_vortex_backend_cpu)

set(serial_library point_vortex_lib)
if(POINT_VORTEX_OPENMP AND OpenMP_CXX_FOUND)
  add_point_vortex_library(point_vortex_lib_serial)
  set(serial_library point_vortex_lib_serial)
endif()
add_point_vortex_backend(serial src/backend_cpu.cpp ${serial_library})

if(POINT_VORTEX_MPI)
  find_package(MPI COMPONENTS CXX)
  if(MPI_CXX_FOUND)
    add_point_vortex_backend(mpi src/backend_mpi.cpp point_vortex_lib MPI::MPI_CXX)
  else()
    message(WARNING "MPI was not found; point_vortex_mpi will not be built")
  endif()
endif()

if(POINT_VORTEX_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    set(cuda_architectures "${POINT_VORTEX_CUDA_ARCHITECTURES}")
    if(cuda_architectures STREQUAL "")
      set(cuda_architectures "${CMAKE_CUDA_ARCHITECTURES}")
    endif()
    foreach(backend IN ITEMS cuda cuda_mixed)
      add_point_vortex_backend(${backend} src/backend_${backend}.cu point_vortex_lib)
      set(target point_vortex_backend_${backend})
      set_target_properties(${target} PROPERTIES CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
      if(CMAKE_VERSION VERSION_LESS 3.23 AND cuda_architectures MATCHES "^all(-major)?$")
        # Older CMake releases do not recognize these NVIDIA compiler modes.
        set_property(TARGET ${target} PROPERTY CUDA_ARCHITECTURES OFF)
        target_compile_options(${target} PRIVATE "-arch=${cuda_architectures}")
      else()
        set_property(TARGET ${target} PROPERTY CUDA_ARCHITECTURES "${cuda_architectures}")
      endif()
    endforeach()
    message(STATUS "PointVortex CUDA architectures: ${cuda_architectures}")
  else()
    message(WARNING "CUDA was not found; CUDA backends will not be built")
  endif()
endif()

add_executable(point_vortex_benchmark src/benchmark.cpp)
target_link_libraries(point_vortex_benchmark PRIVATE point_vortex_lib)
add_executable(point_vortex_initial initial_conditions/generate_initial.cpp)
target_link_libraries(point_vortex_initial PRIVATE point_vortex_lib)
include(CTest)
if(BUILD_TESTING)
  add_executable(point_vortex_tests tests/tests.cpp)
  target_link_libraries(point_vortex_tests PRIVATE point_vortex_lib)
  add_test(NAME point_vortex_tests COMMAND point_vortex_tests)
  add_executable(point_vortex_audit_tests tests/audit_tests.cpp)
  target_link_libraries(point_vortex_audit_tests PRIVATE point_vortex_lib)
  add_test(NAME point_vortex_audit_tests COMMAND point_vortex_audit_tests)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME point_vortex_output_tests
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/output_integration.py
                     $<TARGET_FILE:point_vortex_cpu>)
    if(POINT_VORTEX_MPI_TESTS AND TARGET point_vortex_mpi AND MPIEXEC_EXECUTABLE)
      add_test(NAME point_vortex_mpi_tests
               COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend_consistency.py
                       $<TARGET_FILE:point_vortex_cpu> ${MPIEXEC_EXECUTABLE}
                       ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                       $<TARGET_FILE:point_vortex_mpi> ${MPIEXEC_POSTFLAGS})
      set_tests_properties(point_vortex_mpi_tests PROPERTIES LABELS "mpi")
    endif()
    if(POINT_VORTEX_CUDA_TESTS)
      if(TARGET point_vortex_cuda)
        add_test(NAME point_vortex_cuda_tests
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend_consistency.py
                         $<TARGET_FILE:point_vortex_cpu>
                         $<TARGET_FILE:point_vortex_cuda>)
        set_tests_properties(point_vortex_cuda_tests PROPERTIES LABELS "cuda")
      endif()
      if(TARGET point_vortex_cuda_mixed)
        add_test(NAME point_vortex_cuda_mixed_tests
                 COMMAND ${Python3_EXECUTABLE}
                         ${CMAKE_CURRENT_SOURCE_DIR}/tests/mixed_precision_consistency.py
                         $<TARGET_FILE:point_vortex_cpu>
                         $<TARGET_FILE:point_vortex_cuda_mixed>)
        set_tests_properties(point_vortex_cuda_mixed_tests PROPERTIES LABELS "cuda")
      endif()
    endif()
  endif()
endif()
