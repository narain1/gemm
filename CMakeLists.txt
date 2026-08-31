cmake_minimum_required(VERSION 3.20)
project(m5_gemm_cpp LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

if(APPLE)
  set_source_files_properties(m5_gemm.cpp PROPERTIES LANGUAGE OBJCXX)
endif()

add_library(m5_gemm STATIC m5_gemm.cpp)
target_include_directories(m5_gemm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
if(APPLE)
  target_link_libraries(m5_gemm PUBLIC "-framework Foundation" "-framework Metal")
endif()

target_compile_options(m5_gemm PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang>:-O3 -ffast-math -mcpu=native>
)

add_executable(m5_gemm_bench bench.cpp)
target_link_libraries(m5_gemm_bench PRIVATE m5_gemm)
target_compile_options(m5_gemm_bench PRIVATE
  $<$<CXX_COMPILER_ID:AppleClang,Clang>:-O3 -ffast-math -mcpu=native>
)
