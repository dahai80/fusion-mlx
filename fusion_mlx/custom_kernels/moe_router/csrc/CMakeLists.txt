cmake_minimum_required(VERSION 3.27)

project(fusion_mlx_moe_router LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BUILD_SHARED_LIBS "Build extensions as a shared library" ON)

find_package(
  Python 3.8
  COMPONENTS Interpreter Development.Module
  REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m mlx --cmake-dir
  OUTPUT_STRIP_TRAILING_WHITESPACE
  OUTPUT_VARIABLE MLX_ROOT)
find_package(MLX CONFIG REQUIRED)
list(GET MLX_INCLUDE_DIRS 0 MOE_ROUTER_MLX_INCLUDE_DIR)

add_library(fusion_mlx_moe_router_ops)
target_sources(
  fusion_mlx_moe_router_ops
  PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/moe_router.cpp)
target_include_directories(
  fusion_mlx_moe_router_ops
  PUBLIC ${CMAKE_CURRENT_LIST_DIR})
target_compile_definitions(
  fusion_mlx_moe_router_ops
  PUBLIC MOE_ROUTER_MLX_INCLUDE_DIR="${MOE_ROUTER_MLX_INCLUDE_DIR}")
target_link_libraries(fusion_mlx_moe_router_ops PUBLIC mlx)

if(MLX_BUILD_METAL)
  set(MOE_ROUTER_METAL_SOURCES
      ${CMAKE_CURRENT_LIST_DIR}/moe_router.metal)
  file(GLOB_RECURSE MOE_ROUTER_METAL_HEADERS CONFIGURE_DEPENDS
       ${CMAKE_CURRENT_LIST_DIR}/*.h)
  set(MOE_ROUTER_METAL_FLAGS
      -x
      metal
      -Wall
      -Wextra
      -fno-fast-math
      -Wno-c++17-extensions
      -Wno-c++20-extensions)
  if(NOT CMAKE_OSX_DEPLOYMENT_TARGET STREQUAL "")
    set(MOE_ROUTER_METAL_FLAGS
        ${MOE_ROUTER_METAL_FLAGS}
        "-mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}")
  endif()
  set(MOE_ROUTER_METAL_INCLUDE_ARGS)
  list(APPEND MOE_ROUTER_METAL_INCLUDE_ARGS -I${CMAKE_CURRENT_LIST_DIR})
  foreach(INCLUDE_DIR IN LISTS MLX_INCLUDE_DIRS)
    list(APPEND MOE_ROUTER_METAL_INCLUDE_ARGS -I${INCLUDE_DIR})
  endforeach()
  set(MOE_ROUTER_METAL_AIR)
  foreach(SRCFILE IN LISTS MOE_ROUTER_METAL_SOURCES)
    get_filename_component(TARGET_NAME ${SRCFILE} NAME_WE)
    set(AIR_FILE ${CMAKE_CURRENT_BINARY_DIR}/${TARGET_NAME}.air)
    add_custom_command(
      OUTPUT ${AIR_FILE}
      COMMAND xcrun -sdk macosx metal ${MOE_ROUTER_METAL_FLAGS} -c ${SRCFILE}
              ${MOE_ROUTER_METAL_INCLUDE_ARGS} -o ${AIR_FILE}
      DEPENDS ${SRCFILE} ${MOE_ROUTER_METAL_HEADERS}
      COMMENT "Building ${TARGET_NAME}.air"
      VERBATIM)
    list(APPEND MOE_ROUTER_METAL_AIR ${AIR_FILE})
  endforeach()

  set(MOE_ROUTER_METALLIB
      ${CMAKE_LIBRARY_OUTPUT_DIRECTORY}/fusion_mlx_moe_router.metallib)
  add_custom_command(
    OUTPUT ${MOE_ROUTER_METALLIB}
    COMMAND xcrun -sdk macosx metal ${MOE_ROUTER_METAL_AIR} -o
            ${MOE_ROUTER_METALLIB}
    DEPENDS ${MOE_ROUTER_METAL_AIR}
    COMMENT "Building fusion_mlx_moe_router.metallib"
    VERBATIM)
  add_custom_target(moe_router_metallib DEPENDS ${MOE_ROUTER_METALLIB})

  add_dependencies(fusion_mlx_moe_router_ops moe_router_metallib)
endif()

nanobind_add_module(
  _ext
  NB_STATIC
  STABLE_ABI
  LTO
  NOMINSIZE
  NB_DOMAIN
  mlx
  ${CMAKE_CURRENT_LIST_DIR}/bindings.cpp)
target_link_libraries(_ext PRIVATE fusion_mlx_moe_router_ops)

if(BUILD_SHARED_LIBS)
  target_link_options(_ext PRIVATE -Wl,-rpath,@loader_path)
endif()
