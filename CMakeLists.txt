cmake_minimum_required(VERSION 3.20)

set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Default: Debug (-g, nessuna ottimizzazione). Release: -O2 al posto di -O3.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG" CACHE STRING "" FORCE)

project(room_occupancy LANGUAGES CXX)

add_executable(ro_app src/main.cpp)
target_include_directories(ro_app PRIVATE src)

if(MSVC)
  target_compile_options(ro_app PRIVATE /W4 /WX)
else()
  target_compile_options(
      ro_app PRIVATE -Wall -Wextra -Wpedantic -Werror
      -Wdangling-else -Wreturn-local-addr
      -Wpessimizing-move -Wredundant-move)
endif()

# In Release (-DNDEBUG) gli assert sono disattivati: compila i test solo in dev
if(NOT CMAKE_BUILD_TYPE STREQUAL "Release")
  add_executable(verify_tests tests/verify_architecture.cpp)
  target_include_directories(verify_tests PRIVATE src)
  if(MSVC)
    target_compile_options(verify_tests PRIVATE /W4 /WX)
  else()
    target_compile_options(
        verify_tests PRIVATE -Wall -Wextra -Wpedantic -Werror
        -Wdangling-else -Wreturn-local-addr
        -Wpessimizing-move -Wredundant-move)
  endif()

  enable_testing()
  add_test(NAME ArchitectureAndMathTests COMMAND verify_tests)
endif()
