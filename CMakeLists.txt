cmake_minimum_required(VERSION 3.20)

set(CMAKE_CXX_COMPILER clang++)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

project(room_occupancy LANGUAGES CXX)

add_executable(ro_app src/main.cpp)
target_include_directories(ro_app PRIVATE src)

add_executable(verify_tests tests/verify_architecture.cpp)
target_include_directories(verify_tests PRIVATE src)
target_compile_options(
  verify_tests PRIVATE -Wall -Wextra -Wpedantic
  -Werror -Wdangling-else -Wreturn-local-addr
  -Wpessimizing-move -Wredundant-move)

enable_testing()
add_test(NAME ArchitectureAndMathTests COMMAND verify_tests)

if(MSVC)
  target_compile_options(ro_app PRIVATE /W4)
else()
  target_compile_options(
  ro_app PRIVATE -Wall -Wextra -Wpedantic
-Werror -Wdangling-else -Wreturn-local-addr -Wpessimizing-move -Wredundant-move)



endif()
