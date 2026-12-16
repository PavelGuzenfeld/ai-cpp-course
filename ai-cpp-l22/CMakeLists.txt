cmake_minimum_required(VERSION 3.20)
project(nanobind-l22)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python3 COMPONENTS Interpreter Development)
find_package(Python REQUIRED COMPONENTS Interpreter Development)
find_package(nanobind CONFIG REQUIRED HINTS /usr/local/nanobind/cmake)
find_package(Threads REQUIRED)

include_directories(SYSTEM /usr/local/nanobind/include)

nanobind_add_module(sched_native NB_STATIC NOMINSIZE FREE_THREADED sched_native.cpp)
target_compile_options(sched_native PRIVATE -O3)
target_link_libraries(sched_native PRIVATE Threads::Threads)
set_target_properties(sched_native PROPERTIES PREFIX "" SUFFIX ".so")
install(TARGETS sched_native
    DESTINATION lib/python${Python3_VERSION_MAJOR}.${Python3_VERSION_MINOR}/site-packages)
