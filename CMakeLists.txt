cmake_minimum_required(VERSION 3.16)
project(quarterbyte_infer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_executable(quarterbyte_infer src/main.cpp)
