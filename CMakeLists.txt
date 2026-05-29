cmake_minimum_required(VERSION 3.10)

project(YoloCatDetect)

find_package(OpenCV REQUIRED)

add_executable(YoloCatDetect main.cpp)

target_link_libraries(YoloCatDetect ${OpenCV_LIBS})