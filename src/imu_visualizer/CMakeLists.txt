cmake_minimum_required(VERSION 3.8)
project(imu_visualizer)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options(-Wall -Wextra -Wpedantic)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(builtin_interfaces REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rosbag2_interfaces REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(yaml_cpp_vendor REQUIRED)
find_package(yaml-cpp REQUIRED)
find_package(Qt5 REQUIRED COMPONENTS Widgets)

add_library(imu_visualizer_core STATIC
  src/config.cpp
  src/time_series_ring_buffer.cpp
  src/topic_layout.cpp
)
target_include_directories(imu_visualizer_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(imu_visualizer_core yaml_cpp_vendor)
target_link_libraries(imu_visualizer_core PUBLIC yaml-cpp)

add_executable(imu_visualizer
  src/imu_collector.cpp
  src/main.cpp
  src/main_window.cpp
  src/time_series_plot_widget.cpp
)
target_include_directories(imu_visualizer PRIVATE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
ament_target_dependencies(imu_visualizer
  ament_index_cpp
  builtin_interfaces
  rclcpp
  rosbag2_interfaces
  sensor_msgs
)
target_link_libraries(imu_visualizer
  PRIVATE
    imu_visualizer_core
    Qt5::Widgets
)

install(TARGETS imu_visualizer
  DESTINATION lib/${PROJECT_NAME}
)
install(DIRECTORY include/
  DESTINATION include
)
install(DIRECTORY config/
  DESTINATION share/${PROJECT_NAME}/config
)
install(FILES README.md
  DESTINATION share/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_config_cpp test/test_config_cpp.cpp)
  if(TARGET test_config_cpp)
    target_link_libraries(test_config_cpp imu_visualizer_core)
  endif()

  ament_add_gtest(
    test_time_series_ring_buffer
    test/test_time_series_ring_buffer.cpp
  )
  if(TARGET test_time_series_ring_buffer)
    target_link_libraries(test_time_series_ring_buffer imu_visualizer_core)
  endif()

  ament_add_gtest(test_topic_layout test/test_topic_layout.cpp)
  if(TARGET test_topic_layout)
    target_link_libraries(test_topic_layout imu_visualizer_core)
  endif()
endif()

ament_package()
