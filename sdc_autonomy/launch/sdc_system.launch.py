import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_gazebo = get_package_share_directory('sdc_gazebo')
    pkg_autonomy = get_package_share_directory('sdc_autonomy')

    params_file = os.path.join(pkg_autonomy, 'config', 'sdc_params.yaml')
    headless = LaunchConfiguration('headless')
    use_rviz = LaunchConfiguration('use_rviz')
    auto_start = LaunchConfiguration('auto_start')

    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo, 'launch', 'city_sim.launch.py')
        ),
        launch_arguments={
            'headless': headless,
            'use_rviz': use_rviz,
        }.items(),
    )

    perception_node = Node(
        package='sdc_autonomy',
        executable='perception_node',
        name='perception_node',
        parameters=[params_file],
        output='screen',
    )

    traffic_node = Node(
        package='sdc_autonomy',
        executable='world_traffic_node',
        name='world_traffic_node',
        parameters=[params_file],
        output='screen',
    )

    controller_node = Node(
        package='sdc_autonomy',
        executable='driving_controller_node',
        name='driving_controller_node',
        parameters=[params_file, {'auto_start': auto_start}],
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('use_rviz', default_value='false'),
        DeclareLaunchArgument('auto_start', default_value='true'),
        sim_launch,
        perception_node,
        traffic_node,
        controller_node,
    ])
