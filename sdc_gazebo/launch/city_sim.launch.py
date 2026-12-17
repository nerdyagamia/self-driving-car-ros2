import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _launch_gazebo(context, *args, **kwargs):
    pkg_gazebo = get_package_share_directory('sdc_gazebo')
    pkg_ros_gz = get_package_share_directory('ros_gz_sim')
    world_path = os.path.join(pkg_gazebo, 'worlds', 'city_road.sdf')

    headless = LaunchConfiguration('headless').perform(context).lower() == 'true'
    gz_flags = '-r -s -v 2' if headless else '-r -v 2'

    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(pkg_ros_gz, 'launch', 'gz_sim.launch.py')
            ),
            launch_arguments={
                'gz_args': f'{gz_flags} {world_path}',
                'on_exit_shutdown': 'true',
            }.items(),
        )
    ]


def generate_launch_description():
    pkg_desc = get_package_share_directory('sdc_description')
    pkg_gazebo = get_package_share_directory('sdc_gazebo')

    xacro_path = os.path.join(pkg_desc, 'urdf', 'ackermann_car.urdf.xacro')
    rviz_path = os.path.join(pkg_desc, 'rviz', 'sdc.rviz')
    bridge_cfg = os.path.join(pkg_gazebo, 'config', 'ros_gz_bridge.yaml')

    robot_description = ParameterValue(Command(['xacro ', xacro_path]), value_type=str)
    use_rviz = LaunchConfiguration('use_rviz')

    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument('use_rviz', default_value='false'),

        OpaqueFunction(function=_launch_gazebo),

        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description, 'use_sim_time': True}],
            output='screen',
        ),

        # Spawn Ackermann EV centered in right driving lane (x=0.0, y=-1.50, yaw=0.0)
        Node(
            package='ros_gz_sim',
            executable='create',
            arguments=[
                '-name', 'ackermann_car',
                '-topic', 'robot_description',
                '-x', '0.0',
                '-y', '-1.50',
                '-z', '0.02',
                '-Y', '0.0',
            ],
            output='screen',
        ),

        Node(
            package='ros_gz_bridge',
            executable='parameter_bridge',
            parameters=[{'config_file': bridge_cfg, 'use_sim_time': True}],
            output='screen',
        ),

        Node(
            package='rviz2',
            executable='rviz2',
            arguments=['-d', rviz_path],
            parameters=[{'use_sim_time': True}],
            condition=IfCondition(use_rviz),
            output='screen',
        ),
    ])
