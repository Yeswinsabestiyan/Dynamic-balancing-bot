import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory

def generate_launch_description():
    pkg = get_package_share_directory("dynamic_balancing_bot_description")
    urdf = os.path.join(pkg, "urdf", "dynamic_balancing_bot.urdf")
    with open(urdf, "r") as f:
        robot_description = f.read()
    return LaunchDescription([
        Node(package="robot_state_publisher", executable="robot_state_publisher",
             parameters=[{"robot_description": robot_description}]),
        Node(package="joint_state_publisher_gui", executable="joint_state_publisher_gui"),
        Node(package="rviz2", executable="rviz2",
             arguments=["-d", os.path.join(pkg, "rviz", "display.rviz")]),
    ])
