import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, Shutdown
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


# ノードを作る瞬間に ROS 2 の内部で落ちることがまれにある（F269、docs/48）。1 秒待って起動し直す。設定の間違いで落ち続けるときのため 3 回まで
RESTART = dict(respawn=True, respawn_delay=1.0, respawn_max_retries=3)


def generate_launch_description():
    cfg = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument("robot", default_value="space_arm_leg", description="configs/field/robots/ の名前"),
        DeclareLaunchArgument("stage", default_value="space", description="configs/field/stages/ の名前"),
        DeclareLaunchArgument("demo", default_value="true", description="見本の動きを繰り返す（指令を受けると止まる）"),
        DeclareLaunchArgument("rviz", default_value="true"),
        # Windows の sim_node.exe は中で別の Python を起動し、止めても Python が残る。そのため Python を直接起動する
        Node(executable=sys.executable, arguments=["-m", "ambac_sim.sim_node"], name="ambac_sim", output="screen", **RESTART,
             parameters=[{"robot": cfg("robot"), "stage": cfg("stage"),
                          "demo": ParameterValue(cfg("demo"), value_type=bool)}]),
        Node(package="rviz2", executable="rviz2", on_exit=Shutdown(), condition=IfCondition(cfg("rviz")),
             parameters=[{"use_sim_time": True}],
             arguments=["-d", PathJoinSubstitution([FindPackageShare("ambac_sim"), "rviz", "ambac.rviz"])]),
    ])
