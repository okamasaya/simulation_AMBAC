"""宇宙の姿勢制御（段階 43）：sim_node（space_arm2）＋ attitude_node ＋ RViz2.

  ros2 launch ambac_sim attitude.launch.py
  ros2 topic pub --once /target_attitude geometry_msgs/msg/QuaternionStamped "{header: {frame_id: world}, quaternion: {z: 0.7071068, w: 0.7071068}}"
"""
import sys
from typing import List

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
        DeclareLaunchArgument("corridor_deg", default_value="5.0", description="道筋からの外れの上限 [deg]。0 で制限なし"),
        DeclareLaunchArgument("plan_ahead", default_value="true", description="動いている間に次の 1 周を先に計画する"),
        DeclareLaunchArgument("spin", default_value="[0.0, 0.0, 0.0]", description="始めに残っている胴体の回転 [deg/s]（胴体座標）。例: spin:='[0.3, 0.3, 0.3]'"),
        DeclareLaunchArgument("shapes", default_value="true", description="段階 45 の新しい腕の動かし方も使う（docs/48）。false で円錐だけ"),
        DeclareLaunchArgument("hold", default_value="true", description="届いた後も向きを保つ"),
        DeclareLaunchArgument("stream", default_value="false", description="true なら前の方式（関節角を 10 ms ごとに送る）"),
        DeclareLaunchArgument("rviz", default_value="true"),
        # sim_node と同じく、Windows では Python を直接起動する（sim.launch.py の注を参照）
        Node(executable=sys.executable, arguments=["-m", "ambac_sim.sim_node"], name="ambac_sim", output="screen", **RESTART,
             parameters=[{"robot": "space_arm2", "stage": "space", "demo": False, "max_joint_rate": 4.0,
                          "spin_deg_s": ParameterValue(cfg("spin"), value_type=List[float])}]),   # 経路の速さの最大 3 rad/s を削らない
        Node(executable=sys.executable, arguments=["-m", "ambac_sim.attitude_node"], name="ambac_attitude", output="screen", **RESTART,
             parameters=[{"robot": "space_arm2", "corridor_deg": ParameterValue(cfg("corridor_deg"), value_type=float),
                          "stream": ParameterValue(cfg("stream"), value_type=bool),
                          "shapes": ParameterValue(cfg("shapes"), value_type=bool), "hold": ParameterValue(cfg("hold"), value_type=bool),
                          "plan_ahead": ParameterValue(cfg("plan_ahead"), value_type=bool)}]),
        Node(package="rviz2", executable="rviz2", on_exit=Shutdown(), condition=IfCondition(cfg("rviz")),
             parameters=[{"use_sim_time": True}],
             arguments=["-d", PathJoinSubstitution([FindPackageShare("ambac_sim"), "rviz", "ambac.rviz"])]),
    ])
