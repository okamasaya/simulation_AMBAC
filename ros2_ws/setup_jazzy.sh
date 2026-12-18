#!/usr/bin/env bash
# Ubuntu 24.04（WSL2）に ROS 2 Jazzy を入れ、ambac_sim をビルドする。何度実行してもよい。
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WS="$HOME/ambac_ws"          # ビルドの生成物は速い Linux 側に置く
VENV="$HOME/ambac_venv"
APT_SOURCE_VER=1.3.0

. /etc/os-release
[ "${VERSION_CODENAME:-}" = noble ] || { echo "Ubuntu 24.04 で実行してください（今: ${PRETTY_NAME:-不明}）"; exit 1; }

sudo apt-get update
sudo apt-get install -y curl ca-certificates software-properties-common locales
sudo locale-gen en_US.UTF-8
sudo add-apt-repository -y universe
if ! dpkg -s ros2-apt-source >/dev/null 2>&1; then
  tmp="$(mktemp -d)"
  curl -fL -o "$tmp/ros2-apt-source.deb" \
    "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${APT_SOURCE_VER}/ros2-apt-source_${APT_SOURCE_VER}.noble_all.deb"
  sudo dpkg -i "$tmp/ros2-apt-source.deb"
  rm -r "$tmp"
fi
sudo apt-get update
sudo apt-get upgrade -y
sudo apt-get install -y ros-jazzy-desktop python3-colcon-common-extensions python3-venv python3-scipy

# MuJoCo は apt にないので仮想環境へ。rclpy は Ubuntu の numpy 1.26 向けなので、numpy 2 には上げない
python3 -m venv --system-site-packages "$VENV"
"$VENV/bin/pip" install "mujoco>=4.0" "numpy<2"

mkdir -p "$WS"
cat > "$WS/env.sh" <<EOF
source /opt/ros/jazzy/setup.bash
[ -f "$WS/install/setup.bash" ] && source "$WS/install/setup.bash"
export PYTHONPATH="$REPO/src:$VENV/lib/python3.12/site-packages:\${PYTHONPATH:-}"
EOF
set +u
source /opt/ros/jazzy/setup.bash
set -u
cd "$WS"
colcon build --symlink-install --base-paths "$REPO/ros2_ws/src"
set +u
source "$WS/env.sh"
set -u
python3 "$REPO/ros2_ws/src/ambac_sim/test/test_core.py"
python3 -c "import ambac_sim.sim_node"
echo "完了。次で起動できます:"
echo "  source ~/ambac_ws/env.sh && ros2 launch ambac_sim sim.launch.py"
