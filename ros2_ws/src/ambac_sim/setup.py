from setuptools import setup

setup(
    name="ambac_sim",
    version="0.1.0",
    license="MIT",
    packages=["ambac_sim"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/ambac_sim"]),
        ("share/ambac_sim", ["package.xml"]),
        ("share/ambac_sim/launch", ["launch/sim.launch.py", "launch/attitude.launch.py"]),
        ("share/ambac_sim/rviz", ["rviz/ambac.rviz", "rviz/terrain.rviz"]),
    ],
    install_requires=["setuptools"],
    entry_points={"console_scripts": ["sim_node = ambac_sim.sim_node:main", "show_all = ambac_sim.show_all:main",
                                      "replay = ambac_sim.replay:main", "record_motion = ambac_sim.record_motion:main",
                                      "attitude_node = ambac_sim.attitude_node:main"]},
)
