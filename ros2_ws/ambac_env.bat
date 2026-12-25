@rem Called by pixi (activation.scripts): adds the built node and ../src to the environment
@if exist "%~dp0install\local_setup.bat" call "%~dp0install\local_setup.bat"
@set "PYTHONPATH=%~dp0..\src;%PYTHONPATH%"
@rem Keep ROS 2 traffic inside this PC, over UDP on 127.0.0.1 only. Shared memory can crash or hang nodes at start-up (F269, docs/48).
@rem With LOCALHOST, rmw_fastrtps always adds shared memory, so the profile limits the traffic instead. No profile file -> LOCALHOST.
@set "ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST"
@if exist "%~dp0config\udp_only.xml" set "FASTRTPS_DEFAULT_PROFILES_FILE=%~dp0config\udp_only.xml"
@if exist "%~dp0config\udp_only.xml" set "ROS_AUTOMATIC_DISCOVERY_RANGE=SYSTEM_DEFAULT"
