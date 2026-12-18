@rem Called by pixi (activation.scripts): adds the built node and ../src to the environment
@if exist "%~dp0install\local_setup.bat" call "%~dp0install\local_setup.bat"
@set "PYTHONPATH=%~dp0..\src;%PYTHONPATH%"
