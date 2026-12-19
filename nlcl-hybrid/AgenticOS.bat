@echo off
rem AgenticOS (Windows launcher) -- run NLCL as a program, no `python -m nlcl`.
rem Uses the Python on PATH; falls back to the Windows `py` launcher.
setlocal
set "HERE=%~dp0"
where python >nul 2>nul
if %errorlevel%==0 (
  python "%HERE%agenticos.py" %*
) else (
  py -3 "%HERE%agenticos.py" %*
)
exit /b %errorlevel%
