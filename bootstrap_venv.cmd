@echo off
REM bootstrap_venv.cmd
REM Run this from CMD to create/refresh a venv for the project.

SET PROJECT_PATH=.\univa-attrition-engine

echo Using project path: %PROJECT_PATH%
cd /d %PROJECT_PATH%

IF NOT EXIST .venv (
    echo Creating virtual environment in .venv ...
    python -m venv .venv
) ELSE (
    echo Virtual environment already exists. Using existing .venv.
)

IF EXIST .venv\Scripts\activate.bat (
    echo Activating virtual environment...
    CALL .venv\Scripts\activate.bat
) ELSE (
    echo Could not find activate script at .venv\Scripts\activate.bat
    GOTO :EOF
)

IF EXIST requirements.txt (
    echo Installing requirements from requirements.txt ...
    python -m pip install --upgrade pip
    pip install -r requirements.txt
) ELSE (
    echo requirements.txt not found. Please create one and rerun.
)

echo Environment ready. You can now run notebooks or scripts in this window.
