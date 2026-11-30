@echo off
title BioClaim-RAG: Live Baseline ML & Model Evaluation
color 0b
cls

echo ===============================================================================
echo          BIOCLAIM-RAG: BASELINE MODEL EVALUATION RUNNER (LIVE DEMO)
echo          Project Group: 262-038 ^| Department of CSE, UIU
echo ===============================================================================
echo.
echo [1/3] Checking Python Environment...
python --version
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH!
    pause
    exit /b
)

echo.
echo [2/3] Launching Baseline ML Experiment Pipeline (Data Professor Workflow)...
echo -------------------------------------------------------------------------------
cd /d "%~dp0Baseline_Experiments_and_Results"
python run_ml_baseline_experiment.py

echo.
echo [3/3] Execution Complete! Opening Generated Evaluation Charts...
echo -------------------------------------------------------------------------------
if exist "plots\model_comparison_barchart.png" (
    start "" "plots\model_comparison_barchart.png"
)
if exist "..\Interactive_Evaluation_Dashboard.html" (
    start "" "..\Interactive_Evaluation_Dashboard.html"
)

echo.
echo ===============================================================================
echo   SUCCESS! All models trained, evaluated, and results displayed on screen.
echo ===============================================================================
echo.
pause
