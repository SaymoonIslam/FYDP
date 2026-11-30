@echo off
title BioClaim-RAG: Extended Multi-Model Benchmark Runner
color 0b
cls

echo ===============================================================================
echo       BIOCLAIM-RAG: EXTENDED MULTI-MODEL EVALUATION RUNNER (LIVE DEMO)
echo       Project Group: 262-038 ^| Department of CSE, UIU
echo ===============================================================================
echo.
echo [1/3] Launching Extended Multi-Model Benchmark (11 ML Models + Ensembles)...
echo -------------------------------------------------------------------------------
cd /d "%~dp0Baseline_Experiments_and_Results"
uv run --with scikit-learn --with pandas --with matplotlib --with seaborn python run_extended_model_benchmark.py

echo.
echo [2/3] Benchmark Complete! Opening Visual Plots & Evaluation Dashboard...
echo -------------------------------------------------------------------------------
if exist "plots\extended_model_comparison_barchart.png" (
    start "" "plots\extended_model_comparison_barchart.png"
)
if exist "..\Interactive_Evaluation_Dashboard.html" (
    start "" "..\Interactive_Evaluation_Dashboard.html"
)

echo.
echo ===============================================================================
echo   SUCCESS! Extended models evaluated, comparison table & chart updated!
echo ===============================================================================
echo.
pause
