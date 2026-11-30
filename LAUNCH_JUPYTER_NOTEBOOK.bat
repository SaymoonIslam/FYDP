@echo off
title Launching Jupyter Notebook for BioClaim-RAG
color 0a
cls

echo ===============================================================================
echo            LAUNCHING INTERACTIVE JUPYTER NOTEBOOK (BROWSER DEMO)
echo            Project Group: 262-038 ^| Department of CSE, UIU
echo ===============================================================================
echo.
echo Starting local Jupyter Notebook server...
echo Your web browser (Edge/Chrome) will open automatically in 3-5 seconds!
echo.
echo NOTE: Keep this terminal window open while using the notebook.
echo.

cd /d "%~dp0"
python -m notebook "BioClaim_Baseline_ML_Experiment.ipynb"

pause
