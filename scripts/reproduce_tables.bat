@echo off
rem Reproduce every table and figure of the paper from the saved base-model features, identity-encoder embeddings
rem and trained 330-parameter modules (docs/REPRODUCE.md, steps 1-5), then compare the reports with results\reference\.
rem Run from the repository root after "call scripts\env_local.bat":
rem     scripts\reproduce_tables.bat          (about an hour on one GPU)
rem     scripts\reproduce_tables.bat full     (adds the neighbourhood sweep of the supplementary material, 84 minutes)
rem Only text reports and figures are written; no checkpoint, feature file or trained module is changed.
setlocal
cd /d "%~dp0.."
if "%IERL_ROOT%"=="" (echo IERL_ROOT is not set: run "call scripts\env_local.bat" first & exit /b 1)

echo [1/12] Tables 2 and 3, supplementary APTM tables: RSTPReid
python -m ierl.evaluate --dataset rstp || goto :fail
echo [2/12] Tables 2 and 3: CUHK-PEDES
python -m ierl.evaluate --dataset cuhk || goto :fail
echo [3/12] Tables 2 and 3: ICFG-PEDES
python -m ierl.evaluate --dataset icfg || goto :fail
echo [4/12] Table 1 (IRRA and APTM on RSTPReid, ICFG-PEDES rows), Table 5 "fixed weights", cost table
python -m ierl.main_experiments || goto :fail
echo [5/12] Table 1: released RDE on RSTPReid
python -m ierl.main_experiments --matchers RDE=%IERL_ROOT%/rde_models/rde_rstp --ierl_dir %IERL_ROOT%/runs/RSTPReid/learned_ier_released --skip_icfg 1 --out %IERL_ROOT%/runs/RSTPReid/final_released.txt || goto :fail
echo [6/12] Table 1: CUHK-PEDES rows
python -m ierl.main_experiments_cuhk || goto :fail
echo [7/12] Table 5: ablation
python -m ierl.ablation || goto :fail
echo [8/12] k-reciprocal and GCR stand-alone runs and times: RSTPReid, CUHK-PEDES, ICFG-PEDES
python -m ierl.graph_eval --dataset rstp || goto :fail
python -m ierl.graph_eval --dataset cuhk || goto :fail
python -m ierl.graph_eval --dataset icfg || goto :fail
echo [9/12] ICFG-PEDES / RSTPReid overlap audit (supplementary)
python tools/overlap_audit.py || goto :fail
echo [10/12] Fig. 3 and the supplementary figures
python -m ierl.qualitative || goto :fail
if /i "%~1"=="full" (
    echo [11/12] supplementary neighbourhood sweep
    python -m ierl.neighbourhood_sweep || goto :fail
) else (
    echo [11/12] neighbourhood sweep skipped ^(add "full" to run it^)
)
echo [12/12] comparison with results\reference
python scripts/compare_reports.py
exit /b 0

:fail
echo.
echo FAILED at the step above; the reports written so far are kept.
exit /b 1
