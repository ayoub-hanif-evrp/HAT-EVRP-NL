# Reproduce the development result

The following commands describe the frozen V3 checkout. Use the historical revision and environment specified below. [Research archive](../README.md)

The frozen code tags are `rf-nco-v3-stage-01` and `rf-nco-v3-stage-02-no-go`. The first diagnostic engine and protocol were committed at `5bda7cef018b18a21bbbf5802295d52438fc7a1e`. The bounded correction and its independent input cohort were frozen at `69f081f20d68c5835758d198fea586f95c485524`. The development diagnostics use CPU only. The original execution used Windows 11, Python 3.12.10 and an Intel i7-13700. One native process per 40-instance slice ran with one numerical-library thread. Individual wall times depend on hardware and host load. [Progress ledger](../docs/PROGRESS.md) · [Historical archive](../../../archive_manifest.json)

From the repository root with Python 3.12 on the chosen platform, use a virtual environment and activate it. The README gives the PowerShell calls for Windows. The following paths are platform-independent once the environment is active.

```text
python -m pip install -r configs/v3/requirements-learning-cpu.txt
python -m pip install --no-deps --no-build-isolation .
python -m pip check
python -m compileall -q rf_nco experiments tests
python -m unittest discover -s tests -v
rf-nco smoke --learning-dependency
rf-nco smoke-frontier
rf-nco verify-montoya dataset/montoya-et-al-2017
```

Expected outputs are 18 passing test methods, an exact checked smoke-route objective of 1.8833333333333333 hours, and 120 parsed original XMLs. The CPU-learning smoke exercises tensor arithmetic and gradients. The training gate excluded training any routing policy. The installed commands are tested in a separate directory as well. [Clean checkout log](../../../results/v3/stage5/clean_checkout.log)

```text
python -m experiments.stage2_correctness --kind open --output replay-open
python -m experiments.stage2_correctness --kind closed --output replay-closed
python -m experiments.stage2_tiny --output replay-tiny
python -m experiments.stage2_profile --output replay-profile
python -m experiments.stage2_correction_data --output replay-correction
python -m experiments.stage2_diagnostic --manifest replay-correction/synthetic.jsonl --output replay-diagnostic
python -m experiments.stage2_gate --manifest replay-correction/synthetic.jsonl --profile replay-profile/summary.json --output replay-gate replay-diagnostic/diagnostic.jsonl
python -m experiments.closeout_audit --output replay-audit
```

Use a fresh output directory for every invocation. The original corrected run partitioned the 160 records using `--skip` values 0, 40, 80 and 120 and `--take 40`. For a parallel replay, pass the four resulting JSONL paths to `stage2_gate` under its single output directory. The independent closeout audit recomputes point estimates and material regret incidences from the committed corrected shards and cross-checks the frozen gate output. It reproduces the released CSV and JSON byte-for-byte. To render both vector figures, use `matplotlib==3.9.2`, run `closeout_audit` with `--figure`, and run `python -m experiments.stage2_frontier_figure --output replay-frontier.pdf`. [Independent audit](../../../results/v3/stage5/independent_audit.json) · [Historical source mapping](../../../results/v3/stage1/archive/historical_blobs.jsonl)
