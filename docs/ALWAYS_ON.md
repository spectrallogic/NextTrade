# Cheap paper loop

The always-on loop is a scheduled GitHub Actions run, not a server. It refetches free daily prices, reruns the walk-forward, and does **not** commit the result.

## While this repo is public

- Workflow: `.github/workflows/paper.yml` (weekdays, plus "Run workflow").
- Price caches live in the Actions cache. Those are public market prints, not alpha.
- The job prints only `lockdown=yes|no`. It does not print returns, Sharpe, or parameters.
- It does not upload an artifact and it does not publish GitHub Pages. Both of those would put the result on the public internet.
- Read a run on your own machine: `NEXTTRADE_MODE=real ./start.sh` or `NEXTTRADE_SEED=7 NEXTTRADE_MODELS=1 PYTHONPATH=backend python -m nexttrade.publish`. Output lands in `data/private/`, which is gitignored. The public job sets `NEXTTRADE_MODELS=0` and `NEXTTRADE_NEWS=0` so it does not download model weights or headline embeddings.
- If a lockdown fires on the runner, even the local file written there is replaced with a withheld flag. Re-run on a machine you control.

## If the repo is later made private

The same workflow still runs. Two things change:

- GitHub Actions minutes are billed. Free private repos get a limited monthly allowance (2,000 minutes on GitHub Free as of this writing). This job is daily and should stay under that, but an hourly schedule would not. Do not switch the cron to hourly without checking the bill.
- You may then turn on artifact upload of `data/private/` for yourself. Do that only after the repo is private. Leave it off on a public repo.

Making the repo private does not by itself enable live trading. The hard disable stays in the code.
