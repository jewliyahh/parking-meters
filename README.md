# Uptown San Diego Parking Meter Utilization, 2026

Measures how heavily single-space parking meters were used in Uptown San Diego in 2026, and presents the results as an HTML report.

**Report:** https://jewliyahh.github.io/parking-meters/

**Utilization** = minutes paid for during enforcement hours ÷ minutes the meter was enforced. It reflects paid time, not observed occupancy.

## Contents

| Path | Description |
| --- | --- |
| `parking_meter_utilization/parking_utils.py` | Loading, cleaning, calculation and report functions |
| `parking_meter_utilization/parking_utilization.ipynb` | Step-by-step walkthrough; builds the report |
| `parking_meter_utilization/report_template.html` | Report template |
| `parking_meter_utilization/index.html` | Generated report (this is what gets published) |
| `parking_meter_utilization/parking_meters_current.csv` | Meter locations and posted hours |
| `analysis.ipynb` | Early exploration |
| `.github/workflows/pages.yml` | GitHub Pages deployment |

## Run it

The payments file is too large for GitHub, so it isn't in the repo. Download the 2026 file from [Parking Meters Transactions](https://data.sandiego.gov/datasets/parking-meters-transactions/) and save it as:

    parking_meter_utilization/treas_parking_payments_2026_datasd.csv

Then, from the repo root (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install pandas numpy jupyter
cd parking_meter_utilization
jupyter notebook parking_utilization.ipynb
```

Run all cells. The last one rewrites `index.html`.

## Publish with GitHub Actions

**One-time setup:** on GitHub, go to **Settings → Pages → Build and deployment → Source** and choose **GitHub Actions**.

**To publish an updated report,** run this from the repo root:

```powershell
git add parking_meter_utilization/index.html
git commit -m "Update report"
git push origin main
```

The **Deploy parking report** workflow runs when `index.html` or the workflow file changes on `main`. It publishes only `index.html`.

**To deploy manually:** **Actions → Deploy parking report → Run workflow**.

**If it fails:** check that the Pages source is set to **GitHub Actions**, then re-run the workflow.
