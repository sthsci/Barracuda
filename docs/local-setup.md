# Run BARRACUDA locally

Use this guide for the research checkout, the Dash interface and CSV uploads. For the standalone Python package, follow the [installation guide](https://sthsci.github.io/Barracuda/getting-started/).

## Dash and tests

In a fresh checkout of the [main branch](https://github.com/sthsci/Barracuda), run these commands from the repository root with Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
python -m pytest -q
python dash_app.py
```

Open <http://127.0.0.1:8501>. All analyses run without an account. Start with synthetic data and the small default sampling settings to check your workflow.

### Docker

To run Dash in a container, build from the same directory and bind the port to localhost.

```bash
docker build -t barracuda-dash-app .
docker run --rm -p 127.0.0.1:8501:8501 barracuda-dash-app
```

### Optional workspace

The [Django service](../platform/README.md) adds accounts, opt-in CSV storage and expiring read-only links. With the local Dash server running, open a second terminal at the repository root.

```bash
source .venv/bin/activate
python -m pip install -r platform/api/requirements.txt
cd platform/api
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
```

Open <http://127.0.0.1:8501/workspace>. A local test setup does not establish approval to host sensitive data. Before hosting, agree access, retention, deletion, compute limits, privacy, security and accessibility requirements with your institution. For an Imperial deployment, follow the ASK ICT process.

## Prepare a CSV

Use one row per cell. Upload only synthetic or approved anonymised data. Exclude names, clinical metadata, identifiable donor information and raw microscopy files.

Each upload can contain one to four conditions. Without a `condition` column the app assigns all rows to `Condition 1`. It fits conditions separately with the same model choices and priors. Enter a single observation time that applies to all rows.

### Event counts

```csv
cell_id,condition,count
cell_001,Control,3
cell_002,Control,0
cell_003,Control,1
cell_004,Treatment,2
cell_005,Treatment,0
```

### Event counts by donor

```csv
cell_id,donor_id,condition,count
cell_001,donor_A,Control,3
cell_002,donor_A,Control,0
cell_003,donor_A,Control,1
cell_004,donor_B,Treatment,2
cell_005,donor_B,Treatment,0
cell_006,donor_B,Treatment,1
```

### Ordered contact histories

```csv
cell_id,condition,history
cell_001,Control,"0,0,1,0"
cell_002,Control,"1,1"
cell_003,Control,""
cell_004,Treatment,"0,1,1"
```

Each history lists contact outcomes in chronological order. Use `1` for a lethal contact and `0` for a non-lethal contact. An empty history retains a cell with no observed contacts. Use quotes around histories containing commas.

## Public demo limits

The examples above show column formats. Expand them to meet the minimum sample sizes before uploading.

- Include 5–1,000 cells per condition.
- For counts, use a single outcome per file, either contacts or kills. Supply integers from 0 to 100 with at least one positive count per condition.
- For donor-aware fits, include 2–12 donors with at least three cells per donor in each condition. Larger groups give more information about donor differences.

See the [notebook collection](../notebooks/README.md) for analysis examples and the [reproduction guide](reproduction.md) for the paper workflows.
