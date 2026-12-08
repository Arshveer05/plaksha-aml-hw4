# HW4 · Who Should Be in the Room

A shared 16-dimensional embedding for the 197 stocks and 200 managers in Plaksha AML HW4. For any pair, take the cosine of the supplied stock and manager rows.

## Reproduce the tables

Use Python 3.12 and install the two pinned dependencies. Put the four supplied course CSVs in a directory named `data` or pass its absolute path. The original course data is available in the [assignment folder](https://github.com/nikhilgeorge2/PlakshaAMLB-Monsoon2026/tree/03da750800523367e1c75657031b6cec05b43541/homework/hw4).

```sh
python -m pip install -r requirements.txt
python make_vectors.py --data-dir data --out-dir reproduced
```

Table generation runs offline once the dependencies and inputs are present. `external.parquet` contains one SEC industry record per stock, identified by stock ID and issuer CIK, with the SIC code, industry title, public filing date, filing type and SEC filing-detail URL. There are no pretrained models or API calls. The model uses no random draws and fixes the sign of each singular direction.

To reproduce the historical comparisons, run `python make_vectors.py --data-dir data --validate`. The scores are retrospective 2025 proxies. The 2026 evaluation labels are unavailable to the model.
