# AI305 Project - Saudi Used Cars

Raw file (8,248 ads) -> cleaning -> exploration -> 5 regression models -> 5 classifiers for 2 targets -> FastAPI + Docker.

## Files
| File | What it is |
|---|---|
| `project.ipynb` | the whole analysis (Tasks 1-3), saved with all its outputs |
| `features.py` | cleaning + feature engineering + preprocessing pipeline (used by the notebook AND the API) |
| `main.py` | FastAPI app with two prediction routes (Task 4) |
| `test_api.py` | calls the two routes of the running container and prints the answers (`python test_api.py`) |
| `Dockerfile`, `requirements.txt` | the container. `requirements.txt` is **written by the notebook** with the exact library versions used for training |
| `requirements-notebook.txt` | libraries needed to run the notebook |
| `models/` | the final models (`best_regression.joblib`, `best_options.joblib`, `best_fuel.joblib`) + `meta.json` |
| `data/` | the raw csv from Kaggle (`turkibintalib/saudi-arabia-used-cars-dataset`) |
| `figures/`, `results/` | plots and result tables created by the notebook |

## 1. Run the analysis
```
pip install -r requirements-notebook.txt
jupyter notebook project.ipynb        # Kernel -> Restart & Run All (about 15 minutes)
```
Running it recreates `models/`, `figures/`, `results/` and `requirements.txt`.
The `.joblib` files must be loaded with the same scikit-learn version that created them;
`requirements.txt` takes care of that inside Docker.

## 2. Run the API without Docker
```
pip install -r requirements.txt
uvicorn main:app --reload
```
Open http://localhost:8000/docs to try the two routes in the browser.

## 3. Docker
```
docker build -t cars-api .
docker run -d --name cars -p 8000:8000 cars-api
```
Test (PowerShell):
```
Invoke-RestMethod -Uri http://localhost:8000/predict/price -Method Post -ContentType "application/json" -Body '{"Make":"Toyota","Type":"Camry","Year":2016,"Region":"Riyadh","Engine_Size":2.5,"Mileage":120000,"Gear_Type":"Automatic","Origin":"Saudi","Color":"White","Fuel_Type":"Gas","Options":"Full"}'

Invoke-RestMethod -Uri http://localhost:8000/predict/options -Method Post -ContentType "application/json" -Body '{"Make":"Toyota","Type":"Camry","Year":2016,"Region":"Riyadh","Engine_Size":2.5,"Mileage":120000,"Gear_Type":"Automatic","Origin":"Saudi","Color":"White","Fuel_Type":"Gas","Price":55000}'
```
Test (curl, Linux / macOS / Git Bash):
```
curl -X POST http://localhost:8000/predict/price -H "Content-Type: application/json" -d '{"Make":"Toyota","Type":"Camry","Year":2016,"Region":"Riyadh","Engine_Size":2.5,"Mileage":120000,"Gear_Type":"Automatic","Origin":"Saudi","Color":"White","Fuel_Type":"Gas","Options":"Full"}'
```
Logs:
```
docker logs cars
```

## Inputs of the API
`Make`, `Type`, `Year` and `Region` are required. `Engine_Size`, `Mileage`, `Gear_Type`, `Origin`, `Color`, `Fuel_Type`
(and `Options` for the price route, `Price` for the options route) can be left out: the pipeline fills them the same way as in training.
A request without a required field, or with a wrong type, gets an HTTP 422 answer.
