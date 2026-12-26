# Electric Vehicle Range Prediction

Estimates how far an electric car can drive from its specifications. University team project (team of 4, 2026).

**Stack:** Python, NumPy, pandas, Matplotlib

## Method
Linear, quadratic, exponential and power regression, built from the least-squares normal equations without ready-made fitting functions.

## Results (478 vehicles)
| Predictor | Best model | R² | RMSE |
|---|---|---|---|
| Battery capacity | Quadratic | 0.782 | 48 km |
| Top speed | Quadratic | 0.642 | 62 km |

## Run it
Download the "Electric Vehicle Specifications Dataset 2025" from Kaggle, save it here as `electric_vehicles_spec_2025.csv`, then:
```bash
pip install -r requirements.txt
python ev_regression.py
```

## My role
I chose the model forms with a teammate and worked on the method and code with AI assistance.
