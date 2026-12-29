# Electric Vehicle Range Prediction

How far can an electric car drive? This project estimates it from the car's specifications, using regression written from the basic formulas.

**Python · NumPy · pandas · Matplotlib** | University team project, team of 4, 2026

![Range against battery capacity with four fitted curves](images/range-vs-battery.png)

[Question](#the-question) · [Models](#the-four-models) · [Results](#results) · [Run it](#run-it) · [Limits](#known-limits)

## The question

Which tells you more about an electric car's range: its **battery capacity** or its **top speed**? We compared both on 478 cars.

## The four models

| Model | Shape | In plain words |
|---|---|---|
| Linear | `y = a0 + a1·x` | A straight line |
| Quadratic | `y = a0 + a1·x + a2·x²` | A curve that can bend once |
| Exponential | `y = b·e^(m·x)` | Grows by a steady percentage |
| Power | `y = b·x^m` | Grows as a power of the input |

We used **least squares**: pick the numbers that make the squared errors as small as possible. We built the equations ourselves with NumPy, without ready-made fitting functions.

```mermaid
flowchart LR
    A[Car data] --> B[Drop missing values] --> C[Build the normal equations] --> D[Solve with NumPy] --> E[Compare R² and RMSE] --> F[Plot]
```

For the exponential and power models, we take logarithms first so they can be solved like a straight line.

## Results

**R²** shows how much of the difference in range the model explains (closer to 1 is better). **RMSE** is the typical size of the error (smaller is better).

| Model | Battery R² | Battery RMSE | Top speed R² | Top speed RMSE |
|---|---|---|---|---|
| Linear | 0.775 | 48.9 km | 0.536 | 70.3 km |
| Quadratic | **0.782** | **48.2 km** | **0.642** | **61.7 km** |
| Exponential | 0.727 | 53.9 km | 0.410 | 79.2 km |
| Power | 0.777 | 48.7 km | 0.500 | 73.0 km |

**What we learned**

- Battery capacity predicts range much better than top speed.
- The quadratic model fits best for both, but for battery capacity it is only slightly better than a straight line.

![Range against top speed with four fitted curves](images/range-vs-top-speed.png)

## Run it

1. Download the "Electric Vehicle Specifications Dataset 2025" from Kaggle and save it in this folder as `electric_vehicles_spec_2025.csv`.
2. Then:

```bash
pip install -r requirements.txt
python ev_regression.py
```

It prints each equation and its scores, then saves the charts and `results_summary.csv`.

## Known limits

- Each model uses one input at a time.
- The scores use the same data the models were fitted on, so they do not show how well the models predict new cars.
- A model may give unrealistic values outside the range of the data.
