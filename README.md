# Haggle Week 1
Attempts to predict the number of hours spent on a project. Trained with data provided by the Haggle team (Seba and Sash!). Model blend consists of CatBoost, LightGBM and XGBoost.
## Usage
Run `main.py` to see the blend performance on `train.csv` (data provided by Haggle team).

Run `tain_save_models.py` to train the models on the entire dataset and save it to `./models`.

Run `predict.py` to use the saved models to predict the `hours_spent` on a `test.csv`.
## Disclaimers
Parts of this repo (namely `predict.py` and files associated with it) are AI generated out of pure laziness.
