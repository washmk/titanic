### Titanic (Kaggle): прогноз выживаемости пассажиров

Короткий проект по задаче бинарной классификации: предсказать переменную `Survived` для пассажиров Титаника на основе признаков (пол, возраст, класс каюты, стоимость билета и др.).

### Ключевые выводы EDA
- **Распределение целевой**: выжили 38.38%, не выжили 61.62% (по `train.csv`).
- **Пол (Sex)**: женщины выживали значительно чаще — 74.2% против 18.9% у мужчин.
- **Класс (Pclass)**: 1-й класс ~63%, 2-й ~47%, 3-й ~24% выживаемости.
- **Порт посадки (Embarked)**: C ~55.36%, Q ~38.96%, S ~33.70%.
- **Fare**: положительная связь с выживаемостью (corr ~ +0.257); по квинтилям — почти монотонный рост (Q1≈21.8% → Q5≈64.2%).
- **Возраст (Age)**: в среднем выжившие моложе внутри каждого класса; наибольшая доля пропусков в 3-м классе.
- **Семья (FamilySize = SibSp + Parch + 1)**: лучший диапазон ~2–4; одиночки и большие семьи имеют меньшую выживаемость. `isAlone=1` ~30.35% vs не один ~50.56%.

### Визуализации и отчёты
- Скрипт `titanic/eda_explore.py` сохраняет сводки в `titanic/figures/`:
  - CSV: `survival_by_Sex.csv`, `survival_by_Pclass.csv`, `survival_by_Embarked.csv`, `correlation_matrix.csv`, `survival_by_fare_quantile.csv`, `age_by_*.csv`, `survival_by_family_size.csv`, `survival_by_isAlone.csv`.
  - PNG (если установлены `seaborn`/`matplotlib`): `survived_distribution.png`, `survival_by_{feature}.png`, `correlation_matrix.png`, `age_box_by_*.png`, `survival_by_fare_quantile.png`, `survival_vs_family_size.png`.

### Модели и результаты (5-fold Stratified CV, accuracy)
- **XGBoost**: mean=0.8417, std=0.0077
- **LogisticRegression**: mean=0.8305, std=0.0056
- **RandomForest**: mean=0.8171, std=0.0057

Лучшей оказалась XGBoost на текущем наборе признаков.

### Как запустить
1) Подготовка окружения (Windows PowerShell):
```powershell
python -m venv .venv
./.venv/Scripts/Activate.ps1
python -m pip install -U pip
```
2) Установка зависимостей:
```powershell
python -m pip install pandas numpy scikit-learn seaborn matplotlib xgboost
# (опционально) LightGBM: python -m pip install lightgbm
```
3) Разведочный анализ и отчёты:
```powershell
python titanic/eda.py
python titanic/eda_explore.py
```
4) Предобработка и фичи:
```powershell
python titanic/preprocess.py      # заполнение Age/Embarked/Fare
python titanic/features.py        # FamilySize, IsAlone, Title
```
5) Базовые модели и сравнение:
```powershell
python titanic/model_baseline.py  # LogisticRegression + CV
python titanic/model_compare.py   # LR, RF, XGBoost/(LightGBM) + CV
```
6) Финальные предсказания и сабмишн:
```powershell
python titanic/make_submission.py # создаст submission.csv в корне
```

### Структура проекта (основное)
- `train.csv`, `test.csv` — исходные данные Kaggle (лежать в корне проекта)
- `submission.csv` — итоговый файл для загрузки на Kaggle
- `titanic/eda.py` — базовый обзор (shape, dtypes, head, пропуски)
- `titanic/eda_explore.py` — расширенный EDA (распределения, влияния, корреляции)
- `titanic/preprocess.py` — заполнение пропусков: Age (медиана по Pclass), Embarked (mode), Fare (медиана)
- `titanic/features.py` — генерация фич: FamilySize, IsAlone, Title
- `titanic/model_baseline.py` — LogisticRegression с 5-fold CV
- `titanic/model_compare.py` — сравнение LR, RandomForest, XGBoost/(LightGBM)
- `titanic/make_submission.py` — обучение лучшей модели и создание `submission.csv`
- `titanic/processed/` — сохранённые обработанные файлы (`train_processed.csv`, `test_processed.csv`, `train_features.csv`, `test_features.csv`)
- `titanic/figures/` — CSV/PNG отчёты визуализаций

Примечания:
- Везде используется фиксированный `random_state=42`, `StratifiedKFold(n_splits=5, shuffle=True)`.
- Для воспроизводимости держите версию Python и пакетов стабильной; при необходимости используйте локальное `.venv`.


