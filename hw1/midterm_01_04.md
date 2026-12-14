# Контрольная работа по темам 1–4

**Темы:** Введение в RecSys · Данные и постановка задачи · Коллаборативная фильтрация · Матричная факторизация
**Длительность:** 90 минут · **Максимум:** 100 баллов

---

## Часть 1. Теория (40 баллов)

### Блок А. Короткие вопросы (по 3 балла, всего 15)

**А1.** Пользовательская активность в музыкальном сервисе: события `play`, `skip`, `like`, `add_to_playlist`. Какие из них — implicit, какие — explicit? Приведите пример, когда `play` может быть **шумом**, а не позитивным сигналом.

**А2.** Матрица взаимодействий MovieLens 1M: 6 040 пользователей, 3 706 фильмов, ~1 000 000 оценок. Вычислите sparsity. Почему для реальных e-commerce датасетов значение меньше?

**А3.** Объясните, почему `random split` даёт **утечку** будущего в прошлое. Какой split вы выберете, если у логов есть `timestamp`, и как проверите отсутствие утечки одной строкой кода?

**А4.** В чём отличие **item-based** CF от **user-based** CF с точки зрения:
- (а) вычислительной сложности построения матрицы similarity;
- (б) частоты пересчёта в проде;
- (в) интерпретируемости рекомендации.

**А5.** Почему `np.linalg.svd(R)` на разреженной матрице рейтингов с заполненными нулями — **плохая идея**? Какая постановка задачи у FunkSVD решает эту проблему?

---

### Блок B. Развёрнутый вопрос — на выбор один (10 баллов)

**B1.** Опишите алгоритм **weighted ALS** для implicit feedback (Hu, Koren, Volinsky, 2008). Приведите:
- функцию потерь с confidence $c_{ui}$;
- аналитическое решение для $\mathbf p_u$ на шаге обновления;
- почему именно confidence, а не бинарные веса, работает лучше для просмотров/кликов.

**B2.** Что такое **popularity bias** и **filter bubble**? Как они возникают из обучения на логах предыдущей версии рекомендатора? Какие две конкретные метрики помогут их задетектировать, и как они считаются?

---

### Блок C. Разбор ошибки (15 баллов)

Коллега пишет baseline `most_popular`:

```python
def most_popular(df: pd.DataFrame, k: int = 10) -> list[int]:
    counts = df.groupby("item_id").size()
    top = counts.sort_values(ascending=False).head(k)
    return top.index.tolist()

# использование
top_k = most_popular(df_full)  # df_full = train + test
precision = evaluate(top_k, test_df)
```

Найдите **минимум 3 ошибки**: концептуальные и практические. Для каждой — объясните, почему это проблема, и как исправить. Исправленный код приводить не обязательно (это задание на разбор).

---

## Часть 2. Практика (60 баллов)

Во всех задачах можно пользоваться `numpy`, `pandas`, `scipy.sparse`, `scikit-learn`. **Нельзя** использовать готовые реализации RecSys (`implicit`, `surprise`, `LightFM`).

Входные данные (общие для задач 2.1–2.3):

```python
# логи: DataFrame columns = ["user_id", "item_id", "timestamp", "rating"]
# rating in [1..5], timestamp — unix seconds
```

---

### Задача 2.1 — Подготовка данных (15 баллов)

Реализуйте функцию:

```python
def prepare_split(
    logs: pd.DataFrame,
    k_core: int = 5,
    test_frac: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    1) k-core фильтрация: оставить только пользователей и объекты
       с >= k_core взаимодействий (итеративно, пока условие не стабилизируется).
    2) Глобальный временной split: нижние (1 - test_frac) по timestamp -> train,
       верхние test_frac -> test.
    3) Из test удалить пользователей и объекты, которых нет в train.
    4) Проверить: train.timestamp.max() < test.timestamp.min().
    Вернуть (train, test).
    """
```

---

### Задача 2.2 — Item-based kNN на cosine similarity (20 баллов)

Реализуйте класс:

```python
class ItemKNN:
    def __init__(self, k: int = 50, shrink: float = 10.0):
        self.k = k
        self.shrink = shrink

    def fit(self, train: pd.DataFrame) -> "ItemKNN":
        """
        Построить sparse user-item матрицу R (scipy.sparse.csr_matrix),
        посчитать cosine similarity между объектами с shrinkage:
            sim'(i, j) = (|U_i ∩ U_j| / (|U_i ∩ U_j| + shrink)) * cos(i, j).
        Оставить top-k соседей для каждого объекта.
        """

    def recommend(self, user_id: int, n: int = 10) -> list[int]:
        """
        Для user_id посчитать score для каждого item как сумму
        sim(i, j) * r_uj по j из истории пользователя.
        Исключить уже увиденные объекты. Вернуть top-n item_id по score.
        """
```

Требования:
- матрица similarity должна строиться через **разреженные** операции (без плотного $O(n^2)$ хранения в памяти при $n > 10^4$);
- для косинуса использовать нормировку по L2 **колонок** матрицы $R$;
- shrinkage применяется поэлементно к финальной similarity.

---

### Задача 2.3 — FunkSVD с bias и ранней остановкой (25 баллов)

Реализуйте матричную факторизацию SGD-методом:

$$
\hat r_{ui} = \mu + b_u + b_i + \mathbf p_u^\top \mathbf q_i
$$

```python
class FunkSVD:
    def __init__(
        self,
        n_factors: int = 32,
        lr: float = 0.01,
        reg: float = 0.05,
        n_epochs: int = 30,
        patience: int = 3,
        seed: int = 42,
    ): ...

    def fit(
        self,
        train: pd.DataFrame,
        valid: pd.DataFrame | None = None,
    ) -> "FunkSVD":
        """
        - Инициализировать P, Q нормальным шумом (std=0.1 / sqrt(n_factors)),
          b_u, b_i нулями, mu — средним рейтингом train.
        - На каждой эпохе: shuffle пар, SGD-обновление по формулам из лекции.
        - Если valid != None — считать RMSE на valid; если он не улучшается
          patience эпох подряд, остановиться (early stopping).
        """

    def predict(self, user_id: int, item_id: int) -> float: ...

    def recommend(self, user_id: int, n: int = 10) -> list[int]: ...
```

Отдельно напишите функцию

```python
def rmse(model: FunkSVD, df: pd.DataFrame) -> float: ...
```

и короткий **скрипт эксперимента** (10–20 строк): прогнать `prepare_split` → обучить `FunkSVD` → замерить RMSE на тесте → сравнить с baseline `global_mean` (просто $\mu$). Ожидается, что FunkSVD даст RMSE **ниже** baseline хотя бы на 0.05.
