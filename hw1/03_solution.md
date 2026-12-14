# Семинар 3. Решения задач

Код ниже рассчитан на то, что ячейки семинара уже выполнены: есть `R`, `S_item`, `S_user`, `u2idx`, `item_ids`, `users_eval`, `test_by_user`, `evaluate`.

## Задача 1. NDCG@10 vs число соседей

```python
def userknn_reco_n(u, k=10, n_neighbors=30):
    if u not in u2idx:
        return []
    ui = u2idx[u]
    sims = S_user[ui]
    n_avail = sims.size - 1  # диагональ уже обнулена, себя не берём
    n_neighbors = min(n_neighbors, n_avail)
    if n_neighbors <= 0:
        return []
    # argpartition не сортирует, поэтому соседей ещё раз упорядочиваем по sim
    cand = np.argpartition(-sims, n_neighbors - 1)[:n_neighbors]
    cand = cand[np.argsort(-sims[cand])]
    weights = sims[cand]
    scores = np.asarray(weights @ R[cand]).ravel()
    seen = R.getrow(ui).indices
    scores[seen] = -np.inf
    order = np.argsort(scores)[::-1]
    return [item_ids[i] for i in order if scores[i] > -np.inf][:k]


neighbor_grid = [5, 10, 30, 50, 100, 200]
ndcg_by_neighbors = []
for n in neighbor_grid:
    m, _ = evaluate(lambda u, k, n=n: userknn_reco_n(u, k, n), test_by_user, users_eval, k=10)
    ndcg_by_neighbors.append(m['ndcg'])
    print(f'KNN_USERS={n:3d}  NDCG@10={m["ndcg"]:.4f}')

plt.figure(figsize=(7, 4))
plt.plot(neighbor_grid, ndcg_by_neighbors, marker='o')
plt.xlabel('Число соседей')
plt.ylabel('NDCG@10')
plt.title('userKNN: NDCG@10 vs число соседей')
plt.show()
```

При маленьком `n` рекомендации шумные: один случайный сосед может перетянуть топ. При слишком большом в сумму попадают пользователи с околонулевой похожестью, и userKNN сползает к популярности. Обычно кривая растёт до нескольких десятков соседей и дальше выходит на плато.

## Задача 2. Доноры itemKNN

Скор кандидата в `itemknn_reco` - сумма cosine-похожестей на объекты из истории. Вклад донора `j` в рекомендацию `i` - это `S_item[i, j]`.

```python
rng = np.random.default_rng(RANDOM_STATE)
eligible = [u for u in users_eval if R.getrow(u2idx[u]).nnz >= 5]
u = int(rng.choice(eligible))
ui = u2idx[u]
seen = R.getrow(ui).indices

scores = S_item[:, seen].sum(axis=1).astype(float).copy()
scores[seen] = -np.inf
top3 = np.argsort(scores)[::-1][:3]

print(f'user_id={u}, объектов в истории: {len(seen)}')
for rank, item_idx in enumerate(top3, start=1):
    contrib = S_item[item_idx, seen]
    donor_order = np.argsort(contrib)[::-1][:5]
    print(f'\n#{rank} рекомендация item_id={item_ids[item_idx]}, score={scores[item_idx]:.4f}')
    for j_local in donor_order:
        j = seen[j_local]
        print(f'  donor item_id={item_ids[j]:5d}  similarity={contrib[j_local]:.4f}')
```

Если у топ-рекомендации почти весь скор сидит в одном-двух донорах, объяснение честное: «посмотрели X — рядом Y». Если вклады размазаны по десяткам слабых связей, цепочка уже неинтерпретируема, хотя сумма и вытаскивает объект в топ.

## Задача 3. Mean-centering («adjusted cosine»)

Центрируем только наблюдаемые единицы: из каждой строки вычитаем среднее пользователя по его позитивам, нули матрицы не трогаем. Дальше обычный item-cosine.

```python
R_c = R.tolil(copy=True)
for i in range(R_c.shape[0]):
    idx = R_c.rows[i]
    if not idx:
        continue
    vals = np.asarray(R_c.data[i], dtype=float)
    R_c.data[i] = (vals - vals.mean()).tolist()
R_c = R_c.tocsr()

Rn_items_c = normalize(R_c, norm='l2', axis=0)
S_item_centered = (Rn_items_c.T @ Rn_items_c).toarray()
np.fill_diagonal(S_item_centered, 0.0)


def itemknn_centered(u, k=10):
    if u not in u2idx:
        return []
    seen = R.getrow(u2idx[u]).indices
    if len(seen) == 0:
        return []
    scores = S_item_centered[:, seen].sum(axis=1).astype(float).copy()
    scores[seen] = -np.inf
    order = np.argsort(scores)[::-1]
    return [item_ids[i] for i in order if scores[i] > -np.inf][:k]


m_centered, reco_centered = evaluate(itemknn_centered, test_by_user, users_eval, k=10)
cmp = pd.DataFrame({'itemKNN': m_itemknn, 'itemKNN centered': m_centered}).T.round(4)
print(cmp)
```

На бинарной матрице позитивов у всех наблюдаемых значений стоит 1, поэтому среднее пользователя тоже 1, и центрирование обнуляет всю матрицу. Чтобы приём имел смысл, в `R` нужно класть сами рейтинги, а не индикатор `rating >= 4`:

```python
rows_r = train['user_id'].map(u2idx)
cols_r = train['item_id'].map(i2idx)
mask = rows_r.notna() & cols_r.notna()
R_rating = csr_matrix(
    (train.loc[mask, 'rating'].astype(float).values,
     (rows_r[mask].astype(int).values, cols_r[mask].astype(int).values)),
    shape=R.shape,
)

R_adj = R_rating.tolil(copy=True)
for i in range(R_adj.shape[0]):
    idx = R_adj.rows[i]
    if not idx:
        continue
    vals = np.asarray(R_adj.data[i], dtype=float)
    R_adj.data[i] = (vals - vals.mean()).tolist()
R_adj = R_adj.tocsr()

Rn_adj = normalize(R_adj, norm='l2', axis=0)
S_adj = (Rn_adj.T @ Rn_adj).toarray()
np.fill_diagonal(S_adj, 0.0)


def itemknn_adjusted(u, k=10):
    if u not in u2idx:
        return []
    seen = R.getrow(u2idx[u]).indices
    if len(seen) == 0:
        return []
    scores = S_adj[:, seen].sum(axis=1).astype(float).copy()
    scores[seen] = -np.inf
    order = np.argsort(scores)[::-1]
    return [item_ids[i] for i in order if scores[i] > -np.inf][:k]


m_adj, _ = evaluate(itemknn_adjusted, test_by_user, users_eval, k=10)
print(pd.DataFrame({'itemKNN binary': m_itemknn, 'adjusted cosine': m_adj}).T.round(4))
```

Adjusted cosine убирает пользовательский сдвиг: «щедрый» пользователь с пятёрками перестаёт быть похожим на всех подряд только потому, что ставит высокие оценки. На бинарных кликах центрировать нечего — там работает обычный cosine или Jaccard.
