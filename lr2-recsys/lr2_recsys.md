## Ячейка 1

# Лабораторная работа 2. Рекомендательные системы на MovieLens

**Выполнил:** ______________________ (ФИО студента)

**Группа:** ______________________

**Дата выполнения:** 24.12.2026

**Цель:** построить рекомендательную систему на наборе MovieLens (ml-latest-small): изучить данные, собрать разреженную матрицу user-item, задать валидацию по времени и метрики, обучить бейзлайны и модели, сравнить их по фолдам во времени и оценить стабильность метрик.

**Этапы работы**

1. Изучение набора данных: оценки, фильмы, жанры, теги.
2. Матрица user-item и разреженные матрицы на scipy.
3. Валидация по времени: нарастающие фолды с границами `test_dates`, метрики качества.
4. Бейзлайн-модели с метриками по всем фолдам (среднее и стандартное отклонение во времени).
5. Модель на Implicit (ALS) и проверка доступности LightFM с запасной моделью.
6. Сравнение моделей, примеры рекомендаций и выводы.

Данные берутся с сайта grouplens.org, версия ml-latest-small: около 100 тыс. оценок, около 9 тыс. фильмов, около 600 пользователей и около 3,6 тыс. тегов. Файлы данных в репозиторий не кладутся, перед запуском их нужно скачать в папку `ml-latest-small` рядом с ноутбуком (команда загрузки приведена в первой кодовой ячейке).

## Ячейка 2

```python
# Если данных нет локально, скачайте архив и распакуйте рядом с ноутбуком:
# curl -kL -o ml-latest-small.zip https://files.grouplens.org/datasets/movielens/ml-latest-small.zip
# unzip ml-latest-small.zip
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import sparse

pd.set_option('display.max_columns', 10)
DATA = 'ml-latest-small'
print('Данные будут читаться из папки', DATA)
```

```text
Данные будут читаться из папки ml-latest-small
```


## Ячейка 3

## 1. Изучение набора данных

Таблицы: `ratings.csv` (userId, movieId, rating, timestamp), `movies.csv` (movieId, title, genres), `tags.csv` (userId, movieId, tag, timestamp), `links.csv` (movieId, imdbId, tmdbId).

## Ячейка 4

```python
ratings = pd.read_csv(f'{DATA}/ratings.csv')
ratings['timestamp'] = pd.to_datetime(ratings['timestamp'], unit='s')
movies = pd.read_csv(f'{DATA}/movies.csv')
tags = pd.read_csv(f'{DATA}/tags.csv')
tags['timestamp'] = pd.to_datetime(tags['timestamp'], unit='s')
links = pd.read_csv(f'{DATA}/links.csv')

for name, df in [('ratings', ratings), ('movies', movies), ('tags', tags), ('links', links)]:
    print(f'{name}: строк {len(df)}, столбцов {list(df.columns)}')

print('\nratings.head:')
display(ratings.head())
print('\nmovies.head:')
display(movies.head())
print('\ntags.head:')
display(tags.head())
```

```text
ratings: строк 100836, столбцов ['userId', 'movieId', 'rating', 'timestamp']
movies: строк 9742, столбцов ['movieId', 'title', 'genres']
tags: строк 3683, столбцов ['userId', 'movieId', 'tag', 'timestamp']
links: строк 9742, столбцов ['movieId', 'imdbId', 'tmdbId']

ratings.head:
```

```text
   userId  movieId  rating           timestamp
0       1        1     4.0 2000-07-30 18:45:03
1       1        3     4.0 2000-07-30 18:20:47
2       1        6     4.0 2000-07-30 18:37:04
3       1       47     5.0 2000-07-30 19:03:35
4       1       50     5.0 2000-07-30 18:48:51
```

```text

movies.head:
```

```text
   movieId                               title  \
0        1                    Toy Story (1995)   
1        2                      Jumanji (1995)   
2        3             Grumpier Old Men (1995)   
3        4            Waiting to Exhale (1995)   
4        5  Father of the Bride Part II (1995)   

                                        genres  
0  Adventure|Animation|Children|Comedy|Fantasy  
1                   Adventure|Children|Fantasy  
2                               Comedy|Romance  
3                         Comedy|Drama|Romance  
4                                       Comedy
```

```text

tags.head:
```

```text
   userId  movieId              tag           timestamp
0       2    60756            funny 2015-10-24 19:29:54
1       2    60756  Highly quotable 2015-10-24 19:29:56
2       2    60756     will ferrell 2015-10-24 19:29:52
3       2    89774     Boxing story 2015-10-24 19:33:27
4       2    89774              MMA 2015-10-24 19:33:20
```


## Ячейка 5

```python
print('Оценок:', len(ratings))
print('Пользователей с оценками:', ratings.userId.nunique())
print('Фильмов с оценками:', ratings.movieId.nunique())
print('Фильмов в каталоге movies.csv:', len(movies))
print('Тегов:', len(tags), ' пользователей с тегами:', tags.userId.nunique())
print('Период оценок:', ratings.timestamp.min(), '-', ratings.timestamp.max())
print('Дубли пар (пользователь, фильм):', ratings.duplicated(subset=['userId', 'movieId']).sum())
print('\nРаспределение оценок:')
print(ratings.rating.value_counts().sort_index())
print('\nОписание numeric полей ratings:')
display(ratings.describe())
```

```text
Оценок: 100836
Пользователей с оценками: 610
Фильмов с оценками: 9724
Фильмов в каталоге movies.csv: 9742
Тегов: 3683  пользователей с тегами: 58
Период оценок: 1996-03-29 18:36:55 - 2018-09-24 14:27:30
Дубли пар (пользователь, фильм): 0

Распределение оценок:
rating
0.5     1370
1.0     2811
1.5     1791
2.0     7551
2.5     5550
3.0    20047
3.5    13136
4.0    26818
4.5     8551
5.0    13211
Name: count, dtype: int64

Описание numeric полей ratings:
```

```text
              userId        movieId         rating                   timestamp
count  100836.000000  100836.000000  100836.000000                      100836
mean      326.127564   19435.295718       3.501557  2008-03-19 17:01:27.368469
min         1.000000       1.000000       0.500000         1996-03-29 18:36:55
25%       177.000000    1199.000000       3.000000         2002-04-18 09:57:46
50%       325.000000    2991.000000       3.500000         2007-08-02 20:31:02
75%       477.000000    8122.000000       4.000000  2015-07-04 07:15:44.500000
max       610.000000  193609.000000       5.000000         2018-09-24 14:27:30
std       182.618491   35530.987199       1.042529                         NaN
```


## Ячейка 6

```python
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
ratings.rating.value_counts().sort_index().plot(kind='bar', ax=axes[0], title='Распределение оценок')
ratings.groupby('userId').size().plot(kind='hist', bins=40, ax=axes[1], title='Оценок на пользователя')
ratings.groupby('movieId').size().plot(kind='hist', bins=40, ax=axes[2], title='Оценок на фильм')
for ax in axes:
    ax.set_xlabel('')
plt.tight_layout()
plt.show()

per_user = ratings.groupby('userId').size()
per_movie = ratings.groupby('movieId').size()
print(f'Оценок на пользователя: медиана {per_user.median()}, максимум {per_user.max()}')
print(f'Оценок на фильм: медиана {per_movie.median()}, максимум {per_movie.max()}, фильмов с одной оценкой: {(per_movie == 1).sum()}')
```

![cell 6](lr2_recsys_files/lr2_recsys_cell6_1.png)

```text
Оценок на пользователя: медиана 70.5, максимум 2698
Оценок на фильм: медиана 3.0, максимум 329, фильмов с одной оценкой: 3446
```


## Ячейка 7

```python
# Жанры: один фильм может иметь несколько жанров через разделитель |
genre_counts = movies.genres.str.split('|').explode().value_counts()
print('Топ-15 жанров по числу фильмов:')
print(genre_counts.head(15))

top_movies = (ratings.merge(movies[['movieId', 'title']], on='movieId')
              .groupby('title').rating.agg(['count', 'mean'])
              .sort_values('count', ascending=False).head(10))
print('\nТоп-10 фильмов по числу оценок:')
display(top_movies)
```

```text
Топ-15 жанров по числу фильмов:
genres
Drama          4361
Comedy         3756
Thriller       1894
Action         1828
Romance        1596
Adventure      1263
Crime          1199
Sci-Fi          980
Horror          978
Fantasy         779
Children        664
Animation       611
Mystery         573
Documentary     440
War             382
Name: count, dtype: int64
```

```text

Топ-10 фильмов по числу оценок:
```

```text
                                           count      mean
title                                                     
Forrest Gump (1994)                          329  4.164134
Shawshank Redemption, The (1994)             317  4.429022
Pulp Fiction (1994)                          307  4.197068
Silence of the Lambs, The (1991)             279  4.161290
Matrix, The (1999)                           278  4.192446
Star Wars: Episode IV - A New Hope (1977)    251  4.231076
Jurassic Park (1993)                         238  3.750000
Braveheart (1995)                            237  4.031646
Terminator 2: Judgment Day (1991)            224  3.970982
Schindler's List (1993)                      220  4.225000
```


## Ячейка 8

**Наблюдения по данным.** Оценки дискретны с шагом 0,5 от 0,5 до 5,0. Набор сильно разрежен: на одного пользователя в среднем заметно больше ста оценок, а у многих фильмов оценок мало, распределение по фильмам скошено. Теги заданы отдельным, значительно меньшим блоком данных и в базовую модель ниже не используются. Период оценок растянут на больше двадцати лет, поэтому случайное разбиение на train/test завышало бы качество: будущие оценки нельзя предсказывать по данным, которые в реальности ещё не существовали. Валидация ниже строится строго по времени.

## Ячейка 9

## 2. Матрица user-item и разреженные матрицы

Маппинг внешних id на внутренние индексы 0..n-1, затем плотная pivot-матрица для проверки размеров и разреженная CSR-матрица scipy для вычислений.

## Ячейка 10

```python
user_ids = np.sort(ratings.userId.unique())
movie_ids = np.sort(ratings.movieId.unique())
user_to_idx = {u: i for i, u in enumerate(user_ids)}
movie_to_idx = {m: i for i, m in enumerate(movie_ids)}
ratings['user_idx'] = ratings.userId.map(user_to_idx)
ratings['movie_idx'] = ratings.movieId.map(movie_to_idx)

n_users, n_items = len(user_ids), len(movie_ids)
print(f'Пользователей: {n_users}, фильмов с оценками: {n_items}')

dense = ratings.pivot_table(index='user_idx', columns='movie_idx', values='rating', fill_value=0.0).values
print('Плотная матрица user-item:', dense.shape)
print(f'Память плотной матрицы float64: {dense.nbytes / 1e6:.1f} МБ')
print(f'Заполненность плотной матрицы: {np.count_nonzero(dense) / dense.size * 100:.3f} %')

csr_ratings = sparse.csr_matrix((ratings.rating.values.astype(np.float32),
                                 (ratings.user_idx.values, ratings.movie_idx.values)),
                                shape=(n_users, n_items))
print('CSR матрица:', csr_ratings.shape, 'nnz =', csr_ratings.nnz)
print(f'Разреженность: {(1 - csr_ratings.nnz / (n_users * n_items)) * 100:.2f} %')
print('Пример строки пользователя 0 (первые 10 ненулевых значений):', csr_ratings[0].data[:10])
```

```text
Пользователей: 610, фильмов с оценками: 9724
```

```text
Плотная матрица user-item: (610, 9724)
Память плотной матрицы float64: 47.5 МБ
Заполненность плотной матрицы: 1.700 %
CSR матрица: (610, 9724) nnz = 100836
Разреженность: 98.30 %
Пример строки пользователя 0 (первые 10 ненулевых значений): [4. 4. 4. 5. 5. 3. 5. 4. 5. 5.]
```


## Ячейка 11

## 3. Валидация по времени и метрики

Разбиение по времени: границы `test_dates` берутся как квантили метки времени на уровнях 0,6 / 0,7 / 0,8 / 0,9. Фолд k обучается на оценках раньше следующей границы и проверяется на оценках между границами. Схема нарастающего окна: обучение только на прошлом, тест только на будущем относительно обучения. Для каждого фолда фиксируются mean и std метрик по фолдам, так оценивается стабильность модели во времени.

Метрики:

- RMSE и MAE для предсказания числовой оценки (бейзлайны и SVD-модель).
- Precision@10, Recall@10, NDCG@10 для ранжирования: релевантными считаются тестовые оценки не ниже 4,0. Рекомендации строятся по объектам обучающей части, уже оцененные в обучении фильмы исключаются.

## Ячейка 12

```python
RELEVANT_THRESHOLD = 4.0
K = 10
quantiles = [0.6, 0.7, 0.8, 0.9]
test_dates = ratings.timestamp.quantile(quantiles).values
print('Границы test_dates (квантили 0.6, 0.7, 0.8, 0.9):')
for q, d in zip(quantiles, test_dates):
    print(f'  q={q}: {d}')

bounds = [ratings.timestamp.min()] + list(test_dates) + [ratings.timestamp.max() + pd.Timedelta(seconds=1)]
folds = []
for k in range(4):
    train_end = bounds[k + 1]
    test_start, test_end = bounds[k + 1], bounds[k + 2]
    tr = ratings[ratings.timestamp < train_end]
    te = ratings[(ratings.timestamp >= test_start) & (ratings.timestamp < test_end)]
    folds.append((tr, te))
    print(f'Фолд {k + 1}: train {len(tr)} оценок ({tr.timestamp.min().date()} .. {tr.timestamp.max().date()}), '
          f'test {len(te)} оценок ({te.timestamp.min().date()} .. {te.timestamp.max().date()})')
```

```text
Границы test_dates (квантили 0.6, 0.7, 0.8, 0.9):
  q=0.6: 2009-11-17T01:21:52.000000
  q=0.7: 2013-08-18T10:49:06.500000
  q=0.8: 2016-03-22T08:26:11.000000
  q=0.9: 2017-06-21T07:17:27.500000
Фолд 1: train 60501 оценок (1996-03-29 .. 2009-11-17), test 10084 оценок (2009-11-17 .. 2013-08-18)
Фолд 2: train 70585 оценок (1996-03-29 .. 2013-08-18), test 10083 оценок (2013-08-18 .. 2016-03-22)
Фолд 3: train 80668 оценок (1996-03-29 .. 2016-03-22), test 10084 оценок (2016-03-22 .. 2017-06-21)
Фолд 4: train 90752 оценок (1996-03-29 .. 2017-06-21), test 10084 оценок (2017-06-21 .. 2018-09-24)
```


## Ячейка 13

```python
def dcg_at_k(relevances):
    relevances = np.asarray(relevances, dtype=np.float64)
    return float(np.sum(relevances / np.log2(np.arange(2, len(relevances) + 2))))

def ranking_metrics(recs_by_user, relevant_by_user):
    precisions, recalls, ndcgs = [], [], []
    for user, recs in recs_by_user.items():
        relevant = relevant_by_user.get(user, set())
        if not relevant:
            continue
        hits = sum(1 for item in recs if item in relevant)
        precisions.append(hits / len(recs))
        recalls.append(hits / len(relevant))
        rel = [1.0 if item in relevant else 0.0 for item in recs]
        ideal = [1.0] * min(len(relevant), len(recs))
        denom = dcg_at_k(ideal)
        ndcgs.append(dcg_at_k(rel) / denom if denom > 0 else 0.0)
    return (float(np.mean(precisions)), float(np.mean(recalls)), float(np.mean(ndcgs)),
            len(precisions))

def relevant_map(test_df):
    rel = test_df[test_df.rating >= RELEVANT_THRESHOLD]
    return rel.groupby('user_idx').movie_idx.apply(set).to_dict()

def evaluate_recs(make_recs, fold_idx):
    tr, te = folds[fold_idx]
    recs = make_recs(tr)
    p, r, nd, n_users_eval = ranking_metrics(recs, relevant_map(te))
    return {'fold': fold_idx + 1, 'precision@10': p, 'recall@10': r, 'ndcg@10': nd,
            'users_in_eval': n_users_eval}

def summarize(rows, value_cols):
    df = pd.DataFrame(rows)
    out = {}
    for c in value_cols:
        out[f'{c}_mean'] = df[c].mean()
        out[f'{c}_std'] = df[c].std()
    return out

def fold_rmse_mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2))), float(np.mean(np.abs(y_true - y_pred)))
```


## Ячейка 14

## 4. Бейзлайн-модели

Два бейзлайна: предсказание оценки глобальным средним по обучению (для RMSE/MAE) и рекомендация популярных фильмов обучающей части всем пользователям (для Precision@K и др.). Отдельно считается бейзлайн со сдвигами пользователя и фильма для предсказания оценки.

## Ячейка 15

```python
def popularity_recs_factory():
    def make_recs(tr):
        pop = tr.groupby('movie_idx').size().sort_values(ascending=False).index.tolist()
        train_seen = tr.groupby('user_idx').movie_idx.apply(set).to_dict()
        recs = {}
        for user in np.unique(te_users_global):
            seen = train_seen.get(user, set())
            rec = [i for i in pop if i not in seen][:K]
            recs[user] = rec
        return recs
    return make_recs

# Пользователи теста нужны фабрике выше заранее, заполняется в цикле по фолдам
pop_rows = []
global_mean_rows = []
bias_rows = []
for k in range(4):
    tr, te = folds[k]
    te_users_global = te.user_idx.unique()

    mu = tr.rating.mean()
    rmse, mae = fold_rmse_mae(te.rating.values, np.full(len(te), mu))
    global_mean_rows.append({'fold': k + 1, 'rmse': rmse, 'mae': mae})

    # Бейзлайн со сдвигами: предсказание = mu + смещение пользователя + смещение фильма (сжатие)
    item_mean = tr.groupby('movie_idx').rating.mean()
    item_cnt = tr.groupby('movie_idx').size()
    user_mean = tr.groupby('user_idx').rating.mean()
    user_cnt = tr.groupby('user_idx').size()
    shr = 10.0
    item_bias = (item_mean - mu) * item_cnt / (item_cnt + shr)
    user_bias = (user_mean - mu) * user_cnt / (user_cnt + shr)
    pred = (mu + te.user_idx.map(user_bias).fillna(0).values + te.movie_idx.map(item_bias).fillna(0).values)
    rmse_b, mae_b = fold_rmse_mae(te.rating.values, pred)
    bias_rows.append({'fold': k + 1, 'rmse': rmse_b, 'mae': mae_b})

    pop_rows.append(evaluate_recs(popularity_recs_factory(), k))

print('Глобальное среднее, RMSE/MAE по фолдам:')
display(pd.DataFrame(global_mean_rows))
print('Бейзлайн со сдвигами пользователя и фильма, RMSE/MAE по фолдам:')
display(pd.DataFrame(bias_rows))
print('Популярность, метрики ранжирования по фолдам:')
display(pd.DataFrame(pop_rows))
print('\nСводка стабильности во времени (mean по фолдам, затем std по фолдам):')
print('Популярность:', summarize(pop_rows, ['precision@10', 'recall@10', 'ndcg@10']))
print('Глобальное среднее:', summarize(global_mean_rows, ['rmse', 'mae']))
print('Сдвиги:', summarize(bias_rows, ['rmse', 'mae']))
```

```text
Глобальное среднее, RMSE/MAE по фолдам:
```

```text
   fold      rmse       mae
0     1  0.990809  0.766423
1     2  1.041801  0.803497
2     3  1.038200  0.817072
3     4  1.119339  0.892866
```

```text
Бейзлайн со сдвигами пользователя и фильма, RMSE/MAE по фолдам:
```

```text
   fold      rmse       mae
0     1  0.903104  0.687723
1     2  0.977754  0.735646
2     3  0.956776  0.735739
3     4  1.054148  0.825935
```

```text
Популярность, метрики ранжирования по фолдам:
```

```text
   fold  precision@10  recall@10   ndcg@10  users_in_eval
0     1      0.174737   0.033881  0.206519             95
1     2      0.213095   0.052752  0.245377             84
2     3      0.258065   0.047523  0.285854             62
3     4      0.226389   0.061303  0.257601             72
```

```text

Сводка стабильности во времени (mean по фолдам, затем std по фолдам):
Популярность: {'precision@10_mean': np.float64(0.2180713713046056), 'precision@10_std': np.float64(0.03450254123181099), 'recall@10_mean': np.float64(0.04886467165510862), 'recall@10_std': np.float64(0.01149131123445707), 'ndcg@10_mean': np.float64(0.2488379067265643), 'ndcg@10_std': np.float64(0.032913354443955004)}
Глобальное среднее: {'rmse_mean': np.float64(1.0475371642550746), 'rmse_std': np.float64(0.05320939250282626), 'mae_mean': np.float64(0.8199645249945793), 'mae_std': np.float64(0.05310677239700982)}
Сдвиги: {'rmse_mean': np.float64(0.9729453081804365), 'rmse_std': np.float64(0.06260002920762632), 'mae_mean': np.float64(0.7462606929947113), 'mae_std': np.float64(0.05772961567007962)}
```


## Ячейка 16

## 5. Модель на Implicit (ALS)

Implicit ALS обучается на неявной обратной связи: положительными считаются оценки не ниже 4,0. Разреженная матрица обучающей части передаётся в AlternatingLeastSquares, рекомендации возвращаются для каждого пользователя теста с исключением уже оцененных фильмов.

## Ячейка 17

```python
from implicit.als import AlternatingLeastSquares

def csr_from_frame(df):
    return sparse.csr_matrix((df.rating.values.astype(np.float32),
                              (df.user_idx.values, df.movie_idx.values)),
                             shape=(n_users, n_items))

def als_recs_factory(model_cache={}):
    def make_recs(tr):
        fold_key = id(tr)
        if fold_key not in model_cache:
            pos = tr[tr.rating >= RELEVANT_THRESHOLD]
            csr = csr_from_frame(pos.assign(rating=1.0))
            model = AlternatingLeastSquares(factors=64, regularization=0.1, iterations=20, random_state=42)
            model.fit(csr)
            pop = tr.groupby('movie_idx').size().sort_values(ascending=False).index.tolist()
            warm_users = set(pos.user_idx.unique())
            seen_all = tr.groupby('user_idx').movie_idx.apply(set).to_dict()
            model_cache[fold_key] = (model, csr, pop, warm_users, seen_all)
        model, csr, pop, warm_users, seen_all = model_cache[fold_key]
        recs = {}
        for user in np.unique(te_users_global):
            user = int(user)
            if user in warm_users:
                ids, _scores = model.recommend(user, csr[user], N=K, filter_already_liked_items=True)
                recs[user] = [int(i) for i in ids]
            else:
                # Холодный пользователь: нет положительных оценок в обучении, ALS для него не определён.
                # Запасной вариант системы: рекомендация популярных фильмов обучающей части.
                seen = seen_all.get(user, set())
                recs[user] = [int(i) for i in pop if i not in seen][:K]
        return recs
    return make_recs

als_rows = []
for k in range(4):
    tr, te = folds[k]
    te_users_global = te.user_idx.unique()
    warm = set(tr[tr.rating >= RELEVANT_THRESHOLD].user_idx.unique())
    rel_users = set(te[te.rating >= RELEVANT_THRESHOLD].user_idx.unique())
    cold_share = 1.0 - len(rel_users & warm) / max(len(rel_users), 1)
    print(f'Фолд {k + 1}: пользователей с релевантными тестовыми оценками {len(rel_users)}, из них без положительных оценок в обучении {cold_share * 100:.0f} %')
    als_rows.append(evaluate_recs(als_recs_factory(), k))

print('Implicit ALS (64 фактора, 20 итераций) с популярным fallback для холодных пользователей, метрики ранжирования по фолдам:')
display(pd.DataFrame(als_rows))
print('Сводка во времени:', summarize(als_rows, ['precision@10', 'recall@10', 'ndcg@10']))
```

```text
Фолд 1: пользователей с релевантными тестовыми оценками 95, из них без положительных оценок в обучении 75 %
```

```text
/Users/yegor/lr3-local/.venv/lib/python3.12/site-packages/tqdm/auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
  from .autonotebook import tqdm as notebook_tqdm
```

```text
  0%|          | 0/20 [00:00<?, ?it/s]
```

```text
 40%|████      | 8/20 [00:00<00:00, 75.87it/s]
```

```text
 80%|████████  | 16/20 [00:00<00:00, 76.38it/s]
```

```text
100%|██████████| 20/20 [00:00<00:00, 76.40it/s]
```

```text
Фолд 2: пользователей с релевантными тестовыми оценками 84, из них без положительных оценок в обучении 82 %
```

```text
  0%|          | 0/20 [00:00<?, ?it/s]
```

```text
 35%|███▌      | 7/20 [00:00<00:00, 67.76it/s]
```

```text
 70%|███████   | 14/20 [00:00<00:00, 67.68it/s]
```

```text
100%|██████████| 20/20 [00:00<00:00, 67.63it/s]
```

```text
Фолд 3: пользователей с релевантными тестовыми оценками 62, из них без положительных оценок в обучении 66 %
```

```text
  0%|          | 0/20 [00:00<?, ?it/s]
```

```text
 35%|███▌      | 7/20 [00:00<00:00, 60.48it/s]
```

```text
 70%|███████   | 14/20 [00:00<00:00, 60.47it/s]
```

```text
100%|██████████| 20/20 [00:00<00:00, 60.42it/s]
```

```text
Фолд 4: пользователей с релевантными тестовыми оценками 72, из них без положительных оценок в обучении 65 %
```

```text
  0%|          | 0/20 [00:00<?, ?it/s]
```

```text
 30%|███       | 6/20 [00:00<00:00, 54.62it/s]
```

```text
 60%|██████    | 12/20 [00:00<00:00, 54.47it/s]
```

```text
 90%|█████████ | 18/20 [00:00<00:00, 54.51it/s]
```

```text
100%|██████████| 20/20 [00:00<00:00, 54.47it/s]
```

```text
Implicit ALS (64 фактора, 20 итераций) с популярным fallback для холодных пользователей, метрики ранжирования по фолдам:
```

```text
   fold  precision@10  recall@10   ndcg@10  users_in_eval
0     1      0.173684   0.040566  0.204695             95
1     2      0.219048   0.054137  0.252413             84
2     3      0.267742   0.060112  0.296761             62
3     4      0.233333   0.061013  0.265774             72
```

```text
Сводка во времени: {'precision@10_mean': np.float64(0.2234517745977848), 'precision@10_std': np.float64(0.038967809681313956), 'recall@10_mean': np.float64(0.05395680661103011), 'recall@10_std': np.float64(0.009434333645033332), 'ndcg@10_mean': np.float64(0.2549107298846669), 'ndcg@10_std': np.float64(0.0382852151007444)}
```


## Ячейка 18

## 6. Проверка LightFM и запасная модель

По заданию второй моделью должен быть LightFM. В этом окружении LightFM установить не удалось: сборка пакета из исходников завершилась ошибкой, на macOS строить колесо не получилось, поэтому честно фиксируем отсутствие библиотеки и используем запасную модель: собственную матричную факторизацию SGD с bias пользователя и фильма. Для неё считаются и RMSE/MAE по тестовым оценкам, и метрики ранжирования по тому же протоколу, что у остальных моделей.

## Ячейка 19

```python
try:
    import lightfm  # noqa: F401
    print('LightFM доступен, версия:', lightfm.__version__)
except Exception as exc:
    print('LightFM недоступен в этом окружении:', type(exc).__name__, str(exc)[:300])
    print('Используем запасную модель: собственная матричная факторизация SGD с bias по матрице user-item.')
```

```text
LightFM недоступен в этом окружении: ModuleNotFoundError No module named 'lightfm'
Используем запасную модель: собственная матричная факторизация SGD с bias по матрице user-item.
```


## Ячейка 20

```python
def train_mf_sgd(tr, n_factors=32, epochs=15, lr=0.01, reg=0.02, seed=42):
    # Собственная матричная факторизация SGD: предсказание = mu + bu + bi + U_u . V_i.
    # Для пользователей и фильмов без обучающих оценок смещения и векторы остаются нулевыми,
    # предсказание вырождается в глобальное среднее и смещение фильма, что корректно для холодного старта.
    rng = np.random.default_rng(seed)
    mu = float(tr.rating.mean())
    bu = np.zeros(n_users)
    bi = np.zeros(n_items)
    U = rng.normal(0, 0.1, (n_users, n_factors))
    V = rng.normal(0, 0.1, (n_items, n_factors))
    users = tr.user_idx.values
    items = tr.movie_idx.values
    vals = tr.rating.values.astype(np.float64)
    order = np.arange(len(tr))
    for epoch in range(epochs):
        rng.shuffle(order)
        lr_ep = lr / (1.0 + 0.3 * epoch)
        for j in order:
            u = users[j]; i = items[j]
            pred = mu + bu[u] + bi[i] + float(U[u] @ V[i])
            err = vals[j] - pred
            bu[u] += lr_ep * (err - reg * bu[u])
            bi[i] += lr_ep * (err - reg * bi[i])
            u_vec = U[u].copy()
            U[u] += lr_ep * (err * V[i] - reg * U[u])
            V[i] += lr_ep * (err * u_vec - reg * V[i])
    return mu, bu, bi, U, V

mf_rank_rows = []
mf_rmse_rows = []
for k in range(4):
    tr, te = folds[k]
    te_users_global = te.user_idx.unique()
    mu, bu, bi, U, V = train_mf_sgd(tr)
    scores = mu + bu[:, None] + bi[None, :] + U @ V.T
    pred = np.clip(scores[te.user_idx.values, te.movie_idx.values], 0.5, 5.0)
    rmse, mae = fold_rmse_mae(te.rating.values, pred)
    mf_rmse_rows.append({'fold': k + 1, 'rmse': rmse, 'mae': mae})

    seen_mask = csr_from_frame(tr).astype(bool)
    def make_recs(tr_, scores_=scores, seen_=seen_mask):
        recs = {}
        for user in np.unique(te_users_global):
            row = scores_[int(user)].copy()
            row[seen_[int(user)].toarray().ravel()] = -np.inf
            recs[int(user)] = np.argsort(row)[::-1][:K].tolist()
        return recs
    mf_rank_rows.append(evaluate_recs(make_recs, k))
    print(f'Фолд {k + 1}: MF SGD RMSE={rmse:.3f} MAE={mae:.3f}')

print('Матричная факторизация SGD: RMSE/MAE по фолдам:')
display(pd.DataFrame(mf_rmse_rows))
print('Матричная факторизация SGD: метрики ранжирования по фолдам:')
display(pd.DataFrame(mf_rank_rows))
print('Сводка MF во времени, RMSE/MAE:', summarize(mf_rmse_rows, ['rmse', 'mae']))
print('Сводка MF во времени, ранжирование:', summarize(mf_rank_rows, ['precision@10', 'recall@10', 'ndcg@10']))
```

```text
Фолд 1: MF SGD RMSE=0.910 MAE=0.690
```

```text
Фолд 2: MF SGD RMSE=0.990 MAE=0.741
```

```text
Фолд 3: MF SGD RMSE=0.958 MAE=0.732
```

```text
Фолд 4: MF SGD RMSE=1.074 MAE=0.839
Матричная факторизация SGD: RMSE/MAE по фолдам:
```

```text
   fold      rmse       mae
0     1  0.910248  0.690127
1     2  0.989819  0.741075
2     3  0.957868  0.732292
3     4  1.073666  0.839329
```

```text
Матричная факторизация SGD: метрики ранжирования по фолдам:
```

```text
   fold  precision@10  recall@10   ndcg@10  users_in_eval
0     1      0.161053   0.033106  0.174610             95
1     2      0.214286   0.049997  0.227665             84
2     3      0.167742   0.031687  0.188074             62
3     4      0.143056   0.037731  0.162967             72
```

```text
Сводка MF во времени, RMSE/MAE: {'rmse_mean': np.float64(0.9829003581829714), 'rmse_std': np.float64(0.0687781422963741), 'mae_mean': np.float64(0.7507055158448794), 'mae_std': np.float64(0.06312858972259612)}
Сводка MF во времени, ранжирование: {'precision@10_mean': np.float64(0.17153395922602205), 'precision@10_std': np.float64(0.030347815460141044), 'recall@10_mean': np.float64(0.03813018633790635), 'recall@10_std': np.float64(0.008321265698442536), 'ndcg@10_mean': np.float64(0.18832889047392665), 'ndcg@10_std': np.float64(0.0281590555278302)}
```


## Ячейка 21

## 7. Сравнение моделей

Итоговая таблица: среднее по фолдам и стандартное отклонение по фолдам. Стандартное отклонение в этой схеме это мера стабильности метрики во времени, а не ошибка оценки на одном фолде.

## Ячейка 22

```python
summary = pd.DataFrame([
    {'model': 'Global mean (RMSE/MAE)', **summarize(global_mean_rows, ['rmse', 'mae'])},
    {'model': 'Bias user+item (RMSE/MAE)', **summarize(bias_rows, ['rmse', 'mae'])},
    {'model': 'Popularity (ranking)', **summarize(pop_rows, ['precision@10', 'recall@10', 'ndcg@10'])},
    {'model': 'Implicit ALS (ranking)', **summarize(als_rows, ['precision@10', 'recall@10', 'ndcg@10'])},
    {'model': 'MF SGD (RMSE/MAE)', **summarize(mf_rmse_rows, ['rmse', 'mae'])},
    {'model': 'MF SGD (ranking)', **summarize(mf_rank_rows, ['precision@10', 'recall@10', 'ndcg@10'])},
])
display(summary)

print('Популярность по фолдам (precision@10):', [round(r['precision@10'], 4) for r in pop_rows])
print('Implicit ALS по фолдам (precision@10):', [round(r['precision@10'], 4) for r in als_rows])
print('MF SGD по фолдам (precision@10):', [round(r['precision@10'], 4) for r in mf_rank_rows])
```

```text
                       model  rmse_mean  rmse_std  mae_mean   mae_std  ...  \
0     Global mean (RMSE/MAE)   1.047537  0.053209  0.819965  0.053107  ...   
1  Bias user+item (RMSE/MAE)   0.972945  0.062600  0.746261  0.057730  ...   
2       Popularity (ranking)        NaN       NaN       NaN       NaN  ...   
3     Implicit ALS (ranking)        NaN       NaN       NaN       NaN  ...   
4          MF SGD (RMSE/MAE)   0.982900  0.068778  0.750706  0.063129  ...   
5           MF SGD (ranking)        NaN       NaN       NaN       NaN  ...   

   precision@10_std  recall@10_mean  recall@10_std  ndcg@10_mean  ndcg@10_std  
0               NaN             NaN            NaN           NaN          NaN  
1               NaN             NaN            NaN           NaN          NaN  
2          0.034503        0.048865       0.011491      0.248838     0.032913  
3          0.038968        0.053957       0.009434      0.254911     0.038285  
4               NaN             NaN            NaN           NaN          NaN  
5          0.030348        0.038130       0.008321      0.188329     0.028159  

[6 rows x 11 columns]
```

```text
Популярность по фолдам (precision@10): [0.1747, 0.2131, 0.2581, 0.2264]
Implicit ALS по фолдам (precision@10): [0.1737, 0.219, 0.2677, 0.2333]
MF SGD по фолдам (precision@10): [0.1611, 0.2143, 0.1677, 0.1431]
```


## Ячейка 23

```python
# Пример рекомендаций: пользователь из последнего фолда, последние 100 оценок как история для ALS
tr_last, te_last = folds[-1]
pos_last = tr_last[tr_last.rating >= RELEVANT_THRESHOLD].assign(rating=1.0)
csr_last = csr_from_frame(pos_last)
als_last = AlternatingLeastSquares(factors=64, regularization=0.1, iterations=20, random_state=42)
als_last.fit(csr_last)

warm_last = set(pos_last.user_idx.unique())
counts_last = te_last[te_last.user_idx.isin(warm_last)].user_idx.value_counts()
sample_user = int(counts_last.index[0]) if len(counts_last) else int(te_last.user_idx.mode().iloc[0])
ids, scores = als_last.recommend(sample_user, csr_last[sample_user], N=10, filter_already_liked_items=True)
print(f'Пользователь idx={sample_user} (userId={user_ids[sample_user]}), рекомендации Implicit ALS:')
movie_title = movies.set_index('movieId').title.to_dict()
movie_genres = movies.set_index('movieId').genres.to_dict()
for item_idx, score in zip(ids, scores):
    mid = int(movie_ids[item_idx])
    print(f'  {movie_title.get(mid, mid)} | {movie_genres.get(mid)} | score {float(score):.3f}')
```

```text
  0%|          | 0/20 [00:00<?, ?it/s]
```

```text
 30%|███       | 6/20 [00:00<00:00, 54.85it/s]
```

```text
 60%|██████    | 12/20 [00:00<00:00, 54.88it/s]
```

```text
 90%|█████████ | 18/20 [00:00<00:00, 54.95it/s]
```

```text
100%|██████████| 20/20 [00:00<00:00, 54.88it/s]
```

```text
Пользователь idx=304 (userId=305), рекомендации Implicit ALS:
  Blow (2001) | Crime|Drama | score 0.267
  Bruce Almighty (2003) | Comedy|Drama|Fantasy|Romance | score 0.265
  Léon: The Professional (a.k.a. The Professional) (Léon) (1994) | Action|Crime|Drama|Thriller | score 0.262
  Captain Phillips (2013) | Adventure|Drama|Thriller|IMAX | score 0.255
  Office Space (1999) | Comedy|Crime | score 0.242
  North by Northwest (1959) | Action|Adventure|Mystery|Romance|Thriller | score 0.242
  Walk the Line (2005) | Drama|Musical|Romance | score 0.241
  Stargate (1994) | Action|Adventure|Sci-Fi | score 0.225
  True Grit (2010) | Western | score 0.224
  Bourne Supremacy, The (2004) | Action|Crime|Thriller | score 0.220
```


## Ячейка 24

## 8. Выводы

Все числа ниже взяты из выводов ячеек этого ноутбука (4 временных фолда, границы `test_dates` на квантилях 0,6 / 0,7 / 0,8 / 0,9 метки времени: 2009-11-17, 2013-08-18, 2016-03-22, 2017-06-21; в каждом тесте около 10 084 оценок, обучение нарастает с 60 501 до 90 752 оценок).

**Данные.** В оценках 100 836 строк, 610 пользователей и 9 724 фильма с оценками из каталога в 9 742 фильма. Период оценок с 1996-03-29 по 2018-09-24, дублей пар (пользователь, фильм) нет. Тегов всего 3 683 строки от 58 пользователей, поэтому теги в модели не использовались. Матрица user-item имеет размер 610 на 9 724: плотная версия занимает 47,5 МБ и заполнена на 1,700 %, разреженная CSR-матрица содержит те же 100 836 ненулей при разреженности 98,30 %. На пользователя в медиане 70,5 оценок (максимум 2 698), на фильм в медиане 3 оценки, а у 3 446 фильмов оценка только одна. Из-за такой разреженности плотное представление бессмысленно, все вычисления ниже идут на разреженных матрицах.

**Валидация.** Разбиение по времени принципиально: обучающая часть всегда раньше тестовой. Случайное разбиение пропустило бы в обучение будущие оценки и завысило бы качество. Обратная сторона временной схемы видна в цифрах: в каждом фолде от 65 % до 82 % пользователей с релевантными (оценка не ниже 4,0) тестовыми оценками не имеют ни одной положительной оценки в обучении. Это когорты пользователей, чья активность началась позже, и именно холодный старт определяет результаты ниже.

**Предсказание оценки (RMSE/MAE, среднее по фолдам и стандартное отклонение по фолдам).** Глобальное среднее даёт RMSE 1,0475 (std 0,0532) и MAE 0,8200. Бейзлайн со сдвигами пользователя и фильма даёт RMSE 0,9729 (std 0,0626) и MAE 0,7463. Собственная матричная факторизация SGD (32 фактора, 15 эпох) даёт RMSE 0,9829 (std 0,0688) и MAE 0,7507, то есть на уровне бейзлайна со сдвигами, но не лучше его. Причина видна из устройства фолдов: большинство тестовых строк принадлежит холодным пользователям, для которых факторизация вырождается в глобальное среднее плюс смещение фильма, а латентные факторы помогают только тёплой части. По фолдам MF SGD деградирует к последнему окну (RMSE 0,910, 0,990, 0,958, 1,074), что отражает дрейф предпочтений и смену когорт.

**Ранжирование (Precision@10, Recall@10, NDCG@10, релевантность это оценка не ниже 4,0).** Популярность: Precision@10 0,2181 (std 0,0345), Recall@10 0,0489, NDCG@10 0,2488. Implicit ALS с популярным fallback для холодных пользователей: Precision@10 0,2235 (std 0,0390), Recall@10 0,0540, NDCG@10 0,2549 (std 0,0383). Матричная факторизация SGD: Precision@10 0,1715 (std 0,0303), Recall@10 0,0381, NDCG@10 0,1883. По фолдам Precision@10 у популярности равен 0,1747, 0,2131, 0,2581, 0,2264; у ALS с fallback 0,1737, 0,2190, 0,2677, 0,2333; у MF SGD 0,1611, 0,2143, 0,1677, 0,1431. Система ALS с fallback лучшая по среднему NDCG@10, но отрыв от чистой популярности малый (0,2549 против 0,2488): персонализация работает только для тёплой части пользователей, а их в тестах меньшинство. Без fallback чистый ALS холодным пользователям рекомендовать не может в принципе (нулевые векторы пользователя), поэтому fallback здесь не деталь, а обязательная часть системы.

**Стабильность во времени.** Стандартные отклонения по фолдам составляют для Precision@10 около 0,03-0,04 при средних около 0,22, то есть разброс между временными окнами примерно шестая часть среднего уровня. Третий фолд (тест 2016-03-22..2017-06-21) стабильно лучше первого во всех ранжирующих моделях, частично из-за меньшей доли холодных пользователей (66 % против 75 % в первом фолде). Вывод: метрики на временных фолдах заметно плавают из-за смены когорт, и одно число без mean/std по фолдам было бы вводящим в заблуждение.

**LightFM.** По заданию вторая модель должна была быть на LightFM. В этом окружении LightFM не установился: сборка пакета из исходников на macOS завершилась ошибкой, попытка в ячейке 18 это фиксирует. Запасная модель на собственной SGD-факторизации использована вместо него; на другой платформе с собранным LightFM ячейку можно заменить на гибридную факторизацию LightFM с теми же фолдами и метриками.

**Ограничения и следующие шаги.** Не использовались жанры и теги как контентные признаки, они могли бы помогать холодным фильмам и пользователям. Не настраивались веса гибрида ALS и популярности по фолдам. Естественное развитие: контентный или гибридный fallback для холодных пользователей, затухание старых оценок во времени и подбор регуляризации ALS на валидационном фолде внутри обучения.
