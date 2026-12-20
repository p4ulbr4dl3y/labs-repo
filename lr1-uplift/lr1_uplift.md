## Ячейка 1

# Лабораторная работа №1
#Uplift modeling

## Ячейка 2

```python
# Локальный запуск в отдельном venv (Python 3.12, macOS).
# Пакеты уже установлены: pandas, scikit-learn, scikit-uplift, catboost, dill, matplotlib.
import sys
print(sys.version)
```

```text
3.12.13 (main, Apr 14 2026, 14:33:40) [Clang 22.1.3 ]
```


## Ячейка 3

# Load data

Мы собираемся использовать «набор данных Ленты» из хакатона BigTarget, организованного летом 2020 года Лентой и Microsoft.

Лента — российский продуктовый ритейлер.

### Data description


####   Major columns:

- `group` - treatment / control flag
- `response_att` - binary target
- `CardHolder` - customer id
- `gender` - customer gender
- `age` - customer age

## Ячейка 4

```python
# В оригинале здесь монтировался Google Drive. Локально данные лежат рядом,
# пути задаются в следующих ячейках относительно домашней директории.
from pathlib import Path

LAB_DIR = Path.home() / "lr1-local"
DATA_DIR = LAB_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR
```

```text
PosixPath('/Users/yegor/lr1-local/data')
```


## Ячейка 5

```python
# Если csv ещё нет, распаковываем локальный архив archive_uplift.zip.
import zipfile

csv_path = DATA_DIR / "lenta.csv"
if not csv_path.exists():
    archive = LAB_DIR / "archive_uplift.zip"
    with zipfile.ZipFile(archive) as z:
        entry = z.namelist()[0]
        with z.open(entry) as src, open(csv_path, "wb") as dst:
            dst.write(src.read())
print(csv_path, csv_path.stat().st_size // 10**6, "MB")
```

```text
/Users/yegor/lr1-local/data/lenta.csv 573 MB
```


## Ячейка 6

```python
path = str(DATA_DIR / "lenta.csv")
```


## Ячейка 7

```python
import pandas as pd

data = pd.read_csv(path)
```


## Ячейка 8

```python
data.head()
```

```text
   CardHolder   age  cheque_count_12m_g20  cheque_count_12m_g21  \
0    16095858  47.0                   3.0                  22.0   
1    15906620  57.0                   1.0                   0.0   
2    16495466  38.0                   7.0                   0.0   
3    16570217  65.0                   6.0                   3.0   
4    16346871  61.0                   0.0                   1.0   

   cheque_count_12m_g25  cheque_count_12m_g32  cheque_count_12m_g33  \
0                  19.0                   3.0                  28.0   
1                   2.0                   1.0                   1.0   
2                  15.0                   4.0                   9.0   
3                  25.0                   2.0                  10.0   
4                   2.0                   0.0                   2.0   

   cheque_count_12m_g38  cheque_count_12m_g39  cheque_count_12m_g41  ...  \
0                   8.0                   7.0                   6.0  ...   
1                   1.0                   0.0                   1.0  ...   
2                   5.0                   9.0                  14.0  ...   
3                  14.0                  11.0                   8.0  ...   
4                   1.0                   0.0                   3.0  ...   

   sale_sum_6m_g24  sale_sum_6m_g25  sale_sum_6m_g26  sale_sum_6m_g32  \
0          3141.25           356.67           237.25           283.84   
1           113.39            62.69            58.71            87.01   
2          1239.19           533.46            83.37           593.13   
3           139.68          1849.91           360.40           175.73   
4           226.98           168.05           461.37             0.00   

   sale_sum_6m_g33  sale_sum_6m_g44  sale_sum_6m_g54  \
0          3648.23          1195.37           535.42   
1           179.83             0.00           122.98   
2          1217.43          1336.83          3709.82   
3           496.73           172.58          1246.21   
4           237.93           225.51           995.27   

   stdev_days_between_visits_15d  stdev_discount_depth_15d  \
0                         1.7078                    0.2798   
1                         0.0000                    0.0000   
2                         0.0000                       NaN   
3                         0.0000                    0.0000   
4                         1.4142                    0.3495   

   stdev_discount_depth_1m  
0                   0.3008  
1                   0.0000  
2                   0.0803  
3                   0.0000  
4                   0.3495  

[5 rows x 196 columns]
```


## Ячейка 9

```python
print(f"Dataset features shape: {data.shape}")
```

```text
Dataset features shape: (687029, 196)
```


## Ячейка 10

```python
data.columns.values.tolist ()
```

```text
['CardHolder',
 'age',
 'cheque_count_12m_g20',
 'cheque_count_12m_g21',
 'cheque_count_12m_g25',
 'cheque_count_12m_g32',
 'cheque_count_12m_g33',
 'cheque_count_12m_g38',
 'cheque_count_12m_g39',
 'cheque_count_12m_g41',
 'cheque_count_12m_g42',
 'cheque_count_12m_g45',
 'cheque_count_12m_g46',
 'cheque_count_12m_g48',
 'cheque_count_12m_g52',
 'cheque_count_12m_g56',
 'cheque_count_12m_g57',
 'cheque_count_12m_g58',
 'cheque_count_12m_g79',
 'cheque_count_3m_g20',
 'cheque_count_3m_g21',
 'cheque_count_3m_g25',
 'cheque_count_3m_g42',
 'cheque_count_3m_g45',
 'cheque_count_3m_g52',
 'cheque_count_3m_g56',
 'cheque_count_3m_g57',
 'cheque_count_3m_g79',
 'cheque_count_6m_g20',
 'cheque_count_6m_g21',
 'cheque_count_6m_g25',
 'cheque_count_6m_g32',
 'cheque_count_6m_g33',
 'cheque_count_6m_g38',
 'cheque_count_6m_g39',
 'cheque_count_6m_g40',
 'cheque_count_6m_g41',
 'cheque_count_6m_g42',
 'cheque_count_6m_g45',
 'cheque_count_6m_g46',
 'cheque_count_6m_g48',
 'cheque_count_6m_g52',
 'cheque_count_6m_g56',
 'cheque_count_6m_g57',
 'cheque_count_6m_g58',
 'cheque_count_6m_g79',
 'children',
 'crazy_purchases_cheque_count_12m',
 'crazy_purchases_cheque_count_1m',
 'crazy_purchases_cheque_count_3m',
 'crazy_purchases_cheque_count_6m',
 'crazy_purchases_goods_count_12m',
 'crazy_purchases_goods_count_6m',
 'disc_sum_6m_g34',
 'food_share_15d',
 'food_share_1m',
 'gender',
 'group',
 'k_var_cheque_15d',
 'k_var_cheque_3m',
 'k_var_cheque_category_width_15d',
 'k_var_cheque_group_width_15d',
 'k_var_count_per_cheque_15d_g24',
 'k_var_count_per_cheque_15d_g34',
 'k_var_count_per_cheque_1m_g24',
 'k_var_count_per_cheque_1m_g27',
 'k_var_count_per_cheque_1m_g34',
 'k_var_count_per_cheque_1m_g44',
 'k_var_count_per_cheque_1m_g49',
 'k_var_count_per_cheque_3m_g24',
 'k_var_count_per_cheque_3m_g27',
 'k_var_count_per_cheque_3m_g32',
 'k_var_count_per_cheque_3m_g34',
 'k_var_count_per_cheque_3m_g41',
 'k_var_count_per_cheque_3m_g44',
 'k_var_count_per_cheque_6m_g24',
 'k_var_count_per_cheque_6m_g27',
 'k_var_count_per_cheque_6m_g32',
 'k_var_count_per_cheque_6m_g44',
 'k_var_days_between_visits_15d',
 'k_var_days_between_visits_1m',
 'k_var_days_between_visits_3m',
 'k_var_disc_per_cheque_15d',
 'k_var_disc_share_12m_g32',
 'k_var_disc_share_15d_g24',
 'k_var_disc_share_15d_g34',
 'k_var_disc_share_15d_g49',
 'k_var_disc_share_1m_g24',
 'k_var_disc_share_1m_g27',
 'k_var_disc_share_1m_g34',
 'k_var_disc_share_1m_g40',
 'k_var_disc_share_1m_g44',
 'k_var_disc_share_1m_g49',
 'k_var_disc_share_1m_g54',
 'k_var_disc_share_3m_g24',
 'k_var_disc_share_3m_g26',
 'k_var_disc_share_3m_g27',
 'k_var_disc_share_3m_g32',
 'k_var_disc_share_3m_g33',
 'k_var_disc_share_3m_g34',
 'k_var_disc_share_3m_g38',
 'k_var_disc_share_3m_g40',
 'k_var_disc_share_3m_g41',
 'k_var_disc_share_3m_g44',
 'k_var_disc_share_3m_g46',
 'k_var_disc_share_3m_g48',
 'k_var_disc_share_3m_g49',
 'k_var_disc_share_3m_g54',
 'k_var_disc_share_6m_g24',
 'k_var_disc_share_6m_g27',
 'k_var_disc_share_6m_g32',
 'k_var_disc_share_6m_g34',
 'k_var_disc_share_6m_g44',
 'k_var_disc_share_6m_g46',
 'k_var_disc_share_6m_g49',
 'k_var_disc_share_6m_g54',
 'k_var_discount_depth_15d',
 'k_var_discount_depth_1m',
 'k_var_sku_per_cheque_15d',
 'k_var_sku_price_12m_g32',
 'k_var_sku_price_15d_g34',
 'k_var_sku_price_15d_g49',
 'k_var_sku_price_1m_g24',
 'k_var_sku_price_1m_g26',
 'k_var_sku_price_1m_g27',
 'k_var_sku_price_1m_g34',
 'k_var_sku_price_1m_g40',
 'k_var_sku_price_1m_g44',
 'k_var_sku_price_1m_g49',
 'k_var_sku_price_1m_g54',
 'k_var_sku_price_3m_g24',
 'k_var_sku_price_3m_g26',
 'k_var_sku_price_3m_g27',
 'k_var_sku_price_3m_g32',
 'k_var_sku_price_3m_g33',
 'k_var_sku_price_3m_g34',
 'k_var_sku_price_3m_g40',
 'k_var_sku_price_3m_g41',
 'k_var_sku_price_3m_g44',
 'k_var_sku_price_3m_g46',
 'k_var_sku_price_3m_g48',
 'k_var_sku_price_3m_g49',
 'k_var_sku_price_3m_g54',
 'k_var_sku_price_6m_g24',
 'k_var_sku_price_6m_g26',
 'k_var_sku_price_6m_g27',
 'k_var_sku_price_6m_g32',
 'k_var_sku_price_6m_g41',
 'k_var_sku_price_6m_g42',
 'k_var_sku_price_6m_g44',
 'k_var_sku_price_6m_g48',
 'k_var_sku_price_6m_g49',
 'main_format',
 'mean_discount_depth_15d',
 'months_from_register',
 'perdelta_days_between_visits_15_30d',
 'promo_share_15d',
 'response_att',
 'response_sms',
 'response_viber',
 'sale_count_12m_g32',
 'sale_count_12m_g33',
 'sale_count_12m_g49',
 'sale_count_12m_g54',
 'sale_count_12m_g57',
 'sale_count_3m_g24',
 'sale_count_3m_g33',
 'sale_count_3m_g57',
 'sale_count_6m_g24',
 'sale_count_6m_g25',
 'sale_count_6m_g32',
 'sale_count_6m_g33',
 'sale_count_6m_g44',
 'sale_count_6m_g54',
 'sale_count_6m_g57',
 'sale_sum_12m_g24',
 'sale_sum_12m_g25',
 'sale_sum_12m_g26',
 'sale_sum_12m_g27',
 'sale_sum_12m_g32',
 'sale_sum_12m_g44',
 'sale_sum_12m_g54',
 'sale_sum_3m_g24',
 'sale_sum_3m_g26',
 'sale_sum_3m_g32',
 'sale_sum_3m_g33',
 'sale_sum_6m_g24',
 'sale_sum_6m_g25',
 'sale_sum_6m_g26',
 'sale_sum_6m_g32',
 'sale_sum_6m_g33',
 'sale_sum_6m_g44',
 'sale_sum_6m_g54',
 'stdev_days_between_visits_15d',
 'stdev_discount_depth_15d',
 'stdev_discount_depth_1m']
```


## Ячейка 11

Описание датасета моно найти по ссылке https://www.uplift-modeling.com/en/latest/api/datasets/fetch_lenta.html

## Ячейка 12

#  EDA

## Ячейка 13

```python
pd.concat([data.head(), data.tail()])  # в оригинале было data.head().append(...), append удалён в pandas 2.x
```

```text
        CardHolder   age  cheque_count_12m_g20  cheque_count_12m_g21  \
0         16095858  47.0                   3.0                  22.0   
1         15906620  57.0                   1.0                   0.0   
2         16495466  38.0                   7.0                   0.0   
3         16570217  65.0                   6.0                   3.0   
4         16346871  61.0                   0.0                   1.0   
687024    15705403  35.0                   0.0                   0.0   
687025    16586008  33.0                   0.0                   0.0   
687026    15693616  36.0                   0.0                   0.0   
687027    15915514  37.0                   0.0                   1.0   
687028    15817354  40.0                   0.0                   1.0   

        cheque_count_12m_g25  cheque_count_12m_g32  cheque_count_12m_g33  \
0                       19.0                   3.0                  28.0   
1                        2.0                   1.0                   1.0   
2                       15.0                   4.0                   9.0   
3                       25.0                   2.0                  10.0   
4                        2.0                   0.0                   2.0   
687024                   4.0                   0.0                   2.0   
687025                   0.0                   0.0                   0.0   
687026                   3.0                   0.0                   0.0   
687027                   2.0                   0.0                   0.0   
687028                   0.0                   0.0                   2.0   

        cheque_count_12m_g38  cheque_count_12m_g39  cheque_count_12m_g41  ...  \
0                        8.0                   7.0                   6.0  ...   
1                        1.0                   0.0                   1.0  ...   
2                        5.0                   9.0                  14.0  ...   
3                       14.0                  11.0                   8.0  ...   
4                        1.0                   0.0                   3.0  ...   
687024                   0.0                   1.0                   0.0  ...   
687025                   0.0                   0.0                   0.0  ...   
687026                   0.0                   0.0                   1.0  ...   
687027                   0.0                   0.0                   0.0  ...   
687028                   0.0                   0.0                   2.0  ...   

        sale_sum_6m_g24  sale_sum_6m_g25  sale_sum_6m_g26  sale_sum_6m_g32  \
0               3141.25           356.67           237.25           283.84   
1                113.39            62.69            58.71            87.01   
2               1239.19           533.46            83.37           593.13   
3                139.68          1849.91           360.40           175.73   
4                226.98           168.05           461.37             0.00   
687024           550.09           669.33           111.87             0.00   
687025             0.00             0.00             0.00             0.00   
687026             0.00             0.00             0.00             0.00   
687027             0.00            46.72             0.00             0.00   
687028           290.01             0.00             0.00             0.00   

        sale_sum_6m_g33  sale_sum_6m_g44  sale_sum_6m_g54  \
0               3648.23          1195.37           535.42   
1                179.83             0.00           122.98   
2               1217.43          1336.83          3709.82   
3                496.73           172.58          1246.21   
4                237.93           225.51           995.27   
687024           330.96          1173.84           119.99   
687025             0.00             0.00            28.01   
687026             0.00           449.01             0.00   
687027             0.00             0.00             0.00   
687028           228.47           752.32           596.86   

        stdev_days_between_visits_15d  stdev_discount_depth_15d  \
0                              1.7078                    0.2798   
1                              0.0000                    0.0000   
2                              0.0000                       NaN   
3                              0.0000                    0.0000   
4                              1.4142                    0.3495   
687024                         2.6458                    0.3646   
687025                         0.0000                    0.0000   
687026                         0.0000                       NaN   
687027                         0.0000                       NaN   
687028                         0.0000                    0.0000   

        stdev_discount_depth_1m  
0                        0.3008  
1                        0.0000  
2                        0.0803  
3                        0.0000  
4                        0.3495  
687024                   0.3282  
687025                   0.0000  
687026                      NaN  
687027                      NaN  
687028                   0.0000  

[10 rows x 196 columns]
```


## Ячейка 14

###  target share for `treatment / control`

## Ячейка 15

```python
pd.crosstab(data['group'], data['response_att'], normalize='index')
```

```text
response_att         0         1
group                           
control       0.897421  0.102579
test          0.889874  0.110126
```


## Ячейка 16

```python
treatment = data['group']
target = data['response_att']
data_X=data.drop(['group','response_att'] , axis=1)
```


## Ячейка 17

```python
data_X.columns.values.tolist ()
```

```text
['CardHolder',
 'age',
 'cheque_count_12m_g20',
 'cheque_count_12m_g21',
 'cheque_count_12m_g25',
 'cheque_count_12m_g32',
 'cheque_count_12m_g33',
 'cheque_count_12m_g38',
 'cheque_count_12m_g39',
 'cheque_count_12m_g41',
 'cheque_count_12m_g42',
 'cheque_count_12m_g45',
 'cheque_count_12m_g46',
 'cheque_count_12m_g48',
 'cheque_count_12m_g52',
 'cheque_count_12m_g56',
 'cheque_count_12m_g57',
 'cheque_count_12m_g58',
 'cheque_count_12m_g79',
 'cheque_count_3m_g20',
 'cheque_count_3m_g21',
 'cheque_count_3m_g25',
 'cheque_count_3m_g42',
 'cheque_count_3m_g45',
 'cheque_count_3m_g52',
 'cheque_count_3m_g56',
 'cheque_count_3m_g57',
 'cheque_count_3m_g79',
 'cheque_count_6m_g20',
 'cheque_count_6m_g21',
 'cheque_count_6m_g25',
 'cheque_count_6m_g32',
 'cheque_count_6m_g33',
 'cheque_count_6m_g38',
 'cheque_count_6m_g39',
 'cheque_count_6m_g40',
 'cheque_count_6m_g41',
 'cheque_count_6m_g42',
 'cheque_count_6m_g45',
 'cheque_count_6m_g46',
 'cheque_count_6m_g48',
 'cheque_count_6m_g52',
 'cheque_count_6m_g56',
 'cheque_count_6m_g57',
 'cheque_count_6m_g58',
 'cheque_count_6m_g79',
 'children',
 'crazy_purchases_cheque_count_12m',
 'crazy_purchases_cheque_count_1m',
 'crazy_purchases_cheque_count_3m',
 'crazy_purchases_cheque_count_6m',
 'crazy_purchases_goods_count_12m',
 'crazy_purchases_goods_count_6m',
 'disc_sum_6m_g34',
 'food_share_15d',
 'food_share_1m',
 'gender',
 'k_var_cheque_15d',
 'k_var_cheque_3m',
 'k_var_cheque_category_width_15d',
 'k_var_cheque_group_width_15d',
 'k_var_count_per_cheque_15d_g24',
 'k_var_count_per_cheque_15d_g34',
 'k_var_count_per_cheque_1m_g24',
 'k_var_count_per_cheque_1m_g27',
 'k_var_count_per_cheque_1m_g34',
 'k_var_count_per_cheque_1m_g44',
 'k_var_count_per_cheque_1m_g49',
 'k_var_count_per_cheque_3m_g24',
 'k_var_count_per_cheque_3m_g27',
 'k_var_count_per_cheque_3m_g32',
 'k_var_count_per_cheque_3m_g34',
 'k_var_count_per_cheque_3m_g41',
 'k_var_count_per_cheque_3m_g44',
 'k_var_count_per_cheque_6m_g24',
 'k_var_count_per_cheque_6m_g27',
 'k_var_count_per_cheque_6m_g32',
 'k_var_count_per_cheque_6m_g44',
 'k_var_days_between_visits_15d',
 'k_var_days_between_visits_1m',
 'k_var_days_between_visits_3m',
 'k_var_disc_per_cheque_15d',
 'k_var_disc_share_12m_g32',
 'k_var_disc_share_15d_g24',
 'k_var_disc_share_15d_g34',
 'k_var_disc_share_15d_g49',
 'k_var_disc_share_1m_g24',
 'k_var_disc_share_1m_g27',
 'k_var_disc_share_1m_g34',
 'k_var_disc_share_1m_g40',
 'k_var_disc_share_1m_g44',
 'k_var_disc_share_1m_g49',
 'k_var_disc_share_1m_g54',
 'k_var_disc_share_3m_g24',
 'k_var_disc_share_3m_g26',
 'k_var_disc_share_3m_g27',
 'k_var_disc_share_3m_g32',
 'k_var_disc_share_3m_g33',
 'k_var_disc_share_3m_g34',
 'k_var_disc_share_3m_g38',
 'k_var_disc_share_3m_g40',
 'k_var_disc_share_3m_g41',
 'k_var_disc_share_3m_g44',
 'k_var_disc_share_3m_g46',
 'k_var_disc_share_3m_g48',
 'k_var_disc_share_3m_g49',
 'k_var_disc_share_3m_g54',
 'k_var_disc_share_6m_g24',
 'k_var_disc_share_6m_g27',
 'k_var_disc_share_6m_g32',
 'k_var_disc_share_6m_g34',
 'k_var_disc_share_6m_g44',
 'k_var_disc_share_6m_g46',
 'k_var_disc_share_6m_g49',
 'k_var_disc_share_6m_g54',
 'k_var_discount_depth_15d',
 'k_var_discount_depth_1m',
 'k_var_sku_per_cheque_15d',
 'k_var_sku_price_12m_g32',
 'k_var_sku_price_15d_g34',
 'k_var_sku_price_15d_g49',
 'k_var_sku_price_1m_g24',
 'k_var_sku_price_1m_g26',
 'k_var_sku_price_1m_g27',
 'k_var_sku_price_1m_g34',
 'k_var_sku_price_1m_g40',
 'k_var_sku_price_1m_g44',
 'k_var_sku_price_1m_g49',
 'k_var_sku_price_1m_g54',
 'k_var_sku_price_3m_g24',
 'k_var_sku_price_3m_g26',
 'k_var_sku_price_3m_g27',
 'k_var_sku_price_3m_g32',
 'k_var_sku_price_3m_g33',
 'k_var_sku_price_3m_g34',
 'k_var_sku_price_3m_g40',
 'k_var_sku_price_3m_g41',
 'k_var_sku_price_3m_g44',
 'k_var_sku_price_3m_g46',
 'k_var_sku_price_3m_g48',
 'k_var_sku_price_3m_g49',
 'k_var_sku_price_3m_g54',
 'k_var_sku_price_6m_g24',
 'k_var_sku_price_6m_g26',
 'k_var_sku_price_6m_g27',
 'k_var_sku_price_6m_g32',
 'k_var_sku_price_6m_g41',
 'k_var_sku_price_6m_g42',
 'k_var_sku_price_6m_g44',
 'k_var_sku_price_6m_g48',
 'k_var_sku_price_6m_g49',
 'main_format',
 'mean_discount_depth_15d',
 'months_from_register',
 'perdelta_days_between_visits_15_30d',
 'promo_share_15d',
 'response_sms',
 'response_viber',
 'sale_count_12m_g32',
 'sale_count_12m_g33',
 'sale_count_12m_g49',
 'sale_count_12m_g54',
 'sale_count_12m_g57',
 'sale_count_3m_g24',
 'sale_count_3m_g33',
 'sale_count_3m_g57',
 'sale_count_6m_g24',
 'sale_count_6m_g25',
 'sale_count_6m_g32',
 'sale_count_6m_g33',
 'sale_count_6m_g44',
 'sale_count_6m_g54',
 'sale_count_6m_g57',
 'sale_sum_12m_g24',
 'sale_sum_12m_g25',
 'sale_sum_12m_g26',
 'sale_sum_12m_g27',
 'sale_sum_12m_g32',
 'sale_sum_12m_g44',
 'sale_sum_12m_g54',
 'sale_sum_3m_g24',
 'sale_sum_3m_g26',
 'sale_sum_3m_g32',
 'sale_sum_3m_g33',
 'sale_sum_6m_g24',
 'sale_sum_6m_g25',
 'sale_sum_6m_g26',
 'sale_sum_6m_g32',
 'sale_sum_6m_g33',
 'sale_sum_6m_g44',
 'sale_sum_6m_g54',
 'stdev_days_between_visits_15d',
 'stdev_discount_depth_15d',
 'stdev_discount_depth_1m']
```


## Ячейка 18

```python
# make treatment binary
# test - группа, с которой взаимодействовали
#control - группа, с которой не взаимодействовали
treat_dict = {
    'test': 1,
    'control': 0
}

treatment = treatment.map(treat_dict)
```


## Ячейка 19

```python
# fill NaNs in the categorical feature `gender`
# for CatBoostClassifier
data_X['gender'] = data_X['gender'].fillna(value='Не определен')

print(data_X['gender'].value_counts(dropna=False))
```

```text
gender
Ж               433448
М               243910
Не определен      9671
Name: count, dtype: int64
```


## Ячейка 20

###  train test split

- stratify by two columns: treatment and target.

`Intuition:` In a binary classification problem definition we stratify train set by splitting target `0/1` column. In uplift modeling we have two columns instead of one.

## Ячейка 21

```python
from sklearn.model_selection import train_test_split

stratify_cols = pd.concat([treatment, target], axis=1)

X_train, X_val, trmnt_train, trmnt_val, y_train, y_val = train_test_split(
    data_X,
    treatment,
    target,
    stratify=stratify_cols,
    test_size=0.3,
    random_state=42
)

print(f"Train shape: {X_train.shape}")
print(f"Validation shape: {X_val.shape}")
```

```text
Train shape: (480920, 194)
Validation shape: (206109, 194)
```


## Ячейка 22

#  Class Transformation uplift model

`Class transformation` method is described <a href="https://www.uplift-modeling.com/en/latest/user_guide/models/revert_label.html"> here</a>  

Class transormation method `may` be used in case of treatment unbalanced data. In this case one will get not an uplift score but some *ranking* score still useful for ranking objects.

## Ячейка 23

```python
from sklift.models import ClassTransformation
from catboost import CatBoostClassifier

estimator = CatBoostClassifier(verbose=100,
                               cat_features=['gender'],
                               random_state=42,
                               thread_count=-1)  # локально все ядра, в оригинале 1 поток для Colab

ct_model = ClassTransformation(estimator=estimator)
```


## Ячейка 24

```python
ct_model.fit(
    X=X_train,
    y=y_train,
    treatment=trmnt_train
)
```

```text
Learning rate set to 0.143939
```

```text
0:	learn: 0.6684633	total: 204ms	remaining: 3m 23s
```

```text
100:	learn: 0.5948291	total: 12.3s	remaining: 1m 49s
```

```text
200:	learn: 0.5906518	total: 24.3s	remaining: 1m 36s
```

```text
300:	learn: 0.5869676	total: 36.4s	remaining: 1m 24s
```

```text
400:	learn: 0.5835188	total: 48.8s	remaining: 1m 12s
```

```text
500:	learn: 0.5801790	total: 1m 1s	remaining: 1m
```

```text
600:	learn: 0.5769145	total: 1m 13s	remaining: 48.7s
```

```text
700:	learn: 0.5737637	total: 1m 25s	remaining: 36.6s
```

```text
800:	learn: 0.5707179	total: 1m 38s	remaining: 24.5s
```

```text
900:	learn: 0.5676095	total: 1m 51s	remaining: 12.2s
```

```text
999:	learn: 0.5647562	total: 2m 3s	remaining: 0us
```

```text
ClassTransformation(estimator=CatBoostClassifier(cat_features=['gender'], random_state=42, verbose=100))
```


## Ячейка 25

### Save model

## Ячейка 26

```python
import dill

with open("model.dill", 'wb') as f:
    dill.dump(ct_model, f)
```


## Ячейка 27

### Uplift prediction

## Ячейка 28

```python
uplift_ct = ct_model.predict(X_val)
```


## Ячейка 29

#  Uplift metrics

## Ячейка 30

##   `uplift@k`

- uplift at first k%
- usually falls between [0; 1] depending on k, model quality and data


### `uplift@k` = `target mean at k% in the treatment group` - `target mean at k% in the control group`

___

How to count `uplift@k`:

1. sort by predicted uplift
2. select first k%
3. count target mean in the treatment group
4. count target mean in the control group
5. substract the mean in the control group from the mean in the treatment group

---

Code parameter options:

- `strategy='overall'` - sort by uplift treatment and control together
- `strategy='by_group'` - sort by uplift treatment and control separately

## Ячейка 31

```python
from sklift.metrics import uplift_at_k

# k = 10%
k = 0.1

# strategy='overall' sort by uplift treatment and control together
uplift_overall = uplift_at_k(y_val, uplift_ct, trmnt_val, strategy='overall', k=k)

# strategy='by_group' sort by uplift treatment and control separately
uplift_bygroup = uplift_at_k(y_val, uplift_ct, trmnt_val, strategy='by_group', k=k)


print(f"uplift@{k * 100:.0f}%: {uplift_overall:.4f} (sort groups by uplift together)")
print(f"uplift@{k * 100:.0f}%: {uplift_bygroup:.4f} (sort groups by uplift separately)")
```

```text
uplift@10%: 0.1471 (sort groups by uplift together)
uplift@10%: 0.1534 (sort groups by uplift separately)
```


## Ячейка 32

##  `uplift_by_percentile` table

Count metrics for each percentile in data in descending order by uplift prediction (by rows):

- `n_treatment` - treatment group size in the one percentile
- `n_control` - control group size in the one percentile
- `response_rate_treatment` -  target mean in the treatment group in the one percentile
- `response_rate_control` - target mean in the control group in the one percentile
- `uplift = response_rate_treatment - response_rate_control` in the one percentile

___

Code parameter options are:

- `strategy='overall'` - sort by uplift treatment and control groups together
- `strategy='by_group'` - sort by uplift treatment and control groups separately
- `total=True` - show total metric on full data
- `std=True` - show metrics std by row

## Ячейка 33

```python
from sklift.metrics import uplift_by_percentile

uplift_by_percentile(y_val, uplift_ct, trmnt_val,
                     strategy='overall',
                     total=True, std=True, bins=10)
```

```text
            n_treatment  n_control  response_rate_treatment  \
percentile                                                    
0-10              12726       7885                 0.362722   
10-20             15485       5126                 0.214078   
20-30             15749       4862                 0.152454   
30-40             15729       4882                 0.107127   
40-50             15783       4828                 0.084965   
50-60             15760       4851                 0.065292   
60-70             15734       4877                 0.051417   
70-80             15803       4808                 0.040815   
80-90             15919       4692                 0.035869   
90-100            16080       4530                 0.039303   
total            154768      51341                 0.110126   

            response_rate_control    uplift  std_treatment  std_control  \
percentile                                                                
0-10                     0.215599  0.147123       0.004262     0.004631   
10-20                    0.196059  0.018019       0.003296     0.005545   
20-30                    0.130399  0.022055       0.002864     0.004829   
30-40                    0.100369  0.006758       0.002466     0.004301   
40-50                    0.077672  0.007293       0.002219     0.003852   
50-60                    0.063286  0.002006       0.001968     0.003496   
60-70                    0.046750  0.004667       0.001761     0.003023   
70-80                    0.041805 -0.000990       0.001574     0.002886   
80-90                    0.031756  0.004113       0.001474     0.002560   
90-100                   0.039073  0.000231       0.001532     0.002879   
total                    0.102569  0.007557       0.023417     0.038002   

            std_uplift  
percentile              
0-10          0.006294  
10-20         0.006451  
20-30         0.005615  
30-40         0.004957  
40-50         0.004446  
50-60         0.004012  
60-70         0.003498  
70-80         0.003288  
80-90         0.002954  
90-100        0.003261  
total         0.044776
```


## Ячейка 34

##  `weighted average uplift `

- counts uplift on full data
- uses results from `uplift_by_percentile` table
- result depends on number of bins

### `weighted average uplift` = `sum of uplift by percentile weighted on the treatment group size`

## Ячейка 35

```python
from sklift.metrics import weighted_average_uplift

uplift_full_data = weighted_average_uplift(y_val, uplift_ct, trmnt_val, bins=10)
print(f"average uplift on full data: {uplift_full_data:.4f}")
```

```text
average uplift on full data: 0.0186
```


## Ячейка 36

##  `uplift_by_percentile` plot

- visualize results of `uplift_by_percentile` table

Two ways to plot:

- line plot `kind='line'`
- bar plot `kind='bar'`

## Ячейка 37

```python
from sklift.viz import plot_uplift_by_percentile

# line plot
plot_uplift_by_percentile(y_val, uplift_ct, trmnt_val, strategy='overall', kind='line');
```

![cell 37](lr1_uplift_files/lr1_uplift_cell37_1.png)


## Ячейка 38

```python
# bar plot
plot_uplift_by_percentile(y_val, uplift_ct, trmnt_val, strategy='overall', kind='bar');
```

![cell 38](lr1_uplift_files/lr1_uplift_cell38_2.png)


## Ячейка 39

##   `Qini curve`

The curve plots the absolute incremental outcome of the treated group compared to group with no treatment.


plot Qini curve:
- `blue line` is a `real Qini curve` based on data.
- `red line` is an `ideal Qini curve` based on data. Code: `perfect=True`
- `grey line` is a `random Qini curve` based on data
    

##  `AUQC` (`area under Qini curve` or `Qini coefficient`)

`Qini coefficient` = `light blue area between the real Qini curve and the random Qini curve normalized on area between the random and the ideal line`

<img src="https://habrastorage.org/getpro/habr/upload_files/18a/f90/b30/18af90b30dbdff84e1b3a8ab77195101.png" width="400" alt="qini_curve">


- metric is printed at the title of the Qini curve plot
- can be called as a separate function

## Ячейка 40

```python
from sklift.viz import plot_qini_curve

# with ideal Qini curve (red line)
# perfect=True
plot_qini_curve(y_val, uplift_ct, trmnt_val, perfect=True);
```

![cell 40](lr1_uplift_files/lr1_uplift_cell40_3.png)


## Ячейка 41

```python
# no ideal Qini curve
# only real Qini curve
# perfect=False
plot_qini_curve(y_val, uplift_ct, trmnt_val, perfect=False);
```

![cell 41](lr1_uplift_files/lr1_uplift_cell41_4.png)


## Ячейка 42

```python
from sklift.metrics import qini_auc_score

# AUQC = area under Qini curve = Qini coefficient
auqc = qini_auc_score(y_val, uplift_ct, trmnt_val)
print(f"Qini coefficient on full data: {auqc:.4f}")
```

```text
Qini coefficient on full data: 0.0703
```


## Ячейка 43

##  `Uplift curve`

The Uplift curve plots incremental uplift.


   - `blue line` is a `real Uplift curve` based on data.
   - `red line` is an `ideal Uplift curve` based on data. Code: `perfect=True`
   - `grey line` is a `random Uplift curve` based on data.
    

##  `AUUQ` (`area under uplift curve`)

- `Area under uplift curve` = blue area between the real Uplift curve and the random Uplift curve
    - appears at the title of the Uplift curve plot
    - can be called as a separate function

## Ячейка 44

```python
from sklift.viz import plot_uplift_curve

# with ideal curve
# perfect=True
plot_uplift_curve(y_val, uplift_ct, trmnt_val, perfect=True);
```

![cell 44](lr1_uplift_files/lr1_uplift_cell44_5.png)


## Ячейка 45

```python
# only real
# perfect=False
plot_uplift_curve(y_val, uplift_ct, trmnt_val, perfect=False);
```

![cell 45](lr1_uplift_files/lr1_uplift_cell45_6.png)


## Ячейка 46

```python
from sklift.metrics import uplift_auc_score

# AUUQ = area under uplift curve
auuc = uplift_auc_score(y_val, uplift_ct, trmnt_val)
print(f"Uplift auc score on full data: {auuc:.4f}")
```

```text
Uplift auc score on full data: 0.0428
```


## Ячейка 47

## Выполнение задания

Дальше идут ответы на пункты задания и дополнительные эксперименты. Пример выше уже исполнен локально на всём наборе Lenta (687 029 клиентов, 196 колонок до разделения на признаки и служебные поля).

Разбор примера по шагам (пункт 1). Загружается таблица Lenta: `group` (test/control), `response_att` (бинарный отклик), `CardHolder` (id клиента), демография и сотни поведенческих агрегатов по истории покупок. Группа перекодируется в бинарный treatment: test = 1, control = 0. Выборка делится на train/val стратифицированно по паре treatment и target (подробно пункт 2 ниже). Базовая модель примера это ClassTransformation поверх CatBoostClassifier с категориальным признаком gender (пропуски заполнены строкой «Не определен»). ClassTransformation превращает задачу uplift в задачу бинарной классификации на преобразованной метке: из пары (treatment, response) собирается новая метка, модель предсказывает её вероятность, и предсказание монотонно связано с uplift, поэтому годится как ранжирующий скор. Дальше модель оценивается uplift-метриками на валидации (подробно пункт 3). Пропуски в поведенческих признаках сохраняются как есть, CatBoost их обрабатывает сам.

## Ячейка 48

### Пункт 2. Почему разбиение стратифицировано по паре treatment и target

В обычной классификации стратифицируют по одному столбцу target, чтобы доли классов в train и val совпадали с общей долей. В uplift-задаче наблюдаемый отклик зависит сразу от двух вещей: пришёл ли эффект от воздействия и было ли воздействие вообще. Поэтому страта обязана быть парой (treatment, target), всего четыре страты. В данных Lenta их размеры: control и отклик 0: 153 582; control и отклик 1: 17 555; test и отклик 0: 459 079; test и отклик 1: 56 813. Самая маленькая страта (контроль с откликом) определяет точность всех uplift-оценок: метрики вида uplift@k это разности долей отклика между группами treatment и control внутри верхних процентилей по предсказанному uplift, и знаменатель у контрольной части заметно меньше.

Если делить случайно без стратификации, доля любой страты в валидации будет плавать от сида к сиду. Для больших страт это незаметно, а для маленькой контрольной страты с откликом относительное отклонение чувствительнее, и в каком-то сиде валидация может систематически недооценивать базовый отклик контроля. Тогда разница откликов treatment минус control, то есть сам измеряемый эффект, сдвинется не из-за модели, а из-за разбиения, и сравнения вариантов между собой потеряют смысл. Стратификация по паре (treatment, target) гарантирует, что в train и val доли всех четырёх страт равны общевыборочным с точностью до округления, группы treatment и control в валидации сравнимы по составу, а различия метрик между вариантами моделей можно относить на счёт моделей, а не на счёт случайного разбиения.

## Ячейка 49

### Пункт 3. Uplift-метрики и почему стандартные метрики не подходят

Стандартные метрики классификации (accuracy, ROC AUC по отклику) измеряют, насколько хорошо модель предсказывает сам отклик y. В uplift-задаче объектом предсказания является не отклик, а инкрементальный эффект воздействия для конкретного клиента: разница между его откликом под воздействием и без него. Индивидуальный эффект ненаблюдаем в принципе (так называемая фундаментальная проблема причинного вывода: для одного клиента известна только одна из двух ситуаций). Поэтому оценивать uplift-модель по предсказанию отклика нельзя: модель может отлично предсказывать отклик, ранжируя наверх клиентов, которые купят и без акции, и при этом быть бесполезной для отбора адресатов воздействия. Хороший прогноз отклика и хороший прогноз инкрементального эффекта это разные цели, и первая часто даже вредит второй.

Поэтому качество uplift-модели меряют на сгруппированных данных валидации, где обе группы (treatment и control) наблюдаются. Клиентов сортируют по предсказанному uplift-score и смотрят, как ведут себя наблюдаемые отклики в группах внутри верхних процентилей. Основные метрики, использованные ниже:

- `uplift@k`: разница долей отклика treatment минус control среди первых k% клиентов по скору. Отвечает на практический вопрос: что даст воздействие именно на тех, кого мы выберем первыми.
- `uplift_by_percentile` и `weighted_average_uplift`: та же разница по децилям скора и её средневзвешенное по размеру treatment-группы значение по всей выборке.
- `Qini curve` и `qini_auc_score` (AUQC): кривая накопленного инкрементального отклика от доли обработанных клиентов и её площадь между реальной кривой и кривой случайного выбора, нормированная на идеальную кривую. Значение 0 соответствует случайному ранжированию, отрицательные значения означают ранжирование хуже случайного.
- `uplift_auc_score` (AUUQ): площадь под кривой uplift, аналогичная интерпретация: ноль это случайный отбор, больше нуля лучше.

Общее у этих метрик: все они оценивают именно сортировку по инкрементальному эффекту, а не само предсказание отклика, и все показывают ноль для модели, которая никому не назначает приоритет. Дополнительная оговорка для ClassTransformation: её выход это не вероятность отклика и не оценка эффекта в единицах отклика, а ранжирующий скор, поэтому сравнивать варианты корректно именно uplift-метриками выше, а не accuracy преобразованной задачи.

## Ячейка 50

### Пункт 4. Замена классификатора в ClassTransformation

Ниже та же ClassTransformation обучается поверх RandomForest и HistGradientBoosting вместо CatBoost. CatBoost из примера нативно понимает категориальный gender и пропуски, sklearn-моделям матрица подаётся после one-hot кодирования gender и заполнения пропусков медианами train.

## Ячейка 51

```python
# Пункт 4. ClassTransformation с другими классификаторами вместо CatBoost.
# Для sklearn-классификаторов нужна числовая матрица: gender кодируем one-hot,
# пропуски в признаках заполняем медианами, посчитанными только на train.
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklift.metrics import uplift_at_k, weighted_average_uplift, qini_auc_score, uplift_auc_score
import time

def dummify(frame):
    return pd.get_dummies(frame, columns=['gender'], dummy_na=False)

Xtr_enc = dummify(X_train)
Xva_enc = dummify(X_val)
medians = Xtr_enc.median(numeric_only=True)
n_nan_train = int(Xtr_enc.isna().sum().sum())
Xtr_enc = Xtr_enc.fillna(medians)
Xva_enc = Xva_enc.fillna(medians)
print("one-hot матрица:", Xtr_enc.shape, "| пропусков в train до заполнения:", n_nan_train)

def uplift_metrics(y_true, uplift_pred, treatment):
    return {
        "uplift@10": uplift_at_k(y_true, uplift_pred, treatment, strategy='overall', k=0.1),
        "weighted_avg_uplift": weighted_average_uplift(y_true, uplift_pred, treatment, bins=10),
        "qini_auc": qini_auc_score(y_true, uplift_pred, treatment),
        "uplift_auc": uplift_auc_score(y_true, uplift_pred, treatment),
    }

variants_pred = {"ClassTransformation + CatBoost (пример)": uplift_ct}

rf_pipe = RandomForestClassifier(
    n_estimators=150, min_samples_leaf=10, n_jobs=-1, random_state=42)
ct_rf = ClassTransformation(estimator=rf_pipe)
t0 = time.time()
ct_rf.fit(Xtr_enc, y_train, treatment=trmnt_train)
variants_pred["ClassTransformation + RandomForest"] = ct_rf.predict(Xva_enc)
print("CT+RandomForest обучен за", round(time.time() - t0, 1), "с")

hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=42)
ct_hgb = ClassTransformation(estimator=hgb)
t0 = time.time()
ct_hgb.fit(Xtr_enc, y_train, treatment=trmnt_train)
variants_pred["ClassTransformation + HistGradientBoosting"] = ct_hgb.predict(Xva_enc)
print("CT+HistGradientBoosting обучен за", round(time.time() - t0, 1), "с")
```

```text
one-hot матрица: (480920, 196) | пропусков в train до заполнения: 17946829
```

```text
CT+RandomForest обучен за 103.0 с
```

```text
CT+HistGradientBoosting обучен за 12.2 с
```


## Ячейка 52

### Пункт 5. Другие uplift-модели

В примере только ClassTransformation. Ниже две классические альтернативы из scikit-uplift с тем же CatBoost: TwoModels (T-learner, две модели) и SoloModel (S-learner, одна модель с treatment как признаком).

## Ячейка 53

```python
# Пункт 5. Другие uplift-модели поверх того же CatBoost.
# TwoModels: две отдельные модели отклика на treatment и control подвыборках, uplift = разность предсказаний.
# SoloModel: одна модель отклика, treatment подаётся ей дополнительным признаком, uplift = разность предсказаний при treatment=1 и treatment=0.
from sklift.models import TwoModels, SoloModel

def make_catboost():
    return CatBoostClassifier(verbose=False, cat_features=['gender'], random_state=42, thread_count=-1)

two_model = TwoModels(estimator_trmnt=make_catboost(), estimator_ctrl=make_catboost())
t0 = time.time()
two_model.fit(X_train, y_train, treatment=trmnt_train)
variants_pred["TwoModels + CatBoost"] = two_model.predict(X_val)
print("TwoModels+CatBoost обучены за", round(time.time() - t0, 1), "с")

solo_model = SoloModel(estimator=make_catboost())
t0 = time.time()
solo_model.fit(X_train, y_train, treatment=trmnt_train)
variants_pred["SoloModel + CatBoost"] = solo_model.predict(X_val)
print("SoloModel+CatBoost обучен за", round(time.time() - t0, 1), "с")
```

```text
TwoModels+CatBoost обучены за 134.8 с
```

```text
SoloModel+CatBoost обучен за 139.7 с
```


## Ячейка 54

```python
# Пункт 6. Сравнение всех вариантов на одной валидации одними метриками.
rows = []
for name, pred in variants_pred.items():
    m = uplift_metrics(y_val, pred, trmnt_val)
    m["model"] = name
    rows.append(m)

comparison = pd.DataFrame(rows).set_index("model")[
    ["uplift@10", "weighted_avg_uplift", "qini_auc", "uplift_auc"]]
comparison = comparison.sort_values("uplift_auc", ascending=False)
print(comparison.round(4).to_string())

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9, 4))
comparison["uplift_auc"].plot(kind="barh", ax=ax)
ax.set_xlabel("uplift_auc_score (AUUQ)")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.show()
```

```text
                                            uplift@10  weighted_avg_uplift  qini_auc  uplift_auc
model                                                                                           
ClassTransformation + HistGradientBoosting     0.1613               0.0201    0.0750      0.0454
ClassTransformation + CatBoost (пример)        0.1471               0.0186    0.0703      0.0428
ClassTransformation + RandomForest             0.1523               0.0193    0.0688      0.0414
SoloModel + CatBoost                           0.0155               0.0061    0.0139      0.0076
TwoModels + CatBoost                           0.0095               0.0068    0.0083      0.0046
```

![cell 54](lr1_uplift_files/lr1_uplift_cell54_7.png)


## Ячейка 55

### Пункт 6. Выводы по сравнению вариантов (Lenta)

Все варианты оценены на одной валидации (206 109 клиентов) одними четырьмя метриками. Итоговая таблица из ячейки сравнения:

| Модель | uplift@10 | weighted avg uplift | qini auc | uplift auc |
|---|---|---|---|---|
| ClassTransformation + HistGradientBoosting | 0,1613 | 0,0201 | 0,0750 | 0,0454 |
| ClassTransformation + CatBoost (пример) | 0,1471 | 0,0186 | 0,0703 | 0,0428 |
| ClassTransformation + RandomForest | 0,1523 | 0,0193 | 0,0688 | 0,0414 |
| SoloModel + CatBoost | 0,0155 | 0,0061 | 0,0139 | 0,0076 |
| TwoModels + CatBoost | 0,0095 | 0,0068 | 0,0083 | 0,0046 |

Выводы по смене классификатора внутри ClassTransformation: выбор базового классификатора влияет на результат, но умеренно. HistGradientBoosting оказался лучшим по всем четырём метрикам сразу и при этом самым быстрым (12,2 с против 103,0 с у RandomForest на 150 деревьях). RandomForest близок к CatBoost из примера, чуть лучше по uplift@10 и средневзвешенному uplift и чуть хуже по площадям под кривыми. То есть примерный CatBoost не является слабым местом схемы: три разных классификатора дают uplift auc в коридоре 0,0414 до 0,0454.

Выводы по uplift-моделям: TwoModels и SoloModel с тем же CatBoost делят последние места с большим отрывом. Их uplift@10 равен 0,0095 и 0,0155 против 0,1471 у ClassTransformation, то есть верхние 10 процентов по их скорам почти не дают прироста отклика. Гипотеза о причине (в работе не проверялась отдельно): TwoModels строит uplift как разность двух независимо обученных прогнозов отклика, поэтому шум каждой модели складывается, а контрольная подвыборка в Lenta втрое меньше обработанной (171 137 против 515 892 до разбиения); SoloModel получает treatment одним признаком среди 194, и на сильно несбалансированных по группам данных сигнал воздействия легко тонет в признаках отклика.

Практический итог по Lenta: для этого набора и этого разбиения ClassTransformation устойчиво лучше двух классических альтернатив, а внутри неё HistGradientBoosting даёт лучший результат и самый дешёвый по времени. Переносить этот вывод на другие данные нельзя без проверки, что и сделано в пункте 7 на X5.

## Ячейка 56

## Пункт 7. Задача uplift для X5 RetailHero (ods.ai)

Набор данных X5 RetailHero uplift-моделирования отдаётся в сыром виде тремя таблицами: `uplift_train` (client_id, treatment_flg, target по 200 039 клиентам), `clients` (общие сведения о клиентах) и `purchases` (история покупок до коммуникации, строки товаров внутри транзакций). Публичная копия лежит в релизе scikit-uplift-data на GitHub и загружается штатной функцией `fetch_x5()` из scikit-uplift, поэтому задача решается локально без доступа к ods.ai. Первичное скачивание файла purchases занимает порядка десяти минут.

Логика решения: целевые treatment и target берутся из uplift_train, к ним присоединяются признаки клиента из clients и агрегаты по истории покупок из purchases (число транзакций и товаров, израсходованные и полученные баллы, средний чек транзакции, давность последней покупки, число магазинов). Дальше та же схема, что на Lenta: стратифицированное по паре (treatment, target) разбиение 80/20 и uplift-модели, на Lenta выбранные для сравнения. Признаки строятся только по таблицам clients и purchases, то есть по информации, известной до коммуникации.

## Ячейка 57

```python
# Пункт 7, часть 1. Загрузка X5 RetailHero и построение признаков по клиентам.
from sklift.datasets import fetch_x5

x5 = fetch_x5()
x5_train_raw = x5.data.train
x5_clients = x5.data.clients
x5_purchases = x5.data.purchases.drop(columns=x5.data.purchases.columns[0], errors='ignore') if False else x5.data.purchases
print("uplift_train:", x5_train_raw.shape)
print("clients:", x5_clients.shape)
print("purchases (строки товаров):", x5_purchases.shape)
print("target rate:", round(float(x5.target.mean()), 4), "| treatment rate:", round(float(x5.treatment.mean()), 4))
pd.crosstab(x5.treatment, x5.target, normalize='index')
```

```text
/Users/yegor/lr1-local/.venv/lib/python3.12/site-packages/tqdm/auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
  from .autonotebook import tqdm as notebook_tqdm
```

```text
uplift_train: (200039, 1)
clients: (400162, 5)
purchases (строки товаров): (45786568, 13)
target rate: 0.6199 | treatment rate: 0.4998
```

```text
target                0         1
treatment_flg                    
0              0.396720  0.603280
1              0.363489  0.636511
```


## Ячейка 58

```python
# Часть 2. Агрегаты по истории покупок на одного клиента.
use_cols = ['client_id', 'transaction_id', 'transaction_datetime', 'regular_points_received',
            'express_points_received', 'regular_points_spent', 'express_points_spent',
            'purchase_sum', 'store_id', 'product_id', 'product_quantity']
purch = x5_purchases[use_cols].copy()
purch['transaction_datetime'] = pd.to_datetime(purch['transaction_datetime'])
global_max_dt = purch['transaction_datetime'].max()
print("период истории покупок:", purch['transaction_datetime'].min(), "->", global_max_dt)

trn = (purch.drop_duplicates('transaction_id')
       .groupby('client_id')['purchase_sum'].mean().rename('avg_txn_sum'))
agg = purch.groupby('client_id').agg(
    n_transactions=('transaction_id', 'nunique'),
    n_lines=('transaction_id', 'size'),
    n_products=('product_id', 'nunique'),
    n_stores=('store_id', 'nunique'),
    total_qty=('product_quantity', 'sum'),
    points_received=('regular_points_received', 'sum'),
    points_spent=('regular_points_spent', 'sum'),
    max_dt=('transaction_datetime', 'max'),
    min_dt=('transaction_datetime', 'min'),
)
agg = agg.join(trn)
agg['recency_days'] = (global_max_dt - agg['max_dt']).dt.days
agg['active_span_days'] = (agg['max_dt'] - agg['min_dt']).dt.days
agg = agg.drop(columns=['max_dt', 'min_dt'])
print("агрегаты по клиентам:", agg.shape)
agg.head()
```

```text
период истории покупок: 2018-11-21 21:02:33 -> 2019-03-18 23:40:03
```

```text
агрегаты по клиентам: (400162, 10)
```

```text
            n_transactions  n_lines  n_products  n_stores  total_qty  \
client_id                                                              
000012768d               4       52          46         3       54.0   
000036f903              32      162          96         5      169.0   
000048b7a6               8       56          44         2       91.0   
000073194a              17       82          68         1      127.0   
00007c7133              11       83          64         2       83.0   

            points_received  points_spent  avg_txn_sum  recency_days  \
client_id                                                              
000012768d            392.7           0.0   700.750000             4   
000036f903            348.3           0.0   306.406250             1   
000048b7a6            218.8           0.0   471.500000             6   
000073194a            518.8        -576.0   564.788235             2   
00007c7133            459.7       -1680.0   610.894545            14   

            active_span_days  
client_id                     
000012768d               103  
000036f903               108  
000048b7a6                86  
000073194a               110  
00007c7133               100
```


## Ячейка 59

```python
# bunch хранит target и treatment отдельно от таблицы train, возвращаем их до join-ов
x5_train_raw = x5_train_raw.assign(target=x5.target, treatment_flg=x5.treatment)

# Часть 3. Сборка матрицы признаков: clients + агрегаты покупок + целевые столбцы.
clients = x5_clients.copy()
clients['first_issue_date'] = pd.to_datetime(clients['first_issue_date'])
clients['first_redeem_date'] = pd.to_datetime(clients['first_redeem_date'])
clients['has_redeemed'] = clients['first_redeem_date'].notna().astype(int)
clients['tenure_days'] = (clients['first_redeem_date'] - clients['first_issue_date']).dt.days.fillna(0)

x5_df = x5_train_raw.merge(clients.drop(columns=['first_issue_date', 'first_redeem_date']), on='client_id', how='left')
x5_df = x5_df.merge(agg, on='client_id', how='left')
print("итоговая таблица:", x5_df.shape)
x5_df.head()
```

```text
итоговая таблица: (200039, 17)
```

```text
    client_id  target  treatment_flg  age gender  has_redeemed  tenure_days  \
0  000012768d       1              0   45      U             1        152.0   
1  000036f903       1              1   72      F             1         12.0   
2  00010925a5       1              1   83      U             1         51.0   
3  0001f552b0       1              1   33      F             1        423.0   
4  00020e7b18       1              1   73      U             1         44.0   

   n_transactions  n_lines  n_products  n_stores  total_qty  points_received  \
0               4       52          46         3       54.0            392.7   
1              32      162          96         5      169.0            348.3   
2              18       78          58         2       79.0            163.0   
3              15       86          79         4      106.0            552.2   
4              18      272         175         4      394.0           6088.0   

   points_spent  avg_txn_sum  recency_days  active_span_days  
0           0.0   700.750000             4               103  
1           0.0   306.406250             1               108  
2         -85.0   326.833333            10               102  
3           0.0   410.345333             2               112  
4       -2674.0  1434.422778             3               112
```


## Ячейка 60

```python
# Часть 4. Разбиение и обучение uplift-моделей (схема как на Lenta, страты по паре treatment/target).
x5_feature_cols = [c for c in x5_df.columns if c not in ('client_id', 'treatment_flg', 'target')]
X5 = x5_df[x5_feature_cols]
y5 = x5_df['target']
t5 = x5_df['treatment_flg']

X5_train, X5_val, y5_train, y5_val, t5_train, t5_val = train_test_split(
    X5, y5, t5, stratify=pd.concat([t5, y5], axis=1), test_size=0.2, random_state=42)
print("train:", X5_train.shape, "| val:", X5_val.shape)

def make_catboost_x5():
    return CatBoostClassifier(verbose=False, cat_features=['gender'], random_state=42, thread_count=-1)

x5_variants = {}

ct_x5_model = ClassTransformation(estimator=make_catboost_x5())
t0 = time.time()
ct_x5_model.fit(X5_train, y5_train, treatment=t5_train)
x5_variants["ClassTransformation + CatBoost"] = ct_x5_model.predict(X5_val)
print("X5 CT+CatBoost готов за", round(time.time() - t0, 1), "с")

two_x5_model = TwoModels(estimator_trmnt=make_catboost_x5(), estimator_ctrl=make_catboost_x5())
t0 = time.time()
two_x5_model.fit(X5_train, y5_train, treatment=t5_train)
x5_variants["TwoModels + CatBoost"] = two_x5_model.predict(X5_val)
print("X5 TwoModels+CatBoost готовы за", round(time.time() - t0, 1), "с")

rows = []
for name, pred in x5_variants.items():
    m = uplift_metrics(y5_val, pred, t5_val)
    m["model"] = name
    rows.append(m)
x5_comparison = pd.DataFrame(rows).set_index("model")[
    ["uplift@10", "weighted_avg_uplift", "qini_auc", "uplift_auc"]]
print(x5_comparison.round(4).to_string())
```

```text
train: (160031, 14) | val: (40008, 14)
```

```text
X5 CT+CatBoost готов за 27.0 с
```

```text
X5 TwoModels+CatBoost готовы за 31.5 с
                                uplift@10  weighted_avg_uplift  qini_auc  uplift_auc
model                                                                               
ClassTransformation + CatBoost     0.0731               0.0335    0.0077      0.0117
TwoModels + CatBoost               0.0531               0.0328    0.0058      0.0089
```


## Ячейка 61

### Выводы по X5

Решение построено так. Из `uplift_train` взяты treatment и target по 200 039 клиентам. К ним присоединены признаки из таблицы clients (возраст, пол, факт погашения баллов, срок от выдачи карты до первого погашения) и агрегаты по истории покупок из purchases: 45 786 568 строк товаров за период с 21 ноября 2018 года по 18 марта 2019 года, агрегированы по 400 162 клиентам из таблицы clients и слиты на обучаемых клиентов. Итоговая матрица содержит 14 признаков на клиента (плюс служебные поля), разбиение стратифицировано по паре treatment и target в пропорции 80/20, обучающих строк 160 031, валидационных 40 008. Наблюдаемые доли отклика в исходных данных: контроль 0,6033, воздействие 0,6365, средний эффект по всем клиентам около +0,033, что совпадает со средневзвешенным uplift на валидации ниже.

Результаты на валидации X5:

| Модель | uplift@10 | weighted avg uplift | qini auc | uplift auc |
|---|---|---|---|---|
| ClassTransformation + CatBoost | 0,0731 | 0,0335 | 0,0077 | 0,0117 |
| TwoModels + CatBoost | 0,0531 | 0,0328 | 0,0058 | 0,0089 |

ClassTransformation выигрывает у TwoModels по трём метрикам из четырёх, заметнее всего по uplift@10 (0,0731 против 0,0531): верхние десять процентов клиентов по её скору дают прирост отклика примерно на 2 п.п. больше. Средневзвешенный uplift у обеих моделей практически одинаков (0,0335 и 0,0328) и близок к сырой разнице долей отклика между группами, то есть обе модели в среднем по выборке эффект не теряют, различие именно в сортировке клиентов. Это согласуется с результатом на Lenta, где ClassTransformation также обошла TwoModels и SoloModel, хотя абсолютные значения метрик на X5 заметно ниже, что ожидаемо при другом механизме отклика и высокой базовой доле target (0,62 против 0,11 на Lenta).

Ограничения решения: признаки активности и давности построены относительно глобального максимума даты покупок, а не относительно даты коммуникации, которой в публичной выгрузке нет; клиенты без истории покупок получают пропуски в агрегатах, которые CatBoost обрабатывает сам; сравнивались только две uplift-модели и один базовый классификатор, подбор гиперпараметров не проводился.

## Ячейка 62

#Задание:

1. Разберите пример.
2. Объясните, почему именно таким образом происходит разбиение на обучающую и тестовую выборки.
3. Объясните метрики при uplift-моделировании и почему не подходят стандартные метрики оценки качества модели
4. Попробуйте использовать вместо классификатора CatBoostClassifier другой.
5. Используйте 2-3 разных модели для uplift (в примере рассмотрен только ClassTransformation)
6. Сравните метрики для различных вариаций в пп. 4-5
7. Решите задачу uplift для набора данных https://ods.ai/competitions/x5-retailhero-uplift-modeling/data

## Ячейка 63

