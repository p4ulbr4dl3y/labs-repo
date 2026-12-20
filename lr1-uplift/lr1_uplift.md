# Лабораторная работа №1
#Uplift modeling




```python
# Локальный запуск в отдельном venv (Python 3.12, macOS).
# Пакеты уже установлены: pandas, scikit-learn, scikit-uplift, catboost, dill, matplotlib.
import sys
print(sys.version)
```

    3.12.13 (main, Apr 14 2026, 14:33:40) [Clang 22.1.3 ]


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


```python
# В оригинале здесь монтировался Google Drive. Локально данные лежат рядом,
# пути задаются в следующих ячейках относительно домашней директории.
from pathlib import Path

LAB_DIR = Path.home() / "lr1-local"
DATA_DIR = LAB_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR
```




    PosixPath('/Users/yegor/lr1-local/data')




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

    /Users/yegor/lr1-local/data/lenta.csv 573 MB



```python
path = str(DATA_DIR / "lenta.csv")
```


```python
import pandas as pd

data = pd.read_csv(path)
```


```python
data.head()
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>CardHolder</th>
      <th>age</th>
      <th>cheque_count_12m_g20</th>
      <th>cheque_count_12m_g21</th>
      <th>cheque_count_12m_g25</th>
      <th>cheque_count_12m_g32</th>
      <th>cheque_count_12m_g33</th>
      <th>cheque_count_12m_g38</th>
      <th>cheque_count_12m_g39</th>
      <th>cheque_count_12m_g41</th>
      <th>...</th>
      <th>sale_sum_6m_g24</th>
      <th>sale_sum_6m_g25</th>
      <th>sale_sum_6m_g26</th>
      <th>sale_sum_6m_g32</th>
      <th>sale_sum_6m_g33</th>
      <th>sale_sum_6m_g44</th>
      <th>sale_sum_6m_g54</th>
      <th>stdev_days_between_visits_15d</th>
      <th>stdev_discount_depth_15d</th>
      <th>stdev_discount_depth_1m</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>16095858</td>
      <td>47.0</td>
      <td>3.0</td>
      <td>22.0</td>
      <td>19.0</td>
      <td>3.0</td>
      <td>28.0</td>
      <td>8.0</td>
      <td>7.0</td>
      <td>6.0</td>
      <td>...</td>
      <td>3141.25</td>
      <td>356.67</td>
      <td>237.25</td>
      <td>283.84</td>
      <td>3648.23</td>
      <td>1195.37</td>
      <td>535.42</td>
      <td>1.7078</td>
      <td>0.2798</td>
      <td>0.3008</td>
    </tr>
    <tr>
      <th>1</th>
      <td>15906620</td>
      <td>57.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>2.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>...</td>
      <td>113.39</td>
      <td>62.69</td>
      <td>58.71</td>
      <td>87.01</td>
      <td>179.83</td>
      <td>0.00</td>
      <td>122.98</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>16495466</td>
      <td>38.0</td>
      <td>7.0</td>
      <td>0.0</td>
      <td>15.0</td>
      <td>4.0</td>
      <td>9.0</td>
      <td>5.0</td>
      <td>9.0</td>
      <td>14.0</td>
      <td>...</td>
      <td>1239.19</td>
      <td>533.46</td>
      <td>83.37</td>
      <td>593.13</td>
      <td>1217.43</td>
      <td>1336.83</td>
      <td>3709.82</td>
      <td>0.0000</td>
      <td>NaN</td>
      <td>0.0803</td>
    </tr>
    <tr>
      <th>3</th>
      <td>16570217</td>
      <td>65.0</td>
      <td>6.0</td>
      <td>3.0</td>
      <td>25.0</td>
      <td>2.0</td>
      <td>10.0</td>
      <td>14.0</td>
      <td>11.0</td>
      <td>8.0</td>
      <td>...</td>
      <td>139.68</td>
      <td>1849.91</td>
      <td>360.40</td>
      <td>175.73</td>
      <td>496.73</td>
      <td>172.58</td>
      <td>1246.21</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>16346871</td>
      <td>61.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>2.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>3.0</td>
      <td>...</td>
      <td>226.98</td>
      <td>168.05</td>
      <td>461.37</td>
      <td>0.00</td>
      <td>237.93</td>
      <td>225.51</td>
      <td>995.27</td>
      <td>1.4142</td>
      <td>0.3495</td>
      <td>0.3495</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 196 columns</p>
</div>




```python
print(f"Dataset features shape: {data.shape}")

```

    Dataset features shape: (687029, 196)



```python
data.columns.values.tolist ()
```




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



Описание датасета моно найти по ссылке https://www.uplift-modeling.com/en/latest/api/datasets/fetch_lenta.html

#  EDA


```python
pd.concat([data.head(), data.tail()])  # в оригинале было data.head().append(...), append удалён в pandas 2.x
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>CardHolder</th>
      <th>age</th>
      <th>cheque_count_12m_g20</th>
      <th>cheque_count_12m_g21</th>
      <th>cheque_count_12m_g25</th>
      <th>cheque_count_12m_g32</th>
      <th>cheque_count_12m_g33</th>
      <th>cheque_count_12m_g38</th>
      <th>cheque_count_12m_g39</th>
      <th>cheque_count_12m_g41</th>
      <th>...</th>
      <th>sale_sum_6m_g24</th>
      <th>sale_sum_6m_g25</th>
      <th>sale_sum_6m_g26</th>
      <th>sale_sum_6m_g32</th>
      <th>sale_sum_6m_g33</th>
      <th>sale_sum_6m_g44</th>
      <th>sale_sum_6m_g54</th>
      <th>stdev_days_between_visits_15d</th>
      <th>stdev_discount_depth_15d</th>
      <th>stdev_discount_depth_1m</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>16095858</td>
      <td>47.0</td>
      <td>3.0</td>
      <td>22.0</td>
      <td>19.0</td>
      <td>3.0</td>
      <td>28.0</td>
      <td>8.0</td>
      <td>7.0</td>
      <td>6.0</td>
      <td>...</td>
      <td>3141.25</td>
      <td>356.67</td>
      <td>237.25</td>
      <td>283.84</td>
      <td>3648.23</td>
      <td>1195.37</td>
      <td>535.42</td>
      <td>1.7078</td>
      <td>0.2798</td>
      <td>0.3008</td>
    </tr>
    <tr>
      <th>1</th>
      <td>15906620</td>
      <td>57.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>2.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>...</td>
      <td>113.39</td>
      <td>62.69</td>
      <td>58.71</td>
      <td>87.01</td>
      <td>179.83</td>
      <td>0.00</td>
      <td>122.98</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>2</th>
      <td>16495466</td>
      <td>38.0</td>
      <td>7.0</td>
      <td>0.0</td>
      <td>15.0</td>
      <td>4.0</td>
      <td>9.0</td>
      <td>5.0</td>
      <td>9.0</td>
      <td>14.0</td>
      <td>...</td>
      <td>1239.19</td>
      <td>533.46</td>
      <td>83.37</td>
      <td>593.13</td>
      <td>1217.43</td>
      <td>1336.83</td>
      <td>3709.82</td>
      <td>0.0000</td>
      <td>NaN</td>
      <td>0.0803</td>
    </tr>
    <tr>
      <th>3</th>
      <td>16570217</td>
      <td>65.0</td>
      <td>6.0</td>
      <td>3.0</td>
      <td>25.0</td>
      <td>2.0</td>
      <td>10.0</td>
      <td>14.0</td>
      <td>11.0</td>
      <td>8.0</td>
      <td>...</td>
      <td>139.68</td>
      <td>1849.91</td>
      <td>360.40</td>
      <td>175.73</td>
      <td>496.73</td>
      <td>172.58</td>
      <td>1246.21</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>4</th>
      <td>16346871</td>
      <td>61.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>2.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>3.0</td>
      <td>...</td>
      <td>226.98</td>
      <td>168.05</td>
      <td>461.37</td>
      <td>0.00</td>
      <td>237.93</td>
      <td>225.51</td>
      <td>995.27</td>
      <td>1.4142</td>
      <td>0.3495</td>
      <td>0.3495</td>
    </tr>
    <tr>
      <th>687024</th>
      <td>15705403</td>
      <td>35.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>4.0</td>
      <td>0.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>...</td>
      <td>550.09</td>
      <td>669.33</td>
      <td>111.87</td>
      <td>0.00</td>
      <td>330.96</td>
      <td>1173.84</td>
      <td>119.99</td>
      <td>2.6458</td>
      <td>0.3646</td>
      <td>0.3282</td>
    </tr>
    <tr>
      <th>687025</th>
      <td>16586008</td>
      <td>33.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>...</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>28.01</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
    <tr>
      <th>687026</th>
      <td>15693616</td>
      <td>36.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>3.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>...</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>449.01</td>
      <td>0.00</td>
      <td>0.0000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>687027</th>
      <td>15915514</td>
      <td>37.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>...</td>
      <td>0.00</td>
      <td>46.72</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.0000</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>687028</th>
      <td>15817354</td>
      <td>40.0</td>
      <td>0.0</td>
      <td>1.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>2.0</td>
      <td>0.0</td>
      <td>0.0</td>
      <td>2.0</td>
      <td>...</td>
      <td>290.01</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>0.00</td>
      <td>228.47</td>
      <td>752.32</td>
      <td>596.86</td>
      <td>0.0000</td>
      <td>0.0000</td>
      <td>0.0000</td>
    </tr>
  </tbody>
</table>
<p>10 rows × 196 columns</p>
</div>



###  target share for `treatment / control`


```python
pd.crosstab(data['group'], data['response_att'], normalize='index')
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>response_att</th>
      <th>0</th>
      <th>1</th>
    </tr>
    <tr>
      <th>group</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>control</th>
      <td>0.897421</td>
      <td>0.102579</td>
    </tr>
    <tr>
      <th>test</th>
      <td>0.889874</td>
      <td>0.110126</td>
    </tr>
  </tbody>
</table>
</div>




```python
treatment = data['group']
target = data['response_att']
data_X=data.drop(['group','response_att'] , axis=1)
```


```python
data_X.columns.values.tolist ()
```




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


```python
# fill NaNs in the categorical feature `gender`
# for CatBoostClassifier
data_X['gender'] = data_X['gender'].fillna(value='Не определен')

print(data_X['gender'].value_counts(dropna=False))
```

    gender
    Ж               433448
    М               243910
    Не определен      9671
    Name: count, dtype: int64


###  train test split

- stratify by two columns: treatment and target.

`Intuition:` In a binary classification problem definition we stratify train set by splitting target `0/1` column. In uplift modeling we have two columns instead of one.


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

    Train shape: (480920, 194)
    Validation shape: (206109, 194)


#  Class Transformation uplift model

`Class transformation` method is described <a href="https://www.uplift-modeling.com/en/latest/user_guide/models/revert_label.html"> here</a>  

Class transormation method `may` be used in case of treatment unbalanced data. In this case one will get not an uplift score but some *ranking* score still useful for ranking objects.


```python
from sklift.models import ClassTransformation
from catboost import CatBoostClassifier

estimator = CatBoostClassifier(verbose=100,
                               cat_features=['gender'],
                               random_state=42,
                               thread_count=-1)  # локально все ядра, в оригинале 1 поток для Colab

ct_model = ClassTransformation(estimator=estimator)
```


```python
ct_model.fit(
    X=X_train,
    y=y_train,
    treatment=trmnt_train
)
```

    Learning rate set to 0.143939


    0:	learn: 0.6684633	total: 204ms	remaining: 3m 23s


    100:	learn: 0.5948291	total: 12.3s	remaining: 1m 49s


    200:	learn: 0.5906518	total: 24.3s	remaining: 1m 36s


    300:	learn: 0.5869676	total: 36.4s	remaining: 1m 24s


    400:	learn: 0.5835188	total: 48.8s	remaining: 1m 12s


    500:	learn: 0.5801790	total: 1m 1s	remaining: 1m


    600:	learn: 0.5769145	total: 1m 13s	remaining: 48.7s


    700:	learn: 0.5737637	total: 1m 25s	remaining: 36.6s


    800:	learn: 0.5707179	total: 1m 38s	remaining: 24.5s


    900:	learn: 0.5676095	total: 1m 51s	remaining: 12.2s


    999:	learn: 0.5647562	total: 2m 3s	remaining: 0us





<style>#sk-container-id-1 {
  /* Definition of color scheme common for light and dark mode */
  --sklearn-color-text: black;
  --sklearn-color-line: gray;
  /* Definition of color scheme for unfitted estimators */
  --sklearn-color-unfitted-level-0: #fff5e6;
  --sklearn-color-unfitted-level-1: #f6e4d2;
  --sklearn-color-unfitted-level-2: #ffe0b3;
  --sklearn-color-unfitted-level-3: chocolate;
  /* Definition of color scheme for fitted estimators */
  --sklearn-color-fitted-level-0: #f0f8ff;
  --sklearn-color-fitted-level-1: #d4ebff;
  --sklearn-color-fitted-level-2: #b3dbfd;
  --sklearn-color-fitted-level-3: cornflowerblue;

  /* Specific color for light theme */
  --sklearn-color-text-on-default-background: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, black)));
  --sklearn-color-background: var(--sg-background-color, var(--theme-background, var(--jp-layout-color0, white)));
  --sklearn-color-border-box: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, black)));
  --sklearn-color-icon: #696969;

  @media (prefers-color-scheme: dark) {
    /* Redefinition of color scheme for dark theme */
    --sklearn-color-text-on-default-background: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, white)));
    --sklearn-color-background: var(--sg-background-color, var(--theme-background, var(--jp-layout-color0, #111)));
    --sklearn-color-border-box: var(--sg-text-color, var(--theme-code-foreground, var(--jp-content-font-color1, white)));
    --sklearn-color-icon: #878787;
  }
}

#sk-container-id-1 {
  color: var(--sklearn-color-text);
}

#sk-container-id-1 pre {
  padding: 0;
}

#sk-container-id-1 input.sk-hidden--visually {
  border: 0;
  clip: rect(1px 1px 1px 1px);
  clip: rect(1px, 1px, 1px, 1px);
  height: 1px;
  margin: -1px;
  overflow: hidden;
  padding: 0;
  position: absolute;
  width: 1px;
}

#sk-container-id-1 div.sk-dashed-wrapped {
  border: 1px dashed var(--sklearn-color-line);
  margin: 0 0.4em 0.5em 0.4em;
  box-sizing: border-box;
  padding-bottom: 0.4em;
  background-color: var(--sklearn-color-background);
}

#sk-container-id-1 div.sk-container {
  /* jupyter's `normalize.less` sets `[hidden] { display: none; }`
     but bootstrap.min.css set `[hidden] { display: none !important; }`
     so we also need the `!important` here to be able to override the
     default hidden behavior on the sphinx rendered scikit-learn.org.
     See: https://github.com/scikit-learn/scikit-learn/issues/21755 */
  display: inline-block !important;
  position: relative;
}

#sk-container-id-1 div.sk-text-repr-fallback {
  display: none;
}

div.sk-parallel-item,
div.sk-serial,
div.sk-item {
  /* draw centered vertical line to link estimators */
  background-image: linear-gradient(var(--sklearn-color-text-on-default-background), var(--sklearn-color-text-on-default-background));
  background-size: 2px 100%;
  background-repeat: no-repeat;
  background-position: center center;
}

/* Parallel-specific style estimator block */

#sk-container-id-1 div.sk-parallel-item::after {
  content: "";
  width: 100%;
  border-bottom: 2px solid var(--sklearn-color-text-on-default-background);
  flex-grow: 1;
}

#sk-container-id-1 div.sk-parallel {
  display: flex;
  align-items: stretch;
  justify-content: center;
  background-color: var(--sklearn-color-background);
  position: relative;
}

#sk-container-id-1 div.sk-parallel-item {
  display: flex;
  flex-direction: column;
}

#sk-container-id-1 div.sk-parallel-item:first-child::after {
  align-self: flex-end;
  width: 50%;
}

#sk-container-id-1 div.sk-parallel-item:last-child::after {
  align-self: flex-start;
  width: 50%;
}

#sk-container-id-1 div.sk-parallel-item:only-child::after {
  width: 0;
}

/* Serial-specific style estimator block */

#sk-container-id-1 div.sk-serial {
  display: flex;
  flex-direction: column;
  align-items: center;
  background-color: var(--sklearn-color-background);
  padding-right: 1em;
  padding-left: 1em;
}


/* Toggleable style: style used for estimator/Pipeline/ColumnTransformer box that is
clickable and can be expanded/collapsed.
- Pipeline and ColumnTransformer use this feature and define the default style
- Estimators will overwrite some part of the style using the `sk-estimator` class
*/

/* Pipeline and ColumnTransformer style (default) */

#sk-container-id-1 div.sk-toggleable {
  /* Default theme specific background. It is overwritten whether we have a
  specific estimator or a Pipeline/ColumnTransformer */
  background-color: var(--sklearn-color-background);
}

/* Toggleable label */
#sk-container-id-1 label.sk-toggleable__label {
  cursor: pointer;
  display: block;
  width: 100%;
  margin-bottom: 0;
  padding: 0.5em;
  box-sizing: border-box;
  text-align: center;
}

#sk-container-id-1 label.sk-toggleable__label-arrow:before {
  /* Arrow on the left of the label */
  content: "▸";
  float: left;
  margin-right: 0.25em;
  color: var(--sklearn-color-icon);
}

#sk-container-id-1 label.sk-toggleable__label-arrow:hover:before {
  color: var(--sklearn-color-text);
}

/* Toggleable content - dropdown */

#sk-container-id-1 div.sk-toggleable__content {
  max-height: 0;
  max-width: 0;
  overflow: hidden;
  text-align: left;
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-0);
}

#sk-container-id-1 div.sk-toggleable__content.fitted {
  /* fitted */
  background-color: var(--sklearn-color-fitted-level-0);
}

#sk-container-id-1 div.sk-toggleable__content pre {
  margin: 0.2em;
  border-radius: 0.25em;
  color: var(--sklearn-color-text);
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-0);
}

#sk-container-id-1 div.sk-toggleable__content.fitted pre {
  /* unfitted */
  background-color: var(--sklearn-color-fitted-level-0);
}

#sk-container-id-1 input.sk-toggleable__control:checked~div.sk-toggleable__content {
  /* Expand drop-down */
  max-height: 200px;
  max-width: 100%;
  overflow: auto;
}

#sk-container-id-1 input.sk-toggleable__control:checked~label.sk-toggleable__label-arrow:before {
  content: "▾";
}

/* Pipeline/ColumnTransformer-specific style */

#sk-container-id-1 div.sk-label input.sk-toggleable__control:checked~label.sk-toggleable__label {
  color: var(--sklearn-color-text);
  background-color: var(--sklearn-color-unfitted-level-2);
}

#sk-container-id-1 div.sk-label.fitted input.sk-toggleable__control:checked~label.sk-toggleable__label {
  background-color: var(--sklearn-color-fitted-level-2);
}

/* Estimator-specific style */

/* Colorize estimator box */
#sk-container-id-1 div.sk-estimator input.sk-toggleable__control:checked~label.sk-toggleable__label {
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-2);
}

#sk-container-id-1 div.sk-estimator.fitted input.sk-toggleable__control:checked~label.sk-toggleable__label {
  /* fitted */
  background-color: var(--sklearn-color-fitted-level-2);
}

#sk-container-id-1 div.sk-label label.sk-toggleable__label,
#sk-container-id-1 div.sk-label label {
  /* The background is the default theme color */
  color: var(--sklearn-color-text-on-default-background);
}

/* On hover, darken the color of the background */
#sk-container-id-1 div.sk-label:hover label.sk-toggleable__label {
  color: var(--sklearn-color-text);
  background-color: var(--sklearn-color-unfitted-level-2);
}

/* Label box, darken color on hover, fitted */
#sk-container-id-1 div.sk-label.fitted:hover label.sk-toggleable__label.fitted {
  color: var(--sklearn-color-text);
  background-color: var(--sklearn-color-fitted-level-2);
}

/* Estimator label */

#sk-container-id-1 div.sk-label label {
  font-family: monospace;
  font-weight: bold;
  display: inline-block;
  line-height: 1.2em;
}

#sk-container-id-1 div.sk-label-container {
  text-align: center;
}

/* Estimator-specific */
#sk-container-id-1 div.sk-estimator {
  font-family: monospace;
  border: 1px dotted var(--sklearn-color-border-box);
  border-radius: 0.25em;
  box-sizing: border-box;
  margin-bottom: 0.5em;
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-0);
}

#sk-container-id-1 div.sk-estimator.fitted {
  /* fitted */
  background-color: var(--sklearn-color-fitted-level-0);
}

/* on hover */
#sk-container-id-1 div.sk-estimator:hover {
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-2);
}

#sk-container-id-1 div.sk-estimator.fitted:hover {
  /* fitted */
  background-color: var(--sklearn-color-fitted-level-2);
}

/* Specification for estimator info (e.g. "i" and "?") */

/* Common style for "i" and "?" */

.sk-estimator-doc-link,
a:link.sk-estimator-doc-link,
a:visited.sk-estimator-doc-link {
  float: right;
  font-size: smaller;
  line-height: 1em;
  font-family: monospace;
  background-color: var(--sklearn-color-background);
  border-radius: 1em;
  height: 1em;
  width: 1em;
  text-decoration: none !important;
  margin-left: 1ex;
  /* unfitted */
  border: var(--sklearn-color-unfitted-level-1) 1pt solid;
  color: var(--sklearn-color-unfitted-level-1);
}

.sk-estimator-doc-link.fitted,
a:link.sk-estimator-doc-link.fitted,
a:visited.sk-estimator-doc-link.fitted {
  /* fitted */
  border: var(--sklearn-color-fitted-level-1) 1pt solid;
  color: var(--sklearn-color-fitted-level-1);
}

/* On hover */
div.sk-estimator:hover .sk-estimator-doc-link:hover,
.sk-estimator-doc-link:hover,
div.sk-label-container:hover .sk-estimator-doc-link:hover,
.sk-estimator-doc-link:hover {
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-3);
  color: var(--sklearn-color-background);
  text-decoration: none;
}

div.sk-estimator.fitted:hover .sk-estimator-doc-link.fitted:hover,
.sk-estimator-doc-link.fitted:hover,
div.sk-label-container:hover .sk-estimator-doc-link.fitted:hover,
.sk-estimator-doc-link.fitted:hover {
  /* fitted */
  background-color: var(--sklearn-color-fitted-level-3);
  color: var(--sklearn-color-background);
  text-decoration: none;
}

/* Span, style for the box shown on hovering the info icon */
.sk-estimator-doc-link span {
  display: none;
  z-index: 9999;
  position: relative;
  font-weight: normal;
  right: .2ex;
  padding: .5ex;
  margin: .5ex;
  width: min-content;
  min-width: 20ex;
  max-width: 50ex;
  color: var(--sklearn-color-text);
  box-shadow: 2pt 2pt 4pt #999;
  /* unfitted */
  background: var(--sklearn-color-unfitted-level-0);
  border: .5pt solid var(--sklearn-color-unfitted-level-3);
}

.sk-estimator-doc-link.fitted span {
  /* fitted */
  background: var(--sklearn-color-fitted-level-0);
  border: var(--sklearn-color-fitted-level-3);
}

.sk-estimator-doc-link:hover span {
  display: block;
}

/* "?"-specific style due to the `<a>` HTML tag */

#sk-container-id-1 a.estimator_doc_link {
  float: right;
  font-size: 1rem;
  line-height: 1em;
  font-family: monospace;
  background-color: var(--sklearn-color-background);
  border-radius: 1rem;
  height: 1rem;
  width: 1rem;
  text-decoration: none;
  /* unfitted */
  color: var(--sklearn-color-unfitted-level-1);
  border: var(--sklearn-color-unfitted-level-1) 1pt solid;
}

#sk-container-id-1 a.estimator_doc_link.fitted {
  /* fitted */
  border: var(--sklearn-color-fitted-level-1) 1pt solid;
  color: var(--sklearn-color-fitted-level-1);
}

/* On hover */
#sk-container-id-1 a.estimator_doc_link:hover {
  /* unfitted */
  background-color: var(--sklearn-color-unfitted-level-3);
  color: var(--sklearn-color-background);
  text-decoration: none;
}

#sk-container-id-1 a.estimator_doc_link.fitted:hover {
  /* fitted */
  background-color: var(--sklearn-color-fitted-level-3);
}
</style><div id="sk-container-id-1" class="sk-top-container"><div class="sk-text-repr-fallback"><pre>ClassTransformation(estimator=CatBoostClassifier(cat_features=[&#x27;gender&#x27;], random_state=42, verbose=100))</pre><b>In a Jupyter environment, please rerun this cell to show the HTML representation or trust the notebook. <br />On GitHub, the HTML representation is unable to render, please try loading this page with nbviewer.org.</b></div><div class="sk-container" hidden><div class="sk-item sk-dashed-wrapped"><div class="sk-label-container"><div class="sk-label fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually" id="sk-estimator-id-1" type="checkbox" ><label for="sk-estimator-id-1" class="sk-toggleable__label fitted sk-toggleable__label-arrow fitted">&nbsp;ClassTransformation<span class="sk-estimator-doc-link fitted">i<span>Fitted</span></span></label><div class="sk-toggleable__content fitted"><pre>ClassTransformation(estimator=CatBoostClassifier(cat_features=[&#x27;gender&#x27;], random_state=42, verbose=100))</pre></div> </div></div><div class="sk-parallel"><div class="sk-parallel-item"><div class="sk-item"><div class="sk-label-container"><div class="sk-label fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually" id="sk-estimator-id-2" type="checkbox" ><label for="sk-estimator-id-2" class="sk-toggleable__label fitted sk-toggleable__label-arrow fitted">estimator: CatBoostClassifier</label><div class="sk-toggleable__content fitted"><pre>CatBoostClassifier(cat_features=[&#x27;gender&#x27;], random_state=42, verbose=100)</pre></div> </div></div><div class="sk-serial"><div class="sk-item"><div class="sk-estimator fitted sk-toggleable"><input class="sk-toggleable__control sk-hidden--visually" id="sk-estimator-id-3" type="checkbox" ><label for="sk-estimator-id-3" class="sk-toggleable__label fitted sk-toggleable__label-arrow fitted">CatBoostClassifier</label><div class="sk-toggleable__content fitted"><pre>CatBoostClassifier(cat_features=[&#x27;gender&#x27;], random_state=42, verbose=100)</pre></div> </div></div></div></div></div></div></div></div></div>



### Save model


```python
import dill

with open("model.dill", 'wb') as f:
    dill.dump(ct_model, f)
```

### Uplift prediction


```python
uplift_ct = ct_model.predict(X_val)
```

#  Uplift metrics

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

    uplift@10%: 0.1471 (sort groups by uplift together)
    uplift@10%: 0.1534 (sort groups by uplift separately)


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


```python
from sklift.metrics import uplift_by_percentile

uplift_by_percentile(y_val, uplift_ct, trmnt_val,
                     strategy='overall',
                     total=True, std=True, bins=10)
```




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>n_treatment</th>
      <th>n_control</th>
      <th>response_rate_treatment</th>
      <th>response_rate_control</th>
      <th>uplift</th>
      <th>std_treatment</th>
      <th>std_control</th>
      <th>std_uplift</th>
    </tr>
    <tr>
      <th>percentile</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0-10</th>
      <td>12726</td>
      <td>7885</td>
      <td>0.362722</td>
      <td>0.215599</td>
      <td>0.147123</td>
      <td>0.004262</td>
      <td>0.004631</td>
      <td>0.006294</td>
    </tr>
    <tr>
      <th>10-20</th>
      <td>15485</td>
      <td>5126</td>
      <td>0.214078</td>
      <td>0.196059</td>
      <td>0.018019</td>
      <td>0.003296</td>
      <td>0.005545</td>
      <td>0.006451</td>
    </tr>
    <tr>
      <th>20-30</th>
      <td>15749</td>
      <td>4862</td>
      <td>0.152454</td>
      <td>0.130399</td>
      <td>0.022055</td>
      <td>0.002864</td>
      <td>0.004829</td>
      <td>0.005615</td>
    </tr>
    <tr>
      <th>30-40</th>
      <td>15729</td>
      <td>4882</td>
      <td>0.107127</td>
      <td>0.100369</td>
      <td>0.006758</td>
      <td>0.002466</td>
      <td>0.004301</td>
      <td>0.004957</td>
    </tr>
    <tr>
      <th>40-50</th>
      <td>15783</td>
      <td>4828</td>
      <td>0.084965</td>
      <td>0.077672</td>
      <td>0.007293</td>
      <td>0.002219</td>
      <td>0.003852</td>
      <td>0.004446</td>
    </tr>
    <tr>
      <th>50-60</th>
      <td>15760</td>
      <td>4851</td>
      <td>0.065292</td>
      <td>0.063286</td>
      <td>0.002006</td>
      <td>0.001968</td>
      <td>0.003496</td>
      <td>0.004012</td>
    </tr>
    <tr>
      <th>60-70</th>
      <td>15734</td>
      <td>4877</td>
      <td>0.051417</td>
      <td>0.046750</td>
      <td>0.004667</td>
      <td>0.001761</td>
      <td>0.003023</td>
      <td>0.003498</td>
    </tr>
    <tr>
      <th>70-80</th>
      <td>15803</td>
      <td>4808</td>
      <td>0.040815</td>
      <td>0.041805</td>
      <td>-0.000990</td>
      <td>0.001574</td>
      <td>0.002886</td>
      <td>0.003288</td>
    </tr>
    <tr>
      <th>80-90</th>
      <td>15919</td>
      <td>4692</td>
      <td>0.035869</td>
      <td>0.031756</td>
      <td>0.004113</td>
      <td>0.001474</td>
      <td>0.002560</td>
      <td>0.002954</td>
    </tr>
    <tr>
      <th>90-100</th>
      <td>16080</td>
      <td>4530</td>
      <td>0.039303</td>
      <td>0.039073</td>
      <td>0.000231</td>
      <td>0.001532</td>
      <td>0.002879</td>
      <td>0.003261</td>
    </tr>
    <tr>
      <th>total</th>
      <td>154768</td>
      <td>51341</td>
      <td>0.110126</td>
      <td>0.102569</td>
      <td>0.007557</td>
      <td>0.023417</td>
      <td>0.038002</td>
      <td>0.044776</td>
    </tr>
  </tbody>
</table>
</div>



##  `weighted average uplift `

- counts uplift on full data
- uses results from `uplift_by_percentile` table
- result depends on number of bins

### `weighted average uplift` = `sum of uplift by percentile weighted on the treatment group size`



```python
from sklift.metrics import weighted_average_uplift

uplift_full_data = weighted_average_uplift(y_val, uplift_ct, trmnt_val, bins=10)
print(f"average uplift on full data: {uplift_full_data:.4f}")
```

    average uplift on full data: 0.0186


##  `uplift_by_percentile` plot

- visualize results of `uplift_by_percentile` table

Two ways to plot:

- line plot `kind='line'`
- bar plot `kind='bar'`



```python
from sklift.viz import plot_uplift_by_percentile

# line plot
plot_uplift_by_percentile(y_val, uplift_ct, trmnt_val, strategy='overall', kind='line');
```


    
![png](lr1_uplift_files/lr1_uplift_36_0.png)
    



```python
# bar plot
plot_uplift_by_percentile(y_val, uplift_ct, trmnt_val, strategy='overall', kind='bar');
```


    
![png](lr1_uplift_files/lr1_uplift_37_0.png)
    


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


```python
from sklift.viz import plot_qini_curve

# with ideal Qini curve (red line)
# perfect=True
plot_qini_curve(y_val, uplift_ct, trmnt_val, perfect=True);
```


    
![png](lr1_uplift_files/lr1_uplift_39_0.png)
    



```python
# no ideal Qini curve
# only real Qini curve
# perfect=False
plot_qini_curve(y_val, uplift_ct, trmnt_val, perfect=False);
```


    
![png](lr1_uplift_files/lr1_uplift_40_0.png)
    



```python
from sklift.metrics import qini_auc_score

# AUQC = area under Qini curve = Qini coefficient
auqc = qini_auc_score(y_val, uplift_ct, trmnt_val)
print(f"Qini coefficient on full data: {auqc:.4f}")
```

    Qini coefficient on full data: 0.0703


##  `Uplift curve`

The Uplift curve plots incremental uplift.


   - `blue line` is a `real Uplift curve` based on data.
   - `red line` is an `ideal Uplift curve` based on data. Code: `perfect=True`
   - `grey line` is a `random Uplift curve` based on data.
    

##  `AUUQ` (`area under uplift curve`)

- `Area under uplift curve` = blue area between the real Uplift curve and the random Uplift curve
    - appears at the title of the Uplift curve plot
    - can be called as a separate function



```python
from sklift.viz import plot_uplift_curve

# with ideal curve
# perfect=True
plot_uplift_curve(y_val, uplift_ct, trmnt_val, perfect=True);
```


    
![png](lr1_uplift_files/lr1_uplift_43_0.png)
    



```python
# only real
# perfect=False
plot_uplift_curve(y_val, uplift_ct, trmnt_val, perfect=False);
```


    
![png](lr1_uplift_files/lr1_uplift_44_0.png)
    



```python
from sklift.metrics import uplift_auc_score

# AUUQ = area under uplift curve
auuc = uplift_auc_score(y_val, uplift_ct, trmnt_val)
print(f"Uplift auc score on full data: {auuc:.4f}")
```

    Uplift auc score on full data: 0.0428


## Выполнение задания

Дальше идут ответы на пункты задания и дополнительные эксперименты. Пример выше уже исполнен локально на всём наборе Lenta (687 029 клиентов, 196 колонок до разделения на признаки и служебные поля).

Разбор примера по шагам (пункт 1). Загружается таблица Lenta: `group` (test/control), `response_att` (бинарный отклик), `CardHolder` (id клиента), демография и сотни поведенческих агрегатов по истории покупок. Группа перекодируется в бинарный treatment: test = 1, control = 0. Выборка делится на train/val стратифицированно по паре treatment и target (подробно пункт 2 ниже). Базовая модель примера это ClassTransformation поверх CatBoostClassifier с категориальным признаком gender (пропуски заполнены строкой «Не определен»). ClassTransformation превращает задачу uplift в задачу бинарной классификации на преобразованной метке: из пары (treatment, response) собирается новая метка, модель предсказывает её вероятность, и предсказание монотонно связано с uplift, поэтому годится как ранжирующий скор. Дальше модель оценивается uplift-метриками на валидации (подробно пункт 3). Пропуски в поведенческих признаках сохраняются как есть, CatBoost их обрабатывает сам.


### Пункт 2. Почему разбиение стратифицировано по паре treatment и target

В обычной классификации стратифицируют по одному столбцу target, чтобы доли классов в train и val совпадали с общей долей. В uplift-задаче наблюдаемый отклик зависит сразу от двух вещей: пришёл ли эффект от воздействия и было ли воздействие вообще. Поэтому страта обязана быть парой (treatment, target), всего четыре страты. В данных Lenta их размеры: control и отклик 0: 153 582; control и отклик 1: 17 555; test и отклик 0: 459 079; test и отклик 1: 56 813. Самая маленькая страта (контроль с откликом) определяет точность всех uplift-оценок: метрики вида uplift@k это разности долей отклика между группами treatment и control внутри верхних процентилей по предсказанному uplift, и знаменатель у контрольной части заметно меньше.

Если делить случайно без стратификации, доля любой страты в валидации будет плавать от сида к сиду. Для больших страт это незаметно, а для маленькой контрольной страты с откликом относительное отклонение чувствительнее, и в каком-то сиде валидация может систематически недооценивать базовый отклик контроля. Тогда разница откликов treatment минус control, то есть сам измеряемый эффект, сдвинется не из-за модели, а из-за разбиения, и сравнения вариантов между собой потеряют смысл. Стратификация по паре (treatment, target) гарантирует, что в train и val доли всех четырёх страт равны общевыборочным с точностью до округления, группы treatment и control в валидации сравнимы по составу, а различия метрик между вариантами моделей можно относить на счёт моделей, а не на счёт случайного разбиения.


### Пункт 3. Uplift-метрики и почему стандартные метрики не подходят

Стандартные метрики классификации (accuracy, ROC AUC по отклику) измеряют, насколько хорошо модель предсказывает сам отклик y. В uplift-задаче объектом предсказания является не отклик, а инкрементальный эффект воздействия для конкретного клиента: разница между его откликом под воздействием и без него. Индивидуальный эффект ненаблюдаем в принципе (так называемая фундаментальная проблема причинного вывода: для одного клиента известна только одна из двух ситуаций). Поэтому оценивать uplift-модель по предсказанию отклика нельзя: модель может отлично предсказывать отклик, ранжируя наверх клиентов, которые купят и без акции, и при этом быть бесполезной для отбора адресатов воздействия. Хороший прогноз отклика и хороший прогноз инкрементального эффекта это разные цели, и первая часто даже вредит второй.

Поэтому качество uplift-модели меряют на сгруппированных данных валидации, где обе группы (treatment и control) наблюдаются. Клиентов сортируют по предсказанному uplift-score и смотрят, как ведут себя наблюдаемые отклики в группах внутри верхних процентилей. Основные метрики, использованные ниже:

- `uplift@k`: разница долей отклика treatment минус control среди первых k% клиентов по скору. Отвечает на практический вопрос: что даст воздействие именно на тех, кого мы выберем первыми.
- `uplift_by_percentile` и `weighted_average_uplift`: та же разница по децилям скора и её средневзвешенное по размеру treatment-группы значение по всей выборке.
- `Qini curve` и `qini_auc_score` (AUQC): кривая накопленного инкрементального отклика от доли обработанных клиентов и её площадь между реальной кривой и кривой случайного выбора, нормированная на идеальную кривую. Значение 0 соответствует случайному ранжированию, отрицательные значения означают ранжирование хуже случайного.
- `uplift_auc_score` (AUUQ): площадь под кривой uplift, аналогичная интерпретация: ноль это случайный отбор, больше нуля лучше.

Общее у этих метрик: все они оценивают именно сортировку по инкрементальному эффекту, а не само предсказание отклика, и все показывают ноль для модели, которая никому не назначает приоритет. Дополнительная оговорка для ClassTransformation: её выход это не вероятность отклика и не оценка эффекта в единицах отклика, а ранжирующий скор, поэтому сравнивать варианты корректно именно uplift-метриками выше, а не accuracy преобразованной задачи.


### Пункт 4. Замена классификатора в ClassTransformation

Ниже та же ClassTransformation обучается поверх RandomForest и HistGradientBoosting вместо CatBoost. CatBoost из примера нативно понимает категориальный gender и пропуски, sklearn-моделям матрица подаётся после one-hot кодирования gender и заполнения пропусков медианами train.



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

    one-hot матрица: (480920, 196) | пропусков в train до заполнения: 17946829


    CT+RandomForest обучен за 103.0 с


    CT+HistGradientBoosting обучен за 12.2 с


### Пункт 5. Другие uplift-модели

В примере только ClassTransformation. Ниже две классические альтернативы из scikit-uplift с тем же CatBoost: TwoModels (T-learner, две модели) и SoloModel (S-learner, одна модель с treatment как признаком).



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

    TwoModels+CatBoost обучены за 134.8 с


    SoloModel+CatBoost обучен за 139.7 с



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

                                                uplift@10  weighted_avg_uplift  qini_auc  uplift_auc
    model                                                                                           
    ClassTransformation + HistGradientBoosting     0.1613               0.0201    0.0750      0.0454
    ClassTransformation + CatBoost (пример)        0.1471               0.0186    0.0703      0.0428
    ClassTransformation + RandomForest             0.1523               0.0193    0.0688      0.0414
    SoloModel + CatBoost                           0.0155               0.0061    0.0139      0.0076
    TwoModels + CatBoost                           0.0095               0.0068    0.0083      0.0046



    
![png](lr1_uplift_files/lr1_uplift_53_1.png)
    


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


## Пункт 7. Задача uplift для X5 RetailHero (ods.ai)

Набор данных X5 RetailHero uplift-моделирования отдаётся в сыром виде тремя таблицами: `uplift_train` (client_id, treatment_flg, target по 200 039 клиентам), `clients` (общие сведения о клиентах) и `purchases` (история покупок до коммуникации, строки товаров внутри транзакций). Публичная копия лежит в релизе scikit-uplift-data на GitHub и загружается штатной функцией `fetch_x5()` из scikit-uplift, поэтому задача решается локально без доступа к ods.ai. Первичное скачивание файла purchases занимает порядка десяти минут.

Логика решения: целевые treatment и target берутся из uplift_train, к ним присоединяются признаки клиента из clients и агрегаты по истории покупок из purchases (число транзакций и товаров, израсходованные и полученные баллы, средний чек транзакции, давность последней покупки, число магазинов). Дальше та же схема, что на Lenta: стратифицированное по паре (treatment, target) разбиение 80/20 и uplift-модели, на Lenta выбранные для сравнения. Признаки строятся только по таблицам clients и purchases, то есть по информации, известной до коммуникации.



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

    /Users/yegor/lr1-local/.venv/lib/python3.12/site-packages/tqdm/auto.py:21: TqdmWarning: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
      from .autonotebook import tqdm as notebook_tqdm


    uplift_train: (200039, 1)
    clients: (400162, 5)
    purchases (строки товаров): (45786568, 13)
    target rate: 0.6199 | treatment rate: 0.4998





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th>target</th>
      <th>0</th>
      <th>1</th>
    </tr>
    <tr>
      <th>treatment_flg</th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.396720</td>
      <td>0.603280</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0.363489</td>
      <td>0.636511</td>
    </tr>
  </tbody>
</table>
</div>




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

    период истории покупок: 2018-11-21 21:02:33 -> 2019-03-18 23:40:03


    агрегаты по клиентам: (400162, 10)





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>n_transactions</th>
      <th>n_lines</th>
      <th>n_products</th>
      <th>n_stores</th>
      <th>total_qty</th>
      <th>points_received</th>
      <th>points_spent</th>
      <th>avg_txn_sum</th>
      <th>recency_days</th>
      <th>active_span_days</th>
    </tr>
    <tr>
      <th>client_id</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>000012768d</th>
      <td>4</td>
      <td>52</td>
      <td>46</td>
      <td>3</td>
      <td>54.0</td>
      <td>392.7</td>
      <td>0.0</td>
      <td>700.750000</td>
      <td>4</td>
      <td>103</td>
    </tr>
    <tr>
      <th>000036f903</th>
      <td>32</td>
      <td>162</td>
      <td>96</td>
      <td>5</td>
      <td>169.0</td>
      <td>348.3</td>
      <td>0.0</td>
      <td>306.406250</td>
      <td>1</td>
      <td>108</td>
    </tr>
    <tr>
      <th>000048b7a6</th>
      <td>8</td>
      <td>56</td>
      <td>44</td>
      <td>2</td>
      <td>91.0</td>
      <td>218.8</td>
      <td>0.0</td>
      <td>471.500000</td>
      <td>6</td>
      <td>86</td>
    </tr>
    <tr>
      <th>000073194a</th>
      <td>17</td>
      <td>82</td>
      <td>68</td>
      <td>1</td>
      <td>127.0</td>
      <td>518.8</td>
      <td>-576.0</td>
      <td>564.788235</td>
      <td>2</td>
      <td>110</td>
    </tr>
    <tr>
      <th>00007c7133</th>
      <td>11</td>
      <td>83</td>
      <td>64</td>
      <td>2</td>
      <td>83.0</td>
      <td>459.7</td>
      <td>-1680.0</td>
      <td>610.894545</td>
      <td>14</td>
      <td>100</td>
    </tr>
  </tbody>
</table>
</div>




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

    итоговая таблица: (200039, 17)





<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>client_id</th>
      <th>target</th>
      <th>treatment_flg</th>
      <th>age</th>
      <th>gender</th>
      <th>has_redeemed</th>
      <th>tenure_days</th>
      <th>n_transactions</th>
      <th>n_lines</th>
      <th>n_products</th>
      <th>n_stores</th>
      <th>total_qty</th>
      <th>points_received</th>
      <th>points_spent</th>
      <th>avg_txn_sum</th>
      <th>recency_days</th>
      <th>active_span_days</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>000012768d</td>
      <td>1</td>
      <td>0</td>
      <td>45</td>
      <td>U</td>
      <td>1</td>
      <td>152.0</td>
      <td>4</td>
      <td>52</td>
      <td>46</td>
      <td>3</td>
      <td>54.0</td>
      <td>392.7</td>
      <td>0.0</td>
      <td>700.750000</td>
      <td>4</td>
      <td>103</td>
    </tr>
    <tr>
      <th>1</th>
      <td>000036f903</td>
      <td>1</td>
      <td>1</td>
      <td>72</td>
      <td>F</td>
      <td>1</td>
      <td>12.0</td>
      <td>32</td>
      <td>162</td>
      <td>96</td>
      <td>5</td>
      <td>169.0</td>
      <td>348.3</td>
      <td>0.0</td>
      <td>306.406250</td>
      <td>1</td>
      <td>108</td>
    </tr>
    <tr>
      <th>2</th>
      <td>00010925a5</td>
      <td>1</td>
      <td>1</td>
      <td>83</td>
      <td>U</td>
      <td>1</td>
      <td>51.0</td>
      <td>18</td>
      <td>78</td>
      <td>58</td>
      <td>2</td>
      <td>79.0</td>
      <td>163.0</td>
      <td>-85.0</td>
      <td>326.833333</td>
      <td>10</td>
      <td>102</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0001f552b0</td>
      <td>1</td>
      <td>1</td>
      <td>33</td>
      <td>F</td>
      <td>1</td>
      <td>423.0</td>
      <td>15</td>
      <td>86</td>
      <td>79</td>
      <td>4</td>
      <td>106.0</td>
      <td>552.2</td>
      <td>0.0</td>
      <td>410.345333</td>
      <td>2</td>
      <td>112</td>
    </tr>
    <tr>
      <th>4</th>
      <td>00020e7b18</td>
      <td>1</td>
      <td>1</td>
      <td>73</td>
      <td>U</td>
      <td>1</td>
      <td>44.0</td>
      <td>18</td>
      <td>272</td>
      <td>175</td>
      <td>4</td>
      <td>394.0</td>
      <td>6088.0</td>
      <td>-2674.0</td>
      <td>1434.422778</td>
      <td>3</td>
      <td>112</td>
    </tr>
  </tbody>
</table>
</div>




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

    train: (160031, 14) | val: (40008, 14)


    X5 CT+CatBoost готов за 27.0 с


    X5 TwoModels+CatBoost готовы за 31.5 с
                                    uplift@10  weighted_avg_uplift  qini_auc  uplift_auc
    model                                                                               
    ClassTransformation + CatBoost     0.0731               0.0335    0.0077      0.0117
    TwoModels + CatBoost               0.0531               0.0328    0.0058      0.0089


### Выводы по X5

Решение построено так. Из `uplift_train` взяты treatment и target по 200 039 клиентам. К ним присоединены признаки из таблицы clients (возраст, пол, факт погашения баллов, срок от выдачи карты до первого погашения) и агрегаты по истории покупок из purchases: 45 786 568 строк товаров за период с 21 ноября 2018 года по 18 марта 2019 года, агрегированы по 400 162 клиентам из таблицы clients и слиты на обучаемых клиентов. Итоговая матрица содержит 14 признаков на клиента (плюс служебные поля), разбиение стратифицировано по паре treatment и target в пропорции 80/20, обучающих строк 160 031, валидационных 40 008. Наблюдаемые доли отклика в исходных данных: контроль 0,6033, воздействие 0,6365, средний эффект по всем клиентам около +0,033, что совпадает со средневзвешенным uplift на валидации ниже.

Результаты на валидации X5:

| Модель | uplift@10 | weighted avg uplift | qini auc | uplift auc |
|---|---|---|---|---|
| ClassTransformation + CatBoost | 0,0731 | 0,0335 | 0,0077 | 0,0117 |
| TwoModels + CatBoost | 0,0531 | 0,0328 | 0,0058 | 0,0089 |

ClassTransformation выигрывает у TwoModels по трём метрикам из четырёх, заметнее всего по uplift@10 (0,0731 против 0,0531): верхние десять процентов клиентов по её скору дают прирост отклика примерно на 2 п.п. больше. Средневзвешенный uplift у обеих моделей практически одинаков (0,0335 и 0,0328) и близок к сырой разнице долей отклика между группами, то есть обе модели в среднем по выборке эффект не теряют, различие именно в сортировке клиентов. Это согласуется с результатом на Lenta, где ClassTransformation также обошла TwoModels и SoloModel, хотя абсолютные значения метрик на X5 заметно ниже, что ожидаемо при другом механизме отклика и высокой базовой доле target (0,62 против 0,11 на Lenta).

Ограничения решения: признаки активности и давности построены относительно глобального максимума даты покупок, а не относительно даты коммуникации, которой в публичной выгрузке нет; клиенты без истории покупок получают пропуски в агрегатах, которые CatBoost обрабатывает сам; сравнивались только две uplift-модели и один базовый классификатор, подбор гиперпараметров не проводился.


#Задание:

1. Разберите пример.
2. Объясните, почему именно таким образом происходит разбиение на обучающую и тестовую выборки.
3. Объясните метрики при uplift-моделировании и почему не подходят стандартные метрики оценки качества модели
4. Попробуйте использовать вместо классификатора CatBoostClassifier другой.
5. Используйте 2-3 разных модели для uplift (в примере рассмотрен только ClassTransformation)
6. Сравните метрики для различных вариаций в пп. 4-5
7. Решите задачу uplift для набора данных https://ods.ai/competitions/x5-retailhero-uplift-modeling/data






```python

```
