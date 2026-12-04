import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from utils import REQUIRED, clean_input

st.set_page_config(page_title='Стоимость автомобилей', layout='wide')


@st.cache_resource
def load_artifact():
    with open('model.pickle', 'rb') as f:
        return pickle.load(f)


@st.cache_data
def load_train():
    return pd.read_csv('cars_train_clean.csv')


art = load_artifact()
train = load_train()
pipe = art['pipeline']

st.title('Предсказание стоимости автомобилей')
st.caption('Модель: Ridge-регрессия + стандартизация числовых и OneHot-кодирование категориальных признаков')

tab_eda, tab_pred, tab_w = st.tabs(['EDA', 'Предсказание', 'Веса модели'])

# ---------------- EDA ----------------
with tab_eda:
    st.subheader('Данные (train после очистки)')
    st.write(f'Объектов: {len(train)}, признаков: {train.shape[1]}')
    st.dataframe(train.head(20))

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots()
        sns.histplot(train['selling_price'], bins=50, ax=ax)
        ax.set_title('Распределение цены')
        st.pyplot(fig)
    with c2:
        fig, ax = plt.subplots()
        sns.histplot(np.log1p(train['selling_price']), bins=50, ax=ax)
        ax.set_title('Распределение log(1 + цена)')
        st.pyplot(fig)

    c3, c4 = st.columns(2)
    with c3:
        num = ['year', 'selling_price', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(train[num].corr(), annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
        ax.set_title('Корреляция Пирсона')
        st.pyplot(fig)
    with c4:
        cat = st.selectbox('Категориальный признак для boxplot', ['fuel', 'seller_type', 'transmission', 'owner'])
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.boxplot(data=train, x=cat, y=np.log1p(train['selling_price']), ax=ax)
        ax.set_ylabel('log(1 + цена)')
        plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
        st.pyplot(fig)

    feat = st.selectbox('Зависимость цены от признака', ['year', 'km_driven', 'mileage', 'engine', 'max_power'])
    fig, ax = plt.subplots()
    sns.scatterplot(data=train, x=feat, y='selling_price', alpha=0.3, ax=ax)
    st.pyplot(fig)

# ---------------- Предсказание ----------------
with tab_pred:
    st.subheader('Ввод одного объекта')
    c1, c2, c3 = st.columns(3)
    year = c1.number_input('Год выпуска', 1990, 2025, 2015)
    km = c1.number_input('Пробег, км', 0, 1_000_000, 70000, step=1000)
    mileage = c1.number_input('Расход (mileage), kmpl', 0.0, 50.0, float(art['medians']['mileage']))
    engine = c2.number_input('Объём двигателя, CC', 500, 6000, int(art['medians']['engine']), step=50)
    power = c2.number_input('Мощность, bhp', 30.0, 600.0, float(art['medians']['max_power']))
    seats = c2.selectbox('Число мест', sorted(train['seats'].unique()), index=sorted(train['seats'].unique()).index(5)
                         if 5 in set(train['seats']) else 0)
    fuel = c3.selectbox('Топливо', sorted(train['fuel'].unique()))
    seller = c3.selectbox('Тип продавца', sorted(train['seller_type'].unique()))
    trans = c3.selectbox('Коробка передач', sorted(train['transmission'].unique()))
    owner = c3.selectbox('Владелец', sorted(train['owner'].unique()))

    if st.button('Предсказать цену'):
        row = pd.DataFrame([dict(year=year, km_driven=km, fuel=fuel, seller_type=seller, transmission=trans,
                                 owner=owner, mileage=mileage, engine=engine, max_power=power, seats=seats)])
        pred = pipe.predict(clean_input(row, art['medians']))[0]
        st.success(f'Предсказанная цена: {max(pred, 0):,.0f}')
        if pred < 0:
            st.warning('Модель выдала отрицательное значение (ограничение линейной модели); показан 0.')

    st.divider()
    st.subheader('Или загрузите CSV')
    st.write('Нужные колонки: ' + ', '.join(REQUIRED) +
             '. Значения `mileage`, `engine`, `max_power` можно с единицами измерения (`23.4 kmpl`, `1248 CC`).')
    file = st.file_uploader('CSV-файл', type='csv')
    if file is not None:
        try:
            raw = pd.read_csv(file)
            X = clean_input(raw, art['medians'])
            out = raw.copy()
            out['predicted_price'] = pipe.predict(X).round(0)
            st.dataframe(out.head(50))
            st.download_button('Скачать предсказания', out.to_csv(index=False).encode('utf-8'),
                               'predictions.csv', 'text/csv')
        except Exception as e:
            st.error(f'Не удалось обработать файл: {e}')

# ---------------- Веса ----------------
with tab_w:
    st.subheader('Коэффициенты Ridge-модели')
    st.write('Числовые признаки стандартизованы, поэтому веса числовых признаков можно сравнивать между собой. '
             'Веса OHE-признаков показывают сдвиг цены относительно базовой категории.')
    w = pd.Series(art['coefficients'], index=art['feature_names'])
    w = w.reindex(w.abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(w) + 1))
    ax.barh(w.index, w.values, color=np.where(w.values >= 0, 'tab:blue', 'tab:red'))
    ax.set_xlabel('Коэффициент')
    st.pyplot(fig)
    st.dataframe(w.sort_values(key=abs, ascending=False).to_frame('coef'))
