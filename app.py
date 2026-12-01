import pickle

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

st.title('Прогноз цены автомобиля')

# загружаем данные и модель (pipeline: предобработка + Ridge)
df_train = pd.read_csv('data/train_clean.csv')

with open('model.pickle', 'rb') as f:
    model = pickle.load(f)


# ---------------- EDA ----------------
st.header('EDA')


# графики долго рисуются, поэтому кэшируем: строятся один раз, а не при каждом клике
@st.cache_resource
def make_pairplot():
    g = sns.pairplot(df_train, diag_kind='hist', plot_kws={'alpha': 0.45, 's': 15})
    return g.figure


@st.cache_resource
def make_boxplots():
    cat_cols = ['transmission', 'seller_type', 'fuel', 'owner']
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, col in zip(axes.ravel(), cat_cols):
        # порядок категорий по медианной цене
        order = df_train.groupby(col)['selling_price'].median().sort_values().index
        sns.boxplot(data=df_train, x=col, y='selling_price', order=order, ax=ax)
        ax.set_yscale('log')
        ax.set_title(f'Цена по {col}')
    plt.tight_layout()
    return fig


@st.cache_resource
def make_heatmap():
    corr = df_train.corr(numeric_only=True)
    fig = plt.figure(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1, center=0)
    plt.title('Корреляция Пирсона (train)')
    return fig


st.subheader('Попарные распределения')
st.pyplot(make_pairplot(), width=700)

st.subheader('Цена по категориям')
st.pyplot(make_boxplots(), width=700)

st.subheader('Корреляция Пирсона')
st.pyplot(make_heatmap(), width=500)


# ---------------- Прогноз ----------------
st.header('Прогноз')

year = st.number_input('Год выпуска', 1990, 2025, 2015)
km_driven = st.number_input('Пробег, км', 0, 1000000, 60000)
fuel = st.selectbox('Топливо', df_train['fuel'].unique())
seller_type = st.selectbox('Продавец', df_train['seller_type'].unique())
transmission = st.selectbox('Коробка', df_train['transmission'].unique())
owner = st.selectbox('Владелец', df_train['owner'].unique())
mileage = st.number_input('Расход, kmpl', 0.0, 50.0, 19.0)
engine = st.number_input('Объём двигателя, CC', 0, 7000, 1248)
max_power = st.number_input('Мощность, bhp', 0.0, 500.0, 80.0)
seats = st.selectbox('Мест', sorted(df_train['seats'].unique()), index=2)

if st.button('Предсказать'):
    # одна строка с теми же колонками, на которых обучалась модель
    car = pd.DataFrame([{
        'year': year, 'km_driven': km_driven, 'fuel': fuel,
        'seller_type': seller_type, 'transmission': transmission, 'owner': owner,
        'mileage': mileage, 'engine': engine, 'max_power': max_power, 'seats': seats,
    }])
    price = model.predict(car)[0]
    st.write(f'Цена: {price:,.0f}'.replace(',', ' '))


# ---------------- Веса модели ----------------
st.header('Веса модели')

# названия признаков после предобработки (после One-Hot их 23)
names = model.named_steps['preprocessing'].get_feature_names_out()
weights = pd.Series(model.named_steps['model'].coef_, index=names)

# сортируем по модулю, чтобы сверху были самые важные
weights = weights.sort_values(key=abs, ascending=False)

# sort=False — оставляем наш порядок (по модулю), а не сортировку streamlit
st.bar_chart(weights, horizontal=True, sort=False)
