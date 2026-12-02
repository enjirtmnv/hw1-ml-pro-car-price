from pathlib import Path
import pickle
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model.pickle"
DATA_PATH = BASE_DIR / "cars_train_clean.csv"

st.set_page_config(page_title="Цена автомобиля", layout="wide")


@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


if not MODEL_PATH.exists() or not DATA_PATH.exists():
    st.error("Не найден model.pickle или cars_train_clean.csv")
    st.stop()

art = load_artifacts()
df = load_data()

model = art["model"]
scaler = art["scaler"]
ohe = art["ohe"]
medians = art["medians"]
num_features = art["num_features"]
num_features_fe = art["num_features_fe"]
ohe_cols = art["ohe_cols"]
feature_names = art["feature_names"]

categories = {col: list(cats) for col, cats in zip(ohe_cols, ohe.categories_)}


# предобработка
def to_number(series):
    if series.dtype == object:
        series = series.str.split(" ").str[0]
    return pd.to_numeric(series, errors="coerce")


def parse_torque(s):
    if pd.isna(s):
        return np.nan, np.nan
    if not isinstance(s, str):
        return float(s), np.nan
    s = s.lower().replace(",", "")
    nums = [float(x) for x in re.findall(r"\d+\.?\d*", s)]
    if not nums:
        return np.nan, np.nan
    torque = nums[0]
    if "kgm" in s and "nm" not in s and torque < 60:
        torque = torque * 9.8
    rpm = max(nums[1:]) if len(nums) > 1 else np.nan
    return torque, rpm


def preprocess(raw):
    data = raw.copy()
    data["name"] = data["name"].astype(str).str.split(" ").str[0]
    for col in ["mileage", "engine", "max_power", "seats", "year", "km_driven"]:
        data[col] = to_number(data[col])

    if "max_torque_rpm" not in data.columns:
        parsed = data["torque"].apply(parse_torque)
        data["torque"] = parsed.str[0]
        data["max_torque_rpm"] = parsed.str[1]

    for col, value in medians.items():
        data[col] = data[col].fillna(value)
    data["engine"] = data["engine"].astype(int)
    data["seats"] = data["seats"].astype(int)

    data["year_sq"] = (data["year"] - 2000) ** 2
    data["power_per_liter"] = data["max_power"] / data["engine"] * 1000
    data["log_km"] = np.log1p(data["km_driven"])

    encoded = pd.DataFrame(
        ohe.transform(data[ohe_cols]),
        columns=ohe.get_feature_names_out(ohe_cols),
        index=data.index,
    )
    X = pd.concat([data[num_features_fe], encoded], axis=1)
    X[num_features_fe] = scaler.transform(X[num_features_fe])
    return X[feature_names]


def predict(raw):
    return np.exp(model.predict(preprocess(raw)))  # модель учили на log цены


st.title("Предсказание цены автомобиля")
st.caption("ДЗ 1 pro, Ridge на логарифме цены")

tab_eda, tab_predict, tab_weights = st.tabs(["EDA", "Прогноз", "Веса модели"])


# eda
with tab_eda:
    st.subheader("Данные")
    st.write(f"{df.shape[0]} машин, {df.shape[1]} столбцов")
    st.dataframe(df.head(10), hide_index=True)

    st.subheader("Распределение цены")
    log_scale = st.checkbox("лог. шкала", value=True)
    fig, ax = plt.subplots(figsize=(8, 3.5))
    sns.histplot(df["selling_price"], bins=50, log_scale=log_scale, ax=ax)
    st.pyplot(fig, width="content")

    st.subheader("Цена и числовые признаки")
    numeric_cols = ["year", "km_driven", "mileage", "engine", "max_power", "torque", "max_torque_rpm", "seats"]
    x_col = st.selectbox("Признак", numeric_cols, index=4)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=df, x=x_col, y="selling_price", alpha=0.3, ax=ax)
    ax.set_yscale("log")
    st.pyplot(fig, width="content")

    st.subheader("Цена по категориям")
    df_brand = df.assign(brand=df["name"].str.split(" ").str[0])
    cat_col = st.selectbox("Категория", ["brand", "transmission", "fuel", "seller_type", "owner"])
    fig, ax = plt.subplots(figsize=(10, 4))
    order = df_brand.groupby(cat_col)["selling_price"].median().sort_values().index
    sns.boxplot(data=df_brand, x=cat_col, y="selling_price", order=order, ax=ax)
    ax.set_yscale("log")
    ax.tick_params(axis="x", rotation=60 if cat_col == "brand" else 20)
    st.pyplot(fig, width="content")

    st.subheader("Корреляции")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, fmt=".2f", cmap="RdBu", vmin=-1, vmax=1, ax=ax)
    st.pyplot(fig, width="content")


# прогноз
with tab_predict:
    st.subheader("Одна машина")
    with st.form("car"):
        c1, c2, c3 = st.columns(3)
        with c1:
            brand = st.selectbox("Марка", categories["name"], index=categories["name"].index("Maruti"))
            year = st.number_input("Год", min_value=1980, max_value=2025, value=2015)
            km_driven = st.number_input("Пробег, км", min_value=0, max_value=3_000_000, value=60000, step=1000)
            mileage = st.number_input("Расход, kmpl", min_value=0.0, max_value=50.0, value=19.4)
        with c2:
            engine = st.number_input("Двигатель, CC", min_value=600, max_value=7000, value=1248)
            max_power = st.number_input("Мощность, bhp", min_value=30.0, max_value=600.0, value=82.0)
            torque = st.number_input("Момент, Nm", min_value=40.0, max_value=900.0, value=160.0)
            rpm = st.number_input("Обороты макс. момента", min_value=1000, max_value=7000, value=3000, step=100)
        with c3:
            seats = st.selectbox("Мест", categories["seats"], index=categories["seats"].index(5))
            fuel = st.selectbox("Топливо", categories["fuel"], index=categories["fuel"].index("Diesel"))
            seller_type = st.selectbox("Продавец", categories["seller_type"],
                                       index=categories["seller_type"].index("Individual"))
            transmission = st.selectbox("Коробка", categories["transmission"],
                                        index=categories["transmission"].index("Manual"))
            owner = st.selectbox("Владелец", categories["owner"], index=categories["owner"].index("First Owner"))
        submitted = st.form_submit_button("Предсказать")

    if submitted:
        car = pd.DataFrame([{
            "name": brand, "year": year, "km_driven": km_driven, "mileage": mileage, "engine": engine,
            "max_power": max_power, "torque": torque, "max_torque_rpm": rpm, "seats": seats, "fuel": fuel,
            "seller_type": seller_type, "transmission": transmission, "owner": owner,
        }])
        price = predict(car)[0]
        st.metric("Прогноз цены", f"{price:,.0f}".replace(",", " "))

    st.subheader("Прогноз по файлу")
    uploaded = st.file_uploader("CSV в формате cars_test.csv", type="csv")
    needed = ["name", "year", "km_driven", "mileage", "engine", "max_power", "torque", "seats",
              "fuel", "seller_type", "transmission", "owner"]
    if uploaded is None:
        st.info("Нужные столбцы: " + ", ".join(needed))
    else:
        batch = pd.read_csv(uploaded)
        missing = [col for col in needed if col not in batch.columns]
        if missing:
            st.error(f"Нет столбцов: {', '.join(missing)}")
        else:
            result = batch.copy()
            result["predicted_price"] = predict(batch).round(0)

            # бизнес-метрика
            if "selling_price" in batch.columns:
                error = (result["predicted_price"] - batch["selling_price"]).abs() / batch["selling_price"]
                st.metric("Ошибка ≤ 10%", f"{(error <= 0.1).mean():.1%}")

            st.dataframe(result, hide_index=True)
            st.download_button(
                "Скачать прогнозы",
                data=result.to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
                on_click="ignore",
            )


# веса
with tab_weights:
    st.subheader("Коэффициенты Ridge")
    st.caption("модель предсказывает log цены, поэтому вес 0.1 значит примерно +10% к цене")

    coefs = pd.Series(model.coef_, index=feature_names)
    group = st.radio("Какие признаки", ["все", "числовые", "марки", "остальные категории"], horizontal=True)
    if group == "числовые":
        coefs = coefs[num_features_fe]
    elif group == "марки":
        coefs = coefs[coefs.index.str.startswith("name_")]
    elif group == "остальные категории":
        coefs = coefs[~coefs.index.isin(num_features_fe) & ~coefs.index.str.startswith("name_")]

    top_n = st.slider("Сколько показать", 1, len(coefs), min(20, len(coefs)))
    shown = coefs.reindex(coefs.abs().sort_values(ascending=False).index[:top_n]).sort_values()

    fig, ax = plt.subplots(figsize=(8, 0.35 * top_n + 1))
    colors = ["#c0392b" if v < 0 else "#2e86c1" for v in shown]
    ax.barh(shown.index, shown.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("вес")
    st.pyplot(fig, width="content")

    st.dataframe(coefs.sort_values().rename("вес").to_frame(), width="stretch")
