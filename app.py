import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.title("Course Recommendation System (prototype)")

st.write(
    "Use the filters below to select a course category, platform, "
    "price range and the number of recommendations. "
    "The model predicts course ratings and shows the top options for you."
)

@st.cache_data
def load_data():
    df = pd.read_csv("online_courses_uses.csv")
    df = df.rename(columns={
        "Duration (hours)": "duration_hours",
        "Completion_Rate (%)": "completion_rate",
        "Enrolled_Students": "enrolled_students",
        "Price ($)": "price_usd",
        "Rating (out of 5)": "rating"
    })
    return df


df = load_data()


@st.cache_resource
def load_model():
    model = joblib.load("rf_final_model.joblib")
    feature_cols = joblib.load("feature_columns.joblib")
    return model, feature_cols


model, feature_cols = load_model()

# --- Фильтры --- #

st.subheader("Filter courses")

# выбор категории
categories = sorted(df["Category"].unique())
selected_category = st.selectbox(
    "Select category:",
    options=categories
)

# выбор платформы
platforms = ["All"] + sorted(df["Platform"].unique().tolist())
selected_platform = st.selectbox(
    "Select platform:",
    options=platforms
)

# выбор диапазона цены
min_price = float(df["price_usd"].min())
max_price = float(df["price_usd"].max())

price_range = st.slider(
    "Price range (USD):",
    min_value=round(min_price),
    max_value=round(max_price),
    value=(round(min_price), round(max_price))
)

top_n = st.number_input(
    "How many courses to show (top N by predicted rating):",
    min_value=1,
    max_value=50,
    value=10,
    step=1
)

# --- фильтрация --- #
filtered_df = df[df["Category"] == selected_category]

if selected_platform != "All":
    filtered_df = filtered_df[filtered_df["Platform"] == selected_platform]

filtered_df = filtered_df[
    (filtered_df["price_usd"] >= price_range[0]) &
    (filtered_df["price_usd"] <= price_range[1])
]

# Если после фильтрации ничего не осталось — просто показываем сообщение
if len(filtered_df) == 0:
    st.write(
        f"Category: **{selected_category}**, "
        f"Platform: **{selected_platform}**, "
        f"Price: **{price_range[0]}–{price_range[1]} USD**"
    )
    st.write("No courses found for this combination of filters.")
else:
    # --- подготовка признаков для модели --- #
    model_df = filtered_df.copy()

    model_df["enrolled_students_log"] = np.log1p(model_df["enrolled_students"])
    model_df["price_log"] = np.log1p(model_df["price_usd"])

    model_df_small = model_df[[
        "duration_hours",
        "completion_rate",
        "enrolled_students_log",
        "price_log",
        "Category",
        "Platform"
    ]].copy()

    model_df_encoded = pd.get_dummies(
        model_df_small,
        columns=["Category", "Platform"],
        drop_first=False
    )

    for col in feature_cols:
        if col not in model_df_encoded.columns:
            model_df_encoded[col] = 0

    model_df_encoded = model_df_encoded[feature_cols]

    preds = model.predict(model_df_encoded)

    result_df = filtered_df.copy()
    result_df["predicted_rating"] = preds

    # сортируем и берём top_n
    result_df = result_df.sort_values(
        by="predicted_rating",
        ascending=False
    )
    result_top = result_df.head(int(top_n))

    result_df = filtered_df.copy()
    result_df["predicted_rating"] = preds

    # сортируем и берём top_n
    result_df = result_df.sort_values(
        by="predicted_rating",
        ascending=False
    )
    result_top = result_df.head(int(top_n)).copy()

    # --- округление чисел --- #
    result_top["predicted_rating"] = result_top["predicted_rating"].round(2)
    result_top["price_usd"] = result_top["price_usd"].round(2)
    result_top["rating"] = result_top["rating"].round(2)

    price_min_disp = int(price_range[0])
    price_max_disp = int(price_range[1])

    st.write(
        f"Category: **{selected_category}**, "
        f"Platform: **{selected_platform}**, "
        f"Price: **{price_min_disp}–{price_max_disp} USD**, "
        f"Top N: **{int(top_n)}**"
    )
    st.write(f"Number of courses after filters: {len(result_df)}")

    st.dataframe(
        result_top[[
            "Course_Name",
            "Category",
            "Platform",
            "price_usd",
            "rating",
            "predicted_rating"
        ]]
    )