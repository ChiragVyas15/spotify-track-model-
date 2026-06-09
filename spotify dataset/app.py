from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier


st.set_page_config(
    page_title="Spotify Hit Predictor",
    page_icon="SP",
    layout="wide",
)

DATA_DIR = Path(__file__).parent / "archive (5)"
DECADE_FILES = {
    "1960s": "dataset-of-60s.csv",
    "1970s": "dataset-of-70s.csv",
    "1980s": "dataset-of-80s.csv",
    "1990s": "dataset-of-90s.csv",
    "2000s": "dataset-of-00s.csv",
    "2010s": "dataset-of-10s.csv",
}
DROP_COLUMNS = ["track", "artist", "uri"]
FEATURE_COLUMNS = [
    "danceability",
    "energy",
    "key",
    "loudness",
    "mode",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
    "duration_ms",
    "time_signature",
    "chorus_hit",
    "sections",
    "decade",
]


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    frames = []
    for label, file_name in DECADE_FILES.items():
        path = DATA_DIR / file_name
        decade = int(label[:4])
        frame = pd.read_csv(path)
        frame["decade"] = decade
        frames.append(frame)

    return (
        pd.concat(frames, ignore_index=True)
        .sample(frac=1.0, random_state=1)
        .reset_index(drop=True)
    )


def build_model(name: str):
    models = {
        "Logistic Regression": LogisticRegression(random_state=1, max_iter=1000),
        "K-Nearest Neighbors": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(random_state=1),
        "Linear SVM": LinearSVC(random_state=1, max_iter=5000),
        "SVM": SVC(random_state=1, probability=True),
        "Random Forest": RandomForestClassifier(random_state=1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=1),
    }
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", models[name]),
        ]
    )


@st.cache_resource(show_spinner=False)
def train_models(model_names: tuple[str, ...], train_size: float, decades: tuple[int, ...]):
    data = load_data()
    training_data = data[data["decade"].isin(decades)]
    X = training_data.drop(columns=DROP_COLUMNS + ["target"])
    y = training_data["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        train_size=train_size,
        shuffle=True,
        random_state=1,
        stratify=y,
    )

    results = []
    trained = {}
    for name in model_names:
        model = build_model(name)
        model.fit(X_train, y_train)
        train_score = accuracy_score(y_train, model.predict(X_train))
        test_score = accuracy_score(y_test, model.predict(X_test))
        results.append(
            {
                "Model": name,
                "Train accuracy": train_score,
                "Test accuracy": test_score,
            }
        )
        trained[name] = model

    return trained, pd.DataFrame(results), X_test, y_test


def metric_card(label: str, value: str) -> None:
    st.metric(label=label, value=value)


data = load_data()

st.title("Spotify Hit Predictor")
st.caption("Train classification models on Spotify audio features and predict whether a track is likely to be a hit.")

with st.sidebar:
    st.header("Settings")
    selected_decades = st.multiselect(
        "Decades",
        options=list(DECADE_FILES.keys()),
        default=list(DECADE_FILES.keys()),
    )
    model_options = [
        "Logistic Regression",
        "K-Nearest Neighbors",
        "Decision Tree",
        "Linear SVM",
        "SVM",
        "Random Forest",
        "Gradient Boosting",
    ]
    selected_models = st.multiselect(
        "Models to compare",
        options=model_options,
        default=["Logistic Regression", "Random Forest", "Gradient Boosting"],
    )
    primary_model = st.selectbox(
        "Prediction model",
        options=selected_models or model_options,
        index=0,
    )
    train_size = st.slider("Training split", min_value=0.5, max_value=0.9, value=0.7, step=0.05)

filtered_data = data[data["decade"].isin([int(label[:4]) for label in selected_decades])]
selected_decade_values = tuple(int(label[:4]) for label in selected_decades)

if filtered_data.empty:
    st.warning("Choose at least one decade to view the dataset.")
    st.stop()

overview, training, predictor = st.tabs(["Dataset", "Training", "Predict"])

with overview:
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        metric_card("Tracks", f"{len(filtered_data):,}")
    with col2:
        metric_card("Hit rate", f"{filtered_data['target'].mean() * 100:.1f}%")
    with col3:
        metric_card("Artists", f"{filtered_data['artist'].nunique():,}")
    with col4:
        metric_card("Decades", f"{filtered_data['decade'].nunique()}")

    st.subheader("Audio feature averages")
    chart_features = ["danceability", "energy", "valence", "acousticness", "instrumentalness", "liveness"]
    st.bar_chart(filtered_data.groupby("decade")[chart_features].mean())

    st.subheader("Browse tracks")
    search = st.text_input("Search by track or artist")
    visible_data = filtered_data
    if search:
        query = search.casefold()
        visible_data = visible_data[
            visible_data["track"].str.casefold().str.contains(query, na=False)
            | visible_data["artist"].str.casefold().str.contains(query, na=False)
        ]
    st.dataframe(
        visible_data[
            ["track", "artist", "decade", "danceability", "energy", "valence", "tempo", "target"]
        ],
        use_container_width=True,
        hide_index=True,
    )

with training:
    if not selected_models:
        st.info("Select at least one model in the sidebar.")
    else:
        with st.spinner("Training models..."):
            trained_models, results, X_test, y_test = train_models(
                tuple(selected_models),
                train_size,
                selected_decade_values,
            )

        st.subheader("Model comparison")
        st.dataframe(
            results.sort_values("Test accuracy", ascending=False).style.format(
                {"Train accuracy": "{:.3f}", "Test accuracy": "{:.3f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.bar_chart(results.set_index("Model")[["Train accuracy", "Test accuracy"]])

        active_model = trained_models[primary_model]
        y_pred = active_model.predict(X_test)
        matrix = confusion_matrix(y_test, y_pred)
        report = classification_report(y_test, y_pred, target_names=["Flop", "Hit"], output_dict=True)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader(f"{primary_model} confusion matrix")
            st.dataframe(
                pd.DataFrame(matrix, index=["Actual flop", "Actual hit"], columns=["Predicted flop", "Predicted hit"]),
                use_container_width=True,
            )
        with col2:
            st.subheader("Classification report")
            st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)

with predictor:
    if not selected_models:
        st.info("Select a model in the sidebar before predicting.")
    else:
        trained_models, _, _, _ = train_models(tuple(selected_models), train_size, selected_decade_values)
        model = trained_models[primary_model]

        defaults = data[FEATURE_COLUMNS].median(numeric_only=True)
        st.subheader("Enter track audio features")
        col1, col2, col3 = st.columns(3)

        with col1:
            danceability = st.slider("Danceability", 0.0, 1.0, float(defaults["danceability"]), 0.01)
            energy = st.slider("Energy", 0.0, 1.0, float(defaults["energy"]), 0.01)
            valence = st.slider("Valence", 0.0, 1.0, float(defaults["valence"]), 0.01)
            acousticness = st.slider("Acousticness", 0.0, 1.0, float(defaults["acousticness"]), 0.01)
            instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, float(defaults["instrumentalness"]), 0.01)

        with col2:
            speechiness = st.slider("Speechiness", 0.0, 1.0, float(defaults["speechiness"]), 0.01)
            liveness = st.slider("Liveness", 0.0, 1.0, float(defaults["liveness"]), 0.01)
            loudness = st.slider("Loudness (dB)", -60.0, 0.0, float(defaults["loudness"]), 0.1)
            tempo = st.slider("Tempo", 40.0, 240.0, float(defaults["tempo"]), 1.0)
            duration_ms = st.number_input("Duration (ms)", 30_000, 900_000, int(defaults["duration_ms"]), step=1000)

        with col3:
            key = st.selectbox("Key", options=list(range(12)), index=int(defaults["key"]))
            mode = st.selectbox("Mode", options=[0, 1], format_func=lambda value: "Major" if value == 1 else "Minor")
            time_signature = st.selectbox("Time signature", options=[3, 4, 5], index=1)
            chorus_hit = st.number_input("Chorus hit time", 0.0, 300.0, float(defaults["chorus_hit"]), step=0.5)
            sections = st.number_input("Sections", 1, 30, int(defaults["sections"]), step=1)
            decade = st.selectbox("Decade", options=[1960, 1970, 1980, 1990, 2000, 2010], index=5)

        input_row = pd.DataFrame(
            [
                {
                    "danceability": danceability,
                    "energy": energy,
                    "key": key,
                    "loudness": loudness,
                    "mode": mode,
                    "speechiness": speechiness,
                    "acousticness": acousticness,
                    "instrumentalness": instrumentalness,
                    "liveness": liveness,
                    "valence": valence,
                    "tempo": tempo,
                    "duration_ms": duration_ms,
                    "time_signature": time_signature,
                    "chorus_hit": chorus_hit,
                    "sections": sections,
                    "decade": decade,
                }
            ],
            columns=FEATURE_COLUMNS,
        )

        prediction = model.predict(input_row)[0]
        label = "Hit" if prediction == 1 else "Flop"
        st.metric("Prediction", label)

        if hasattr(model.named_steps["model"], "predict_proba"):
            hit_probability = model.predict_proba(input_row)[0][1]
            st.progress(float(hit_probability), text=f"Hit probability: {hit_probability * 100:.1f}%")
        else:
            st.caption("This selected model does not expose calibrated hit probabilities.")
