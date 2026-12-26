"""Local, single-user CXR Studio interface."""

import hashlib
import pandas as pd
import plotly.express as px
import streamlit as st
from core.engine import MODELS, read_image, load, classify
from core.storage import ROOT, available
from core.reference import LABELS
from core.ui import laboratory, pair, plot, COLORS
from plugins.preprocessing import apply, PRESETS

st.set_page_config(
    page_title="CXR Studio", page_icon=":material/radiology:", layout="wide"
)
st.markdown(
    """<style>
.block-container {padding-top:3rem;max-width:1320px}
h1,h2,h3 {letter-spacing:-.035em}
[data-testid="stSidebar"] h2 {color:#006f68}
[data-testid="stMetricValue"] {font-size:1.65rem}
</style>""",
    unsafe_allow_html=True,
)
with st.sidebar:
    st.header(":material/radiology: CXR Studio")
    page = st.radio(
        "Workspace",
        ["Home", "Image laboratory", "Classification", "Model comparison", "About"],
        label_visibility="collapsed",
    )
    st.divider()
    sample = ROOT / "assets" / "098.webp"
    source = st.file_uploader(
        "Open a radiograph",
        type=["png", "jpg", "jpeg", "bmp", "webp", "tif", "tiff"],
        help="Use de-identified images only. Maximum 15 MB.",
    )
    data = (
        source.getvalue()
        if source is not None
        else sample.read_bytes()
        if sample.exists()
        else None
    )
    if data is not None:
        try:
            a, (width, height, fmt) = read_image(data)
        except Exception:
            st.error(
                "Cannot open this image. Use a single frame, 16 px per side or larger, up to 24 MP."
            )
            st.stop()
        st.caption(
            ("Uploaded image" if source is not None else "Local sample • unlabeled")
            + f"  /  {fmt}  /  {width} × {height}"
        )
    st.caption("For education and research only. Do not use for diagnosis.")


@st.cache_resource(show_spinner=False)
def model(key):
    return load(key)


def run_models():
    st.title("Classification")
    st.caption(
        "Fixed P08 pipeline • Gaussian filter, contrast stretching, feature scaling and classification"
    )
    keys = [k for k in MODELS if available(k)]
    if not keys:
        st.error("No models installed. See the installation guide.")
        return
    if len(keys) < 3:
        st.info(
            "This installation has "
            + ", ".join(keys)
            + ". See README.md to install optional models."
        )
    choice = st.selectbox(
        "Classifier", keys, format_func=lambda k: f"{MODELS[k]} ({k})"
    )
    run, compare, _ = st.columns([1, 1, 2])
    single = run.button("Run classification", type="primary", use_container_width=True)
    multi = compare.button(
        "Compare all", disabled=len(keys) < 2, use_container_width=True
    )
    image_id = hashlib.sha256(data).hexdigest()
    if single or multi:
        results = {}
        for key in keys if multi else [choice]:
            with st.spinner("Running " + MODELS[key] + "…"):
                try:
                    results[key] = classify(data, model(key))
                except Exception as exc:
                    st.error(f"{key} could not run. {exc}")
        st.session_state.result = (image_id, results)
    old, results = st.session_state.get("result", (None, {}))
    if old != image_id or choice not in results:
        pair(
            a,
            apply(a, *PRESETS["P08"])[1],
            ("Grayscale input", "P08 input to feature extraction"),
        )
        return
    if len(results) > 1:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Model": MODELS[k],
                        "Predicted label": v["label"],
                        "Time (ms)": round(v["ms"], 2),
                    }
                    for k, v in results.items()
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Choose a classifier above to inspect its scores. Compare all runs every installed model."
        )
    result = results[choice]
    st.subheader(MODELS[choice])
    left, right = st.columns([1, 1.2])
    left.image(
        result["processed"], caption="Processed input • P08", use_container_width=True
    )
    with right:
        st.metric("Predicted dataset label", result["label"])
        st.caption(
            "Uncalibrated class probabilities"
            if result["probability"]
            else "SVM decision scores. These can be negative and are not probabilities."
        )
        plot(
            px.bar(
                x=result["values"],
                y=[s.capitalize() for s in LABELS],
                orientation="h",
                text=[f"{x:.4f}" for x in result["values"]],
                labels={"x": "Score", "y": ""},
                color_discrete_sequence=COLORS,
            ).update_traces(textposition="inside"),
            230,
        )
        st.caption(
            f"Local inference {result['ms']:.2f} ms, excluding model loading and display."
        )
    st.subheader("Feature selection")
    frame = pd.DataFrame(result["selected"])
    st.write(
        f"{frame.Original.sum():,} input features → {frame.Retained.sum():,} retained. "
        + (
            "KNN keeps all HOG coordinates."
            if choice == "KNN"
            else "Extra Trees selects 50% of the combined vector."
        )
    )
    st.dataframe(frame, hide_index=True, use_container_width=True)
    plot(
        px.bar(
            frame,
            x="Block",
            y=["Original", "Retained"],
            barmode="group",
            labels={"value": "Coordinates"},
            color_discrete_sequence=COLORS,
        ),
        250,
    )
    st.caption(
        "These counts describe the saved model. Paper averages can differ across training seeds."
    )


def comparison():
    st.title("Model comparison")
    st.caption(
        "Study results on 816 held-out radiographs. These values do not change with the uploaded image."
    )
    folder = ROOT / "results"
    df = pd.read_csv(folder / "summary.csv").set_index("model")
    df.index.name = "Model"
    view = st.radio(
        "Analysis",
        ["Performance", "Class errors", "Feature selection", "CPU cost"],
        horizontal=True,
    )
    if view == "Performance":
        st.write(
            "The first four rows use handcrafted features. The neural networks are independent benchmarks."
        )
        metrics = df[["accuracy", "precision", "recall", "f1", "auc"]] * 100
        metrics.columns = [
            "Accuracy",
            "Macro precision",
            "Macro recall",
            "Macro F1",
            "AUC",
        ]
        measure = st.selectbox("Metric (%)", list(metrics.columns), index=3)
        plot(
            px.bar(
                metrics.reset_index(),
                y="Model",
                x=measure,
                orientation="h",
                range_x=[0, 100],
                text_auto=".2f",
                color_discrete_sequence=COLORS,
            ).update_yaxes(autorange="reversed"),
            380,
        )
        metrics["Runs"] = df.runs
        st.dataframe(
            metrics.style.format({c: "{:.2f}" for c in metrics.columns[:-1]}),
            use_container_width=True,
        )
        st.caption(
            "All scores in percent. Five seeds per model except deterministic KNN. P01 uses the original input and P08 applies Gaussian filtering and stretching."
        )
    elif view == "Class errors":
        selected = st.selectbox("Study model", list(df.index))
        table = pd.read_csv(folder / "confusion.csv")
        m = table[table.Model == selected].set_index("Actual").drop(columns="Model")
        plot(
            px.imshow(
                m,
                text_auto=".1f",
                color_continuous_scale="Teal",
                labels={"x": "Predicted", "y": "Actual", "color": "Mean count"},
            ),
            405,
        )
        recall = [100 * m.iloc[i, i] / m.iloc[i].sum() for i in range(3)]
        for col, label, value in zip(st.columns(3), m.index, recall):
            col.metric(label + " recall", f"{value:.2f}%")
    elif view == "Feature selection":
        st.write(
            "Mean validation macro F1 (%) across twelve preprocessing settings with a fixed linear SVM."
        )
        plot(
            px.imshow(
                pd.read_csv(folder / "selection.csv").set_index("Features"),
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="Teal",
            ),
            400,
        )
    else:
        st.caption(
            "Paper measurements, 30 single-image trials after five warm-ups. Timings are in milliseconds."
        )
        cost = pd.read_csv(folder / "cost.csv")
        plot(
            px.bar(
                cost,
                x="Model",
                y=list(cost.columns[1:5]),
                labels={"value": "Time (ms)"},
                color_discrete_sequence=COLORS + ["#74879a"],
            )
        )
        st.dataframe(cost, hide_index=True, use_container_width=True)


if page == "Model comparison":
    comparison()
elif page == "About":
    st.title("About CXR Studio")
    st.subheader(
        "Effects of Image Preprocessing and Handcrafted Features on Three-Class Pneumonia Classification from Chest X-Rays"
    )
    st.write("Joshua Pinem")
    st.write(
        "The study used 5,437 unique radiographs. It assigned 3,805 to training, 816 to validation and 816 to testing. Patient independence could not be verified."
    )
    st.write(
        "This demonstration compares dataset labels. It cannot determine the cause of illness or validate whether an upload is a chest radiograph."
    )
    st.markdown(
        "Study data reference: Kermany, Zhang and Goldbaum, [Mendeley Data v2](https://doi.org/10.17632/rscbjbr9sj.2). The optional local example has no supplied reference label."
    )
elif page == "Home":
    st.title("Chest X-ray classification")
    st.write(
        "Explore how image processing changes texture and edge features, then compare three trained classifiers."
    )
    if data is not None:
        pair(
            a,
            apply(a, *PRESETS["P08"])[1],
            ("Original grayscale", "Gaussian filtering and contrast stretching"),
        )
    else:
        st.info("Open a de-identified radiograph in the sidebar to begin.")
    st.subheader("Start here")
    st.markdown(
        "**Image laboratory** lets you adjust filters and compare feature maps.\n\n**Classification** runs the saved models with their original settings.\n\n**Model comparison** shows the study results, including class errors and CPU time."
    )
elif data is None:
    st.info("Choose an image in the sidebar to begin.")
elif page == "Image laboratory":
    laboratory(data)
else:
    run_models()
