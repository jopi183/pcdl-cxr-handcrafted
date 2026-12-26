import base64
from io import BytesIO
import numpy as np
import pandas as pd
import plotly.express as px
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components
from core.engine import read_image
from core.reference import extract
from plugins.preprocessing import apply, PRESETS, FILTERS, CONTRAST
from plugins.features import PLUGINS

COLORS = ["#087C75", "#25496C", "#CE742C"]


def png(a):
    out = BytesIO()
    Image.fromarray(a).save(out, "PNG")
    return out.getvalue()


def display_map(m):
    # Only the display is rescaled. Classification always uses the raw descriptor.
    f = np.asarray(m, dtype=float)
    return np.uint8(np.clip((f - f.min()) / max(np.ptp(f), 1e-12), 0, 1) * 255)


def pair(a, b, captions=("Original", "Processed")):
    for col, image, name in zip(st.columns(2), (a, b), captions):
        col.image(image, caption=name, use_container_width=True)


def wipe(a, b):
    src = [base64.b64encode(png(x)).decode() for x in (a, b)]
    # Only PNG bytes created here enter this isolated iframe.
    components.html(
        f"""
    <style>body{{margin:0;color:#23445d;font:14px Arial}}
    div{{position:relative;background:#071421;height:340px;border-radius:8px;overflow:hidden}}
    img{{position:absolute;width:100%;height:100%;object-fit:contain}}
    #bar{{position:absolute;left:50%;height:100%;width:2px;background:white}}
    input{{width:99%;accent-color:#00776f}}span{{float:right}}</style>
    <div><img src="data:image/png;base64,{src[1]}">
    <img id="orig" style="clip-path:inset(0 50% 0 0)" src="data:image/png;base64,{src[0]}">
    <i id="bar"></i></div>
    <input aria-label="Image comparison" type="range" min="0" max="100" value="50"
    oninput="document.getElementById('orig').style.clipPath='inset(0 '+(100-this.value)+'% 0 0)';
    document.getElementById('bar').style.left=this.value+'%'">
    Original <span>Processed</span>""",
        height=396,
    )


def plot(fig, height=300):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=12, t=12, b=10),
        legend=dict(orientation="h", y=-0.22),
        font_color="#23445d",
    )
    st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False})


def reset():
    for k in list(st.session_state):
        if k.startswith("lab_"):
            del st.session_state[k]


def laboratory(data):
    with st.sidebar:
        st.divider()
        st.markdown("**Processing controls**")
        preset = st.selectbox(
            "Preset",
            [*PRESETS, "Custom"],
            index=7,
            key="lab_p",
            format_func=lambda p: p + "  " + " / ".join(PRESETS.get(p, ())),
        )
        kw, size = {}, 224
        if preset == "Custom":
            size = st.select_slider(
                "Longest side (px)", [128, 160, 192, 224], value=224, key="lab_size"
            )
            f = st.selectbox("Filter", list(FILTERS), key="lab_f")
            c = st.selectbox("Contrast", list(CONTRAST), key="lab_c")
            if f != "None":
                kw["kernel"] = st.select_slider(
                    "Kernel width", [3, 5, 7, 9], key="lab_k"
                )
            if f == "Gaussian":
                kw["sigma"] = st.slider("Sigma", 0.1, 4.0, 0.8, key="lab_s")
            if c == "CLAHE":
                kw["clip"] = st.slider("Clip limit", 0.5, 8.0, 2.0, key="lab_clip")
                kw["tiles"] = st.slider("Tiles per axis", 2, 16, 8, key="lab_tile")
            if c == "Stretch":
                kw["limits"] = st.slider(
                    "Percentile limits", 0, 100, (1, 99), key="lab_lim"
                )
        else:
            f, c = PRESETS[preset]
        st.button("Reset settings", on_click=reset)
    a, _ = read_image(data, size)
    mid, b = apply(a, f, c, **kw)
    st.title("Image laboratory")
    st.caption(
        "Exploration only. Changing these controls leaves the trained models unchanged."
    )
    mode = st.radio(
        "View",
        ["Processing", "Feature maps", "All presets"],
        horizontal=True,
        label_visibility="collapsed",
        key="lab_mode",
    )
    if mode == "All presets":
        a, _ = read_image(data)
        st.caption(
            "All twelve presets start from the same grayscale thumbnail, up to 224 × 224 pixels."
        )
        for i, (name, (f, c)) in enumerate(PRESETS.items()):
            if i % 4 == 0:
                cols = st.columns(4)
            cols[i % 4].image(
                apply(a, f, c)[1],
                caption=f"{name}   {f} / {c}",
                use_container_width=True,
            )
        return
    if mode == "Feature maps":
        feature_view(a, b)
        return
    st.subheader(f"{preset}   /   {f} filter   /   {c}")
    for col, im, name in zip(
        st.columns(3),
        (a, mid, b),
        ("Original grayscale", "After filter", "Final image"),
    ):
        col.image(im, caption=name, use_container_width=True)
        col.caption(
            f"Mean {im.mean():.1f}   ·   SD {im.std():.1f}   ·   Range {im.min()}–{im.max()}"
        )
    st.download_button("Download processed PNG", png(b), "processed.png", "image/png")
    st.subheader("Pixel changes")
    left, right = st.columns([3, 2])
    with left:
        wipe(a, b)
    diff = np.abs(a.astype(float) - b)
    right.image(
        display_map(diff),
        caption=f"Absolute change, rescaled for display. Maximum {diff.max():.0f} gray levels.",
        use_container_width=True,
    )
    st.subheader("Intensity distributions")
    frame = pd.DataFrame(
        {
            k: np.bincount(v.ravel(), minlength=256)
            for k, v in zip(["Original", "Filtered", "Final"], [a, mid, b])
        }
    )
    plot(
        px.line(
            frame,
            labels={"index": "Gray level", "value": "Pixels", "variable": "Stage"},
            color_discrete_sequence=COLORS,
        )
    )
    st.caption("Use the expand icon on an image to inspect it at a larger size.")


def feature_view(a, b):
    chosen = st.multiselect(
        "Feature plugins", list(PLUGINS), default=["HOG"], key="lab_blocks"
    )
    if not chosen:
        st.info("Choose at least one feature plugin.")
        return
    r = (
        st.slider("LBP radius for display", 1, 3, 1, key="lab_r")
        if "LBP" in chosen
        else 1
    )
    for name in chosen:
        st.subheader(name)
        (before, v), (after, w) = (PLUGINS[name](x, r) for x in (a, b))
        if name == "GLCM":
            for col, m, label in zip(
                st.columns(2), [before, after], ["Original", "Processed"]
            ):
                with col:
                    st.caption(label + " • one pixel to the right")
                    plot(
                        px.imshow(
                            m,
                            color_continuous_scale="Teal",
                            zmin=0,
                            zmax=max(before.max(), after.max()),
                        )
                    )
            st.caption("Properties averaged over three distances and four directions.")
            st.dataframe(
                pd.DataFrame({"Original": v, "Processed": w}), use_container_width=True
            )
        else:
            pair(
                display_map(before),
                display_map(after),
                ("Original image map", "Processed image map"),
            )
            if name == "LBP":
                plot(
                    px.bar(
                        pd.DataFrame({"Original": v, "Processed": w}),
                        barmode="group",
                        labels={"index": "LBP bin", "value": "Fraction"},
                        color_discrete_sequence=COLORS,
                    )
                )
                st.caption(
                    "The descriptor combines radii 1, 2 and 3 regardless of the displayed radius."
                )
            else:
                pair(
                    display_map(v),
                    display_map(w),
                    ("Original gradient magnitude", "Processed gradient magnitude"),
                )
                st.caption(
                    "HOG uses edge padding to 224 × 224. Display brightness scales independently for each map."
                )
    vectors, _ = extract(b, "".join(k[0] for k in chosen))
    vector = np.concatenate(list(vectors.values()))
    st.markdown(f"**{vector.size:,} raw features** before scaling and selection")
    plot(
        px.histogram(
            x=vector,
            nbins=70,
            labels={"x": "Feature value"},
            color_discrete_sequence=COLORS,
        )
    )
