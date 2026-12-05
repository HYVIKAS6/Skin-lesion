"""Academic Streamlit interface backed by the same predictor as FastAPI."""

import base64
import json
import logging

import streamlit as st

from inference_ui import (
    ARTIFACTS, DemoUnavailable, InvalidImage, ModelUnavailable,
    decode_image, demo_bytes, demo_manifest, predict,
)

DISCLAIMER = "This academic prototype is for research demonstrations only. It cannot diagnose a lesion or guide treatment."

st.set_page_config(page_title="Calibrated AI Skin Lesion Diagnosis System", layout="wide")
st.title("Calibrated AI Skin Lesion Diagnosis System")
st.info(DISCLAIMER)
st.write("Use a dermoscopic image acquired with a dermatoscope. JPEG and PNG uploads are processed in memory.")

analysis, evaluation = st.tabs(["Analyze Image", "Model Evaluation"])

with analysis:
    upload = st.file_uploader("Choose a dermoscopic JPEG or PNG up to 8 MiB", type=["jpg", "jpeg", "png"], max_upload_size=8)
    selected = None
    if upload is None:
        try:
            demos = demo_manifest()
            if demos["samples"]:
                selected = st.selectbox("Permitted academic demonstration image", demos["samples"], index=None)
                st.caption(f'{demos["attribution"]} Selection: {demos["selected_from"]}.')
        except DemoUnavailable as error:
            logging.exception("Unable to load local demonstration manifest")
            st.error(str(error))
    image = None
    if upload is not None or selected:
        try:
            image = decode_image(upload.getvalue() if upload is not None else demo_bytes(selected))
        except InvalidImage as error:
            st.error(str(error))
        except (DemoUnavailable, FileNotFoundError):
            logging.exception("Unable to load demonstration image")
            st.error("The selected demonstration image could not be read.")
    if image is not None:
        preview = image.copy()
        preview.thumbnail((700, 700))
        st.image(preview, caption="Image preview")
    if st.button("Run analysis", disabled=image is None, type="primary"):
        with st.spinner("Analysis request in progress…"):
            try:
                result = predict(image)
            except ModelUnavailable as error:
                if error.__cause__:
                    logging.exception("Model loading failed")
                st.error(str(error))
            except (ValueError, RuntimeError, OSError):
                logging.exception("Prediction failed")
                st.error("Analysis failed. Review the local application logs.")
            else:
                st.subheader("AI model prediction")
                st.write(f"{result['class_name']} ({result['class_code']})")
                raw, calibrated = st.columns(2)
                raw.metric("Raw model confidence", f"{result['confidence_raw']:.2%}")
                calibrated.metric("Calibrated model confidence", f"{result['confidence_calibrated']:.2%}")
                st.caption(f"Model {result['model_version']} · {result['inference_ms']:.1f} ms inference")
                st.write("Calibration uses the dedicated calibration partition to align confidence with observed correctness. Model confidence cannot establish an individual medical probability.")
                st.table([{"Class code": key, "Calibrated probability": f"{value:.2%}"} for key, value in result["probabilities"].items()])
                st.subheader("Grad-CAM explanation")
                if not result["grad_cam_has_positive_signal"]:
                    st.write("Grad-CAM detected no positive activation for this prediction.")
                columns = st.columns(3)
                columns[0].image(preview, caption="Original")
                columns[1].image(base64.b64decode(result["heatmap_png"]), caption="Grad-CAM heatmap")
                columns[2].image(base64.b64decode(result["overlay_png"]), caption="Grad-CAM overlay")
                st.caption("Highlighted regions indicate areas that influenced the model's prediction. They do not confirm the presence or boundaries of a disease.")
                st.info(DISCLAIMER)

with evaluation:
    try:
        report = json.loads((ARTIFACTS / "evaluation.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        st.info("Evaluation results are not available yet.")
    except (OSError, ValueError):
        st.error("The evaluation report could not be read.")
    else:
        st.json(report, expanded=False)
        for name, caption in [
            ("confusion_matrix.png", "Test confusion matrix"),
            ("reliability.png", "Test reliability before and after calibration"),
            ("learning_curves.png", "Training and validation learning curves"),
        ]:
            if (ARTIFACTS / name).is_file():
                st.image(str(ARTIFACTS / name), caption=caption)
