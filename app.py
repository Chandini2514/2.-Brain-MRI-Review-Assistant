import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import hashlib
import json
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError
from reportlab.pdfbase.pdfdoc import PDFError
from reportlab.platypus.doctemplate import LayoutError

from auth import (
    authenticate_user,
    change_password,
    register_user,
    update_profile_name,
)
from database import (
    build_history_csv,
    clear_user_predictions,
    count_user_predictions,
    delete_user_prediction,
    get_user_profile,
    initialize_database,
    list_user_predictions,
    save_prediction,
)
from explainability import generate_gradcam
from inference import predict_images
from pdf_report import MANUAL_CONFIRMATION_NOTE, build_prediction_pdf


# Streamlit cleanup triggers this false positive although Keras uses compat.v1.
class _KerasClearSessionWarningFilter(logging.Filter):
    def __init__(self) -> None:
        super().__init__("brain-mri-keras-clear-session")

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage().replace("\\", "/").lower()
        return not (
            record.name == "tensorflow"
            and "/keras/src/backend/common/global_state.py:" in message
            and (
                "the name tf.reset_default_graph is deprecated. "
                "please use tf.compat.v1.reset_default_graph instead."
            )
            in message
        )


_tensorflow_logger = logging.getLogger("tensorflow")
if not any(
    getattr(logger_filter, "name", None) == "brain-mri-keras-clear-session"
    for logger_filter in _tensorflow_logger.filters
):
    _tensorflow_logger.addFilter(_KerasClearSessionWarningFilter())


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "brain_mri_model.keras"
DATASET_DIR = PROJECT_DIR.parent / "Dataset" / "Training"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
EVALUATION_PATH = OUTPUTS_DIR / "validation_results.json"
TEST_EVALUATION_PATH = OUTPUTS_DIR / "test_results.json"
TRAINING_HISTORY_PATH = OUTPUTS_DIR / "training_history.json"
SPLIT_MANIFEST_PATH = OUTPUTS_DIR / "data_split.json"
CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "confusion_matrix.png"
VALIDATION_CONFUSION_MATRIX_PATH = OUTPUTS_DIR / "validation_confusion_matrix.png"
CLASS_NAMES_PATH = PROJECT_DIR / "models" / "class_names.json"
IMAGE_SIZE = (224, 224)
EXPECTED_CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]


def load_class_names() -> list[str]:
    if not CLASS_NAMES_PATH.is_file():
        return EXPECTED_CLASS_NAMES.copy()
    class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    if class_names != EXPECTED_CLASS_NAMES:
        raise ValueError(
            "models/class_names.json does not match the class order expected "
            f"by this app: {EXPECTED_CLASS_NAMES}"
        )
    return class_names


CLASS_NAMES = load_class_names()
MRI_VERIFICATION_WARNING = (
    "MRI image verification is not currently available. Please ensure that "
    "you are uploading a brain MRI scan."
)
CLASS_DIRECTORIES = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}
CATEGORY_DESCRIPTIONS = {
    "Glioma": "Images assigned to the dataset's glioma category.",
    "Meningioma": "Images assigned to the dataset's meningioma category.",
    "No Tumor": "Images assigned to the dataset's notumor category.",
    "Pituitary": "Images assigned to the dataset's pituitary category.",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
DISCLAIMER = (
    "This application is developed for educational and research purposes only. "
    "Its predictions are not medical diagnoses. Please consult a qualified "
    "radiologist or healthcare professional for medical interpretation."
)
MRI_ANALYSIS_DISCLAIMER = (
    "This project is an educational AI research prototype. It is not a medical "
    "diagnostic system. Predictions may be incorrect and must not be used for "
    "medical decisions. All findings require review by a qualified radiologist."
)
VALIDATION_ACCURACY_EXPLANATION = (
    "Validation accuracy represents the model's performance on the validation "
    "dataset used during model development. It is not independent test accuracy "
    "or proof of clinical performance. Independent evaluation on unseen test "
    "images is required for a more reliable assessment."
)

st.set_page_config(
    page_title="Brain MRI Review Assistant",
    page_icon=":material/neurology:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_css() -> None:
    css_paths = [PROJECT_DIR / "style.css"]
    if st.session_state.get("dark_theme", False):
        css_paths.append(PROJECT_DIR / "style_dark.css")
    css = "\n".join(
        path.read_text(encoding="utf-8") for path in css_paths if path.is_file()
    )
    if css:
        st.html(f"<style>{css}</style>")


@st.cache_resource
def load_model(model_path: str) -> tf.keras.Model:
    model = tf.keras.models.load_model(model_path)
    if model.input_shape != (None, IMAGE_SIZE[0], IMAGE_SIZE[1], 3):
        raise ValueError(
            "The saved model input shape does not match the expected "
            f"(None, {IMAGE_SIZE[0]}, {IMAGE_SIZE[1]}, 3) image input."
        )
    if model.output_shape != (None, len(CLASS_NAMES)):
        raise ValueError(
            f"The saved model must return {len(CLASS_NAMES)} class scores."
        )
    return model


@st.cache_data
def get_dataset_statistics(dataset_path: str) -> dict[str, int] | None:
    path = Path(dataset_path)
    if not path.is_dir():
        return None

    counts = {directory: 0 for directory in CLASS_DIRECTORIES}
    for directory in counts:
        category_path = path / directory
        if category_path.is_dir():
            counts[directory] = sum(
                1
                for image_path in category_path.iterdir()
                if image_path.is_file()
                and image_path.suffix.lower() in IMAGE_EXTENSIONS
            )
    return counts


def read_uploaded_image(uploaded_file) -> Image.Image:
    uploaded_file.seek(0)
    with Image.open(uploaded_file) as opened_image:
        opened_image.load()
        return ImageOps.exif_transpose(opened_image).convert("RGB")


def predict_image(model: tf.keras.Model, image: Image.Image) -> dict:
    return predict_images(model, [image], CLASS_NAMES, IMAGE_SIZE)[0]


def add_score_comparison(report_row: dict, probabilities: list[float]) -> None:
    scores = np.asarray(probabilities, dtype=np.float64)
    if scores.shape != (len(CLASS_NAMES),):
        raise ValueError("Prediction report has an unexpected number of class scores.")
    predicted_index = int(np.argmax(scores))
    alternative_scores = scores.copy()
    alternative_scores[predicted_index] = -np.inf
    alternative_index = int(np.argmax(alternative_scores))
    report_row["Next-highest category"] = CLASS_NAMES[alternative_index]
    report_row["Next-highest score (%)"] = scores[alternative_index] * 100
    report_row["Top-two score gap (percentage points)"] = (
        scores[predicted_index] - scores[alternative_index]
    ) * 100


def build_prediction_report_csv(result: dict) -> bytes:
    report_row = {
        "Image filename": result["filename"],
        "Predicted category": result["predicted_class"],
        "Confidence (%)": result["confidence"] * 100,
        "MRI image verification": MANUAL_CONFIRMATION_NOTE,
    }
    add_score_comparison(report_row, result["probabilities"])
    report_row.update(
        {
            f"Probability - {class_name} (%)": probability * 100
            for class_name, probability in zip(
                CLASS_NAMES, result["probabilities"]
            )
        }
    )
    report_row["Prediction timestamp"] = result["timestamp"]
    return pd.DataFrame([report_row]).to_csv(index=False).encode("utf-8")


def render_category_information(
    dataset_stats: dict[str, int] | None = None,
) -> None:
    category_columns = st.columns(4)
    for column, (directory, class_name) in zip(
        category_columns, CLASS_DIRECTORIES.items()
    ):
        with column.container(border=True):
            st.markdown(f"**{class_name}**")
            st.write(CATEGORY_DESCRIPTIONS[class_name])
            if dataset_stats is not None:
                st.caption(f"{dataset_stats[directory]:,} training images")
    st.caption(
        "These names are dataset labels used by the model, not verified medical diagnoses."
    )


def render_dataset_split_explorer() -> None:
    st.subheader("Dataset split breakdown")
    try:
        split_info = load_dataset_split_summary()
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        st.error(f"Saved dataset split summary could not be read: {error}")
        return
    if split_info is None:
        st.info(
            "No saved split manifest is available. Run `python train.py` to "
            "create the reproducible dataset split summary."
        )
        return

    split_names = ("train", "validation", "test")
    split_labels = {
        "train": "Training",
        "validation": "Validation",
        "test": "Independent test",
    }
    split_rows = []
    for split_name in split_names:
        details = split_info["splits"][split_name]
        split_rows.append(
            {
                "Split": split_labels[split_name],
                "Images": details["samples"],
                "Share (%)": details["percentage"],
                **details["classes"],
            }
        )

    split_df = pd.DataFrame(split_rows)
    st.caption(
        f"Counts from the saved stratified split manifest (random seed "
        f"{split_info['seed']}). Exact duplicate image files were grouped "
        "together to reduce split leakage."
    )
    st.dataframe(
        split_df,
        hide_index=True,
        column_config={
            "Split": st.column_config.TextColumn("Split"),
            "Images": st.column_config.NumberColumn("Images", format="%d"),
            "Share (%)": st.column_config.NumberColumn("Share (%)", format="%.2f"),
            **{
                class_name: st.column_config.NumberColumn(class_name, format="%d")
                for class_name in CLASS_NAMES
            },
        },
        alt="Actual image counts per class in the saved training, validation, and independent test splits",
    )
    st.download_button(
        "Download dataset split summary (CSV)",
        data=split_df.to_csv(index=False).encode("utf-8"),
        file_name="brain_mri_dataset_split_summary.csv",
        mime="text/csv",
        icon=":material/download:",
        key="download_dataset_split_summary",
    )

    dark_theme = st.session_state.get("dark_theme", False)
    chart_text_color = "#E8F0F8" if dark_theme else "#17324D"
    chart_grid_color = "#36516B" if dark_theme else "#D8E5F2"
    category_colors = (
        ["#60A5FA", "#FBBF24", "#34D399", "#C4B5FD"]
        if dark_theme
        else ["#2563EB", "#B45309", "#0F766E", "#7C3AED"]
    )
    st.echarts_chart(
        {
            "dataset": {"source": split_df},
            "backgroundColor": "transparent",
            "textStyle": {"color": chart_text_color},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "legend": {"data": CLASS_NAMES},
            "grid": {"left": "6%", "right": "4%", "top": "14%", "bottom": "12%"},
            "xAxis": {
                "type": "category",
                "axisLabel": {"color": chart_text_color},
            },
            "yAxis": {
                "type": "value",
                "name": "Images",
                "axisLabel": {"color": chart_text_color},
                "splitLine": {"lineStyle": {"color": chart_grid_color}},
            },
            "series": [
                {
                    "type": "bar",
                    "name": class_name,
                    "stack": "dataset",
                    "itemStyle": {"color": category_colors[index]},
                    "encode": {"x": "Split", "y": class_name},
                }
                for index, class_name in enumerate(CLASS_NAMES)
            ],
        },
        height=330,
        alt="Stacked bar chart of real per-class image counts across training, validation, and independent test splits",
    )


def logout_user() -> None:
    st.session_state["authenticated_user"] = None
    st.session_state["analysis_result"] = None
    st.session_state["gradcam_result"] = None
    st.session_state["mri_upload_confirmed"] = False
    st.session_state["show_profile_view"] = False
    st.session_state["pending_history_delete_id"] = None
    st.session_state["pending_history_clear"] = False
    st.session_state["show_auth_screen"] = False
    for key in (
        "profile_current_password",
        "profile_new_password",
        "profile_confirm_password",
        "profile_full_name_reset",
    ):
        st.session_state.pop(key, None)
    st.session_state.pop("history_notice", None)
    st.session_state.pop("auth_notice", None)
    st.session_state.pop("profile_notice", None)
    st.session_state.pop("clear_profile_password_fields", None)


def open_profile_view() -> None:
    st.session_state["show_profile_view"] = True
    st.session_state["show_auth_screen"] = False
    st.session_state["navigation_page"] = "Home"


def close_navigation_overlays() -> None:
    st.session_state["show_profile_view"] = False
    st.session_state["show_auth_screen"] = False


def open_auth_screen() -> None:
    st.session_state["show_auth_screen"] = True
    st.session_state["show_profile_view"] = False
    st.session_state["navigation_page"] = "Home"


def return_to_home() -> None:
    st.session_state["show_auth_screen"] = False
    st.session_state["show_profile_view"] = False
    st.session_state["navigation_page"] = "Home"


def render_sidebar_account(database_error: str | None) -> None:
    if database_error:
        st.error(f"Account database is unavailable: {database_error}")
        return

    user = st.session_state.get("authenticated_user")
    if user is not None:
        st.caption(f"Signed in as **{user.get('full_name') or user['email']}**")
        st.caption(user["email"])
        st.button(
            "My profile",
            icon=":material/account_circle:",
            key="open_profile_view",
            on_click=open_profile_view,
        )
        notice = st.session_state.pop("auth_notice", None)
        if notice:
            st.caption(notice)
        st.button(
            "Log out",
            icon=":material/logout:",
            key="logout_button",
            on_click=logout_user,
        )
        return

    st.button(
        "Log in / Register",
        icon=":material/login:",
        key="open_auth_screen_button",
        on_click=open_auth_screen,
    )


def render_auth_screen(database_error: str | None) -> None:
    st.space("large")
    _, form_column, _ = st.columns([1, 1.2, 1])
    with form_column:
        with st.container(border=True):
            mode = st.segmented_control(
                "Account",
                options=["Log in", "Register"],
                default="Log in",
                key="auth_screen_mode",
                width="stretch",
            )
            st.title(
                "Welcome back" if mode == "Log in" else "Create your account",
                icon=":material/neurology:",
                text_alignment="center",
            )
            st.caption(
                "Sign in to analyze MRI scans and manage your private prediction history.",
                text_alignment="center",
            )
            if database_error:
                st.error(f"Account database is unavailable: {database_error}")
            else:
                with st.form("centered_auth_form"):
                    full_name = ""
                    if mode == "Register":
                        full_name = st.text_input(
                            "Full Name",
                            max_chars=100,
                            key="auth_full_name",
                        )
                    email = st.text_input(
                        "Email Address",
                        max_chars=254,
                        key="auth_email",
                    )
                    password = st.text_input(
                        "Password",
                        type="password",
                        max_chars=256,
                        key="auth_password",
                    )
                    password_confirmation = ""
                    if mode == "Register":
                        password_confirmation = st.text_input(
                            "Confirm Password",
                            type="password",
                            max_chars=256,
                            key="auth_password_confirmation",
                        )
                    submitted = st.form_submit_button(
                        "Create Account" if mode == "Register" else "Log In",
                        type="primary",
                        width="stretch",
                        key="auth_screen_submit",
                    )

                if mode == "Register":
                    st.caption(
                        "Passwords must be at least 12 characters. They are "
                        "stored as salted PBKDF2 hashes."
                    )

                if submitted:
                    try:
                        if mode == "Register":
                            if password != password_confirmation:
                                raise ValueError(
                                    "The password confirmation does not match."
                                )
                            user = register_user(full_name, email, password)
                            st.session_state["auth_notice"] = (
                                "Account created and signed in."
                            )
                        else:
                            user = authenticate_user(email, password)
                            if user is None:
                                st.error("Email address or password is incorrect.")
                                user = None
                            else:
                                st.session_state["auth_notice"] = (
                                    "Signed in successfully."
                                )
                        if user is not None:
                            st.session_state["authenticated_user"] = user
                            st.session_state["show_auth_screen"] = False
                            st.rerun()
                    except (ValueError, sqlite3.Error) as error:
                        st.error(f"Account action could not be completed: {error}")

            st.button(
                "Back to Home",
                key="auth_back_home",
                width="stretch",
                on_click=return_to_home,
            )


def _format_account_created_at(value: str) -> str:
    try:
        created_at = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    if created_at.tzinfo is not None:
        created_at = created_at.astimezone()
    return created_at.strftime("%B %d, %Y at %I:%M %p %Z").strip()


def render_user_profile() -> None:
    user = st.session_state.get("authenticated_user")
    if user is None:
        st.error("Sign in to access your account profile.")
        return

    user_id = int(user["id"])
    try:
        profile = get_user_profile(user_id)
    except sqlite3.Error as error:
        st.error(f"Your profile could not be loaded: {error}")
        return
    if profile is None:
        st.error("This account could not be found. Please sign in again.")
        return

    st.title("User profile", icon=":material/account_circle:")
    st.caption("Manage your account details and password.")
    st.button(
        "Back to Home Dashboard",
        icon=":material/arrow_back:",
        key="profile_back_home",
        on_click=return_to_home,
    )
    notice = st.session_state.pop("profile_notice", None)
    if notice:
        st.success(notice)

    with st.container(border=True):
        st.subheader("Account information")
        st.text(f"Full name: {profile['full_name'] or 'Not set'}")
        st.text(f"Email address: {profile['email'] or 'Unavailable'}")
        st.text(
            "Account created: "
            + _format_account_created_at(profile["created_at"])
        )

    name_key = f"profile_full_name_{user_id}"
    reset_name = st.session_state.pop("profile_full_name_reset", None)
    if reset_name is not None:
        st.session_state[name_key] = reset_name
    elif name_key not in st.session_state:
        st.session_state[name_key] = profile["full_name"] or ""

    if st.session_state.pop("clear_profile_password_fields", False):
        for key in (
            "profile_current_password",
            "profile_new_password",
            "profile_confirm_password",
        ):
            st.session_state[key] = ""

    st.subheader("Update your profile")
    with st.form("profile_name_form"):
        st.text_input(
            "Full name",
            max_chars=100,
            key=name_key,
        )
        name_submitted = st.form_submit_button(
            "Save name",
            type="primary",
            icon=":material/save:",
        )
    if name_submitted:
        try:
            updated_profile = update_profile_name(
                user_id,
                st.session_state[name_key],
            )
            st.session_state["authenticated_user"] = {
                "id": updated_profile["id"],
                "full_name": updated_profile["full_name"],
                "email": updated_profile["email"],
            }
            st.session_state["profile_full_name_reset"] = (
                updated_profile["full_name"]
            )
            st.session_state["profile_notice"] = "Your name has been updated."
            st.rerun()
        except (ValueError, sqlite3.Error) as error:
            st.error(f"Your profile could not be updated: {error}")

    st.subheader("Change password")
    st.caption(
        "Enter your current password to verify your identity. Passwords remain "
        "stored as salted PBKDF2 hashes."
    )
    with st.form("profile_password_form"):
        st.text_input(
            "Current password",
            type="password",
            max_chars=256,
            key="profile_current_password",
        )
        st.text_input(
            "New password",
            type="password",
            max_chars=256,
            key="profile_new_password",
        )
        st.text_input(
            "Confirm new password",
            type="password",
            max_chars=256,
            key="profile_confirm_password",
        )
        password_submitted = st.form_submit_button(
            "Change password",
            type="primary",
            icon=":material/lock_reset:",
        )
    if password_submitted:
        current_password = st.session_state["profile_current_password"]
        new_password = st.session_state["profile_new_password"]
        confirmation = st.session_state["profile_confirm_password"]
        if new_password != confirmation:
            st.error("The new password confirmation does not match.")
        else:
            try:
                change_password(user_id, current_password, new_password)
                st.session_state["clear_profile_password_fields"] = True
                st.session_state["profile_notice"] = (
                    "Your password has been changed successfully."
                )
                st.rerun()
            except (ValueError, sqlite3.Error) as error:
                st.error(f"Your password could not be changed: {error}")


def render_prediction_history() -> None:
    st.subheader("Prediction history")
    st.caption(
        "Only saved prediction details are stored; uploaded MRI images are not. "
        "Model results are educational outputs, not diagnoses."
    )
    user = st.session_state.get("authenticated_user")
    if user is None:
        st.info("Sign in to view your private prediction history.")
        st.button(
            "Log in or register",
            icon=":material/login:",
            key="history_auth_cta",
            on_click=open_auth_screen,
        )
        return

    user_id = int(user["id"])
    try:
        predictions = list_user_predictions(user_id)
    except (sqlite3.Error, ValueError, json.JSONDecodeError) as error:
        st.error(f"Prediction history could not be loaded: {error}")
        return
    try:
        history_csv = build_history_csv(predictions, CLASS_NAMES)
    except (KeyError, TypeError, ValueError) as error:
        st.error(f"Prediction history export could not be prepared: {error}")
        return

    notice = st.session_state.pop("history_notice", None)
    if notice:
        level, message = notice
        if level == "success":
            st.success(message)
        else:
            st.info(message)

    if not predictions:
        st.info("You do not have any saved predictions yet.")
        return

    st.download_button(
        "Download History as CSV",
        data=history_csv,
        file_name="brain_mri_prediction_history.csv",
        mime="text/csv",
        icon=":material/download:",
        key="download_prediction_history_csv",
    )

    clear_pending = st.session_state.get("pending_history_clear", False)
    if clear_pending:
        st.warning(
            f"This will permanently delete all {len(predictions)} saved "
            "predictions for your account.",
            title="Confirm clearing your history",
        )
        confirm_column, cancel_column = st.columns(2)
        with confirm_column:
            if st.button(
                "Confirm Clear All History",
                type="primary",
                key="confirm_clear_all_history",
            ):
                try:
                    deleted_count = clear_user_predictions(user_id)
                    st.session_state["pending_history_clear"] = False
                    st.session_state["pending_history_delete_id"] = None
                    st.session_state["history_notice"] = (
                        "success",
                        f"Cleared {deleted_count} saved prediction(s).",
                    )
                    st.rerun()
                except sqlite3.Error as error:
                    st.error(f"History could not be cleared: {error}")
        with cancel_column:
            if st.button("Cancel", key="cancel_clear_all_history"):
                st.session_state["pending_history_clear"] = False
                st.rerun()
    else:
        if st.button(
            "Clear All History",
            icon=":material/delete_sweep:",
            type="secondary",
            key="request_clear_all_history",
            disabled=not predictions
            or st.session_state.get("pending_history_delete_id") is not None,
        ):
            st.session_state["pending_history_clear"] = True
            st.session_state["pending_history_delete_id"] = None
            st.rerun()

    pending_delete_id = st.session_state.get("pending_history_delete_id")
    for prediction in predictions:
        prediction_id = prediction["prediction_id"]
        with st.container(border=True):
            details_column, action_column = st.columns([5, 1])
            with details_column:
                st.text(f"Image filename: {prediction['image_filename']}")
                st.caption(
                    f"{prediction['predicted_category']} · "
                    f"{prediction['confidence'] * 100:.2f}% confidence · "
                    f"{prediction['predicted_at']}"
                )
                st.text(
                    "Review status: "
                    + (prediction.get("review_status") or "Not recorded")
                )
                st.caption(f"Prediction ID: {prediction_id}")
            with action_column:
                if st.button(
                    "Delete",
                    icon=":material/delete:",
                    key=f"delete_prediction_{prediction_id}",
                    disabled=clear_pending,
                ):
                    st.session_state["pending_history_delete_id"] = prediction_id
                    st.session_state["pending_history_clear"] = False
                    st.rerun()

            if pending_delete_id == prediction_id:
                st.warning(
                    "Delete this saved prediction?",
                    title="Confirm deletion",
                )
                confirm_column, cancel_column = st.columns(2)
                with confirm_column:
                    if st.button(
                        "Confirm Delete",
                        type="primary",
                        key=f"confirm_delete_{prediction_id}",
                    ):
                        try:
                            deleted = delete_user_prediction(user_id, prediction_id)
                            st.session_state["pending_history_delete_id"] = None
                            st.session_state["history_notice"] = (
                                ("success", "Saved prediction deleted.")
                                if deleted
                                else ("info", "That saved prediction no longer exists.")
                            )
                            st.rerun()
                        except sqlite3.Error as error:
                            st.error(f"Prediction could not be deleted: {error}")
                with cancel_column:
                    if st.button(
                        "Cancel",
                        key=f"cancel_delete_{prediction_id}",
                    ):
                        st.session_state["pending_history_delete_id"] = None
                        st.rerun()

            with st.expander(f"Probability scores · {prediction_id[:8]}"):
                probability_columns = st.columns(len(CLASS_NAMES))
                for column, class_name, score in zip(
                    probability_columns,
                    CLASS_NAMES,
                    prediction["probabilities"],
                ):
                    column.metric(class_name, f"{score * 100:.2f}%")


def render_save_prediction_action(result: dict) -> None:
    user = st.session_state.get("authenticated_user")
    if result.get("prediction_id"):
        st.success("This prediction is saved to your history.")
        return
    if user is None:
        st.button(
            "Save to History",
            disabled=True,
            help="Log in or register in the sidebar to save this prediction.",
            key="save_prediction_to_history",
        )
        st.info("Log in or register in the sidebar to save this prediction.")
        return

    if st.button(
        "Save to History",
        icon=":material/bookmark_add:",
        type="primary",
        key="save_prediction_to_history",
    ):
        try:
            prediction_id = save_prediction(
                user_id=int(user["id"]),
                image_filename=result["filename"],
                predicted_category=result["predicted_class"],
                confidence=result["confidence"],
                probabilities=result["probabilities"],
                predicted_at=result["timestamp"],
                review_status=result["review_status"],
            )
            result["prediction_id"] = prediction_id
            st.session_state["analysis_result"] = result
            st.rerun()
        except (sqlite3.Error, ValueError, TypeError) as error:
            st.error(f"Prediction could not be saved to history: {error}")


def load_evaluation_results() -> dict | None:
    if not EVALUATION_PATH.is_file():
        return None
    with EVALUATION_PATH.open("r", encoding="utf-8") as results_file:
        results = json.load(results_file)
    if results.get("evaluation_type") != "validation":
        raise ValueError("The saved evaluation results are not validation results.")
    required_keys = {
        "validation_accuracy",
        "validation_loss",
        "validation_samples",
        "class_names",
        "classification_report",
        "confusion_matrix",
    }
    missing_keys = required_keys.difference(results)
    if missing_keys:
        raise ValueError(
            "Saved validation results are incomplete; missing: "
            + ", ".join(sorted(missing_keys))
        )
    if results["class_names"] != CLASS_NAMES:
        raise ValueError("Saved validation classes do not match the app categories.")
    return results


def load_test_evaluation_results() -> dict | None:
    if not TEST_EVALUATION_PATH.is_file():
        return None
    results = json.loads(TEST_EVALUATION_PATH.read_text(encoding="utf-8"))
    required_keys = {
        "evaluation_type",
        "samples",
        "loss",
        "accuracy",
        "class_names",
        "classification_report",
        "confusion_matrix",
    }
    missing_keys = required_keys.difference(results)
    if missing_keys:
        raise ValueError(
            "Saved independent test results are incomplete; missing: "
            + ", ".join(sorted(missing_keys))
        )
    if results["evaluation_type"] != "independent_test":
        raise ValueError("Saved test results are not labeled independent_test.")
    if results["class_names"] != CLASS_NAMES:
        raise ValueError("Saved test classes do not match the app categories.")
    return results


def load_training_history() -> dict | None:
    if not TRAINING_HISTORY_PATH.is_file():
        return None
    results = json.loads(TRAINING_HISTORY_PATH.read_text(encoding="utf-8"))
    required_metrics = {"accuracy", "loss", "val_accuracy", "val_loss"}
    best_metrics = results.get("best_metrics", {})
    if not required_metrics.issubset(best_metrics):
        raise ValueError("Saved training history is missing required best-epoch metrics.")
    history = results.get("history", {})
    for metric_name in required_metrics:
        if metric_name not in history or not history[metric_name]:
            raise ValueError(
                f"Saved training history does not contain {metric_name!r} values."
            )
    return results


def load_dataset_split_summary() -> dict | None:
    if not SPLIT_MANIFEST_PATH.is_file():
        return None
    manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("class_names") != CLASS_NAMES:
        raise ValueError("Saved dataset split class order does not match the model.")
    if Path(manifest.get("dataset_path", "")).resolve() != DATASET_DIR.resolve():
        raise ValueError("Saved dataset split points to a different dataset path.")

    split_summary = manifest.get("split_summary")
    required_splits = {"train", "validation", "test"}
    if not isinstance(split_summary, dict) or set(split_summary) != required_splits:
        raise ValueError("Saved dataset split summary is incomplete.")
    for split_name, details in split_summary.items():
        if not isinstance(details, dict):
            raise ValueError(f"Saved details are invalid for the {split_name} split.")
        class_counts = details.get("classes")
        if not isinstance(class_counts, dict) or set(class_counts) != set(CLASS_NAMES):
            raise ValueError(f"Class counts are incomplete for the {split_name} split.")
        if any(
            not isinstance(count, int) or isinstance(count, bool) or count < 0
            for count in class_counts.values()
        ):
            raise ValueError(f"Class counts are invalid for the {split_name} split.")
        sample_count = details.get("samples")
        if not isinstance(sample_count, int) or isinstance(sample_count, bool):
            raise ValueError(f"Image count is invalid for the {split_name} split.")
        if sum(class_counts.values()) != details.get("samples"):
            raise ValueError(f"Class counts do not match samples in {split_name}.")
        percentage = details.get("percentage")
        if (
            not isinstance(percentage, (int, float))
            or isinstance(percentage, bool)
            or not 0 <= percentage <= 100
        ):
            raise ValueError(f"Split percentage is invalid for {split_name}.")
    return {"seed": manifest.get("seed"), "splits": split_summary}


def clear_previous_result() -> None:
    st.session_state["analysis_result"] = None
    st.session_state["gradcam_result"] = None
    st.session_state["mri_upload_confirmed"] = False


def clear_analysis_result() -> None:
    st.session_state["analysis_result"] = None
    st.session_state["gradcam_result"] = None


def reset_analysis() -> None:
    st.session_state["upload_version"] = st.session_state.get("upload_version", 0) + 1
    st.session_state["analysis_result"] = None
    st.session_state["gradcam_result"] = None
    st.session_state["mri_upload_confirmed"] = False


def clear_batch_result() -> None:
    st.session_state["batch_analysis_results"] = []
    st.session_state["batch_analysis_errors"] = []
    st.session_state["batch_saved_result_keys_by_user"] = {}


def go_to_analysis() -> None:
    st.session_state["navigation_page"] = "MRI Analysis"


def go_to_about_project() -> None:
    st.session_state["navigation_page"] = "About Project"


def render_home(dataset_stats: dict[str, int] | None) -> None:
    st.title("Brain MRI Review Assistant", icon=":material/neurology:")
    st.caption("Educational brain-MRI CNN prototype")
    user = st.session_state.get("authenticated_user")
    with st.container(key="home_welcome_card", width="stretch"):
        if user is not None:
            display_name = user.get("full_name") or user.get("email") or "there"
            st.subheader("Welcome back", icon=":material/waving_hand:")
            st.text(f"Welcome back, {display_name}.")
            st.caption(
                "Your dashboard and saved prediction count are private to your account."
            )
        else:
            st.subheader("Welcome", icon=":material/waving_hand:")
            st.caption(
                "Explore the educational prototype. Sign in to access MRI analysis "
                "and your private prediction history."
            )
    st.space("xsmall")
    st.markdown(
        """
        <section class="mri-hero">
            <p class="mri-eyebrow">Educational research prototype</p>
            <p class="mri-hero-copy">
                A guided workspace for a trained CNN and its four dataset
                categories. Single-image and batch predictions require manual
                confirmation that each upload is a brain MRI scan.
            </p>
            <p class="mri-hero-note">
                MRI image verification is not currently available. Manual
                confirmation is not automatic MRI verification.
            </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    st.space("xsmall")
    st.subheader("Project overview")
    st.space("xsmall")
    total_images = (
        sum(dataset_stats.values()) if dataset_stats is not None else None
    )
    saved_prediction_count = None
    prediction_count_error = None
    if user is not None:
        try:
            saved_prediction_count = count_user_predictions(int(user["id"]))
        except (sqlite3.Error, TypeError, ValueError) as error:
            prediction_count_error = str(error)

    with st.grid("auto", min_column_width=190, gap="small"):
        st.metric(
            "Total dataset images",
            f"{total_images:,}" if total_images is not None else "Unavailable",
            icon=":material/image:",
            border=True,
        )
        st.metric(
            "Total image categories",
            len(CLASS_NAMES),
            icon=":material/category:",
            border=True,
        )
        st.metric(
            "Model",
            "Custom CNN",
            icon=":material/neurology:",
            border=True,
        )
        st.metric(
            "Input size",
            "224 x 224 x 3",
            icon=":material/photo_size_select_large:",
            border=True,
        )
        st.metric(
            "Saved predictions",
            (
                f"{saved_prediction_count:,}"
                if saved_prediction_count is not None
                else "Sign in"
                if user is None
                else "Unavailable"
            ),
            icon=":material/bookmark:",
            help=(
                "Only saved records belonging to your signed-in account are counted."
                if user is not None
                else "Sign in to see your private saved-prediction count."
            ),
            border=True,
        )
    if prediction_count_error:
        st.warning(
            "Your saved-prediction count could not be loaded: "
            f"{prediction_count_error}"
        )

    try:
        evaluation_results = load_evaluation_results()
    except (
        OSError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        evaluation_results = None
        st.warning(f"Saved validation results could not be read: {error}")
    try:
        training_results = load_training_history()
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        training_results = None
        st.warning(f"Saved training history could not be read: {error}")
    training_accuracy = (
        training_results["best_metrics"]["accuracy"]
        if training_results is not None
        else None
    )
    st.space("small")
    with st.grid("auto", min_column_width=220, gap="small"):
        st.metric(
            "Training accuracy",
            f"{training_accuracy * 100:.2f}%"
            if training_accuracy is not None
            else "Unavailable",
            icon=":material/model_training:",
            border=True,
            help=(
                "Accuracy at the best validation-loss epoch from saved training history."
                if training_results is not None
                else "No saved training history is available; no value is inferred."
            ),
        )
        st.metric(
            "Validation accuracy",
            (
                f"{evaluation_results['validation_accuracy'] * 100:.2f}%"
                if evaluation_results is not None
                else "Unavailable"
            ),
            icon=":material/verified:",
            border=True,
            help="Measured validation accuracy from outputs/validation_results.json.",
        )
        st.metric(
            "Saved model file",
            "Found" if MODEL_PATH.is_file() else "Not found",
            icon=(
                ":material/check_circle:"
                if MODEL_PATH.is_file()
                else ":material/error:"
            ),
            border=True,
        )
    if training_results is None:
        st.info(
            "Saved training history is unavailable; training accuracy is not reported."
        )
    else:
        st.caption(
            f"Training accuracy is from epoch {training_results['best_epoch']} "
            "selected by validation loss. Training and validation results are "
            "not independent test performance."
        )
        st.caption(
            "Metrics shown here come from the latest saved run. Earlier "
            "preliminary figures are not substituted for these measured results."
        )
    if dataset_stats is None:
        st.info(
            "Dataset counts are unavailable. The app expects the dataset at "
            f"`{DATASET_DIR}`. You can still review the model, but predictions "
            "require manual confirmation that an upload is a brain MRI scan."
        )

    with st.container(key="home_objective_card", width="stretch"):
        st.subheader("Project objective")
        st.write(
            "Demonstrate a transparent, educational workflow around a custom CNN "
            "trained on four brain-MRI dataset labels, while avoiding unsupported "
            "medical claims."
        )

    with st.container(key="home_workflow_card", width="stretch"):
        st.subheader("How the application works")
        workflow_columns = st.columns(3)
        workflow_steps = [
            ("01 · Dataset", "Review the four labeled categories and training counts."),
            ("02 · Model", "A custom CNN was trained with 224 × 224 RGB image inputs."),
            (
                "03 · Safety",
                "Manual confirmation is required; the app does not automatically verify MRI content.",
            ),
        ]
        for column, (heading, description) in zip(workflow_columns, workflow_steps):
            with column.container(border=True):
                st.markdown(f"**{heading}**")
                st.caption(description)

    with st.container(key="home_categories_card", width="stretch"):
        st.subheader("Supported MRI categories")
        render_category_information(dataset_stats)

    with st.container(key="home_highlights_card", width="stretch"):
        st.subheader("Model and project highlights")
        highlight_columns = st.columns(3)
        highlights = [
            (
                "Saved CNN model",
                "Preserved in the project; each image must be manually confirmed before inference.",
            ),
            (
                "Consistent image preparation",
                "Uploaded images are converted to RGB and resized to 224 × 224.",
            ),
            (
                "Transparent validation",
                "Performance is labeled as validation results, not independent test performance.",
            ),
        ]
        for column, (heading, description) in zip(highlight_columns, highlights):
            with column.container(border=True):
                st.markdown(f"**{heading}**")
                st.caption(description)

    st.warning(DISCLAIMER, icon=":material/health_and_safety:")
    st.subheader("Quick navigation", icon=":material/shortcut:")
    analysis_column, about_column = st.columns(2)
    analysis_column.button(
        "Open MRI analysis",
        icon=":material/arrow_forward:",
        type="primary",
        width="stretch",
        key="open_mri_analysis",
        on_click=go_to_analysis,
    )
    about_column.button(
        "About project",
        icon=":material/info:",
        width="stretch",
        key="open_about_project",
        on_click=go_to_about_project,
    )
    render_prediction_history()


def render_batch_analysis() -> None:
    with st.expander("Analyze multiple images", icon=":material/library_add:"):
        st.write(
            "Upload several images, preview each one, and confirm each file "
            "individually before analyzing the confirmed images together."
        )
        uploaded_files = st.file_uploader(
            "Choose MRI images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="batch_mri_image_upload",
            on_change=clear_batch_result,
            help="Select multiple JPG, JPEG, or PNG images.",
        )
        if uploaded_files:
            st.caption(
                "MRI type is not automatically verified. Unreadable and "
                "unconfirmed files will not be analyzed."
            )
            confirmed_images = []
            for index, uploaded_file in enumerate(uploaded_files):
                file_digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()[:16]
                try:
                    image = read_uploaded_image(uploaded_file)
                except (
                    UnidentifiedImageError,
                    Image.DecompressionBombError,
                    OSError,
                    ValueError,
                ) as error:
                    st.error(f"{uploaded_file.name} could not be opened: {error}")
                    continue

                with st.container(border=True):
                    preview_column, details_column = st.columns([1, 3])
                    with preview_column:
                        st.image(
                            image,
                            caption=uploaded_file.name,
                            width=180,
                        )
                    with details_column:
                        st.write(f"**{uploaded_file.name}**")
                        st.caption(
                            f"Image dimensions: {image.width} × {image.height} pixels"
                        )
                        confirmed = st.checkbox(
                            "I confirm this file is a brain MRI scan.",
                            key=f"batch_confirm_{index}_{file_digest}",
                            on_change=clear_batch_result,
                        )
                if confirmed:
                    confirmed_images.append(
                        {
                            "filename": uploaded_file.name,
                            "image": image,
                        }
                    )

            if not MODEL_PATH.is_file():
                st.error(f"The trained model file was not found at `{MODEL_PATH}`.")
            elif not confirmed_images:
                st.info("Confirm at least one readable image to enable batch analysis.")

            if st.button(
                "Analyze confirmed images",
                type="primary",
                icon=":material/analytics:",
                width="stretch",
                key="analyze_batch_images_button",
                disabled=not confirmed_images or not MODEL_PATH.is_file(),
            ):
                st.session_state["batch_analysis_results"] = []
                st.session_state["batch_analysis_errors"] = []
                try:
                    with st.spinner(
                        f"Analyzing {len(confirmed_images)} confirmed image(s)..."
                    ):
                        model = load_model(str(MODEL_PATH))
                        predictions = predict_images(
                            model,
                            [item["image"] for item in confirmed_images],
                            CLASS_NAMES,
                            IMAGE_SIZE,
                        )
                    timestamp = datetime.now().astimezone().isoformat(
                        timespec="seconds"
                    )
                    for item, result in zip(confirmed_images, predictions):
                        result["filename"] = item["filename"]
                        result["image_dimensions"] = (
                            item["image"].width,
                            item["image"].height,
                        )
                        result["review_status"] = MANUAL_CONFIRMATION_NOTE
                        result["timestamp"] = timestamp
                    st.session_state["batch_analysis_results"] = predictions
                except (
                    BadZipFile,
                    OSError,
                    ValueError,
                    tf.errors.OpError,
                ) as error:
                    st.session_state["batch_analysis_errors"] = [
                        f"Batch image analysis could not be completed: {error}"
                    ]

            for error in st.session_state.get("batch_analysis_errors", []):
                st.error(error)

            results = st.session_state.get("batch_analysis_results", [])
            if results:
                st.subheader("Batch prediction results")
                category_counts = pd.Series(
                    [result["predicted_class"] for result in results]
                ).value_counts()
                summary_columns = st.columns(3)
                summary_columns[0].metric("Images analyzed", len(results))
                summary_columns[1].metric(
                    "Average top model score",
                    f"{np.mean([result['confidence'] for result in results]) * 100:.2f}%",
                    help="Mean of the highest model output scores; this is not clinical certainty.",
                )
                summary_columns[2].metric(
                    "Most frequent category",
                    category_counts.index[0],
                    help=f"Predicted for {int(category_counts.iloc[0])} image(s) in this batch.",
                )
                st.caption(
                    "These are educational model outputs, not diagnoses. "
                    "Results are shown for this session and are not saved to "
                    "Prediction History automatically."
                )
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Image": result["filename"],
                                "Dimensions": (
                                    f"{result['image_dimensions'][0]} × "
                                    f"{result['image_dimensions'][1]}"
                                ),
                                "Predicted category": result["predicted_class"],
                                "Confidence (%)": round(
                                    result["confidence"] * 100, 2
                                ),
                            }
                            for result in results
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )
                csv_rows = []
                for result in results:
                    row = {
                        "Image": result["filename"],
                        "Dimensions": (
                            f"{result['image_dimensions'][0]} x "
                            f"{result['image_dimensions'][1]}"
                        ),
                        "Predicted category": result["predicted_class"],
                        "Confidence (%)": round(result["confidence"] * 100, 2),
                        "Review status": result["review_status"],
                    }
                    row.update(
                        {
                            f"Probability - {class_name} (%)": round(score * 100, 2)
                            for class_name, score in zip(
                                CLASS_NAMES, result["probabilities"]
                            )
                        }
                    )
                    csv_rows.append(row)
                st.download_button(
                    "Download batch results (CSV)",
                    data=pd.DataFrame(csv_rows).to_csv(index=False).encode("utf-8-sig"),
                    file_name="brain_mri_batch_predictions.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    key="download_batch_prediction_report",
                    width="stretch",
                )
                user = st.session_state.get("authenticated_user")
                saved_by_user = st.session_state.setdefault(
                    "batch_saved_result_keys_by_user", {}
                )
                user_key = str(user["id"]) if user is not None else None
                saved_keys = set(
                    saved_by_user.get(user_key, []) if user_key is not None else []
                )
                result_keys = [
                    hashlib.sha256(
                        (
                            result["filename"]
                            + "|"
                            + result["timestamp"]
                            + "|"
                            + ",".join(str(score) for score in result["probabilities"])
                        ).encode("utf-8")
                    ).hexdigest()
                    for result in results
                ]
                saved_count = sum(key in saved_keys for key in result_keys)
                if user is None:
                    st.info("Sign in to save batch predictions to your private history.")
                elif saved_count == len(results):
                    st.success(
                        f"All {saved_count} batch prediction(s) are saved to your history."
                    )
                else:
                    st.caption(
                        f"{saved_count} of {len(results)} batch prediction(s) saved."
                    )
                if st.button(
                    "Save batch to history",
                    icon=":material/bookmark_add:",
                    type="primary",
                    disabled=user is None or saved_count == len(results),
                    key="save_batch_predictions_to_history",
                    width="stretch",
                ):
                    updated_saved_keys = set(saved_keys)
                    saved_now = 0
                    save_errors = []
                    for result, result_key in zip(results, result_keys):
                        if result_key in updated_saved_keys:
                            continue
                        try:
                            save_prediction(
                                user_id=int(user["id"]),
                                image_filename=result["filename"],
                                predicted_category=result["predicted_class"],
                                confidence=result["confidence"],
                                probabilities=result["probabilities"],
                                predicted_at=result["timestamp"],
                                review_status=result["review_status"],
                            )
                        except (sqlite3.Error, ValueError, TypeError) as error:
                            save_errors.append(f"{result['filename']}: {error}")
                        else:
                            updated_saved_keys.add(result_key)
                            saved_now += 1
                    saved_by_user[user_key] = sorted(updated_saved_keys)
                    st.session_state["batch_saved_result_keys_by_user"] = saved_by_user
                    if saved_now:
                        st.success(
                            f"Saved {saved_now} batch prediction(s) to your history."
                        )
                    for save_error in save_errors:
                        st.error(f"Prediction could not be saved: {save_error}")
                for result in results:
                    with st.expander(
                        f"{result['filename']} · {result['predicted_class']} "
                        f"({result['confidence'] * 100:.2f}%)"
                    ):
                        st.caption(
                            "Manually confirmed by the user; this is not "
                            "automatic MRI verification."
                        )
                        st.dataframe(
                            pd.DataFrame(
                                {
                                    "MRI category": CLASS_NAMES,
                                    "Score (%)": [
                                        round(value * 100, 2)
                                        for value in result["probabilities"]
                                    ],
                                }
                            ),
                            hide_index=True,
                            width="stretch",
                        )


def render_analysis() -> None:
    st.title("MRI image analysis", icon=":material/image_search:")
    st.write(
        "Preview an image and, if it is a brain MRI scan, confirm that manually "
        "before requesting an educational category prediction."
    )
    st.warning(MRI_ANALYSIS_DISCLAIMER, icon=":material/health_and_safety:")
    st.warning(MRI_VERIFICATION_WARNING, icon=":material/image_not_supported:")

    render_batch_analysis()

    uploaded_file = st.file_uploader(
        "Upload a brain MRI image",
        type=["jpg", "jpeg", "png"],
        key=f"mri_image_upload_{st.session_state.get('upload_version', 0)}",
        on_change=clear_previous_result,
        help="Choose one JPG, JPEG, or PNG image.",
    )
    st.session_state.setdefault("analysis_result", None)

    if uploaded_file is None:
        st.info("Choose an image above to preview and review it.")
        return

    try:
        image = read_uploaded_image(uploaded_file)
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        ValueError,
    ) as error:
        st.error(f"This file could not be opened as an image: {error}")
        return

    preview_column, details_column = st.columns([1.2, 1], gap="large")
    with preview_column:
        st.subheader("Image preview")
        st.image(
            image,
            caption="Uploaded image, displayed in RGB",
            width="stretch",
            alt="Uploaded brain MRI image",
        )
    with details_column:
        st.subheader("Image details")
        with st.container(border=True):
            st.write(f"**Dimensions:** {image.width} × {image.height} pixels")
            st.write("**Color mode:** RGB")
            st.write("**Model input:** 224 × 224 × 3")
            st.caption(
                "The saved model includes its own input rescaling layer; "
                "image pixels are not normalized a second time."
            )
        confirmed = st.checkbox(
            "I confirm that this uploaded image is a brain MRI scan.",
            key="mri_upload_confirmed",
            on_change=clear_analysis_result,
        )
        st.caption(
            "Manual confirmation is not automatic MRI verification. The "
            "four-class model does not detect non-MRI images and may assign "
            "an unrelated image to one of its categories."
        )
        if not MODEL_PATH.is_file():
            st.error(f"The trained model file was not found at `{MODEL_PATH}`.")
        elif not confirmed:
            st.info("Confirm that the upload is a brain MRI scan to enable analysis.")
        elif st.button(
            "Analyze image",
            type="primary",
            icon=":material/analytics:",
            width="stretch",
            key="analyze_image_button",
        ):
            st.session_state["analysis_result"] = None
            try:
                with st.spinner("Loading the saved model and analyzing the image..."):
                    model = load_model(str(MODEL_PATH))
                    result = predict_image(model, image)
                    result["filename"] = uploaded_file.name
                    result["image_dimensions"] = (image.width, image.height)
                    result["review_status"] = MANUAL_CONFIRMATION_NOTE
                    result["timestamp"] = datetime.now().astimezone().isoformat(
                        timespec="seconds"
                    )
                    st.session_state["analysis_result"] = result
            except (BadZipFile, OSError, ValueError, tf.errors.OpError) as error:
                st.error(f"Image analysis could not be completed: {error}")

        st.button(
            "Clear image and start over",
            icon=":material/restart_alt:",
            width="stretch",
            key="reset_analysis_button",
            on_click=reset_analysis,
        )

    result = st.session_state.get("analysis_result")
    if result is None:
        return

    st.subheader("Prediction summary")
    result_columns = st.columns(3)
    result_columns[0].metric("Predicted category", result["predicted_class"], border=True)
    result_columns[1].metric(
        "Model confidence score",
        f"{result['confidence'] * 100:.2f}%",
        help="This is the model's top output score, not clinical certainty.",
        border=True,
    )
    result_columns[2].metric(
        "Next-highest category",
        result["alternative_class"],
        border=True,
        help=(
            f"Score: {result['alternative_score'] * 100:.2f}%. "
            "This is the second-highest model output."
        ),
    )
    st.caption(
        f"The top score is {result['score_gap'] * 100:.2f} percentage points "
        "above the next-highest score. This score gap describes model output "
        "only; it is not medical certainty."
    )
    st.caption(
        "Model scores describe this model's output only and should not be "
        "interpreted as clinical certainty. This image was manually confirmed "
        "by the user; it was not automatically verified as an MRI."
    )
    render_save_prediction_action(result)
    st.download_button(
        "Download prediction report (CSV)",
        data=build_prediction_report_csv(result),
        file_name="brain_mri_prediction_report.csv",
        mime="text/csv",
        icon=":material/download:",
        key="download_prediction_report",
    )
    try:
        pdf_report = build_prediction_pdf(result, CLASS_NAMES)
    except (
        KeyError,
        LayoutError,
        OSError,
        PDFError,
        TypeError,
        UnicodeError,
        ValueError,
    ) as error:
        st.error(f"PDF report could not be generated: {error}")
    else:
        st.download_button(
            "Download PDF Report",
            data=pdf_report,
            file_name="brain_mri_prediction_report.pdf",
            mime="application/pdf",
            icon=":material/picture_as_pdf:",
            key="download_prediction_report_pdf",
        )

    score_df = pd.DataFrame(
        {
            "MRI category": CLASS_NAMES,
            "Score (%)": [value * 100 for value in result["probabilities"]],
        }
    )
    score_chart_df = pd.DataFrame(
        {
            "category": CLASS_NAMES,
            "score": [value * 100 for value in result["probabilities"]],
        }
    )
    st.subheader("Scores for all categories")
    dark_theme = st.session_state.get("dark_theme", False)
    chart_text_color = "#E8F0F8" if dark_theme else "#17324D"
    chart_grid_color = "#36516B" if dark_theme else "#D8E5F2"
    st.echarts_chart(
        {
            "dataset": {"source": score_chart_df},
            "backgroundColor": "transparent",
            "textStyle": {"color": chart_text_color},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "grid": {"left": "5%", "right": "12%", "top": "6%", "bottom": "6%"},
            "xAxis": {
                "type": "value",
                "max": 100,
                "axisLabel": {
                    "formatter": "{value}%",
                    "color": chart_text_color,
                },
                "splitLine": {"lineStyle": {"color": chart_grid_color}},
            },
            "yAxis": {
                "type": "category",
                "inverse": True,
                "axisLabel": {"color": chart_text_color},
            },
            "series": [
                {
                    "type": "bar",
                    "itemStyle": {"color": "#3B82F6"},
                    "encode": {"x": "score", "y": "category"},
                    "label": {
                        "show": True,
                        "position": "right",
                        "formatter": "%.2f%%",
                    },
                }
            ],
        },
        height=280,
        alt=f"Model output scores across four categories, highest for {result['predicted_class']}.",
    )
    st.dataframe(
        score_df,
        hide_index=True,
        column_config={
            "MRI category": st.column_config.TextColumn("MRI category"),
            "Score (%)": st.column_config.NumberColumn(
                "Score (%)", format="%.2f%%"
            ),
        },
        alt="Model output score for each supported MRI category",
    )

    st.subheader("Grad-CAM explainability")
    st.caption(
        "Generate a gradient-based visualization from the saved model for its "
        "predicted category. The calculation is performed only when requested."
    )
    if st.button(
        "Generate Grad-CAM explanation",
        icon=":material/center_focus_strong:",
        key="generate_gradcam",
    ):
        try:
            with st.spinner("Computing Grad-CAM from the saved CNN..."):
                model = load_model(str(MODEL_PATH))
                class_index = CLASS_NAMES.index(result["predicted_class"])
                st.session_state["gradcam_result"] = generate_gradcam(
                    model,
                    image,
                    class_index,
                )
        except (BadZipFile, OSError, TypeError, ValueError, tf.errors.OpError) as error:
            st.session_state["gradcam_result"] = None
            st.error(f"Grad-CAM could not be generated: {error}")

    gradcam_result = st.session_state.get("gradcam_result")
    if gradcam_result is not None:
        st.caption(
            f"Final convolutional layer used: {gradcam_result.target_layer_name}"
        )
        image_columns = st.columns(3)
        image_columns[0].image(
            image,
            caption="Original uploaded image",
            width="stretch",
            alt="Original uploaded MRI image used for the prediction",
        )
        image_columns[1].image(
            gradcam_result.heatmap,
            caption="Grad-CAM heatmap",
            width="stretch",
            alt=(
                "Grad-CAM heatmap highlighting image regions that contributed "
                "to the predicted category"
            ),
        )
        image_columns[2].image(
            gradcam_result.overlay,
            caption="Heatmap overlay",
            width="stretch",
            alt="Grad-CAM heatmap overlaid on the resized uploaded image",
        )
        st.warning(
            "Grad-CAM is an explanation aid showing image regions associated "
            "with this model output. It is not medical evidence or diagnostic "
            "confirmation.",
            icon=":material/info:",
        )


def render_model_performance_section() -> None:
    st.subheader("D. Model performance")
    st.write(
        "The latest saved training and validation measurements are reported "
        "separately from the held-out independent test results."
    )
    try:
        results = load_evaluation_results()
    except (
        OSError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        st.error(f"Saved validation results could not be read: {error}")
        return

    if results is None:
        st.info(
            "Validation metrics have not been saved yet. Run `train.py` and "
            "then `evaluate.py` from the project folder."
        )
        return

    try:
        training_results = load_training_history()
        test_results = load_test_evaluation_results()
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
        st.error(f"Saved training or test results could not be read: {error}")
        return

    metric_columns = st.columns(3)
    metric_columns[0].metric(
        "Val. accuracy",
        f"{results['validation_accuracy'] * 100:.2f}%",
        border=True,
    )
    metric_columns[1].metric(
        "Val. loss", f"{results['validation_loss']:.4f}", border=True
    )
    metric_columns[2].metric(
        "Val. samples", f"{results['validation_samples']:,}", border=True
    )
    st.info(
        f"{VALIDATION_ACCURACY_EXPLANATION}\n\n"
        f"Validation uses {results.get('validation_samples', 0):,} images from "
        "the training dataset. It guides checkpoint selection and is not an "
        "independent test set."
    )
    if training_results is not None:
        st.caption(
            f"Current saved run: training accuracy "
            f"{training_results['best_metrics']['accuracy'] * 100:.2f}% and "
            f"validation accuracy "
            f"{results['validation_accuracy'] * 100:.2f}%. Older preliminary "
            "figures are not used because they do not match these artifacts."
        )

    dark_theme = st.session_state.get("dark_theme", False)
    chart_text_color = "#E8F0F8" if dark_theme else "#17324D"
    chart_grid_color = "#36516B" if dark_theme else "#D8E5F2"
    if training_results is None:
        st.info(
            "Saved training history is unavailable. No training accuracy or "
            "training-versus-validation curves are inferred."
        )
    else:
        history = training_results["history"]
        epochs = [str(epoch) for epoch in range(1, training_results["epochs_completed"] + 1)]
        for title, series_names, value_key in (
            (
                "Training and validation accuracy by epoch",
                ("Training", "Validation"),
                ("accuracy", "val_accuracy"),
            ),
            (
                "Training and validation loss by epoch",
                ("Training", "Validation"),
                ("loss", "val_loss"),
            ),
        ):
            st.subheader(title)
            chart_data = pd.DataFrame(
                {
                    "epoch": epochs,
                    "training": history[value_key[0]],
                    "validation": history[value_key[1]],
                }
            )
            st.echarts_chart(
                {
                    "dataset": {"source": chart_data},
                    "backgroundColor": "transparent",
                    "textStyle": {"color": chart_text_color},
                    "tooltip": {"trigger": "axis"},
                    "legend": {"data": list(series_names)},
                    "grid": {"left": "8%", "right": "5%", "top": "12%", "bottom": "12%"},
                    "xAxis": {
                        "type": "category",
                        "name": "Epoch",
                        "axisLabel": {"color": chart_text_color},
                    },
                    "yAxis": {
                        "type": "value",
                        "axisLabel": {"color": chart_text_color},
                        "splitLine": {"lineStyle": {"color": chart_grid_color}},
                    },
                    "series": [
                        {
                            "type": "line",
                            "name": "Training",
                            "showSymbol": True,
                            "encode": {"x": "epoch", "y": "training"},
                        },
                        {
                            "type": "line",
                            "name": "Validation",
                            "showSymbol": True,
                            "encode": {"x": "epoch", "y": "validation"},
                        },
                    ],
                },
                height=300,
                alt=f"{title}, measured during this training run.",
            )
        st.caption(
            f"Training accuracy {training_results['best_metrics']['accuracy'] * 100:.2f}% "
            f"and validation accuracy {training_results['best_metrics']['val_accuracy'] * 100:.2f}% "
            f"are from best validation-loss epoch {training_results['best_epoch']}."
        )

    report = results["classification_report"]
    report_rows = []
    category_metric_rows = []
    for class_name in results["class_names"]:
        values = report[class_name]
        category_metric_rows.append(
            {
                "category": class_name,
                "precision": values["precision"] * 100,
                "recall": values["recall"] * 100,
                "f1_score": values["f1-score"] * 100,
            }
        )
        report_rows.append(
            {
                "Category": class_name,
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1-score": values["f1-score"],
                "Support": int(values["support"]),
            }
        )
    for summary_name in ("macro avg", "weighted avg"):
        values = report[summary_name]
        report_rows.append(
            {
                "Category": summary_name.title(),
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1-score": values["f1-score"],
                "Support": int(values["support"]),
            }
        )

    st.subheader("Validation classification report")
    st.dataframe(
        pd.DataFrame(report_rows),
        hide_index=True,
        column_config={
            "Precision": st.column_config.NumberColumn("Precision", format="%.2f"),
            "Recall": st.column_config.NumberColumn("Recall", format="%.2f"),
            "F1-score": st.column_config.NumberColumn("F1-score", format="%.2f"),
            "Support": st.column_config.NumberColumn("Support", format="%d"),
        },
        alt="Precision, recall, F1-score, and sample support by validation category",
    )

    st.subheader("Validation precision, recall, and F1-score")
    st.echarts_chart(
        {
            "dataset": {"source": pd.DataFrame(category_metric_rows)},
            "backgroundColor": "transparent",
            "textStyle": {"color": chart_text_color},
            "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
            "legend": {"data": ["Precision", "Recall", "F1-score"]},
            "grid": {"left": "5%", "right": "5%", "top": "12%", "bottom": "8%"},
            "xAxis": {
                "type": "category",
                "axisLabel": {"color": chart_text_color},
            },
            "yAxis": {
                "type": "value",
                "max": 100,
                "axisLabel": {"formatter": "{value}%", "color": chart_text_color},
                "splitLine": {"lineStyle": {"color": chart_grid_color}},
            },
            "series": [
                {
                    "type": "bar",
                    "name": "Precision",
                    "itemStyle": {
                        "color": "#60A5FA" if dark_theme else "#2563EB"
                    },
                    "encode": {"x": "category", "y": "precision"},
                },
                {
                    "type": "bar",
                    "name": "Recall",
                    "itemStyle": {
                        "color": "#34D399" if dark_theme else "#0F766E"
                    },
                    "encode": {"x": "category", "y": "recall"},
                },
                {
                    "type": "bar",
                    "name": "F1-score",
                    "itemStyle": {
                        "color": "#C4B5FD" if dark_theme else "#7C3AED"
                    },
                    "encode": {"x": "category", "y": "f1_score"},
                },
            ],
        },
        height=320,
        alt="Validation precision, recall, and F1-score by dataset category",
    )

    st.subheader("Validation confusion matrix")
    if VALIDATION_CONFUSION_MATRIX_PATH.is_file():
        st.image(
            VALIDATION_CONFUSION_MATRIX_PATH,
            width="stretch",
            alt="Confusion matrix showing actual and predicted validation categories",
        )
    else:
        st.info("A validation confusion-matrix image is unavailable.")
    matrix_df = pd.DataFrame(
        results["confusion_matrix"],
        index=results["class_names"],
        columns=results["class_names"],
    )
    matrix_df.index.name = "Actual category"
    st.dataframe(
        matrix_df,
        column_config={
            column: st.column_config.NumberColumn(column, format="%d")
            for column in results["class_names"]
        },
        alt="Validation confusion matrix counts, actual categories by predicted categories",
    )

    st.subheader("Independent test results")
    if test_results is None:
        st.info(
            "Independent test evaluation has not yet been completed or saved. "
            "Run `python evaluate.py` to evaluate the held-out test split."
        )
        return

    st.write(
        "These metrics are from the held-out test split. Test images are not "
        "used during training, early stopping, or checkpoint selection."
    )
    test_metric_columns = st.columns(3)
    test_metric_columns[0].metric(
        "Test accuracy", f"{test_results['accuracy'] * 100:.2f}%", border=True
    )
    test_metric_columns[1].metric(
        "Test loss", f"{test_results['loss']:.4f}", border=True
    )
    test_metric_columns[2].metric(
        "Test samples", f"{test_results['samples']:,}", border=True
    )
    test_report = test_results["classification_report"]
    test_report_rows = []
    for class_name in CLASS_NAMES:
        values = test_report[class_name]
        test_report_rows.append(
            {
                "Category": class_name,
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1-score": values["f1-score"],
                "Support": int(values["support"]),
            }
        )
    for summary_name in ("macro avg", "weighted avg"):
        values = test_report[summary_name]
        test_report_rows.append(
            {
                "Category": summary_name.title(),
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1-score": values["f1-score"],
                "Support": int(values["support"]),
            }
        )
    st.dataframe(
        pd.DataFrame(test_report_rows),
        hide_index=True,
        column_config={
            "Precision": st.column_config.NumberColumn("Precision", format="%.2f"),
            "Recall": st.column_config.NumberColumn("Recall", format="%.2f"),
            "F1-score": st.column_config.NumberColumn("F1-score", format="%.2f"),
            "Support": st.column_config.NumberColumn("Support", format="%d"),
        },
        alt="Precision, recall, and F1-score on the independent test split",
    )
    st.subheader("Independent test confusion matrix")
    if CONFUSION_MATRIX_PATH.is_file():
        st.image(
            CONFUSION_MATRIX_PATH,
            width="stretch",
            alt="Confusion matrix for independent test predictions",
        )
    test_matrix_df = pd.DataFrame(
        test_results["confusion_matrix"],
        index=CLASS_NAMES,
        columns=CLASS_NAMES,
    )
    test_matrix_df.index.name = "Actual category"
    st.dataframe(
        test_matrix_df,
        column_config={
            class_name: st.column_config.NumberColumn(class_name, format="%d")
            for class_name in CLASS_NAMES
        },
        alt="Independent test confusion matrix counts, actual versus predicted category",
    )


def render_about(dataset_stats: dict[str, int] | None) -> None:
    st.title("About Project", icon=":material/info:")
    st.caption("Project overview, dataset, architecture, and measured evaluation.")

    st.subheader("A. Project overview")
    st.write(
        "Brain MRI Review Assistant is an educational hackathon prototype "
        "built to demonstrate a custom convolutional neural network trained "
        "on four brain-MRI dataset labels."
    )
    st.markdown("**Problem statement**")
    st.write(
        "Image-classification models can return a category even when given an "
        "unrelated image. No validated MRI-versus-non-MRI screening model is "
        "available, so users must manually confirm an upload before the "
        "educational model is run."
    )
    st.markdown("**Objective and current features**")
    st.write(
        "Explore CNN training and evaluation, display dataset category "
        "information, and provide a clear interface for performance results. "
        "The saved four-class CNN can provide a demonstration prediction after "
        "manual confirmation; that confirmation does not verify image type."
    )

    st.subheader("B. Dataset information")
    st.write(
        "The dataset is stored outside the project in the sibling "
        "`Dataset/Training` directory. Counts below are read from the available "
        "dataset folders; they are not generated or estimated."
    )
    if dataset_stats is not None:
        st.metric("Total training images", f"{sum(dataset_stats.values()):,}")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Category": CLASS_DIRECTORIES[directory],
                        "Training images": count,
                    }
                    for directory, count in dataset_stats.items()
                ]
            ),
            hide_index=True,
            alt="Training dataset image counts by category",
        )
    else:
        st.info("Dataset folder not found; image counts are unavailable.")
    render_category_information(dataset_stats)
    render_dataset_split_explorer()

    st.subheader("C. Model architecture")
    st.write(
        "The custom CNN learns image patterns through successive convolution "
        "and pooling layers. Its final softmax layer returns scores for the "
        "four dataset labels; these are not medical diagnoses."
    )
    architecture_columns = st.columns(3)
    architecture_cards = [
        ("Input and scaling", "224 × 224 × 3 RGB · rescaling by 1/255"),
        ("Convolution blocks", "Conv2D 32 → 64 → 128 · MaxPooling2D"),
        ("Classifier head", "Flatten · Dense 128 ReLU · Dropout 0.5 · Softmax 4"),
    ]
    for column, (heading, description) in zip(
        architecture_columns, architecture_cards
    ):
        with column.container(border=True):
            st.markdown(f"**{heading}**")
            st.caption(description)
    st.caption(
        "Framework: TensorFlow / Keras · Optimizer: Adam · "
        "Loss: categorical cross-entropy · Metric: accuracy."
    )

    render_model_performance_section()

    st.subheader("E. Technology stack")
    st.write(
        "Python · TensorFlow · Keras · CNN · Streamlit · NumPy · Pandas · "
        "Pillow · Scikit-learn · Matplotlib · HTML/CSS"
    )

    st.subheader("F. Team information", icon=":material/groups:")
    st.caption(
        "Replace these placeholders with confirmed team details; no names, roles, "
        "or qualifications have been assumed."
    )
    with st.grid("auto", min_column_width=220, gap="small"):
        for index in range(1, 5):
            with st.container(border=True):
                st.markdown(f"**Team Member {index}**")
                st.caption("Role: To be provided")
                st.write(
                    "Contribution: Add a brief description of this member's "
                    "contribution."
                )

    st.subheader("G. Future scope")
    st.markdown(
        """
        - Collect properly labeled brain-MRI and non-MRI images, then train and
          independently evaluate an image-screening model for automatic verification.
        - Evaluate on broader, independently sourced data and collaborate with
          qualified radiology and medical research experts.
        - Assess model calibration, dataset bias, scanner variation, and
          robustness before considering any real-world use.
        """
    )
    st.warning(DISCLAIMER, icon=":material/health_and_safety:")


st.session_state.setdefault("authenticated_user", None)
st.session_state.setdefault("analysis_result", None)
st.session_state.setdefault("gradcam_result", None)
st.session_state.setdefault("mri_upload_confirmed", False)
st.session_state.setdefault("dark_theme", False)
st.session_state.setdefault("show_auth_screen", False)
st.session_state.setdefault("show_profile_view", False)
database_error = None
try:
    initialize_database()
except (OSError, sqlite3.Error) as error:
    database_error = str(error)
load_css()
dataset_statistics = get_dataset_statistics(str(DATASET_DIR))

with st.sidebar:
    st.markdown("## :material/neurology: MRI Assistant")
    st.caption("Educational CNN prototype · manual MRI confirmation required")
    st.divider()
    render_sidebar_account(database_error)
    st.divider()
    st.markdown("### Navigation")
    page = st.radio(
        "Choose a page",
        ["Home", "MRI Analysis", "About Project"],
        format_func=lambda page_name: {
            "Home": "🏠  Home",
            "MRI Analysis": "🧠  MRI Analysis",
            "About Project": "ℹ️  About Project",
        }[page_name],
        key="navigation_page",
        on_change=close_navigation_overlays,
        label_visibility="collapsed",
    )
    st.divider()
    st.toggle(
        "Dark theme",
        key="dark_theme",
        help="Switch the dashboard to its dark color palette.",
    )
    st.divider()
    st.markdown("### Model information")
    st.caption("Architecture · CNN")
    st.caption("Framework · TensorFlow / Keras")
    st.caption("Input · 224 × 224 × 3")
    st.caption(f"Output categories · {len(CLASS_NAMES)}")
    if MODEL_PATH.is_file():
        st.badge("Saved model file found", icon=":material/check_circle:", color="green")
    else:
        st.badge("Saved model file missing", icon=":material/error:", color="red")
    st.divider()
    st.caption("Educational and research prototype only.")

if st.session_state.get("show_profile_view"):
    if st.session_state.get("authenticated_user") is None:
        st.session_state["show_profile_view"] = False
        st.error("Sign in to access your account profile.")
    else:
        render_user_profile()
elif page == "Home":
    if (
        st.session_state.get("show_auth_screen")
        and st.session_state.get("authenticated_user") is None
    ):
        render_auth_screen(database_error)
    else:
        st.session_state["show_auth_screen"] = False
        render_home(dataset_statistics)
elif page == "MRI Analysis":
    if st.session_state.get("authenticated_user") is None:
        st.session_state["show_auth_screen"] = True
        render_auth_screen(database_error)
    else:
        st.session_state["show_auth_screen"] = False
        render_analysis()
else:
    st.session_state["show_auth_screen"] = False
    render_about(dataset_statistics)

st.markdown(
    """
    <footer class="mri-footer">
        Brain MRI Review Assistant · AI research prototype
    </footer>
    """,
    unsafe_allow_html=True,
)
