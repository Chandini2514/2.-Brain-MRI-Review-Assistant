# Brain MRI Review Assistant

An educational Streamlit prototype containing a saved TensorFlow / Keras CNN
for four brain-MRI dataset categories. Single-image and batch demonstration
predictions are available after the user manually confirms each image. The app
does not automatically verify image type. It includes a home dashboard, MRI
analysis, performance reporting, and project information.

The sidebar has exactly three pages: **Home**, **MRI Analysis**, and
**About Project**. Home is publicly accessible; sign-in is required for MRI
analysis and private prediction history. The centered account screen offers
email-based registration and login. The About page combines project details
with the saved training, validation, and separately labeled independent-test
results.

This is not a medical diagnosis system. Predictions and model scores are not
medical interpretations and must not be used for treatment or clinical decisions.

## Project structure

```text
Brain-MRI-Review-Assistant/
|-- .streamlit/
|   `-- config.toml
|-- .gitignore
|-- data/                    (created at runtime; ignored by Git)
|-- models/
|   |-- brain_mri_model.keras
|   `-- class_names.json
|-- outputs/
|   |-- confusion_matrix.png
|   |-- validation_confusion_matrix.png
|   |-- training_accuracy.png
|   |-- training_loss.png
|   |-- training_history.json
|   |-- evaluation_report.txt
|   `-- test_results.json
|-- static/
|   `-- brain-mri-background.png
|-- app.py
|-- auth.py
|-- check_dataset.py
|-- database.py
|-- dataset_pipeline.py
|-- explainability.py
|-- evaluate.py
|-- pdf_report.py
|-- requirements.txt
|-- style.css
|-- style_dark.css
|-- tests/
|   |-- test_prediction_history.py
|   `-- test_profile_reports_gradcam.py
`-- train.py
```

The custom MRI-themed PNG background is served locally by Streamlit and blended
beneath the app with a blue overlay to keep text readable.

The Home dashboard shows available dataset and model metrics, a private saved
prediction count for signed-in users, and quick links to analysis and project
information. The app also provides persistent per-user prediction history and
CSV export, category descriptions, multi-image upload and analysis, and a
sidebar dark theme toggle. Batch files are individually previewed and confirmed;
only readable, confirmed images are scored together. Batch results are not
automatically saved to prediction history, and uploaded image files are not
written to disk.
The About page includes a split-composition chart and CSV export built from the
saved training/validation/test manifest.
Signed-in users can open **My profile** in the sidebar to update their name,
review account creation details, or change their password after confirming
their current password.

## Accounts and prediction history

The app provides a centered registration and login screen backed by
`data/brain_mri_assistant.sqlite3`. Registration collects a full name, email
address, password, and password confirmation. Email addresses are normalized
for case-insensitive sign-in, and passwords are stored as salted PBKDF2 hashes.
After sign-in, the sidebar shows the user's name and a logout action. MRI
analysis and private history require authentication; Home remains public. A
prediction is added to the separate `prediction_history` table only when the
signed-in user clicks **Save to History**. Queries, individual deletions, and
clear-all operations are scoped by the authenticated user's database ID.
History includes prediction scores, timestamps, and review status, but never
saves the uploaded image itself. New records note manual user confirmation;
older records without a stored status are labeled **Not recorded**. No record
is automatically verified as an MRI. The local SQLite database is excluded
from Git.

This local account system is intended for a standalone educational prototype.
For public deployment, use a managed identity provider and protect the
database file and host with appropriate operational controls.

## PDF reports and Grad-CAM

After a prediction, the MRI Analysis page can create a PDF report from the
actual prediction scores, uploaded filename and dimensions, and report
generation time. It includes a preliminary summary assembled from the actual
CNN output, an explicit manual-confirmation review status, and the educational
disclaimer. The report does not describe a category prediction as a diagnosis
or as an automatically verified MRI review.

The About Project page contains four team-information cards with name, role,
and contribution placeholders. Replace those with confirmed team information;
no identities, roles, or qualifications are assumed.

Grad-CAM is available on request after prediction. It uses gradients from the
saved CNN's final convolution layer (`conv2d_2`) to create a heatmap and an
overlay. The visualization is generated at runtime from the uploaded image and
existing model; no model training or weight updates occur. Grad-CAM is an
explanation aid, not medical evidence or diagnostic confirmation. A heatmap is
not shown if the model's gradients or activation map are invalid or empty.

The dataset is stored outside this project, in the sibling `Dataset/Training`
directory. It is not moved or modified by the app. The expected category folders
are `glioma`, `meningioma`, `notumor`, and `pituitary`.

## MRI image verification limitation

The current dataset contains brain MRI examples for the four output categories,
but no labeled non-MRI images and no separately trained MRI-versus-non-MRI
validator. File extension, dimensions, color mode, and filename do not verify
that an image is a brain MRI. The app displays this warning:

> MRI image verification is not currently available. Please ensure that you are
> uploading a brain MRI scan.

Before a single-image prediction, the user must select **"I confirm that this
uploaded image is a brain MRI scan."** This is manual confirmation, not automatic
MRI verification. The four-class CNN always chooses among its four categories
and may assign an unrelated image to one of them; the app does not claim to
automatically detect or block unrelated images. The CNN's scores are for
educational demonstration only, not medical diagnosis.

## Dataset

`Dataset/Training` is scanned for supported JPG, JPEG, and PNG images. Dataset
counts are discovered from files, unreadable files are reported and skipped,
and SHA-256-identical images are kept in the same split. Images with identical
contents under conflicting class labels stop split creation for manual review.
The fixed mapping is `Glioma`, `Meningioma`, `No Tumor`, `Pituitary` at indices
0 through 3, matching the saved model's output order.

The split is reproducible with seed 42 and stratified by class while grouping
identical files: approximately 70% training, 15% validation, and 15%
independent testing. The exact file assignments and image hashes are saved in
`outputs/data_split.json`. The test split is not used for training, early
stopping, or checkpoint selection.

## Run on Windows

In VS Code, open this project folder as the workspace and create a **new**
integrated terminal. The workspace settings select and activate this project's
`.venv`, so the usual command runs with the correct TensorFlow-enabled Python:

```powershell
streamlit run app.py
```

For an existing terminal or a standalone PowerShell window, activate the
project environment first:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

You can also bypass PATH resolution explicitly with
`.\.venv\Scripts\python.exe -m streamlit run app.py`. If `.venv` is missing,
create it and install dependencies with:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Then open `http://localhost:8501`.

Run the focused test suite from the project folder with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Training and evaluation on Windows

Open PowerShell in the project folder and activate its existing environment:

```powershell
.\.venv\Scripts\Activate.ps1
```

Check the image files, class mapping, and split preview first:

```powershell
python check_dataset.py
```

Train the custom CNN, then evaluate its independent test split:

```powershell
python train.py
python evaluate.py
```

Training uses batch size 16, up to 20 epochs, early stopping on validation
loss, learning-rate reduction on a validation plateau, and a best-validation
checkpoint. If training stops early, inspect `outputs/training_accuracy.png`
and `outputs/training_loss.png` before increasing `EPOCHS` or patience in
`train.py`. The existing model is backed up before the best checkpoint replaces
it. Training history and logs are saved under `outputs/`.

`outputs/validation_results.json` contains validation metrics.
`outputs/test_results.json`, `outputs/confusion_matrix.png`, and
`outputs/evaluation_report.txt` contain independent test results. The
About Project page labels the two evaluation sets separately. Metrics
are measurements from this run only, not clinical performance claims.

## Supported categories

1. Glioma
2. Meningioma
3. No Tumor
4. Pituitary

## Medical disclaimer

This application is developed for educational and research purposes only. Its
predictions are not medical diagnoses. Please consult a qualified radiologist
or healthcare professional for medical interpretation.

## Future improvements

- Study model generalization across scanners and populations.
- Consider calibration and carefully reviewed explainability methods.
- Improve accessibility and usability through user testing.
