from io import BytesIO

from fastapi import APIRouter, File, Form, UploadFile
from PIL import Image

from backend.app.services.inference import inference_engine


router = APIRouter(
    prefix="/predict",
    tags=["Prediction"],
)


@router.post("")
async def predict(
    image: UploadFile = File(...),
    report: str = Form(...),
):

    # --------------------------------------------------
    # Validate report
    # --------------------------------------------------

    if not report.strip():
        return {
            "error": "Radiology report cannot be empty."
        }

    # --------------------------------------------------
    # Read image
    # --------------------------------------------------

    image_bytes = await image.read()

    try:

        pil_image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

    except Exception:

        return {
            "error": "Invalid image file."
        }

    # --------------------------------------------------
    # Run model
    # --------------------------------------------------

    predictions = inference_engine.predict(
        image=pil_image,
        report=report,
    )

    # --------------------------------------------------
    # Response
    # --------------------------------------------------

    return {
        "message": "Prediction completed successfully.",
        "filename": image.filename,
        "report_length": len(report),
        "predictions": predictions,
    }
