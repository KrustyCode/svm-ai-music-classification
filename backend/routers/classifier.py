"""HTTP endpoints for the AI music classifier."""
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile

from backend.schemas.classifier import ErrorResponse, Health, Prediction
from backend.services.classifier import ClassifierService
from backend.utils.errors import ErrorCode, api_error
from backend.utils.middleware import error_location, logger
from backend.utils.validation import validate_file

router = APIRouter(prefix="/api", tags=["classifier"])


def get_classifier(request: Request) -> ClassifierService:
    """The service loaded once at startup (see ``server.lifespan``)."""
    return request.app.state.classifier


@router.get("/health", response_model=Health)
def health(classifier: ClassifierService = Depends(get_classifier)):
    return Health(status="ok", model="SVM", feature=classifier.feature, model_loaded=True)


# A plain `def` (not `async def`): FastAPI runs it in a worker thread, so the
# CPU-heavy decoding and feature extraction do not block other requests.
@router.post(
    "/predict",
    response_model=Prediction,
    responses={
        413: {"model": ErrorResponse, "description": "FILE_TOO_LARGE"},
        415: {"model": ErrorResponse, "description": "UNSUPPORTED_FORMAT"},
        422: {"model": ErrorResponse, "description": "CORRUPT_FILE, DURATION_TOO_SHORT, SILENT_AUDIO "
                                                     "or INVALID_REQUEST"},
        500: {"model": ErrorResponse, "description": "INTERNAL_ERROR"},
    },
)
def predict(
        file: UploadFile = File(..., description="A .wav recording of at least 10 seconds"),
        classifier: ClassifierService = Depends(get_classifier),
):
    try:
        return Prediction(**classifier.predict(validate_file(file)))
    except HTTPException:
        raise
    except Exception as error:
        # Answered here (not left unhandled) so the response still passes through
        # CORSMiddleware; otherwise the page would show "cannot connect".
        logger.error("POST /api/predict (%s)", error_location(error))
        raise api_error(500, ErrorCode.INTERNAL_ERROR, "Prediction failed")
