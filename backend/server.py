"""FastAPI app for the AI music classifier.

Run from the project root (so `config`, `model`, ... can be imported):

    uvicorn backend.server:app
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from starlette.formparsers import MultiPartParser

from backend.routers import classifier
from backend.services.classifier import ClassifierService
from backend.utils.errors import ErrorCode, error_detail
from backend.utils.middleware import LimitBody, RequestLog, logger, setup_logging
from backend.utils.validation import MAX_SIZE

# The saved model that answers every request (models/<MODEL_FILE>.pkl) and the
# feature it was trained on. LFCC has the best test accuracy of the three.
MODEL_FILE = "lfcc_svm"
FEATURE = "lfcc"

# The upload plus the multipart headers around it
MAX_BODY = MAX_SIZE + 64 * 1024

# Starlette writes uploads above 1 MB to a temporary file. LimitBody already
# bounds their size, so keep all of them in memory: no audio ever reaches the disk.
MultiPartParser.spool_max_size = MAX_BODY

CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

setup_logging()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup: load the model into memory ...
    service = ClassifierService.from_file(MODEL_FILE, FEATURE)
    service.warm_up()
    app.state.classifier = service
    logger.info("SVM model loaded")
    yield
    # ... and once at shutdown
    app.state.classifier = None


app = FastAPI(
    title="AI music classifier",
    lifespan=lifespan,
    # FastAPI can export traces, metrics and exception messages when environment
    # variables ask for it. Requests must leave nothing behind, so it is always off.
    telemetry={"tracing": False, "metrics": False, "logs": False, "operation_spans": False, "auto_configure": False},
)

# The middleware added last runs first: RequestLog -> CORS -> LimitBody -> endpoint
app.add_middleware(LimitBody, max_body=MAX_BODY)
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.add_middleware(RequestLog)

app.include_router(classifier.router)


@app.exception_handler(RequestValidationError)
async def request_validation_error(request: Request, exc: RequestValidationError):
    """FastAPI's own 422 (e.g. no `file` field) in the same shape as the others."""
    fields = ", ".join(".".join(str(p) for p in err["loc"]) for err in exc.errors())
    return JSONResponse(
        status_code=422,
        content={"detail": error_detail(ErrorCode.INVALID_REQUEST, f"Invalid request: {fields}")},
    )


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")
