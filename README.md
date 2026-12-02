# AI Music Classifier

Classifies a music recording as **AI** or **Human** with a from-scratch SVM, served through a web app.

| Part                  | What it does                                                            | Main files                                                                                      |
| --------------------- | ----------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- |
| **Model development** | Prepares the audio, extracts MFCC / LFCC / CQCC, trains and tests SVMs  | `experiments.ipynb`, `preprocessing.py`, `feature_extraction.py`, `model.py`, `evaluation.py`   |
| **Backend**           | FastAPI server that loads a trained SVM and classifies uploaded audio   | `backend/`                                                                                      |
| **Frontend**          | Vue web app to upload a recording, play it and see the result           | `frontend/`                                                                                     |

## Setup

Python 3.11 and Node.js `22.18+` or `24.12+`.

```bash
conda activate music-classification
pip install -r requirements.txt

cd frontend
npm install
```

The backend needs `models/lfcc_svm.pkl`, so run `experiments.ipynb` before starting it.

## Running the web app

Use two terminals, both starting in the project root.

```bash
uvicorn backend.server:app
```

```bash
cd frontend
npm run dev
```

Open <http://localhost:5173>. The badge in the header shows **SVM model loaded** when the backend is ready.

| Endpoint            | Description                      |
| ------------------- | -------------------------------- |
| `GET /api/health`   | Whether the model is loaded      |
| `POST /api/predict` | Classify one uploaded WAV `file` |

## What is accepted

| Rule                                                               | Otherwise                           |
| ------------------------------------------------------------------ | ----------------------------------- |
| The extension and the content are WAV                              | Unsupported format                  |
| The file is complete and can be decoded                            | Corrupt file                        |
| At most 10 MB (10 × 1024 × 1024 bytes)                             | File too large                      |
| At least 10 s (9.98 s, the tolerance the training data also used)  | Duration too short                  |
| Something can be heard in the first 10 s (peak above -60 dB)       | Only silence                        |

Only the first 10 seconds are classified, with the same functions as the training data.

## Privacy

- Uploads stay in memory and are never written to disk.
- The log holds only the time, endpoint and status of each request. If a request crashes, it
  also names the type and place of the error, never its message.
- The server only listens on this computer (`127.0.0.1`).

## Using another model

Change `MODEL_FILE` and `FEATURE` in `backend/server.py`, for example to `"mfcc_svm"` and `"mfcc"`.
The limits are set in `config.py` and `backend/utils/validation.py`; keep `LIMITS` in
`frontend/src/constants/errors.ts` in sync.
