from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from schemas import TranslationRequest, TranslationResponse
from model import translate_sentence

app = FastAPI(title="English to Hindi Translation API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/translate", response_model=TranslationResponse)
def translate(req: TranslationRequest):
    hindi_text = translate_sentence(req.text)
    return TranslationResponse(english=req.text, hindi=hindi_text)
