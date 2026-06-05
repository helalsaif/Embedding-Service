from fastapi import FastAPI

from app.api.routes import router as api_router
from app.logging_config import configure_logging

configure_logging()

app = FastAPI()
app.include_router(api_router)
