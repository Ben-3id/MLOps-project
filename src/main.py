from .settings import load_config
import os
from pathlib import Path
import subprocess
from fastapi import FastAPI
from .routes.api import api_route, load_local_model
from contextlib import asynccontextmanager
from .utilities import run_ui , Preprocess
config = load_config()



async def StartSpain(app :FastAPI):

    config = load_config()

    subprocess.Popen(
    ["uv", "run", "mlflow", "ui"],
    creationflags=subprocess.CREATE_NEW_CONSOLE,  # Windows
    )
    src_path = Path(__file__).parent
    run_ui(src_path)

    app.processor = Preprocess(config)
    

    app.model, app.model_name = load_local_model()
    


async def EndSpain(app :FastAPI):
    pass

@asynccontextmanager
async def lifecycle(app :FastAPI):
    await StartSpain(app)

    yield

    await EndSpain(app)


app = FastAPI(lifespan= lifecycle)
app.include_router(api_route)