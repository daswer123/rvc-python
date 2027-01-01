from __future__ import annotations

import base64
import os
import tempfile
import zipfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from loguru import logger
from pydantic import BaseModel

from rvc_python import __version__


class SetDeviceRequest(BaseModel):
    device: str


class ConvertAudioRequest(BaseModel):
    audio_data: str  # Base64 encoded audio data


class SetParamsRequest(BaseModel):
    params: dict


class SetModelsDirRequest(BaseModel):
    models_dir: str


def _safe_extract_zip(zip_path: str, dest_dir: str) -> None:
    """Extract a ZIP archive while preventing path traversal (Zip Slip)."""
    dest_real = os.path.realpath(dest_dir)
    os.makedirs(dest_real, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        for member in zip_ref.infolist():
            target_path = os.path.realpath(os.path.join(dest_real, member.filename))
            if not (target_path == dest_real or target_path.startswith(dest_real + os.sep)):
                raise ValueError(f"Unsafe path in zip archive: {member.filename}")
        zip_ref.extractall(dest_real)


def _unlink_quietly(path: str | None) -> None:
    if path and os.path.exists(path):
        try:
            os.unlink(path)
        except OSError:
            pass


def setup_routes(app: FastAPI):
    @app.get("/health")
    def health():
        """Returns server health, active device, and loaded model."""
        rvc = app.state.rvc
        return JSONResponse(
            content={
                "status": "ok",
                "version": __version__,
                "device": rvc.config.device,
                "is_half": rvc.config.is_half,
                "current_model": rvc.current_model,
            }
        )

    @app.post("/convert")
    async def rvc_convert(request: ConvertAudioRequest):
        """
        Converts audio data using the currently loaded model.
        Accepts base64-encoded audio data and returns converted WAV audio.
        """
        if not app.state.rvc.current_model:
            raise HTTPException(
                status_code=400, detail="No model loaded. Please load a model first."
            )

        input_path = None
        output_path = None
        try:
            logger.info("Received request to convert audio")
            try:
                audio_data = base64.b64decode(request.audio_data, validate=True)
            except Exception as e:
                logger.error(f"Error decoding audio data: {e}")
                raise HTTPException(status_code=400, detail="Invalid audio data")

            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_input:
                input_path = tmp_input.name
                tmp_input.write(audio_data)

            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_output:
                output_path = tmp_output.name

            app.state.rvc.infer_file(input_path, output_path)

            with open(output_path, "rb") as f:
                output_data = f.read()
            return Response(content=output_data, media_type="audio/wav")
        except HTTPException:
            raise
        except Exception as e:
            logger.error(e)
            raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")
        finally:
            _unlink_quietly(input_path)
            _unlink_quietly(output_path)

    @app.post("/convert_file")
    async def rvc_convert_file(file: UploadFile = File(...)):
        """
        Converts an uploaded audio file using the currently loaded model.
        Returns converted WAV audio.
        """
        if not app.state.rvc.current_model:
            raise HTTPException(
                status_code=400, detail="No model loaded. Please load a model first."
            )

        input_path = None
        output_path = None
        try:
            logger.info("Received file to convert")
            suffix = os.path.splitext(file.filename or "")[1] or ".wav"
            try:
                contents = await file.read()
            except Exception as e:
                logger.error(f"Error reading uploaded file: {e}")
                raise HTTPException(status_code=400, detail="Invalid file")

            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_input:
                input_path = tmp_input.name
                tmp_input.write(contents)

            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_output:
                output_path = tmp_output.name

            app.state.rvc.infer_file(input_path, output_path)

            with open(output_path, "rb") as f:
                output_data = f.read()
            return Response(content=output_data, media_type="audio/wav")
        except HTTPException:
            raise
        except Exception as e:
            logger.error(e)
            raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")
        finally:
            _unlink_quietly(input_path)
            _unlink_quietly(output_path)

    @app.get("/models")
    def list_models():
        """
        Lists available models.
        Returns a JSON response with the list of model names.
        """
        return JSONResponse(content={"models": app.state.rvc.list_models()})

    @app.post("/models/{model_name}")
    def load_model(model_name: str):
        """
        Loads a model by name.
        The model must be available in the models directory.
        """
        try:
            app.state.rvc.load_model(model_name)
            return JSONResponse(
                content={"message": f"Model {model_name} loaded successfully"}
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.get("/params")
    def get_params():
        """
        Retrieves current parameters used for inference.
        Returns a JSON response with the parameters.
        """
        return JSONResponse(
            content={
                "f0method": app.state.rvc.f0method,
                "f0up_key": app.state.rvc.f0up_key,
                "index_rate": app.state.rvc.index_rate,
                "filter_radius": app.state.rvc.filter_radius,
                "resample_sr": app.state.rvc.resample_sr,
                "rms_mix_rate": app.state.rvc.rms_mix_rate,
                "protect": app.state.rvc.protect,
            }
        )

    @app.post("/params")
    def set_params(request: SetParamsRequest):
        """
        Sets parameters for inference.
        Accepts a JSON object with parameter names and values.
        """
        try:
            app.state.rvc.set_params(**request.params)
            return JSONResponse(content={"message": "Parameters updated successfully"})
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/upload_model")
    async def upload_models(file: UploadFile = File(...)):
        """
        Uploads and extracts a ZIP file containing models.
        The models are extracted to the models directory.
        """
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tmp_file:
                tmp_path = tmp_file.name
                contents = await file.read()
                tmp_file.write(contents)

            _safe_extract_zip(tmp_path, app.state.rvc.models_dir)

            # Update the list of models after upload
            app.state.rvc.models = app.state.rvc._load_available_models()

            return JSONResponse(
                content={"message": "Models uploaded and extracted successfully"}
            )
        except (zipfile.BadZipFile, ValueError) as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            _unlink_quietly(tmp_path)

    @app.post("/set_device")
    def set_device(request: SetDeviceRequest):
        """
        Sets the device for inference (e.g., 'cpu', 'cpu:0', 'cuda:0', 'mps').
        """
        try:
            device = request.device
            app.state.rvc.set_device(device)
            return JSONResponse(content={"message": f"Device set to {device}"})
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    @app.post("/set_models_dir")
    def set_models_dir(request: SetModelsDirRequest):
        """
        Sets a new directory for models.
        The directory must exist and contain valid models.
        """
        try:
            new_models_dir = request.models_dir
            app.state.rvc.set_models_dir(new_models_dir)
            return JSONResponse(
                content={"message": f"Models directory set to {new_models_dir}"}
            )
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))


def create_app():
    app = FastAPI(
        title="RVC Python API",
        version=__version__,
        description="Retrieval-based Voice Conversion HTTP API",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    setup_routes(app)
    return app
