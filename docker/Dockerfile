# CPU image for ONNX Runtime inference. OpenVINO can be added with requirements-openvino.txt.
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt pyproject.toml README.md LICENSE ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY assets ./assets
COPY models ./models

RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .

ENTRYPOINT ["python", "-m", "edge_cv_runtime"]
CMD ["probe"]
