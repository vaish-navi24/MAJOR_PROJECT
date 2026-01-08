FROM pytorch/pytorch:2.7.0-cuda11.8-cudnn9-runtime

WORKDIR /workspace

# System dependencies (for MNE + EDF)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY docker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY data/ data/

CMD ["bash"]
