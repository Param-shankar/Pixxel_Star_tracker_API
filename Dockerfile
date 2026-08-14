FROM python:3.12-slim

WORKDIR /pixxel

# deps first so this layer caches across code edits
COPY requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# relative destinations -> /pixxel/main.py and /pixxel/app/
COPY main.py main.py
COPY app/ app/

# Skyfield's load() resolves relative to CWD, so the kernel sits in WORKDIR.
# Copied last: it is 114 MB and changes far less often than the code.
COPY de440.bsp de440.bsp

EXPOSE 8000

CMD ["uvicorn", "main:api", "--host", "0.0.0.0", "--port", "8000"]
