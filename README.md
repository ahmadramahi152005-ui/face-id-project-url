# Face ID

Webcam face recognition with a Flask web app and API. The browser requests camera access and sends frames to the Flask server for recognition.

## Run locally

Use Python 3.10, then install dependencies and start the web app:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m recognition.server
```

Open `http://localhost:5000` and allow camera access. Do not open `recognition/templates/index.html` directly: the page needs the Flask server at `/recognize`. Add face images you have permission to use to `known_faces`; files such as `Yazan.jpeg`, `Yazan1.jpeg`, and `Yazan2.jpeg` are treated as one person named `Yazan`.

## Deploy with GitHub and Render

GitHub stores the source code; Render runs the Flask server. Push this project to a GitHub repository, then create a Render **Blueprint** from that repository and apply `render.yaml`. The generated Render URL uses HTTPS, which is required for camera access outside localhost.

Face images are deliberately excluded from Git. To recognize registered people after deployment, provide their images to the service through private, persistent storage and set `KNOWN_FACES_DIR` in Render to that directory. The default Render filesystem is not persistent across deploys. Do not put face images in a public repository or expose them through an unauthenticated upload endpoint. GitHub stores this source code; it does not run the Flask server by itself.

## Endpoints

- `GET /` — browser webcam interface
- `GET /health` — service health
- `POST /recognize` — multipart form upload with an `image` file
