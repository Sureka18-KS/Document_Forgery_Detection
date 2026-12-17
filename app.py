import base64
import io
import uuid
from pathlib import Path

from flask import Flask, render_template_string, request
from PIL import Image, ImageEnhance
from ultralytics import YOLO

from features import ela_image

BASE = Path(__file__).parent
UPLOADS = BASE / "uploads"
YOLO_MODEL_PATH = BASE / "runs" / "detect" / "model" / "document_forgery" / "weights" / "best.pt"
UPLOADS.mkdir(exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

yolo_model = YOLO(str(YOLO_MODEL_PATH)) if YOLO_MODEL_PATH.exists() else None

PAGE = """<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Document forgery check</title>
<style>
:root{color-scheme:light dark;--bg:#e9eef0;--ink:#14262e;--sheet:#fff;--line:#9bb0b8;--stamp:#b3261e;--ok:#17704a}
@media(prefers-color-scheme:dark){:root{--bg:#101b20;--ink:#e3ecef;--sheet:#192930;--line:#4d656f;--stamp:#ff8a80;--ok:#6fd3a5}}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.6 "Trebuchet MS",sans-serif}
main{max-width:960px;margin:auto;padding:32px 16px}
h1{font-family:Georgia,serif;margin:0 0 8px}
form{background:var(--sheet);border:2px dashed var(--line);padding:24px;margin:24px 0}
button{font:inherit;padding:8px 18px;background:var(--ink);color:var(--bg);border:0;cursor:pointer}
.stamp{display:inline-block;border:4px double;padding:4px 16px;font:bold 1.6rem Georgia,serif;transform:rotate(-3deg)}
.forged{color:var(--stamp)}.ok{color:var(--ok)}
.pair{display:flex;gap:16px;flex-wrap:wrap}figure{margin:0;flex:1 1 280px}img{max-width:100%}
</style>
<main>
<h1>Document forgery check</h1>
<p>Upload a JPG or PNG scan of a document.</p>
<form method="post" enctype="multipart/form-data">
<input type="file" name="file" accept=".jpg,.jpeg,.png" required> <button>Check document</button>
</form>
{% if error %}<p class="forged">{{ error }}</p>{% endif %}
{% if verdict %}
<p class="stamp {{ css }}">{{ verdict }}</p>
<p>Model confidence: {{ confidence }}%. This is a screening result, not proof.</p>
<div class="pair">
<figure><img src="{{ original }}" alt="Uploaded document"><figcaption>Uploaded</figcaption></figure>
<figure><img src="{{ detected }}" alt="YOLO Detection"><figcaption>YOLO Detection (Marked areas)</figcaption></figure>
<figure><img src="{{ ela }}" alt="Error level analysis"><figcaption>Error levels (bright areas need a closer look)</figcaption></figure>
</div>
{% endif %}
</main>"""

def data_url(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        return render_template_string(PAGE)
    file = request.files.get("file")
    ext = Path(file.filename).suffix.lower() if file else ""
    if ext not in {".jpg", ".jpeg", ".png"}:
        return render_template_string(PAGE, error="Choose a JPG or PNG file.")
    if yolo_model is None:
        return render_template_string(PAGE, error="YOLO best.pt not found. Check path.")

    path = UPLOADS / f"{uuid.uuid4().hex}{ext}"
    file.save(path)

    if path.stat().st_size == 0:
        path.unlink(missing_ok=True)
        return render_template_string(PAGE, error="Uploaded file is empty. Please choose another image.")

    try:
        with Image.open(path) as img:
            original = img.convert("RGB")
        ela = ImageEnhance.Brightness(ela_image(original)).enhance(15)

        results = yolo_model.predict(source=str(path), conf=0.25)
        result = results[0]

        annotated_bgr = result.plot()
        detected_img = Image.fromarray(annotated_bgr[..., ::-1])

        boxes = result.boxes
        if len(boxes) > 0:
            max_conf = float(boxes.conf.max()) * 100
            forged = True
        else:
            max_conf = 90.0
            forged = False

    except Exception as e:
        return render_template_string(PAGE, error=f"Error: {e}")

    return render_template_string(
        PAGE,
        verdict="Possibly forged" if forged else "Looks authentic",
        css="forged" if forged else "ok",
        confidence=round(max_conf, 1),
        original=data_url(original),
        detected=data_url(detected_img),
        ela=data_url(ela),
    )

if __name__ == "__main__":
    app.run(debug=False)
