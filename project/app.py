import streamlit as st
import streamlit.components.v1 as components
from PIL import Image
import base64
from io import BytesIO

# ========================
# PAGE CONFIG
# ========================
st.set_page_config(
    page_title="🍰 Dessert Image Classification",
    layout="wide"
)

st.title("🍰 Dessert Image Classification")
st.caption("AI-powered dessert recognition — live webcam & image upload")

# 🔴 TEACHABLE MACHINE MODEL
TM_MODEL_URL = "https://teachablemachine.withgoogle.com/models/p8r5otCMk/"

# Dessert classes (must match TM order)
DESSERT_CLASSES = ["Ice Cream", "Donut", "Cheesecake", "Apple Pie"]

# ========================
# TABS
# ========================
tab1, tab2 = st.tabs(["📷 Live Webcam", "📁 Upload Image"])

# ========================
# TAB 1: LIVE WEBCAM
# ========================
with tab1:
    webcam_html = f"""
    <html>
    <head>
        <style>
            body {{
                background:#0f0f0f;
                font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
                margin:0;
                color:white;
            }}
            .app-container {{
                display:grid;
                grid-template-columns:1fr 380px;
                height:520px;
                max-width:1200px;
                margin:auto;
                background:#1c1c1c;
                border-radius:16px;
                overflow:hidden;
            }}
            .webcam-panel {{
                position:relative;
                background:#111;
                display:flex;
                align-items:center;
                justify-content:center;
            }}
            .panel-label {{
                position:absolute;
                bottom:16px;
                left:16px;
                background:rgba(0,0,0,0.8);
                padding:8px 16px;
                border-radius:20px;
                font-size:13px;
            }}
            .controls {{
                position:absolute;
                top:16px;
                right:16px;
                display:flex;
                gap:10px;
            }}
            button {{
                padding:10px 20px;
                border-radius:12px;
                border:none;
                cursor:pointer;
                font-weight:600;
            }}
            .start-btn {{ background:#ff85a2; color:white; }}
            .stop-btn {{ background:#e74c3c; color:white; }}
            .results-panel {{
                background:#1c1c1c;
                padding:24px;
                display:flex;
                flex-direction:column;
                gap:18px;
            }}
            .main-result {{
                background:#2d2d2d;
                padding:24px;
                border-radius:16px;
                text-align:center;
            }}
            .main-prediction {{
                font-size:34px;
                font-weight:800;
                color:#ff85a2;
            }}
            .confidence {{
                font-size:20px;
                font-weight:600;
            }}
            .prediction-item {{
                display:flex;
                align-items:center;
                gap:14px;
                padding:14px;
                background:#222;
                border-radius:12px;
            }}
            .pred-bar-bg {{
                width:110px;
                height:12px;
                background:#333;
                border-radius:6px;
                overflow:hidden;
            }}
            .pred-bar {{
                height:100%;
                background:linear-gradient(90deg,#ff85a2,#ffd6e0);
            }}
        </style>
    </head>

    <body>
    <div class="app-container">
        <div class="webcam-panel">
            <div id="webcam-container"></div>
            <div class="panel-label">📷 Live Webcam</div>
            <div class="controls">
                <button class="start-btn" onclick="startWebcam()">▶ Start</button>
                <button class="stop-btn" onclick="stopWebcam()">⏹ Stop</button>
            </div>
        </div>

        <div class="results-panel">
            <div class="main-result">
                <div id="main-prediction" class="main-prediction">Waiting...</div>
                <div id="confidence" class="confidence">0%</div>
            </div>

            {''.join([
                f'''
                <div class="prediction-item">
                    <div style="flex:1;">{cls}</div>
                    <div class="pred-bar-bg">
                        <div id="bar-{i}" class="pred-bar" style="width:0%"></div>
                    </div>
                    <div id="txt-{i}">0%</div>
                </div>
                '''
                for i, cls in enumerate(DESSERT_CLASSES)
            ])}
        </div>
    </div>

    <script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest/dist/tf.min.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/@teachablemachine/image@latest/dist/teachablemachine-image.min.js"></script>

    <script>
        const URL="{TM_MODEL_URL}";
        let model, webcam, running=false;

        async function startWebcam() {{
            model = await tmImage.load(URL+"model.json", URL+"metadata.json");
            webcam = new tmImage.Webcam(480,480,true);
            await webcam.setup();
            await webcam.play();
            running=true;
            document.getElementById("webcam-container").appendChild(webcam.canvas);
            loop();
        }}

        async function loop() {{
            if(!running) return;
            webcam.update();
            const preds = await model.predict(webcam.canvas);
            let top = preds[0];

            preds.forEach((p,i)=>{{
                const pct=Math.round(p.probability*100);
                document.getElementById(`bar-${{i}}`).style.width=pct+"%";
                document.getElementById(`txt-${{i}}`).innerText=pct+"%";
                if(p.probability>top.probability) top=p;
            }});

            document.getElementById("main-prediction").innerText=top.className;
            document.getElementById("confidence").innerText=
                Math.round(top.probability*100)+"%";

            requestAnimationFrame(loop);
        }}

        function stopWebcam() {{
            running=false;
            if(webcam) webcam.stop();
            document.getElementById("webcam-container").innerHTML="";
        }}
    </script>
    </body>
    </html>
    """
    components.html(webcam_html, height=560)

# ========================
# TAB 2: UPLOAD IMAGE (FIXED)
# ========================
with tab2:
    file = st.file_uploader("Upload a dessert image", type=["jpg","jpeg","png"])

    if file:
        image = Image.open(file)
        buf = BytesIO()
        image.save(buf, format="PNG")
        img64 = base64.b64encode(buf.getvalue()).decode()

        upload_html = f"""
<div style="
    display:grid;
    grid-template-columns:1fr 380px;
    height:520px;
    background:#1c1c1c;
    border-radius:16px;
    overflow:hidden;
">

    <!-- Image -->
    <div style="
        background:#111;
        display:flex;
        align-items:center;
        justify-content:center;
    ">
        <img id="img"
             src="data:image/png;base64,{img64}"
             style="max-width:100%;max-height:100%;object-fit:contain;">
    </div>

    <!-- Results -->
    <div style="padding:24px;color:white;">
        <div style="
            background:#2d2d2d;
            padding:20px;
            border-radius:16px;
            text-align:center;
            margin-bottom:16px;
        ">
            <div id="main"
                 style="font-size:30px;font-weight:800;color:#ff85a2;">
                Analyzing...
            </div>
            <div id="conf" style="font-size:18px;">Loading...</div>
        </div>

        <div id="details"></div>
    </div>
</div>

<script src="https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@latest/dist/tf.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/@teachablemachine/image@latest/dist/teachablemachine-image.min.js"></script>

<script>
window.addEventListener("load", async () => {{
    const img = document.getElementById("img");
    if (!img.complete) {{
        await new Promise(r => img.onload = r);
    }}

    const model = await tmImage.load(
        "{TM_MODEL_URL}model.json",
        "{TM_MODEL_URL}metadata.json"
    );

    const preds = await model.predict(img);
    preds.sort((a,b)=>b.probability-a.probability);

    // Main prediction
    document.getElementById("main").innerText = preds[0].className;
    document.getElementById("conf").innerText =
        Math.round(preds[0].probability*100) + "%";

    // Show all classes (including 0%)
    const details = document.getElementById("details");
    details.innerHTML = "";

    preds.forEach(p => {{
        const pct = Math.round(p.probability * 100);
        details.innerHTML += `
            <div style="
                display:flex;
                align-items:center;
                gap:10px;
                margin-bottom:12px;
            ">
                <div style="width:90px;">${{p.className}}</div>
                <div style="
                    flex:1;
                    height:12px;
                    background:#444;
                    border-radius:6px;
                    overflow:hidden;
                ">
                    <div style="
                        width:${{pct}}%;
                        height:100%;
                        background:linear-gradient(90deg,#ff85a2,#ffd6e0);
                    "></div>
                </div>
                <div style="width:40px;text-align:right;">
                    ${{pct}}%
                </div>
            </div>
        `;
    }});
    }});
</script>
"""

        components.html(upload_html, height=520)

    else:
        st.info("👆 Upload an image to see prediction results")

# Footer
st.markdown("---")
st.caption("🍓 Academic demo • 4-class dessert classification")
