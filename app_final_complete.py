from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from PIL import Image
import io
import uvicorn
import os

# إعدادات TensorFlow لتقليل الرسائل المزعجة
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = '-1' 
import tensorflow as tf

app = FastAPI()

# إعداد المجلدات
os.makedirs("static", exist_ok=True)
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ==================== تحميل الموديل الحقيقي بدقة ====================
CLASS_NAMES = ["COVID-19", "Normal", "Pneumonia", "Tuberculosis"]
MODEL_PATH = "final_model.keras"

if os.path.exists(MODEL_PATH):
    # تحميل الموديل مع تجاهل الـ Compile لضمان السرعة وعدم التعارض
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print(f"✅ Real Model Loaded Successfully: {MODEL_PATH}")
else:
    print(f"❌ Error: {MODEL_PATH} Not Found! Make sure it is in the project folder.")
    exit()

def preprocess_image(image_bytes):
    # تحضير الصورة بنفس مواصفات التدريب (EfficientNet)
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224)) 
    arr = np.array(img).astype(np.float32)
    # أهم سطر لاستعادة دقة الـ 98%:
    arr = tf.keras.applications.efficientnet.preprocess_input(arr)
    return np.expand_dims(arr, axis=0)

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        img_tensor = preprocess_image(contents)
        preds = model.predict(img_tensor, verbose=0)[0]
        
        results = [{"disease": CLASS_NAMES[i], "confidence": float(preds[i]) * 100} for i in range(4)]
        results.sort(key=lambda x: x["confidence"], reverse=True)
        return {"prediction": results[0]["disease"], "confidence": results[0]["confidence"], "all": results}
    except Exception as e: return {"error": str(e)}

# ==================== الواجهة (HTML/JS) المتكاملة ====================
HTML_CONTENT = """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <title>Smart Diagnosis System</title>
    <style>
        :root { --p: #3b82f6; --glass: rgba(255, 255, 255, 0.1); }
        * { box-sizing: border-box; transition: 0.3s; }
        body { 
            margin: 0; font-family: 'Segoe UI', Tahoma; 
            background: #0f172a url('/static/background.jpg') no-repeat center center fixed; 
            background-size: cover; color: white; overflow-x: hidden;
        }
        body::before { content: ''; position: fixed; inset: 0; background: rgba(0,0,0,0.6); z-index: -1; }
        .glass { background: var(--glass); backdrop-filter: blur(20px); border: 1px solid rgba(255,255,255,0.2); border-radius: 25px; }
        
        nav { display: flex; justify-content: space-between; align-items: center; padding: 15px 5%; background: rgba(0,0,0,0.4); backdrop-filter: blur(10px); position: sticky; top: 0; z-index: 100; }
        .lang-btn { background: white; color: black; border: none; padding: 6px 20px; border-radius: 20px; cursor: pointer; font-weight: bold; }

        .login-screen { height: 90vh; display: flex; justify-content: center; align-items: center; }
        .login-card { width: 420px; padding: 40px; text-align: center; }
        input { width: 100%; padding: 14px; margin: 10px 0; border-radius: 12px; border: 1px solid rgba(255,255,255,0.2); background: rgba(255,255,255,0.1); color: white; outline: none; }
        
        #dashboard { display: none; padding: 30px 5%; grid-template-columns: 320px 1fr; gap: 25px; }
        .sidebar { padding: 25px; height: fit-content; }
        .main-content { padding: 40px; text-align: center; }
        
        .upload-zone { border: 2px dashed rgba(255,255,255,0.3); padding: 40px; border-radius: 25px; cursor: pointer; margin-bottom: 25px; }
        .btn { background: linear-gradient(135deg, #2563eb, #3b82f6); color: white; border: none; padding: 15px; border-radius: 12px; cursor: pointer; font-weight: bold; width: 100%; margin-top: 10px; font-size: 16px; }
        
        #preview { max-width: 320px; border-radius: 20px; display: none; margin: 20px auto; border: 4px solid var(--glass); }
        .res-box { display: none; margin-top: 35px; text-align: right; }
        .bar-bg { background: rgba(255,255,255,0.1); height: 14px; border-radius: 10px; overflow: hidden; margin: 8px 0 20px; }
        .bar-fill { height: 100%; width: 0; background: var(--p); }

        .modal { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.8); z-index: 1000; justify-content: center; align-items: center; }
        .modal-content { background: #1e293b; width: 500px; padding: 30px; border-radius: 25px; border: 1px solid var(--p); }
        .doctor-card { background: rgba(255,255,255,0.05); padding: 10px; border-radius: 12px; margin-bottom: 8px; border-right: 4px solid var(--p); }

        @media print { body * { visibility: hidden; } #print-area { visibility: visible; } }
    </style>
</head>
<body>

<nav>
    <div id="navTitle">نظام تحليل الأشعة</div>
    <button class="lang-btn" onclick="toggleLang()">English</button>
</nav>

<div id="loginScreen" class="login-screen">
    <div class="login-card glass">
        <h2 id="loginTitle">تسجيل الدخول</h2>
        <input type="text" id="name" placeholder="الاسم الكامل">
        <input type="number" id="age" placeholder="العمر">
        <input type="text" id="phone" placeholder="رقم الهاتف">
        <button class="btn" onclick="login()" id="loginBtn">دخول</button>
    </div>
</div>

<div id="dashboard" class="dashboard">
    <div class="sidebar glass">
        <h3 id="histTitle">السجل</h3>
        <div id="historyList"></div>
        <button class="btn" style="background:#f59e0b" onclick="showHelp()" id="helpBtn">🆘 المساعدة</button>
        <button class="btn" style="background:#ef4444" onclick="location.reload()" id="exitBtn">🚪 خروج</button>
    </div>
    <div class="main-content glass">
        <h3 id="welcome">مرحباً بك</h3>
        <div class="upload-zone" onclick="document.getElementById('fileInput').click()">
            <p id="uploadTxt">اختر صورة الأشعة</p>
            <input type="file" id="fileInput" hidden onchange="handleImg(event)">
        </div>
        <img id="preview">
        <button id="analyzeBtn" class="btn" disabled onclick="analyze()">🔬 تحليل</button>
        <div id="resArea" class="res-box">
            <h2 id="finalRes"></h2>
            <div id="detailBars"></div>
            <button class="btn" style="background:#475569" onclick="printReport()">📄 طباعة تقرير</button>
        </div>
    </div>
</div>

<div id="helpModal" class="modal" onclick="this.style.display='none'">
    <div class="modal-content glass" onclick="event.stopPropagation()">
        <h2>أرقام الطوارئ</h2>
        <div class="doctor-card">🏥 مستشفى الصدر: 02-23456789</div>
        <div class="doctor-card">🚑 الإسعاف: 123</div>
        <div class="doctor-card">👨‍⚕️ د. أحمد (صدر): 01223456789</div>
        <div class="doctor-card">🦠 خط كورونا: 105</div>
        <button class="btn" onclick="document.getElementById('helpModal').style.display='none'">إغلاق</button>
    </div>
</div>

<script>
    let currentLang = 'ar'; let user = {}; let lastRes = null; let imgData = "";
    const texts = {
        ar: { nav: "نظام تحليل الأشعة", login: "تسجيل الدخول", name: "الاسم", age: "العمر", phone: "الهاتف", loginBtn: "دخول", hist: "السجل", help: "🆘 المساعدة", exit: "🚪 خروج", upload: "اختر صورة الأشعة", welcome: "مرحباً: " },
        en: { nav: "X-Ray System", login: "Login", name: "Name", age: "Age", phone: "Phone", loginBtn: "Login", hist: "History", help: "🆘 Help", exit: "🚪 Exit", upload: "Upload Image", welcome: "Welcome: " }
    };

    function toggleLang() {
        currentLang = currentLang === 'ar' ? 'en' : 'ar';
        document.body.dir = currentLang === 'ar' ? 'rtl' : 'ltr';
        const t = texts[currentLang];
        document.getElementById('navTitle').innerText = t.nav;
        document.getElementById('loginTitle').innerText = t.login;
        document.getElementById('name').placeholder = t.name;
        document.getElementById('loginBtn').innerText = t.loginBtn;
        document.getElementById('welcome').innerText = t.welcome + (user.name || "");
    }

    function login() {
        user = { name: document.getElementById('name').value, age: document.getElementById('age').value };
        if(!user.name || !user.age) return alert("البيانات ناقصة");
        document.getElementById('loginScreen').style.display = 'none';
        document.getElementById('dashboard').style.display = 'grid';
        document.getElementById('welcome').innerText = texts[currentLang].welcome + user.name;
    }

    function handleImg(e) {
        const file = e.target.files[0];
        if(file) {
            const r = new FileReader();
            r.onload = (ex) => {
                imgData = ex.target.result;
                document.getElementById('preview').src = imgData;
                document.getElementById('preview').style.display = 'block';
                document.getElementById('analyzeBtn').disabled = false;
            };
            r.readAsDataURL(file);
        }
    }

    async function analyze() {
        const btn = document.getElementById('analyzeBtn');
        btn.innerText = "⏳..."; btn.disabled = true;
        const fd = new FormData(); fd.append('file', document.getElementById('fileInput').files[0]);
        const res = await fetch('/predict', {method:'POST', body:fd});
        const data = await res.json();
        lastRes = data;
        document.getElementById('resArea').style.display = 'block';
        document.getElementById('finalRes').innerText = data.prediction + " (" + data.confidence.toFixed(1) + "%)";
        let html = "";
        data.all.forEach((r, i) => {
            html += `<div>${r.disease} (${r.confidence.toFixed(1)}%)</div><div class="bar-bg"><div class="bar-fill" style="width:${r.confidence}%; background:#3b82f6"></div></div>`;
        });
        document.getElementById('detailBars').innerHTML = html;
        btn.innerText = "🔬 تحليل"; btn.disabled = false;
    }

    function showHelp() { document.getElementById('helpModal').style.display = 'flex'; }

    function printReport() {
        const win = window.open('', '_blank');
        win.document.write(`<html><body style="direction:rtl; font-family:Arial; padding:50px; border:10px solid #eee;">
            <h1 style="text-align:center; color:#2563eb;">تقرير طبي - أشعة الصدر</h1>
            <hr>
            <p><strong>الاسم:</strong> ${user.name} | <strong>العمر:</strong> ${user.age}</p>
            <h2 style="background:#f1f5f9; padding:10px;">التشخيص: ${lastRes.prediction} (${lastRes.confidence.toFixed(1)}%)</h2>
            <img src="${imgData}" style="width:300px; border-radius:10px;">
            <h3>تفاصيل:</h3>
            ${document.getElementById('detailBars').innerHTML}
            <p style="margin-top:50px; font-size:12px; color:gray;">تم التحليل بواسطة نظام الذكاء الاصطناعي - استشر طبيبك المختص.</p>
            <script>window.print();<\\/script>
        </body></html>`);
        win.document.close();
    }
</script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def index(): return HTML_CONTENT

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)