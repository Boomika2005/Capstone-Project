from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import joblib, numpy as np, pandas as pd
import mysql.connector, bcrypt, jwt, shap
from datetime import datetime, timedelta
from functools import wraps
import io, json, traceback, requests
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.enums import TA_CENTER

app = Flask(__name__)
CORS(app)
app.config['SECRET_KEY'] = 'genoscan-secret-key-2024'

# ── Groq API Key ───────────────────────────────────────────────────
GROQ_API_KEY = "use your api key"

# ── DB Config ──────────────────────────────────────────────────────
DB_CONFIG = {
    'host':     'localhost',
    'user':     'root',
    'password': 'use your password',
    'database': 'genoscan'
}

def get_db():
    return mysql.connector.connect(**DB_CONFIG)

def init_db():
    conn = get_db(); cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id         INT AUTO_INCREMENT PRIMARY KEY,
            name       VARCHAR(100) NOT NULL,
            email      VARCHAR(100) UNIQUE NOT NULL,
            password   VARCHAR(255) NOT NULL,
            role       ENUM('doctor','patient') NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS reports (
            id             INT AUTO_INCREMENT PRIMARY KEY,
            patient_id     INT NOT NULL,
            doctor_id      INT NOT NULL,
            patient_name   VARCHAR(100),
            inputs         JSON,
            disorder_pred  INT,
            disorder_probs JSON,
            subclass_pred  INT,
            subclass_probs JSON,
            top2           JSON,
            shap_values    JSON,
            ai_explanation MEDIUMTEXT,
            doctor_notes   MEDIUMTEXT,
            approved       BOOLEAN DEFAULT FALSE,
            created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            approved_at    TIMESTAMP NULL,
            FOREIGN KEY (patient_id) REFERENCES users(id),
            FOREIGN KEY (doctor_id)  REFERENCES users(id)
        )
    """)
    conn.commit(); cur.close(); conn.close()

    # Safely add new columns to existing DB (ignored if already present)
    for col, definition in [
        ("ai_explanation", "MEDIUMTEXT AFTER shap_values"),
        ("doctor_notes",   "MEDIUMTEXT AFTER ai_explanation"),
    ]:
        try:
            conn = get_db(); cur = conn.cursor()
            cur.execute(f"ALTER TABLE reports ADD COLUMN {col} {definition}")
            conn.commit(); cur.close(); conn.close()
            print(f"Column '{col}' added")
        except Exception:
            pass  # Already exists

    print("Database ready")

# ── Load models ────────────────────────────────────────────────────
print("Loading models...")
disorder_model    = joblib.load("genetic_et_rf_model.pkl")
disorder_encoders = joblib.load("disorder_encoders.pkl")
subclass_model    = joblib.load("subclass_model_final.pkl")
subclass_encoders = joblib.load("encoders.pkl")
feature_selector  = joblib.load("feature_selector.pkl")
print("All models loaded!")

SUBCLASS_COLS = [
    "Patient Age","Genes in mother's side","Inherited from father",
    "Maternal gene","Paternal gene","Blood cell count (mcL)",
    "Mother's age","Father's age","Institute Name","Location of Institute",
    "Status","Respiratory Rate (breaths/min)","Heart Rate (rates/min",
    "Test 1","Test 2","Test 3","Test 4","Test 5",
    "Parental consent","Follow-up","Gender","Birth asphyxia",
    "Autopsy shows birth defect (if applicable)","Place of birth",
    "Folic acid details (peri-conceptional)","H/O serious maternal illness",
    "H/O radiation exposure (x-ray)","H/O substance abuse",
    "Assisted conception IVF/ART","History of anomalies in previous pregnancies",
    "No. of previous abortion","Birth defects",
    "White Blood cell count (thousand per microliter)","Blood test result",
    "Symptom 1","Symptom 2","Symptom 3","Symptom 4","Symptom 5",
    "Genetic Disorder",
]

D_SHORT  = ['Mitochondrial', 'Multifactorial', 'Single-Gene']
SC_NAMES = ["Alzheimer's","Cancer","Cystic Fibrosis","Diabetes",
            "Hemochromatosis","Leber's Hereditary Neuropathy",
            "Leigh Syndrome","Mitochondrial Myopathy","Tay-Sachs"]
D_NAMES  = [
    "Mitochondrial Genetic Inheritance Disorders",
    "Multifactorial Genetic Inheritance Disorders",
    "Single-Gene Inheritance Diseases"
]

# ── Token helper ───────────────────────────────────────────────────
def get_token():
    t = request.headers.get('Authorization', '').replace('Bearer ', '').strip()
    if not t:
        t = request.args.get('token', '').strip()
    return t

# ── Auth decorators ────────────────────────────────────────────────
def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = get_token()
        if not token:
            return jsonify({'error': 'Token missing'}), 401
        try:
            request.user = jwt.decode(token, app.config['SECRET_KEY'], algorithms=['HS256'])
        except Exception:
            return jsonify({'error': 'Invalid token'}), 401
        return f(*args, **kwargs)
    return decorated

def doctor_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = get_token()
        if not token:
            return jsonify({'error': 'Token missing'}), 401
        try:
            data = jwt.decode(token, app.config['SECRET_KEY'], algorithms=['HS256'])
            if data['role'] != 'doctor':
                return jsonify({'error': 'Doctor access required'}), 403
            request.user = data
        except Exception:
            return jsonify({'error': 'Invalid token'}), 401
        return f(*args, **kwargs)
    return decorated

# ── ML helpers ────────────────────────────────────────────────────
def yes_no(v):
    if str(v).lower() in ['yes', 'y', '1', 'true']:
        return 1
    return 0

def parse_input(body):
    syms = body.get("symptoms", [])
    BLOOD_TEST_MAP = {"normal": 2, "slightly abnormal": 3, "inconclusive": 1, "abnormal": 0}
    BIRTH_ASP_MAP  = {"No": 0, "No record": 1, "Yes": 2}
    YES_NO_MAP     = {"Yes": 1, "No": 0}
    defaults = {
        "Parental consent": 1, "Follow-up": 1, "Gender": 1, "Place of birth": 1,
        "Assisted conception IVF/ART": 0,
        "Autopsy shows birth defect (if applicable)": 0,
        "Folic acid details (peri-conceptional)": 1,
        "H/O serious maternal illness": yes_no(body.get("maternalIllness","No")),
        "H/O radiation exposure (x-ray)": yes_no(body.get("radiation","No")),
        "H/O substance abuse": yes_no(body.get("substanceAbuse","No")),
        "History of anomalies in previous pregnancies": 0,
        "Birth defects": 0, "Status": 1, "Institute Name": 1,
        "Location of Institute": 1,
        "Test 1": 1, "Test 2": 1, "Test 3": 1, "Test 4": 1, "Test 5": 1
    }
    data = pd.DataFrame([{
        "Patient Age": float(body.get("age",0) or 0),
        "Mother's age": float(body.get("motherAge",0) or 0),
        "Father's age": float(body.get("fatherAge",0) or 0),
        "Blood cell count (mcL)": float(body.get("bloodCell",0) or 0),
        "White Blood cell count (thousand per microliter)": float(body.get("wbc",0) or 0),
        "Blood test result": BLOOD_TEST_MAP.get(body.get("bloodTestResult","normal"), 2),
        "Birth asphyxia": BIRTH_ASP_MAP.get(body.get("birthAsphyxia","No record"), 1),
        "No. of previous abortion": float(body.get("prevAbortions",0) or 0),
        "Genes in mother's side": YES_NO_MAP.get(body.get("genesMother","No"), 0),
        "Inherited from father": YES_NO_MAP.get(body.get("genesFather","No"), 0),
        "Maternal gene": YES_NO_MAP.get(body.get("maternalGene","No"), 0),
        "Paternal gene": YES_NO_MAP.get(body.get("paternalGene","No"), 0),
        "Symptom 1": 1.0 if len(syms) >= 1 else 0.0,
        "Symptom 2": 1.0 if len(syms) >= 2 else 0.0,
        "Symptom 3": 1.0 if len(syms) >= 3 else 0.0,
        "Symptom 4": 1.0 if len(syms) >= 4 else 0.0,
        "Symptom 5": 1.0 if len(syms) >= 5 else 0.0,
        **defaults
    }])
    for col in ["Leber's Hereditary Neuropathy", "Mitochondrial Myopathy"]:
        if col not in data.columns:
            data[col] = 1
    return data

def apply_enc(df, encoders):
    df = df.copy()
    for col in df.columns:
        if col in encoders:
            le = encoders[col]
            df[col] = df[col].apply(
                lambda v: int(le.transform([v])[0]) if str(v) in le.classes_ else 0
            )
    return df

def align(df, model):
    if hasattr(model, 'feature_names_in_'):
        for col in model.feature_names_in_:
            if col not in df.columns:
                df[col] = 0
        df = df[model.feature_names_in_]
    return df

def build_sub_arr(X_enc, dis_pred):
    X_enc = X_enc.copy()
    X_enc["Genetic Disorder"] = dis_pred
    return np.array([[float(X_enc[c].values[0]) if c in X_enc.columns else 0.0 for c in SUBCLASS_COLS]])

def run_prediction(body, return_all=False):
    X  = parse_input(body)
    Xd = align(apply_enc(X.copy(), disorder_encoders), disorder_model)
    dis_pred  = int(disorder_model.predict(Xd)[0])
    dis_probs = disorder_model.predict_proba(Xd)[0].tolist()
    Xs   = apply_enc(X.copy(), subclass_encoders)
    Xsel = feature_selector.transform(build_sub_arr(Xs, dis_pred))
    sub_pred  = int(subclass_model.predict(Xsel)[0])
    sub_probs = subclass_model.predict_proba(Xsel)[0].tolist()
    top2      = np.argsort(sub_probs)[::-1][:2].tolist()
    shap_vals = {}
    try:
        et_fitted   = disorder_model.estimators_[0]
        feat_names  = list(Xd.columns)
        importances = et_fitted.feature_importances_
        Xd_vals     = Xd.values[0]
        shap_approx = {fname: round(float(importances[i]*Xd_vals[i]),4)
                       for i,fname in enumerate(feat_names)}
        pairs     = sorted(shap_approx.items(), key=lambda x: abs(x[1]), reverse=True)
        shap_vals = dict(pairs[:10])
    except Exception as e:
        print("SHAP error:", e)
    result = {
        "disorder_pred":  dis_pred, "disorder_probs": dis_probs,
        "subclass_pred":  sub_pred, "subclass_probs": sub_probs,
        "top2": top2, "shap_values": shap_vals
    }
    if return_all:
        all_results = []
        for d_idx in range(3):
            Xsel_all = feature_selector.transform(build_sub_arr(Xs, d_idx))
            sub_p    = int(subclass_model.predict(Xsel_all)[0])
            sub_pr   = subclass_model.predict_proba(Xsel_all)[0].tolist()
            top2_all = np.argsort(sub_pr)[::-1][:2].tolist()
            all_results.append({
                "disorder_idx": d_idx, "disorder_name": D_SHORT[d_idx],
                "subclass_pred": sub_p, "subclass_probs": sub_pr, "top2": top2_all
            })
        result["all_disorders"] = all_results
    return result

# ── Shared AI explanation helper ──────────────────────────────────
def generate_ai_explanation(inputs, result):
    """Calls Groq and returns explanation string. Never raises."""
    try:
        shap_vals     = result.get("shap_values", {})
        dis_pred      = result["disorder_pred"]
        sub_pred      = result["subclass_pred"]
        dis_probs     = result["disorder_probs"]
        disorder_name = D_NAMES[dis_pred] if dis_pred < len(D_NAMES) else "Unknown"
        subclass_name = SC_NAMES[sub_pred] if sub_pred < len(SC_NAMES) else "Unknown"
        confidence    = round(max(dis_probs) * 100, 1) if dis_probs else 0
        symptoms_str  = ", ".join(inputs.get("symptoms", [])) or "None reported"
        shap_lines = ""
        for feat, val in list(shap_vals.items())[:8]:
            direction = "INCREASED" if val > 0 else "DECREASED"
            shap_lines += f"  - {feat}: {val:+.4f} ({direction} likelihood)\n"

        prompt = f"""You are a compassionate genetic counselor explaining a genetic disorder prediction to a patient and their family. Use simple, warm, easy-to-understand language. Avoid technical jargon. Explain everything as if talking to someone with no medical background.

PREDICTION RESULTS:
- Disorder: {disorder_name} (Confidence: {confidence}%)
- Subclass: {subclass_name}

PATIENT DATA:
- Age: {inputs.get("age", "N/A")} | Mother's Age: {inputs.get("motherAge", "N/A")} | Father's Age: {inputs.get("fatherAge", "N/A")}
- Blood Cell Count: {inputs.get("bloodCell", "N/A")} | WBC: {inputs.get("wbc", "N/A")}
- Blood Test Result: {inputs.get("bloodTestResult", "N/A")} | Birth Asphyxia: {inputs.get("birthAsphyxia", "N/A")}
- Genes in Mother's Side: {inputs.get("genesMother", "N/A")} | Inherited from Father: {inputs.get("genesFather", "N/A")}
- Maternal Gene: {inputs.get("maternalGene", "N/A")} | Paternal Gene: {inputs.get("paternalGene", "N/A")}
- Symptoms: {symptoms_str}
- Previous Abortions: {inputs.get("prevAbortions", 0)}
- Substance Abuse: {inputs.get("substanceAbuse", "N/A")} | Radiation Exposure: {inputs.get("radiation", "N/A")}
- Maternal Illness: {inputs.get("maternalIllness", "N/A")}

SHAP FEATURE CONTRIBUTIONS (DO NOT mention these numbers to the patient):
{shap_lines}

Write the explanation with EXACTLY these 5 section headers:

1. WHAT IS THIS CONDITION?
- 3-4 simple sentences explaining {subclass_name} in everyday language.
- Use a simple analogy if helpful.
- Reassure the patient this is a risk prediction, not a final diagnosis.

2. WHY MIGHT THIS BE HAPPENING?
- Explain possible reasons based on patient data in simple terms.
- Do NOT mention SHAP values. Say "Our analysis found..." or "Based on your information...".
- Friendly, caring tone. Never blame the patient.

3. THINGS WORKING IN YOUR FAVOUR
- Encouraging list of positive factors from patient data.
- Use language like "The good news is..." or "Something that helps is...".

4. HOW TO STAY HEALTHY & PREVENT PROGRESSION
- Simple practical advice with headings: Food & Diet, Exercise, Sleep & Stress, Supplements, Family Steps.
- 2-3 plain-language tips under each heading.

5. YOUR NEXT STEPS
- Numbered steps (Step 1, Step 2...).
- Who to visit, what tests to ask for, how often to check up, what to tell family.
- End with a warm encouraging sentence.

Rules: NEVER mention SHAP scores, probabilities, or confidence numbers. NEVER use: SHAP, feature importance, ML model, mcL, uL. Always warm, human, caring language."""

        payload = {
            "model": "llama-3.3-70b-versatile",
            "messages": [
                {"role": "system", "content": "You are a compassionate genetic counselor AI. Explain predictions in simple, warm, patient-friendly language."},
                {"role": "user",   "content": prompt}
            ],
            "temperature": 0.4,
            "max_tokens": 1500
        }
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
            json=payload, timeout=30
        )
        if resp.status_code == 200:
            return resp.json()["choices"][0]["message"]["content"]
        print(f"Groq error {resp.status_code}: {resp.text}")
        return "AI explanation could not be generated at this time."
    except Exception as e:
        print("AI explanation error:", e)
        return "AI explanation could not be generated at this time."


# ══════════════════════════════════════════════════════════════════
# AUTH
# ══════════════════════════════════════════════════════════════════

@app.route("/")
def home():
    return jsonify({"status": "GenoScan API running"})

@app.route("/health")
def health():
    return jsonify({"status": "ok"})

@app.route("/auth/register", methods=["POST"])
def register():
    try:
        b        = request.get_json()
        name     = b.get("name","").strip()
        email    = b.get("email","").strip().lower()
        password = b.get("password","")
        role     = b.get("role","patient")
        if not all([name, email, password]):
            return jsonify({"error": "All fields required"}), 400
        hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()
        conn = get_db(); cur = conn.cursor()
        cur.execute("INSERT INTO users(name,email,password,role) VALUES(%s,%s,%s,%s)",
                    (name, email, hashed, role))
        conn.commit(); uid = cur.lastrowid; cur.close(); conn.close()
        token = jwt.encode({'id': uid, 'name': name, 'email': email, 'role': role,
                            'exp': datetime.utcnow() + timedelta(hours=24)},
                           app.config['SECRET_KEY'], algorithm='HS256')
        return jsonify({"token": token, "role": role, "name": name, "id": uid})
    except mysql.connector.IntegrityError:
        return jsonify({"error": "Email already registered"}), 400
    except Exception as e:
        traceback.print_exc(); return jsonify({"error": str(e)}), 500

@app.route("/auth/login", methods=["POST"])
def login():
    try:
        b        = request.get_json()
        email    = b.get("email","").strip().lower()
        password = b.get("password","")
        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT * FROM users WHERE email=%s", (email,))
        user = cur.fetchone(); cur.close(); conn.close()
        if not user or not bcrypt.checkpw(password.encode(), user['password'].encode()):
            return jsonify({"error": "Invalid email or password"}), 401
        token = jwt.encode({'id': user['id'], 'name': user['name'],
                            'email': user['email'], 'role': user['role'],
                            'exp': datetime.utcnow() + timedelta(hours=24)},
                           app.config['SECRET_KEY'], algorithm='HS256')
        return jsonify({"token": token, "role": user['role'],
                        "name": user['name'], "id": user['id']})
    except Exception as e:
        traceback.print_exc(); return jsonify({"error": str(e)}), 500


# ══════════════════════════════════════════════════════════════════
# DOCTOR
# ══════════════════════════════════════════════════════════════════

@app.route("/doctor/patients")
@doctor_required
def get_patients():
    conn = get_db(); cur = conn.cursor(dictionary=True)
    cur.execute("SELECT id,name,email FROM users WHERE role='patient' ORDER BY name")
    p = cur.fetchall(); cur.close(); conn.close()
    return jsonify({"patients": p})

@app.route("/doctor/predict", methods=["POST"])
@doctor_required
def doctor_predict():
    try:
        body = request.get_json()
        return jsonify(run_prediction(body, return_all=True))
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/doctor/save_report", methods=["POST"])
@doctor_required
def save_report():
    try:
        b            = request.get_json()
        pid          = b.get("patient_id")
        inputs       = b.get("inputs", {})
        doctor_notes = b.get("doctor_notes", "").strip()   # optional at save time

        result         = run_prediction(inputs)
        ai_explanation = generate_ai_explanation(inputs, result)

        conn = get_db(); cur = conn.cursor(dictionary=True)
        cur.execute("SELECT name FROM users WHERE id=%s", (pid,))
        pt    = cur.fetchone()
        pname = pt['name'] if pt else "Unknown"

        cur.execute("""
            INSERT INTO reports (
                patient_id, doctor_id, patient_name, inputs,
                disorder_pred, disorder_probs, subclass_pred, subclass_probs,
                top2, shap_values, ai_explanation, doctor_notes
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """, (
            pid, request.user['id'], pname, json.dumps(inputs),
            result['disorder_pred'],  json.dumps(result['disorder_probs']),
            result['subclass_pred'],  json.dumps(result['subclass_probs']),
            json.dumps(result['top2']), json.dumps(result['shap_values']),
            ai_explanation, doctor_notes
        ))
        conn.commit(); rid = cur.lastrowid; cur.close(); conn.close()

        return jsonify({
            "message": "Report saved", "report_id": rid,
            "ai_explanation": ai_explanation,
            "doctor_notes": doctor_notes,
            **result
        })
    except Exception as e:
        traceback.print_exc(); return jsonify({"error": str(e)}), 500


# ── NEW: Add / update doctor notes on an existing report ─────────
@app.route("/doctor/notes/<int:rid>", methods=["POST"])
@doctor_required
def update_notes(rid):
    """
    Doctor adds or edits their personal notes on a saved report.

    Request body:  { "doctor_notes": "Your text here..." }
    Response:      { "message": "...", "report_id": ..., "doctor_notes": "..." }

    Notes are stored in the DB and automatically rendered in the PDF.
    The patient sees them once the doctor approves the report.
    """
    try:
        b            = request.get_json()
        doctor_notes = b.get("doctor_notes", "").strip()

        conn = get_db(); cur = conn.cursor()
        cur.execute(
            "UPDATE reports SET doctor_notes=%s WHERE id=%s AND doctor_id=%s",
            (doctor_notes, rid, request.user['id'])
        )
        conn.commit()
        affected = cur.rowcount
        cur.close(); conn.close()

        if affected == 0:
            return jsonify({"error": "Report not found or access denied"}), 404

        return jsonify({
            "message":      "Doctor notes saved successfully",
            "report_id":    rid,
            "doctor_notes": doctor_notes
        })
    except Exception as e:
        traceback.print_exc(); return jsonify({"error": str(e)}), 500


@app.route("/doctor/reports")
@doctor_required
def doctor_reports():
    conn = get_db(); cur = conn.cursor(dictionary=True)
    cur.execute("""SELECT r.*,u.name as doctor_name FROM reports r
        JOIN users u ON r.doctor_id=u.id WHERE r.doctor_id=%s
        ORDER BY r.created_at DESC""", (request.user['id'],))
    rpts = cur.fetchall(); cur.close(); conn.close()
    for r in rpts:
        for f in ['inputs','disorder_probs','subclass_probs','top2','shap_values']:
            if isinstance(r.get(f), str): r[f] = json.loads(r[f])
        r['created_at']  = str(r['created_at'])
        r['approved_at'] = str(r['approved_at']) if r['approved_at'] else None
        # ai_explanation and doctor_notes are plain text — no JSON parsing
    return jsonify({"reports": rpts})

@app.route("/doctor/approve/<int:rid>", methods=["POST"])
@doctor_required
def approve(rid):
    conn = get_db(); cur = conn.cursor()
    cur.execute("UPDATE reports SET approved=TRUE,approved_at=NOW() WHERE id=%s AND doctor_id=%s",
                (rid, request.user['id']))
    conn.commit(); cur.close(); conn.close()
    return jsonify({"message": "Report approved"})

@app.route("/doctor/delete/<int:rid>", methods=["DELETE"])
@doctor_required
def delete_report(rid):
    conn = get_db(); cur = conn.cursor()
    cur.execute("DELETE FROM reports WHERE id=%s AND doctor_id=%s", (rid, request.user['id']))
    conn.commit(); cur.close(); conn.close()
    return jsonify({"message": "Deleted"})


# ══════════════════════════════════════════════════════════════════
# PATIENT
# ══════════════════════════════════════════════════════════════════

@app.route("/patient/reports")
@token_required
def patient_reports():
    conn = get_db(); cur = conn.cursor(dictionary=True)
    cur.execute("""SELECT r.*,u.name as doctor_name FROM reports r
        JOIN users u ON r.doctor_id=u.id
        WHERE r.patient_id=%s AND r.approved=TRUE
        ORDER BY r.created_at DESC""", (request.user['id'],))
    rpts = cur.fetchall(); cur.close(); conn.close()
    for r in rpts:
        for f in ['inputs','disorder_probs','subclass_probs','top2','shap_values']:
            if isinstance(r.get(f), str): r[f] = json.loads(r[f])
        r['created_at']  = str(r['created_at'])
        r['approved_at'] = str(r['approved_at']) if r['approved_at'] else None
    return jsonify({"reports": rpts})


# ══════════════════════════════════════════════════════════════════
# PDF
# ══════════════════════════════════════════════════════════════════

@app.route("/report/pdf/<int:rid>")
@token_required
def pdf(rid):
    try:
        conn = get_db(); cur = conn.cursor(dictionary=True)
        if request.user['role'] == 'patient':
            cur.execute(
                "SELECT * FROM reports WHERE id=%s AND patient_id=%s AND approved=TRUE",
                (rid, request.user['id']))
        else:
            cur.execute(
                "SELECT * FROM reports WHERE id=%s AND doctor_id=%s",
                (rid, request.user['id']))
        r = cur.fetchone(); cur.close(); conn.close()
        if not r:
            return jsonify({"error": "Report not found"}), 404
        for f in ['inputs','disorder_probs','subclass_probs','top2','shap_values']:
            if isinstance(r.get(f), str): r[f] = json.loads(r[f])
        buf = generate_pdf(r)
        return send_file(buf, as_attachment=True,
                         download_name=f"GenoScan_Report_{rid}.pdf",
                         mimetype='application/pdf')
    except Exception as e:
        traceback.print_exc(); return jsonify({"error": str(e)}), 500


# ══════════════════════════════════════════════════════════════════
# PDF GENERATOR
# ══════════════════════════════════════════════════════════════════

def clean(text):
    """Strip characters outside BMP so ReportLab doesn't crash on emoji."""
    return ''.join(c for c in text if ord(c) < 65536)

def generate_pdf(report):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4,
                            leftMargin=20*mm, rightMargin=20*mm,
                            topMargin=20*mm, bottomMargin=20*mm)
    teal     = colors.HexColor('#3dd9a4')
    dark     = colors.HexColor('#0a0d14')
    gray     = colors.HexColor('#6b7a99')
    light    = colors.HexColor('#f0faf6')
    amber    = colors.HexColor('#b45309')
    story    = []

    # ── Header ────────────────────────────────────────────────────
    # ── Header ────────────────────────────────────────────────────
    # ── Header ────────────────────────────────────────────────────
    # ── Header ────────────────────────────────────────────────────
    story.append(Paragraph("GenoScan",
        ParagraphStyle('t', fontSize=28, textColor=teal,
                       fontName='Helvetica-Bold',
                       spaceBefore=0, spaceAfter=4)))
    story.append(Paragraph("",
        ParagraphStyle('s', fontSize=11, textColor=gray,
                       fontName='Helvetica',
                       spaceBefore=0, spaceAfter=8)))
    story.append(HRFlowable(width="100%", thickness=1.5, color=teal,
                            spaceAfter=0, spaceBefore=0))
    story.append(Spacer(1, 16))
    # ── Meta ──────────────────────────────────────────────────────
    meta = [["Report ID", f"#{report['id']}"],
            ["Patient",   report.get('patient_name', '-')],
            ["Date",      str(report['created_at'])[:16]],
            ["Status",    "Approved" if report['approved'] else "Pending"]]
    mt = Table(meta, colWidths=[50*mm, 120*mm])
    mt.setStyle(TableStyle([
        ('FONTNAME',      (0,0),(-1,-1), 'Helvetica'),
        ('FONTSIZE',      (0,0),(-1,-1), 10),
        ('TEXTCOLOR',     (0,0),(0,-1),  gray),
        ('FONTNAME',      (0,0),(0,-1),  'Helvetica-Bold'),
        ('ROWBACKGROUNDS',(0,0),(-1,-1), [colors.HexColor('#f8f9fa'), colors.white]),
        ('TOPPADDING',    (0,0),(-1,-1), 6),
        ('BOTTOMPADDING', (0,0),(-1,-1), 6),
    ]))
    story.append(mt); story.append(Spacer(1, 12))

    # ── Disorder ──────────────────────────────────────────────────
    dp     = report['disorder_pred']
    dprobs = report['disorder_probs']
    conf   = round(max(dprobs) * 100, 1)
    story.append(Paragraph("Genetic Disorder Classification",
        ParagraphStyle('h2', fontSize=14, textColor=dark, fontName='Helvetica-Bold', spaceAfter=6)))
    story.append(Paragraph(f"Predicted: {D_SHORT[dp]}  ({conf}% confidence)",
        ParagraphStyle('r', fontSize=12, textColor=teal, spaceAfter=6)))
    pd_data = [["Class", "Probability"]] + \
              [[D_SHORT[i], f"{round(p*100,1)}%"] for i, p in enumerate(dprobs)]
    dt = Table(pd_data, colWidths=[100*mm, 70*mm])
    dt.setStyle(TableStyle([
        ('BACKGROUND',    (0,0),(-1,0),  dark),
        ('TEXTCOLOR',     (0,0),(-1,0),  teal),
        ('FONTNAME',      (0,0),(-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0),(-1,-1), 10),
        ('ROWBACKGROUNDS',(0,1),(-1,-1), [light, colors.white]),
        ('GRID',          (0,0),(-1,-1), 0.5, colors.HexColor('#e0e0e0')),
        ('TOPPADDING',    (0,0),(-1,-1), 6),
        ('BOTTOMPADDING', (0,0),(-1,-1), 6),
        ('FONTNAME',      (0,1),(-1,-1), 'Helvetica'),
    ]))
    story.append(dt); story.append(Spacer(1, 12))

    # ── Subclass ──────────────────────────────────────────────────
    sp     = report['subclass_pred']
    sprobs = report['subclass_probs']
    top2   = report['top2']
    story.append(Paragraph("Disorder Subclass",
        ParagraphStyle('h2b', fontSize=14, textColor=dark, fontName='Helvetica-Bold', spaceAfter=6)))
    story.append(Paragraph(f"Top Prediction: {SC_NAMES[sp]}",
        ParagraphStyle('r2', fontSize=12, textColor=teal, spaceAfter=6)))
    sorted_sp = sorted(enumerate(sprobs), key=lambda x: x[1], reverse=True)[:5]
    sc_data = [["Rank","Subclass","Probability","Top-2"]] + \
              [[f"#{i+1}", SC_NAMES[idx], f"{round(p*100,1)}%", "Yes" if idx in top2 else ""]
               for i,(idx,p) in enumerate(sorted_sp)]
    st = Table(sc_data, colWidths=[20*mm, 90*mm, 40*mm, 20*mm])
    st.setStyle(TableStyle([
        ('BACKGROUND',    (0,0),(-1,0),  dark),
        ('TEXTCOLOR',     (0,0),(-1,0),  teal),
        ('FONTNAME',      (0,0),(-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',      (0,0),(-1,-1), 9),
        ('ROWBACKGROUNDS',(0,1),(-1,-1), [light, colors.white]),
        ('GRID',          (0,0),(-1,-1), 0.5, colors.HexColor('#e0e0e0')),
        ('TOPPADDING',    (0,0),(-1,-1), 5),
        ('BOTTOMPADDING', (0,0),(-1,-1), 5),
        ('FONTNAME',      (0,1),(-1,-1), 'Helvetica'),
        ('ALIGN',         (2,0),(-1,-1), 'CENTER'),
    ]))
    story.append(st); story.append(Spacer(1, 12))

    # ── SHAP ──────────────────────────────────────────────────────
    shap_vals = report.get('shap_values', {})
    if shap_vals:
        story.append(Paragraph("Top Contributing Factors (SHAP)",
            ParagraphStyle('h2c', fontSize=14, textColor=dark, fontName='Helvetica-Bold', spaceAfter=6)))
        xd = [["Feature","SHAP Value","Impact"]] + \
             [[k, f"{v:+.4f}", "Positive" if v > 0 else "Negative"]
              for k,v in list(shap_vals.items())[:8]]
        xt = Table(xd, colWidths=[90*mm, 40*mm, 40*mm])
        xt.setStyle(TableStyle([
            ('BACKGROUND',    (0,0),(-1,0),  dark),
            ('TEXTCOLOR',     (0,0),(-1,0),  teal),
            ('FONTNAME',      (0,0),(-1,0),  'Helvetica-Bold'),
            ('FONTSIZE',      (0,0),(-1,-1), 9),
            ('ROWBACKGROUNDS',(0,1),(-1,-1), [light, colors.white]),
            ('GRID',          (0,0),(-1,-1), 0.5, colors.HexColor('#e0e0e0')),
            ('TOPPADDING',    (0,0),(-1,-1), 5),
            ('BOTTOMPADDING', (0,0),(-1,-1), 5),
            ('FONTNAME',      (0,1),(-1,-1), 'Helvetica'),
        ]))
        story.append(xt); story.append(Spacer(1, 12))

    # ── Doctor Notes ──────────────────────────────────────────────
    doctor_notes = report.get('doctor_notes', '') or ''
    if doctor_notes.strip():
        story.append(HRFlowable(width="100%", thickness=1, color=amber, spaceAfter=10))
        story.append(Paragraph("Doctor's Personal Notes",
            ParagraphStyle('dnh', fontSize=14, textColor=amber,
                           fontName='Helvetica-Bold', spaceAfter=4)))
        story.append(Paragraph(
            "The following notes have been personally written by your treating doctor "
            "based on their clinical assessment of your case.",
            ParagraphStyle('dnsub', fontSize=9, textColor=gray,
                           spaceAfter=10, fontName='Helvetica')))
        for line in doctor_notes.split('\n'):
            line = line.strip()
            if not line:
                story.append(Spacer(1, 4)); continue
            if line.startswith(('-', '•', '*')):
                story.append(Paragraph(
                    f"• {clean(line.lstrip('-•* '))}",
                    ParagraphStyle('dnbul', fontSize=10, textColor=dark,
                                   leftIndent=14, spaceAfter=4, fontName='Helvetica')))
            elif line.endswith(':') and len(line) < 60:
                story.append(Spacer(1, 4))
                story.append(Paragraph(clean(line),
                    ParagraphStyle('dnsubhd', fontSize=11, textColor=amber,
                                   fontName='Helvetica-Bold', spaceAfter=2)))
            else:
                story.append(Paragraph(clean(line),
                    ParagraphStyle('dnpara', fontSize=10, textColor=dark,
                                   spaceAfter=4, fontName='Helvetica', leading=14)))
        story.append(Spacer(1, 12))

    # ── AI Explanation ────────────────────────────────────────────
    ai_text = report.get('ai_explanation', '') or ''
    if ai_text.strip():
        story.append(HRFlowable(width="100%", thickness=1, color=teal, spaceAfter=10))
        story.append(Paragraph("AI-Powered Patient Explanation",
            ParagraphStyle('h2d', fontSize=14, textColor=dark,
                           fontName='Helvetica-Bold', spaceAfter=4)))
        story.append(Paragraph(
            "The following section is written in simple language to help the patient "
            "and their family understand the prediction, its causes, and recommended steps.",
            ParagraphStyle('aisub', fontSize=9, textColor=gray,
                           spaceAfter=10, fontName='Helvetica')))
        SECTION_HEADERS = [
            "1. WHAT IS THIS CONDITION",
            "2. WHY MIGHT THIS BE HAPPENING",
            "3. THINGS WORKING IN YOUR FAVOUR",
            "4. HOW TO STAY HEALTHY",
            "5. YOUR NEXT STEPS",
        ]
        for line in ai_text.split('\n'):
            line = line.strip()
            if not line:
                story.append(Spacer(1, 4)); continue
            line_upper = line.upper()
            is_section = any(line_upper.startswith(h) for h in SECTION_HEADERS) or \
                         (len(line) < 80 and line[0].isdigit() and '.' in line[:3])
            if is_section:
                story.append(Spacer(1, 8))
                story.append(Paragraph(clean(line),
                    ParagraphStyle('aisec', fontSize=11, textColor=teal,
                                   fontName='Helvetica-Bold', spaceAfter=4)))
            elif line.endswith(':') and len(line) < 50 and not line.startswith('-'):
                story.append(Spacer(1, 4))
                story.append(Paragraph(clean(line),
                    ParagraphStyle('aisubhd', fontSize=10, textColor=dark,
                                   fontName='Helvetica-Bold', spaceAfter=2, leftIndent=6)))
            elif line.startswith(('-', '•', '*')):
                story.append(Paragraph(
                    f"• {clean(line.lstrip('-•* '))}",
                    ParagraphStyle('aibul', fontSize=9, textColor=dark,
                                   leftIndent=14, spaceAfter=3, fontName='Helvetica')))
            elif line.lower().startswith('step'):
                story.append(Paragraph(clean(line),
                    ParagraphStyle('aistep', fontSize=9, textColor=dark,
                                   leftIndent=14, spaceAfter=3, fontName='Helvetica-Bold')))
            else:
                story.append(Paragraph(clean(line),
                    ParagraphStyle('aipara', fontSize=9, textColor=dark,
                                   spaceAfter=3, fontName='Helvetica')))
        story.append(Spacer(1, 12))

    # ── Disclaimer ────────────────────────────────────────────────
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=0.5, color=gray))
    story.append(Spacer(1, 8))
    story.append(Paragraph(
        "This report is for research and educational purposes only. "
        "Not a substitute for clinical diagnosis. Consult a licensed physician.",
        ParagraphStyle('disc', fontSize=8, textColor=gray, alignment=TA_CENTER)))

    doc.build(story)
    buf.seek(0)
    return buf


# ══════════════════════════════════════════════════════════════════
# AI EXPLANATION ROUTE  (on-demand from frontend)
# ══════════════════════════════════════════════════════════════════

@app.route("/explain", methods=["POST"])
@token_required
def explain():
    try:
        b      = request.get_json()
        inputs = b.get("inputs", {})
        result = {
            "disorder_pred":  b.get("disorder_pred", 0),
            "subclass_pred":  b.get("subclass_pred", 0),
            "disorder_probs": b.get("disorder_probs", []),
            "shap_values":    b.get("shap_values", {})
        }
        explanation = generate_ai_explanation(inputs, result)
        return jsonify({"explanation": explanation})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5000, host="0.0.0.0", use_reloader=False)