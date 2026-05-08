import os
import warnings
import json
import re
import joblib
import numpy as np
import pickle
from scipy import sparse  # تم إضافة scipy للتعامل مع الـ Sparse Matrix
from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS

 
try:
    from sklearn.exceptions import InconsistentVersionWarning
    warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
except ImportError:
    pass

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def safe_load(file_name):
    """تحميل ذكي يدعم joblib و pickle و CatBoost"""
    paths_to_check = [
        os.path.join(BASE_DIR, file_name),
        os.path.join(BASE_DIR, 'Deploy', file_name),
        file_name
    ]
    for path in paths_to_check:
        if os.path.exists(path):
            try:
                # محاولة تحميل CatBoost لو المكتبة موجودة
                if 'side_effect_model' in file_name:
                    try:
                        from catboost import CatBoostClassifier
                        temp_model = CatBoostClassifier()
                        temp_model.load_model(path)
                        return temp_model
                    except: pass
                
                return joblib.load(path)
            except:
                try:
                    with open(path, 'rb') as f:
                        return pickle.load(f)
                except: continue
    return None

# تحميل الموديلات
encoder = safe_load('ingredient_encoder.pkl')
model = safe_load('side_effect_model.pkl')
side_effects_names = safe_load('valid_targets.pkl')

# بناء قاموس الفهرسة (O(1) Search)
if encoder is not None:
    class_to_idx = {str(c).strip().lower(): i for i, c in enumerate(encoder.classes_)}
else:
    class_to_idx = {}

def load_translations():
    json_path = os.path.join(BASE_DIR, 'arabic_side_effects.json')
    if os.path.exists(json_path):
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                return json.load(f)
        except: return {}
    return {}

full_translation_dict = load_translations()

def translate_effect(en_text):
    return full_translation_dict.get(str(en_text).lower().strip(), en_text)

# تعديل درجات الشيوع بناءً على طلبك
def get_category(confidence):
    if confidence >= 70: 
        return {"label": "شائع جداً", "color": "#d32f2f"}
    elif confidence >= 30: # تم التعديل من 40 لـ 30
        return {"label": "شائع", "color": "#f57c00"}
    else: 
        return {"label": "نادر", "color": "#2D8B83"}

# استبدلي السطر اللي فيه HTML_TEMPLATE = '''...''' بالكود ده بالكامل:

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>صيدليتي - فحص الآثار الجانبية</title>
    <link href="https://fonts.googleapis.com/css2?family=Cairo:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Cairo', sans-serif; background: #F4F6F6; display: flex; justify-content: center; padding: 40px 20px; }
        .container { max-width: 550px; width: 100%; background: white; padding: 40px; border-radius: 30px; box-shadow: 0 4px 20px rgba(0,0,0,0.03); }
        .header { text-align: center; margin-bottom: 30px; font-size: 2.2em; color: #2D8B83; font-weight: 700; }
        input[type="text"] { width: 100%; padding: 18px; border: 1px solid #E0E0E0; border-radius: 15px; margin-bottom: 20px; outline: none; box-sizing: border-box; text-align: left; font-size: 16px; }
        button { width: 100%; padding: 16px; background: #4D8B83; color: white; border: none; border-radius: 15px; cursor: pointer; font-weight: 700; font-size: 18px; }
        .result-card { display: flex; justify-content: space-between; align-items: center; padding: 15px 20px; background: #FFF; border: 1px solid #F0F0F0; border-radius: 18px; margin-bottom: 12px; }
        .badge { color: white; padding: 6px 25px; border-radius: 25px; font-size: 0.9em; font-weight: 700; }
        .warning-text { color: #856404; background: #fff3cd; padding: 15px; border-radius: 15px; margin-top: 20px; text-align: center; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">💊 الآثار الجانبية</div>
        <form method="post" action="/predict">
            <input type="text" name="drug_name" placeholder="مثلاً: Aspirin + Paracetamol" value="{{ drug_name }}" required>
            <button type="submit">فحص الأعراض الجانبية</button>
        </form>
        {% if error_msg %}<div class="warning-text">{{ error_msg }}</div>{% endif %}
        {% if results %}
        <div class="results-section">
            <div style="color: #4D8B83; font-weight: 700; margin-bottom: 20px;">النتائج لـ: {{ display_names }}</div>
            {% for result in results %}
            <div class="result-card">
                <span>{{ result.side_effect }}</span>
                <span class="badge" style="background-color: {{ result.cat_color }}">{{ result.category }}</span>
            </div>
            {% endfor %}
        </div>
        {% endif %}
    </div>
</body>
</html>
'''

@app.route('/', methods=['GET'])
def ui():
    return render_template_string(HTML_TEMPLATE, drug_name='', error_msg='', results=[], display_names='')

@app.route('/predict', methods=['POST'])
def predict():
    is_json_request = request.is_json
    drug_input = ""
    final_results = []
    display_names = ""
    invalid_list = []
    error_msg = ""

    try:
        if is_json_request:
            data = request.get_json(silent=True) or {}
            drug_input = data.get('drug_name', '').strip()
        else:
            drug_input = request.form.get('drug_name', '').strip()

        if not drug_input:
            error_msg = "يرجى إدخال اسم الدواء أولاً."
            if is_json_request: return jsonify({"status": "error", "error_message": error_msg}), 400
            return render_template_string(HTML_TEMPLATE, drug_name='', error_msg=error_msg, results=[], display_names='')

        if encoder is None or model is None:
            raise RuntimeError("Backend Logic Error: Models not found.")

        # معالجة المدخلات
        raw_ingredients = [str(i).strip().lower() for i in re.split(r'\+|,|\sو\s', drug_input) if i.strip()]
        ingredients = list(dict.fromkeys(raw_ingredients)) 
        
        # إنشاء Sparse Matrix (التعديل المطلوب)
        row = []
        col = []
        data = []
        valid_matches = []

        for ing in ingredients:
            if ing in class_to_idx:
                idx = class_to_idx[ing]
                row.append(0)
                col.append(idx)
                data.append(1)
                valid_matches.append(encoder.classes_[idx])
            else:
                invalid_list.append(ing)

        if valid_matches:
            display_names = " + ".join(valid_matches)
            
            # بناء المصفوفة بصيغة CSR
            input_sparse = sparse.csr_matrix((data, (row, col)), shape=(1, len(encoder.classes_)))
            
            # التنبؤ
            probs_matrix = model.predict_proba(input_sparse)
            
            if isinstance(probs_matrix, list): 
                flat_probs = [p[0][1] if p.ndim > 1 and p.shape[1] > 1 else p[0][0] for p in probs_matrix]
                extracted_confidences = np.array(flat_probs)
            else:
                extracted_confidences = probs_matrix[0] if probs_matrix.ndim > 1 else probs_matrix

            # بناء النتائج مع حد أدنى 10%
            for i, conf_val in enumerate(extracted_confidences):
                conf_pct = float(conf_val) * 100
                
                # تصفية: عرض النتائج فوق 10% فقط وتجاهل الـ None
                if str(side_effects_names[i]).lower() == "none" or conf_pct < 10:
                    continue

                cat = get_category(conf_pct)
                final_results.append({
                    "side_effect": translate_effect(side_effects_names[i]),
                    "category": cat["label"],
                    "cat_color": cat["color"],
                    "score": round(conf_pct, 2)
                })

            final_results.sort(key=lambda x: x["score"], reverse=True)
            final_results = final_results[:30]

            if invalid_list:
                error_msg = f"لم يتم العثور على: {', '.join(invalid_list)}"
        else:
            error_msg = "لم يتم العثور على أي مواد فعالة معروفة."

    except Exception as e:
        error_msg = f"Internal Error: {str(e)}"

    if is_json_request:
        return jsonify({
            "status": "success" if final_results else "error",
            "results": [{"side_effect": r['side_effect'], "category": r['category']} for r in final_results],
            "error_message": error_msg
        })

    return render_template_string(HTML_TEMPLATE, drug_name=drug_input, error_msg=error_msg, results=final_results, display_names=display_names)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)