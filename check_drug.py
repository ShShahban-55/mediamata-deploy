import joblib

# تحميل ملف الانكودر (المسؤول عن أسماء الأدوية)
try:
    encoder = joblib.load('ingredient_encoder.pkl')

    # محاولة استخراج الأسماء
    # إذا كان MultiLabelBinarizer أو LabelEncoder
    if hasattr(encoder, 'classes_'):
        drugs = encoder.classes_
        print("--- قائمة بأول 20 دواء في قاعدة بياناتك ---")
        for drug in drugs[:20]:
            print(f"- {drug}")
    # إذا كان TfidfVectorizer
    elif hasattr(encoder, 'get_feature_names_out'):
        drugs = encoder.get_feature_names_out()
        print("--- قائمة بالكلمات المفتاحية للأدوية ---")
        for drug in drugs[:20]:
            print(f"- {drug}")
    else:
        print("لم أستطع تحديد نوع الملف، جربي طباعة نوعه:")
        print(type(encoder))

except Exception as e:
    print(f"حدث خطأ: {e}")