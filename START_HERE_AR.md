# ابدؤوا من هنا — مشروع التنبؤ بشراء المتسوق الإلكتروني

## إذا ما عندكم Python مثبت
افتحوا ملف `Online_Shopping_Project_Colab.ipynb` في Google Colab (من المتصفح)، ثم شغّلوا الخلايا بالترتيب. لا تحتاجون تثبيت Python على اللابتوب. ستُثبّت المكتبات داخل جلسة Colab وتُنزّل البيانات الأصلية من UCI.

1. افتحوا https://colab.research.google.com/
2. اختاروا File → Upload notebook وارفعوا ملف `.ipynb`.
3. شغّلوا الخلايا بالترتيب من الأعلى للأسفل.
4. عند طلب ZIP ارفعوا `Online_Shopping_ML_Project.zip`.
5. في نهاية التشغيل سينشأ ملف ZIP للنتائج يمكن تنزيله.

## إذا أردتم التشغيل محلياً على Windows
1. ثبّتوا Python 3.10 أو أحدث من https://www.python.org/downloads/ مع تفعيل **Add Python to PATH**.
2. فكّوا ضغط المشروع وافتحوا مجلده في VS Code.
3. افتحوا Terminal ونفّذوا:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/train.py
streamlit run app.py
```

## ملفات النتائج
- `results/validation_model_comparison.csv`: مقارنة النماذج على Validation.
- `results/final_test_metrics.json`: التقييم النهائي على Test.
- `results/confusion_matrix.csv`: مصفوفة الالتباس.
- `results/experiment_*.csv`: نتائج التجارب.
- `results/knn_from_scratch_verification.csv`: مقارنة KNN المكتوب بـ NumPy مع scikit-learn.
- `models/purchase_model.joblib`: النموذج المحفوظ للتطبيق.

## ملاحظات علمية مهمة
- البيانات الأصلية تضم 12,330 جلسة، و17 feature تنبؤية بالإضافة إلى عمود الهدف `Revenue` (أي 18 عموداً إجمالاً).
- استخدمنا تقسيمًا طبقيًا Train/Validation/Test بنسبة 60/20/20 مع تثبيت random seed.
- لا تُكتب أي نتائج في التقرير قبل تشغيل التجارب على ملف UCI الأصلي.
- اختيار النموذج والعتبة يتم باستخدام Validation فقط، ويُستخدم Test مرة واحدة للتقييم النهائي.
- معالجة البيانات أثناء Grid Search أصبحت داخل Pipeline حتى يتم ملاءمة المعالجة داخل كل طية Cross-Validation.
- افتراض تكلفة الخطأ (False Negative = 3 وFalse Positive = 1) افتراض توضيحي يجب ذكره وتبريره أو تعديله.
- افحصوا `PageValues` لاحتمال قربه من نتيجة الشراء؛ التقرير يجب أن يناقش مقارنة النموذج معه وبدونه.

## الإفصاح عن AI
اذكروا بصدق أن أدوات الذكاء الاصطناعي ساعدت في التخطيط وكتابة/مراجعة أجزاء من الكود والشرح، مع تحديد ما راجعتماه وشغّلتماه فعلياً. لا تدّعوا تشغيل نتائج لم تُنتج.
