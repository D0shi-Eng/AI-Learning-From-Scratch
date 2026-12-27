# المساهمة · Contributing

## العربية

1. ترتيب المنهج كله في `curriculum.psv`. منه تُولَّد الفهارس وأشرطة التنقل، فلا تعدّلها بيدك.
2. لكل درس ملفان بالاسم نفسه في `docs/ar` و`docs/en`، بالبنية والكود والمراجع نفسها.
3. ابدأ بمشكلة يفهمها أي شخص، وعرّف كل مصطلح عند أول ظهوره.
4. ضع مخرجات كل كود في كتلة `text` بعده مباشرة. إن تعذر تشغيل الكود آليًا فضع قبله `<!-- skip: السبب -->`.
5. اربط كل ادعاء بحثي بمصدره الأصلي، واذكر الجهاز والإعدادات مع كل قياس.
6. استخدم بيانات من تأليفك أو برخصة تسمح بالنشر.

## English

1. The whole course order lives in `curriculum.psv`. Indexes and navigation bars are generated from it, so do not edit them by hand.
2. Each lesson is two files with the same name in `docs/ar` and `docs/en`, with the same structure, code and references.
3. Open with a problem anyone can understand and define each term the first time it appears.
4. Put the output of each code block in a `text` block right after it. If code cannot run automatically, put `<!-- skip: reason -->` before it.
5. Link each research claim to its original source and state hardware and settings with each measurement.
6. Use data you wrote yourself or data whose licence allows publishing.

## قبل الإرسال · Before you submit

```bash
pip install -r requirements.txt
python tools/course.py build
python tools/course.py check
python tools/course.py run
python -m unittest discover -s tests
```
