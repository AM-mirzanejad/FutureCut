# FutureCut ✂️

**ویژگی‌هایت آینده را دیده‌اند. قطعش کن.**

FutureCut کد، نوت‌بوک و تقسیم train/test مدل‌های یادگیری ماشین را برای نشت
داده (data leakage) بررسی می‌کند؛ با تمرکز ویژه بر نشت علّی در سیگنال و
سری‌های زمانی (ECG، EEG، پوشیدنی‌ها، آلارم‌های ICU): جایی که ویژگی‌ها
بی‌صدا از نمونه‌های *بعد* از زمان تصمیم استفاده می‌کنند؛ مثل فیلتر
zero-phase قبل از بریدن پنجره تحلیل.

سه بخش دارد: CLI بدون وابستگی، Agent Skill برای Claude Code و Codex و
Cursor که نشت را پیدا و اصلاح می‌کند، و GitHub Action برای CI.

```bash
pip install git+https://github.com/AM-mirzanejad/futurecut
futurecut scan .
futurecut data train.csv test.csv --target label --group patient_id
npx skills add AM-mirzanejad/futurecut
```

اسکن تمیز، اثبات صادقانه‌بودن ارزیابی نیست؛ یعنی این الگوهای مشخص وجود
ندارند. وقتی نشت حذف می‌شود، متریک معمولاً پایین می‌آید؛ همان افت، اندازه
دروغ قبلی است.

[English](README.md) · MIT © AmirHosein Mirzanejad
