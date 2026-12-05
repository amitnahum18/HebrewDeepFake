# הפעלת דשבורד הסינתזה של OpenAI

המדריך מיועד למי שמפיק את צד OpenAI של הפיילוט ממחשב אחר. הענף כולל את [תור הייצור](openai_pairing_manifest.csv), עם 87 תמלולים בעברית והקול שהוקצה לכל תמלול. אפשר להתחיל עם מחשב נקי ומפתח API משלכם. האודיו המקורי נדרש רק למי שצריך להשוות בהאזנה את ההקלטה הסינתטית להקלטה האמיתית.

| מודל | קטעים בתור | מסלול API |
|---|---:|---|
| `gpt-4o-mini-tts` | 29 | OpenAI Speech |
| `tts-1` | 29 | OpenAI Speech |
| `gpt-realtime-mini` | 29 | OpenAI Realtime |

## 1. התקנה ב־Windows

פתחו PowerShell. נדרשים [Git](https://git-scm.com/install/) ו־[Python 3.12](https://www.python.org/downloads/), הגרסה שנבדקה. בדקו שהפקודות הבאות מזוהות.

```powershell
git --version
python --version
```

שכפלו את הענף לתיקייה חדשה והתקינו את התלויות בסביבה מבודדת.

```powershell
git clone --branch setup/openai-synthesis --single-branch https://github.com/amitnahum18/HebrewDeepFake.git HebrewDeepFake-OpenAI
cd HebrewDeepFake-OpenAI
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dashboard.txt
Copy-Item .env.example .env
notepad .env
```

אם כבר יצרתם `.env`, פתחו את הקובץ הקיים ודלגו על פקודת ההעתקה.

## 2. הגדרת מפתח

בקובץ `.env`, הדביקו בשורת `OPENAI_API_KEY=` את מפתח ה־API אחרי סימן השוויון. השתמשו במפתח של פרויקט OpenAI שיש לו גישה למודלים וחיוב פעיל. עבור הענף הזה אפשר להשאיר את `OPENROUTER_API_KEY` ריק. שמרו את המפתח בקובץ המקומי בלבד. [מפתחות OpenAI API](https://platform.openai.com/api-keys)

עבור `gpt-realtime-mini`, מלאו גם את `OPENAI_REALTIME_MINI_AUDIO_USD_PER_MILLION` בתעריף האודיו המאומת **בדולרים למיליון טוקני פלט אודיו**. אם עדיין אין לכם תעריף מאומת, השאירו את השדה ריק והתחילו עם שני מודלי Speech. הדשבורד יעכב את Realtime עד שיוגדר תעריף.

## 3. הפעלת הדשבורד

הריצו מתוך תיקיית המאגר והשאירו את חלון הטרמינל פתוח.

```powershell
.\.venv\Scripts\python.exe -m synthesis_dashboard.server --port 8765
```

פתחו בדפדפן את [הדשבורד המקומי](http://127.0.0.1:8765/). בהפעלה נקייה אמורים להופיע שלושה מודלים, 29 משימות לכל מודל ו־87 בסך הכול. הקבצים שייוצרו יישמרו במחשב שלכם.

<details>
<summary>התקנה והפעלה ב־macOS או Linux</summary>

הריצו בטרמינל עם Python 3.12. ערכו את `.env` בעורך הטקסט שלכם לפי סעיף 2 לפני הפעלת השרת.

```bash
git clone --branch setup/openai-synthesis --single-branch https://github.com/amitnahum18/HebrewDeepFake.git HebrewDeepFake-OpenAI
cd HebrewDeepFake-OpenAI
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dashboard.txt
cp -n .env.example .env
nano .env
.venv/bin/python -m synthesis_dashboard.server --port 8765
```

</details>

## 4. בדיקת ניסיון ראשון והפקה

1. בחרו אחד ממודלי Speech, השאירו את גודל האצווה על **1**, ולחצו **התחלת סינתזה בתשלום**.
2. כשהסטטוס עובר ל־**ממתינה להאזנה**, פתחו את השורה, נגנו את האודיו והשוו לטקסט שמופיע בדשבורד. בדקו גם שמות, מספרים, השמטות ותוספות. השתמשו ב־**אישור לאחר האזנה** או ב־**דחייה** לפי התוצאה.
3. חזרו על בדיקה של קטע אחד בכל מודל שאתם מתכננים להפעיל. כשהתוצאה תקינה, המשיכו באצוות לפי מודל.
4. עקבו אחרי **תקציב מנוצל ומשוריין**. תקרת הדשבורד היא **$10** ליומן במחשב שלכם. חילופי חיוב עם הספק יכולים להתעדכן באיחור, ועלויות מחוץ לדשבורד אינן כלולות. חיוב מדווח, אומדן ושריון מוצגים בשדות נפרדים.
5. אם צריך לעצור, לחצו **עצירה אחרי ההקלטה הנוכחית**. כשהאצווה נעצרת, אפשר לסגור את השרת עם `Ctrl+C`. בהפעלה מחדש עם אותה תיקיית דאטה־סט, הדשבורד חוזר לסטטוסים וליתרת התקציב שנשמרו.

## 5. מסירת התוצרים

תיקיית `synthetic_dataset/` נבנית אוטומטית בתיקיית המאגר. לפני מסירה לחצו **רענון CSV** בדשבורד.

- `manifest.csv` מכיל את כל המשימות, כולל סטטוס האישור והנתיב לכל WAV שנוצר. סננו `status=accepted` כדי לקבל את רשימת ההקלטות שאושרו.
- `billing.csv` מכיל את כל ניסיונות הסינתזה והחיובים שנרשמו.
- קובצי המקור, WAV אחיד ומטא־דאטה נשמרים תחת `openai/<model>/test/<pair_id>/take-<id>/`. הנתיבים במניפסט יחסיים ל־`synthetic_dataset/`.
- להעברת העבודה לצוות, העבירו את תיקיית `synthetic_dataset/` ושמרו על המבנה שלה, כולל `dataset.sqlite3`. את `.env` משאירים במחשב שבו נוצר.

## תקלות נפוצות

| מה רואים | מה לבדוק |
|---|---|
| חסר `OPENAI_API_KEY` | ודאו שקובץ `.env` נמצא בשורש המאגר וששמו אינו `.env.txt`. הדשבורד קורא מחדש את ההגדרות. |
| Realtime עדיין חסום | ודאו שמילאתם את תעריף הפלט המאומת ב־`OPENAI_REALTIME_MINI_AUDIO_USD_PER_MILLION`. |
| הפורט תפוס | הריצו שוב עם `--port 8766` ופתחו את [פורט 8766](http://127.0.0.1:8766/). |
| שגיאת OpenAI ‏401, ‏403 או ‏429 | בדקו בהתאמה את המפתח, הרשאות הפרויקט והמודל, או מגבלות השימוש והחיוב בפרויקט. בדקו את ההודעה לפני ניסיון נוסף. |
| שמרתם בעבר דאטה־סט עבור מניפסט אחר | הפעילו עם `--data-dir synthetic_dataset_openai` כדי להשתמש בתיקייה נפרדת. |
| המודל אינו זמין | בדקו אם המודל זמין בחשבון ואם הגיע מועד הסגירה. תאמו שינוי ברשימת המודלים עם הצוות לפני החלפה. |

לפי לוח הסגירה של OpenAI, ‏`gpt-4o-mini-tts` ו־`tts-1` מיועדים לסגירה ב־6 בינואר 2027, ו־`gpt-realtime-mini` ב־20 בינואר 2027. [לוח סגירת מודלי OpenAI](https://developers.openai.com/api/docs/deprecations)
