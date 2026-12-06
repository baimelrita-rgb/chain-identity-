# דאטה סט נדרש — מפרט מלא

> סיכום: **2 מאגרים ראשיים** (LANL 2015, CERT r6.2), **2 מקורות ידע** לבניית תבניות (MITRE ATT&CK STIX, CTID Attack Flow + ATT&CK Evaluations), **מאגר אופציונלי** (DARPA OpTC) להשוואה מול StageFinder, ו-**מאגר נגזר** שאנחנו מייצרים ומפרסמים (Injected-Chain Benchmark).
> מספרים מסומנים ≈ הם מהזיכרון. לאמת מול דף המאגר לפני שמכניסים אותם למאמר.

## 1. LANL "Comprehensive, Multi-Source Cyber-Security Events" (2015) — הערכה ראשית

- **מקור:** https://csr.lanl.gov/data/cyber1/ (צריך לאשר את תנאי השימוש לפני ההורדה; מצטטים את Kent, 2015).
- **היקף:** ≈58 ימים רצופים, ≈1.6 מיליארד אירועים, ≈12k משתמשים, ≈17k מחשבים. הזמן נמדד בשניות מתחילת התקופה, והשמות מוסתרים (anonymized).
- **קבצים ומיפוי לגרף:**

| קובץ | שדות | מיפוי | נפח (≈, דחוס) |
|---|---|---|---|
| `auth.txt.gz` | time, src_user@domain, dst_user@domain, src_computer, dst_computer, auth_type, logon_type, auth_orientation, success/fail | `authenticate(User→Host)`; `src_user≠dst_user` → אינדיקציה ל-credential use; `auth_type` (NTLM/Kerberos) → Pass-the-Hash/Ticket | ~7 GB |
| `proc.txt.gz` | time, user@domain, computer, process_name, start/end | `execute(User/Host→Process)` | ~2 GB |
| `flows.txt.gz` | time, duration, src_computer, src_port, dst_computer, dst_port, protocol, packet_count, byte_count | הקשר רשת: פיצ'רים של קשת/צומת (לא צומת חדש) | ~1 GB |
| `dns.txt.gz` | time, src_computer, computer_resolved | הקשר רשת: Remote System Discovery | ~0.2 GB |
| `redteam.txt.gz` | time, user@domain, src_computer, dst_computer | אמת: ≈749 אירועי תנועה רוחבית. עוגנים להזרקה (§4.2) ולתיקוף (E5) | KB |

- **אין ב-LANL:** Resource (קבצים/שיתופים) ו-Group/Role מפורשים. לכן:
  - `Resource` → מוסק מפורטי SMB (445/139) ב-flows ומ-logon_type=Network ל-hosts בעלי in-degree גבוה (שרתי קבצים). זה ה-"ציון רגישות מוסק" (תרומה משנית).
  - `Group/Role` → אשכולות משתמשים לפי דפוסי גישה (קהילות בגרף user–host), מסומן כ-*inferred*.
  - `privilege_change` → מעבר ממשתמש רגיל ל-`ANONYMOUS LOGON`/חשבון מחשב/חשבון אדמין (שמות שמסתיימים ב-`$`) באותו host.
- **חלון עבודה מעשי:** ימים 1–30 (מכיל את פעילות ה-redteam). עיבוד ב-streaming ל-parquet מחולק לפי יום.
- **סטטוס: הורד ועובד** (2026-12-02). רישיון CC0 (LANL ויתרה על זכויות היוצרים). ההורדה דורשת טוקן מהטופס באתר, והסקריפטים הם `scripts/download_lanl.py` ו-`scripts/prepare_lanl.py`. ההורדה לוקחת בערך 20 דקות, וההמרה בערך 9 דקות.

| קובץ | שורות (ימים 1–30) | train (1–8) | val (9–12) | test (13–30) |
|---|---|---|---|---|
| `auth` | 508,854,306 | 133,093,773 | 65,699,676 | 310,060,857 |
| `proc` | 204,247,341 | 50,787,556 | 23,592,387 | 129,867,398 |
| `flows` | 129,977,410 | 70,662,148 | 26,928,583 | 32,386,679 |
| `dns` | 6,004,252 | 475,818 | 256,780 | 5,271,654 |
| `redteam` | 749 | 50 | 288 | 411 |

- **בדיקת עקביות:** 749 שורות redteam, מתוכן 715 ייחודיות. 701 מהן נמצאו בדיוק ב-`auth`. ל-14 הנותרות (כולן מ-C17693, ימים 9 ו-13) אין רשומת `auth` מתאימה גם בטווח של ±5 שניות. זה פער במאגר המקורי, ומדווחים עליו במאמר.
- **התפלגות ה-redteam (נמדדה):** 749 אירועים בימים 2–30, לא רק בסוף. השיאים בימים 9 (273) ו-13 (209). 104 משתמשים, 301 מחשבי יעד, ורק **4 מחשבי מקור**. C17693 לבדו מקור של 701 אירועים (94%).
- **פיצול כרונולוגי — אפשרות 1 (נבחרה ב-2026-12-06):** עובדים על כל 58 הימים.

| חלק | ימים | redteam | שימוש |
|---|---|---|---|
| warm-up | 1–7 | 50 (נכנסים להיסטוריה בלבד) | בניית ההיסטוריה של הגלאי הנקודתי. לא מאמנים ולא מעריכים על הימים האלה |
| test | 8–30 | 699 | שרשראות מוזרקות (כולל התבניות המוחזקות בצד) + redteam אמיתי (E5) |
| train | 31–54 | 0 | אימון על רקע + שרשראות מוזרקות (רק תבניות שלא מוחזקות בצד) |
| val | 55–58 | 0 | בחירת מודל וכיול ספים |

  - **Limitation מפורש:** האימון נעשה על נתונים מאוחרים יותר מה-test. מה שמצדיק את זה: ה-redteam קיים רק בימים 2–30, והשרשראות הארוכות (עד שבועות) דורשות חלון אימון ארוך. מה שמונע דליפה: הישויות של שרשראות ה-test חסומות באימון, התבניות המוחזקות בצד מופיעות רק ב-test, והגלאי הנקודתי עדיין סיבתי בזמן.
  - **הסטה בין התקופות:** τ מכויל על val. ב-test, בתקציב של 100 ליום, יוצאות בפועל 519 התרעות ליום, כי ב-test לגלאי יש פחות היסטוריה. מדווחים על כך.
  - **שילובים שלא נכנסים:** שרשרת של 8 חוליות עם פערים של 21 יום ארוכה מכל LANL. ה-grid כולל רק שילובים שנכנסים לחלון.

- **כיסוי איסוף ה-flows (נמדד):** הקובץ `flows` נגמר בפועל ביום 30. בימים 31–58 יש רק 2 שורות, וגם ימים 25–26 חסרים. לכן flows **לא משמשים כמודליות**: צעדי flow מסומנים "לא נצפה" בכל החלוקות, כדי שלא תיווצר אסימטריה בין train ל-test. ב-`dns` יש נתונים בימים 31–58 (34.8 מיליון שורות), אבל הכיסוי שלו לא סטציונרי.

- **השלכה למאמר:** 94% מה-redteam יוצא ממחשב אחד, ולכן מודל עם embedding לכל ישות יכול "ללמוד את C17693". לכן: (1) מודל אינדוקטיבי בלי מזהי ישויות כפיצ'רים; (2) דיווח נפרד על redteam שלא מ-C17693; (3) ההזרקה לא משתמשת במחשבי המקור של ה-redteam כ-foothold.

## 2. CERT Insider Threat Test Dataset r6.2 — תיקוף הכללה

- **מקור:** CMU SEI / KiltHub, https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247 (הקובץ `r6.2.tar.bz2` ותוויות ה-`answers`).
- **היקף:** ≈4,000 משתמשים, ≈516 ימים, 5 תרחישי insider (מופע אחד לכל תרחיש ב-r6.x). **המאגר סינתטי** (צריך להופיע ב-Limitations).
- **מיפוי לאותה סכמה:**

| קובץ | מיפוי |
|---|---|
| `logon.csv` (id, date, user, pc, activity) | `authenticate(User→Host)` |
| `device.csv` (connect/disconnect) | `execute(User→Host→Process:"usb")`, פיצ'ר exfil |
| `file.csv` (filename, activity, to/from removable) | `access(User→Resource)` |
| `email.csv` (to, cc, bcc, from, size, attachments) | `access(User→Resource:"mailbox")` + קשת User↔User (אופציונלי) |
| `http.csv` | פיצ'ר התנהגותי בלבד (לא צומת, כדי לא לנפח את הגרף) |
| `LDAP/*.csv` (חודשי: role, functional_unit, department, team, supervisor) | `member_of(User→Group)`; שינוי role בין חודשים → `privilege_change` |
| `psychometric.csv` | לא בשימוש (מחוץ להיקף identity) |
| `answers/` | אמת: תרחישים רב-שבועיים, מתויגים לפי אירוע |

- **פיצול:** כרונולוגי; התרחישים ב-test בלבד, וה-train לפני תחילת התרחיש הראשון (או leave-one-scenario-out).

## 3. מקורות ידע לבניית התבניות (§4.1)

| מקור | שימוש | קישור |
|---|---|---|
| MITRE ATT&CK Enterprise (STIX 2.1) | מזהי טכניקות, Groups ו-relationship `uses`, לאימות שכל טכניקה בתבנית מתועדת אצל הקבוצה | https://github.com/mitre-attack/attack-stix-data |
| CTID Attack Flow corpus | רצפי צעדים מפורסמים. כל תבנית נגזרת מ-flow עם הפניה לכל צעד | https://github.com/center-for-threat-informed-defense/attack-flow |
| MITRE ATT&CK Evaluations | רצפי אמולציה (למשל APT29, Wizard Spider) כמקור נוסף | https://evals.mitre.org |
| דוחות CTI פומביים | רק כשהם מצוטטים ב-ATT&CK או ב-Attack Flow | — |

**סטטוס:** בוצע. נגזרו 20 תבניות מ-41 ה-flows בקורפוס CTID (ראו `templates/README.md`). ליבה של 12: Gootloader, CISA Iranian APT, FIN13 ×2, Conti, Black Basta, BumbleBee, OceanLotus, MITRE NERVE, Turla Snake, SolarWinds, Cobalt Kitty. המוחזקות בצד: FIN13 Case 2, MITRE NERVE, OceanLotus.

**טכניקות שאפשר לייצג ב-LANL** (ספריית 8–12 תבניות): T1078 Valid Accounts · T1550.002 Pass the Hash · T1550.003 Pass the Ticket · T1021 / T1021.002 Remote Services / SMB · T1087.002 Domain Account Discovery · T1018 Remote System Discovery · T1135 Network Share Discovery · T1069 Permission Groups Discovery · T1570 Lateral Tool Transfer · T1039 Data from Network Shared Drive · T1003 OS Credential Dumping (רק דרך ההשפעה: הופעת credential חדש בהמשך).

## 4. אופציונלי: DARPA OpTC

על OpTC מדווחים StageFinder, CyberGFM ו-UltraLMD++. אם קוד StageFinder לא זמין, הרצה על OpTC מאפשרת לאמת את ה-reimplementation שלנו מול המספרים המפורסמים. זה host-level ומחוץ לליבת המאמר. לשקול רק בשבוע 6.

## 5. המאגר הנגזר: Injected-Chain Benchmark (מתפרסם בקוד פתוח)

```
benchmark/
  templates/*.yaml            # תבניות ATT&CK עם הפניה לכל צעד
  configs/grid.yaml           # הפרמטרים של §4.3
  injected/seed={s}/
    events.parquet            # אירועים מוזרקים (replay), באותה סכמה כמו LANL
    chains.jsonl              # אמת: chain_id, template_id, link_idx, event_id, technique, entities
    split.json                # train/val/test: chain_ids, entity sets, time ranges
  realism/seed={s}.json       # discriminator AUC, KS-test, point-detector recall
```

**שדות `chains.jsonl`:** `chain_id, template_id, seed, length, gap_profile, signal_pct, n_users, n_hosts, admin_overlap, is_decoy, links[{idx, event_id, t, technique_id, src, dst, type}]`.

**גודל יעד לכל seed:** ≈2,000 שרשראות מלאות + ≈2,000 שרשראות חלקיות מטעות (decoys), מפוזרות על ה-grid (§4.3 / `configs/injection_grid.yaml`). התבניות שמוחזקות בצד מופיעות רק ב-test.

## 6. הורדה ואחסון

```
data/raw/lanl/{auth,proc,flows,dns,redteam}.txt.gz
data/raw/cert/r6.2/...
data/processed/lanl/day=XX/*.parquet
data/processed/cert/...
```
`data/` נמצא ב-`.gitignore`, כי אסור להפיץ מחדש את הנתונים הגולמיים. מפרסמים רק את קוד ההזרקה, הזרעים והאירועים המוזרקים (עם מזהים מוסתרים כמו ב-LANL), בכפוף לתנאי LANL.
