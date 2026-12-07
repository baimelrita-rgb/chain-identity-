# תוכנית מאמר — Detecting Long, Quiet Identity-Level Attack Chains via Sub-threshold Evidence Accumulation

> מסמך עבודה חי. מבוסס על מסמך התכנון המקורי (7 עמ'). כל סעיף מסומן בסטטוס: ⬜ לא התחיל · 🟡 בעבודה · ✅ הושלם.

## 0. כותרת עבודה ותקציר (טיוטה)

**כותרת (EN):** *Below the Threshold: Learned Evidence Accumulation for Detecting Week-Long Identity Attack Chains on Temporal Graphs*

**Abstract draft (EN, ~180 words):**
Event-level lateral-movement detectors on LANL and CERT are saturated (F1 ≈ 0.99), yet real intrusions unfold over days or weeks as sequences of individually benign-looking identity actions. We study detection of multi-stage chains in which *every* link scores below the alert threshold of point detectors. We propose (i) a learned sub-threshold evidence-accumulation model on a heterogeneous temporal identity graph, combining a spatio-temporal GNN for soft per-event suspicion, a Temporal Path Attention module that links events through shared entities, and a long-horizon TGN-style memory that does not decay across multi-day gaps; (ii) chain-level explanations — minimal temporal subgraphs mapped to MITRE ATT&CK — evaluated for faithfulness against known ground truth; and (iii) the Detection Progress Ratio (DPR), measuring how much of a chain must occur before detection. We release an ATT&CK-grounded, replay-based chain-injection benchmark over LANL with realism tests (discriminator AUC ≈ 0.5) and validate on LANL red-team events and CERT r6.2 insider scenarios. Our method detects chains missed by StageFinder, LMDetect and TGN baselines, and earlier.

## 1. שאלת מחקר והשערות

**RQ:** האם אפשר לזהות שרשרת תקיפה רב-שלבית ארוכה (ימים עד שבועות) ברמת זהויות והרשאות, כאשר כל חוליה בודדת נמצאת מתחת לסף ההתרעה של גלאים נקודתיים?

| # | השערה | ניסוי שמכריע אותה | תוצאה שתפריך |
|---|---|---|---|
| H1 | צבירה נלמדת מגלה שרשראות שגלאים נקודתיים מפספסים | E2: grid של gap × signal strength | אין פער ב-chain-recall מול baselines באחוזונים 50–80 |
| H2 | זיכרון ארוך טווח הכרחי לפערים של ימים | E3: ablation של memory, פער 1–21 יום | ביצועים ללא זיכרון לא יורדים כשהפער גדל |
| H3 | השיטה מזהה מוקדם יותר | E2/E4: DPR | DPR של השיטה ≥ DPR של baselines |
| H4 | המודל לא "לומד את המחולל" | E1 + E5: discriminator, redteam, CERT | AUC של discriminator > 0.6, או פער גדול injected↔real |
| H5 | ההסבר ברמת שרשרת נאמן ומדויק | E6: fidelity± מול אמת | precision של חוליות בהסבר < TempME/GRExplainer |

## 2. תרומות (נוסח סופי ייקבע בסוף שלב א')

1. **Path-GLR: מבחן יחס נראות סדרתי לאורך מסלולים זמניים בגרף הזהויות** (עודכן אחרי ניסוי ההכרעה, `docs/RESULTS_GO_NOGO.md`; מימוש: `src/chainid/pathglr.py`, `src/chainid/evidence.py`). רכיבים:
   - **ראיה לכל אירוע:** `λ(e) = log p1/p0`, יחס נראות מכויל שנלמד ממרכיבי הגלאים הנקודתיים (auth ו-proc), עם אילוץ מונוטוניות ברכיבי הנדירות.
   - **צבירה בסגנון CUSUM/GLR:** `W(e) = λ(e) + max(0, max_n [M_n − α·log(1+k_n) − β])` על פני כל המסלולים שמסתיימים ב-e. המסלולים עוברים דרך זהות משותפת או דרך המשך במחשב היעד. הזיכרון נשמר בצמתים של משתמשים ומחשבים, בעלות O(1) לכל אירוע.
   - **קנס הסתעפות** `α·log(1+k_n)`: k_n הוא מספר האירועים שנגעו בצומת n מאז שהמסלול נכתב אליו. זה יחס הנראות של המעבר תחת H0. הקנס פותר את בעיית ה-base-rate שנמצאה בניסוי ההכרעה (ישויות עמוסות), ומאפשר חסם התרעות שווא דרך אי-שוויון Ville: `P(W ≥ h) ≤ e^{−h}` לכל התחלת מסלול.
   - **אבלציות:** point(λ), user-CUSUM(λ), path-GLR עם α=0 (בלי קנס), path-GLR מלא.
   - **שדרוג אופציונלי:** קנס מעבר נלמד, כפונקציה של סוג הקשת, Δt ופעילות הצומת. רק אם ה-GLR הבסיסי מצדיק זאת.
2. **Chain-level Explanation** — תת-גרף זמני מינימלי, faithfulness (fidelity+, fidelity−, sparsity) מול אמת ידועה, מיפוי ל-ATT&CK.
3. **Early Detection Metric — DPR** (Detection Progress Ratio), בנוסף ל-F1/AUC.
4. *(משנית)* **Benchmark פתוח** — מחולל שרשראות מבוסס ATT&CK + replay, עם מבחני ריאליזם.
5. *(משנית)* הסקת ציון רגישות ל-Resource מתוך הגרף.

## 3. הגדרה פורמלית (Problem Formulation & Threat Model)

- גרף זמני הטרוגני `G = (V, E, T)`.
  - צמתים: `User, Host, Process, Resource, Group/Role`.
  - קשתות (עם חותמת זמן): `authenticate(User→Host)`, `execute(User/Host→Process)`, `access(User→Resource)`, `member_of(User→Group)`, `privilege_change`.
- **שרשרת** `C = (e_1, …, e_k)`, `3 ≤ k ≤ 8`, `t(e_i) < t(e_{i+1})`, כל זוג חוליות עוקבות חולק לפחות ישות אחת (user/host/credential), ו-`s_point(e_i) < τ` לכל i (τ = סף מכויל של הגלאי הנקודתי ב-FPR נתון).
- **משימה:** בכל זמן t, לתת ציון ברמת שרשרת/ישות `S(t)` ולהתריע כשהוא עובר את `τ_chain`.
- **Threat model:** התוקף מחזיק credentials תקפים (T1078), פועל בשעות העבודה של הקורבן, ומפזר פעולות לאורך ימים–שבועות. מחוץ להיקף: התקפה על הלוגים עצמם (log tampering), poisoning של נתוני האימון.

### DPR — Detection Progress Ratio
עבור שרשרת שזוהתה: `DPR = j* / k`, כאשר `j*` הוא אינדקס החוליה האחרונה שהתרחשה עד רגע ההתרעה הראשונה ו-`k` אורך השרשרת. שרשרת שלא זוהתה מקבלת `DPR = 1 + ε` (penalty) ונספרת גם ב-miss rate. מדווחים: mean DPR על שרשראות שזוהו, chain recall, ועקומת "Recall@progress" (אחוז השרשראות שזוהו עד p% מהשרשרת). מימוש: `src/chainid/metrics.py`.

## 4. מבנה המאמר ויעד אורך (Computers & Security ~ 12–14k מילים; TIFS ~ 14 עמ' דו-טורי)

| סעיף | תוכן | אורך יעד | סטטוס |
|---|---|---|---|
| 1 Introduction | פער: זיהוי נקודתי רווי; טיעון Axelsson (base-rate); 3 תרומות | 1.5 עמ' | ⬜ |
| 2 Related Work | 3 סבבים: תנועה רוחבית/גרפים זמניים · צבירת אותות חלשים · הסבר ל-TGNN | 2 עמ' | ⬜ |
| 3 Problem Formulation & Threat Model | הגדרות לעיל + DPR | 1 עמ' | 🟡 |
| 4 Method | ST-GNN, Temporal Path Attention, Memory, Chain scoring, Explainer | 3 עמ' | ⬜ |
| 5 Datasets & Chain Injection | LANL, CERT, מחולל, ריאליזם, דליפה | 2.5 עמ' | 🟡 |
| 6 Experiments | E1–E6 (ראו למטה) | 3 עמ' | ⬜ |
| 7 Explainability Analysis | faithfulness מול אמת, case studies | 1.5 עמ' | ⬜ |
| 8 Limitations | סינתטיות CERT, סינתטיות ההזרקה, אין נתוני רגישות אמיתיים | 0.5 עמ' | ⬜ |
| 9 Conclusion | | 0.3 עמ' | ⬜ |

**סדר כתיבה:** Method → Experiments → Results → Related Work → Introduction → Abstract.

## 5. מטריצת ניסויים

| ID | שאלה | דאטה | שיטות | מדדים | ממצא צפוי (Figure/Table) |
|---|---|---|---|---|---|
| E1 | האם ההזרקה ריאליסטית? | LANL + injected | GBDT discriminator, KS-test, point detector | AUC (יעד ≈0.5), KS p-values, point recall | Table: realism |
| E2 | ראשי: gap × signal | LANL + injected (grid) | Ours + כל ה-baselines | chain recall@FPR, F1, AUC, DPR | Heatmap: ours − best baseline |
| E3 | Ablation | LANL + injected | −memory, −path attention, −ST-GNN soft scores, −sensitivity | Δ chain recall, DPR | Table + line plot vs gap |
| E4 | רגישות | LANL + injected | Ours | ביצועים מול אורך, #ישויות, רעש, חפיפת אדמין | Line plots |
| E5 | תיקוף מול אמת | LANL redteam.txt, CERT r6.2 | Ours + baselines | F1, AUC, DPR; פער injected↔real | Table: generalization |
| E6 | הסבר | injected (ground truth) | Ours vs TempME, GRExplainer, Memory Backtracking | fidelity+/−, sparsity, chain-link precision/recall, ATT&CK mapping accuracy | Table + case-study figure |
| E7 | held-out templates | injected | Ours | ביצועים על תבניות שלא נראו באימון | Table |

כל ניסוי: ≥5 seeds, ממוצע ± סטיית תקן; מבחן מובהקות (Wilcoxon signed-rank על seeds × תאי grid).

### Baselines
| Baseline | סוג | סטטוס קוד | הערות |
|---|---|---|---|
| Point detector + threshold | ציון אירוע מכויל | נכתב אצלנו | חובה — מגדיר "מתחת לסף" |
| Isolation Forest per-user | פיצ'רים אגרגטיביים | sklearn | |
| Euler (2023) | GNN + RNN על snapshots | קוד פתוח | baseline קלאסי ל-LANL |
| LMDetect (2024) | time-aware subgraph + graph transformer | לבדוק זמינות | F1 99% על LANL — להראות כישלון מתחת לסף |
| UltraLMD++ (2025) | graph foundation model | לבדוק | חלונות שעה ב-LANL |
| CyberGFM (2026) | GFM + random walks | לבדוק | לא אינדוקטיבי |
| StageFinder (2026) | GNN + LSTM, ATT&CK stage | לבדוק; ייתכן reimplementation | host-level; חובה |
| TGN | temporal GNN | PyG | |
| Kairos / Flash | provenance IDS | קוד פתוח | רק אם רלוונטי ל-proc.txt |

## 6. לוח זמנים (18 שבועות)

| שבועות | שלב | Deliverables |
|---|---|---|
| 1–3 | א' ביסוס | סקירה שיטתית (IEEE Xplore, ACM, arXiv); טבלת פערים מול 10–15 עבודות; נוסח תרומות סופי |
| 3–6 | ב' דאטה | pipeline LANL/CERT → PyG HeteroData; מחולל שרשראות + תיעוד; E1 עובר |
| 6–12 | ג' מודל וניסויים | ST-GNN + path attention + memory; baselines; E2–E7 |
| 10–16 | ד' כתיבה | טיוטה מלאה |
| 16–18 | ה' הגשה | סבב משוב פנימי (Dmitry Baimel, Eduard Petlenkov); הגשה ל-Computers & Security (יעד שאפתני: IEEE TIFS) |

## 7. סיכונים ומיתון

| סיכון | השפעה | מיתון |
|---|---|---|
| ה-discriminator מבחין בין מוזרק לאמיתי (AUC ≫ 0.5) | קריסת הטענה המרכזית | replay של אירועים אמיתיים, דגימת שעות מהתפלגות המשתמש, איטרציה עד AUC < 0.6; דיווח שקוף |
| baselines בלי קוד זמין (StageFinder, CyberGFM) | חסר בהשוואה | reimplementation לפי המאמר + פנייה למחברים; תיעוד כ-limitation |
| נפח LANL (~1B אירועי auth) | זמן ריצה | עבודה על תת-תקופה (ימים 1–30 / חלון redteam), streaming, parquet |
| ב-LANL מחשבים רבים מופיעים רק בזמן/אחרי התקיפה | דליפה / transductive bias | מודל אינדוקטיבי; דיווח נפרד על ישויות חדשות |
| אין Red Team | ביקורת על ריאליזם | גזירה מ-CTID Attack Flows + ATT&CK Evaluations; אפשרות לסקירת IR של Varonis בכפוף לאישור |
| הפער הספרותי (צבירה נלמדת ברמת identity) כבר נסגר | חידוש | אימות ב-IEEE Xplore לפני Related Work |

## 8. צ'קליסט קוד (מתוך סעיף 8 במסמך המקורי)

- [x] הורדת LANL והמרה ל-parquet לפי יום (ימים 1–30) — `scripts/`
- [x] גלאי נקודתי בייסיאני (נדירות), מכויל לפי תקציב התרעות — `docs/RESULTS_POINT_DETECTOR.md`
- [ ] pipeline לבניית גרף הטרוגני זמני מ-LANL ב-PyG (HeteroData, חלונות של שעה) — שלד ב-`src/chainid/graph.py`
- [x] ספריית תבניות (§4.1): 20 תבניות שנגזרו מ-CTID Attack Flow ונבדקו מול ATT&CK v20.1. 12 בליבה, מתוכן 3 מוחזקות בצד ל-test — `templates/library.yaml`
- [ ] בדיקה ידנית של כל צעד בתבניות הליבה מול ה-flow והדוח (derived → verified)
- [x] מחולל השרשראות על LANL האמיתי + E1 על 5 seeds — `docs/RESULTS_E1.md` (artifact AUC: auth 0.60, proc 0.62, flow 0.67)
- [ ] להוריד את artifact AUC ל-0.6 ומטה ב-flow וב-auth מותאם-ציון
- [ ] (ישן) מחולל השרשראות לפי סעיף 4, כולל מבחן ההבחנה — שלד ב-`src/chainid/injector.py`, `src/chainid/realism.py`
- [ ] הרצת baselines: LMDetect, Euler, CyberGFM, StageFinder
- [ ] מודל: ST-GNN לניקוד מקומי + מודול קישור + זיכרון בסגנון TGN
- [ ] הערכת הסבר מול אמת ידועה, מול TempME ו-GRExplainer
- [ ] אימות פערי הספרות ב-IEEE Xplore לפני כתיבת ה-Related Work
