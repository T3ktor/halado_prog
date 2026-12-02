# Kézírott Számjegy- és Matematikai Képletfelismerő Rendszer (PhotoMath stílusban)

Egyetemi féléves projektfeladat – **Python programozás és gépi tanulás**.

A projekt egy teljesen önálló, lokális gépi tanulási és számítógépes látás alapú webes alkalmazás, amely kézzel felrajzolt számjegyeket, matematikai műveleteket, egyenleteket és mátrixokat képes valós időben felismerni, két különböző gépi tanulási modellel összehasonlítani, és a SymPy motor segítségével automatikusan megoldani.

> **Fontos:** Az alkalmazás **nem használ mesterséges intelligencia ágenst vagy külső felhős LLM API-t**. A felismerést és kiértékelést 100%-ban lokálisan, saját betanítású gépi tanulási modellek (**PyTorch ConvNet CNN** és **Scikit-Learn SGDClassifier + StandardScaler**) valamint szimbolikus matematikai motor (**SymPy**) végzi.

---

## Főbb Funkciók

1. **Interaktív Rajztábla (HTML5 Canvas):**
   - Érintőképernyő- és egértámogatás, ceruza és radír mód, állítható vonalvastagság, visszavonás (Undo).
   - **Élő, valós idejű felismerés:** a toll felemelése után automatikusan elemzi a rajzot.
   - Gyors tesztelési sablonok (számok, egyenletek, mátrixok egy kattintással).

2. **Képfeldolgozás & Szegmentálás (OpenCV):**
   - Szürkeárnyalatos konverzió, Otsu adaptív binárizálás és invertálás (MNIST szabvány: fekete háttér, fehér rajz).
   - Kontúrkeresés (`cv2.findContours`) és a különálló szimbólumok automatikus kivágása.
   - Többvonásos karakterek intelligens összevonása (pl. az `=` jel két párhuzamos vonása).
   - Karakterek normalizálása 28×28-as méretre, a standard MNIST tömegközéppont (*center of mass*) szerint.

3. **Két Gépi Tanulási Modell Összehasonlítása:**
   - **SGDClassifier + StandardScaler (Scikit-Learn):** A 8. laboron megismert lineáris `SGDClassifier` modell hibáinak javítása és kiterjesztése bináris osztályozásról 19 osztályos többosztályos felismerésre (`Pipeline`, `StandardScaler`, `cross_val_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `joblib.dump/load`). Teszt pontosság: **84,10%** (3-fold CV: **83,85%**).
   - **ConvNet (CNN – PyTorch):** 2 konvolúciós blokkból (Conv2d + BatchNorm + ReLU + MaxPool + Dropout) álló mélytanulási modell, amely 2D térbeli mintázatokat tanul meg. Teszt pontosság: **98,36%**.
   - A webes felületen mindkét modell párhuzamosan, valós időben összehasonlítható (predikció, konfidencia %, inferencia idő ms).

4. **PhotoMath Matematikai Kiértékelő Motor (SymPy):**
   - Térbeli szintaxis elemzés (balról jobbra olvasás, mátrix zárójelek és sorok/oszlopok rácsosítása).
   - Aritmetikai kifejezések kiértékelése (pl. `2 + 5 * 3 = 17`).
   - Algebrai egyenletek megoldása lépésről lépésre (pl. `2x + 4 = 10` &rarr; `x = 3`).
   - Mátrix és vektor műveletek (determináns, nyom, inverz mátrix, vektor norma).
   - Eredmények megjelenítése LaTeX formátumban (KaTeX).

---

## Projekt Architektúra

```text
halado prog beadando/
├── app/
│   ├── main.py               # FastAPI webszerver és REST végpontok
│   ├── models/
│   │   ├── architectures.py  # PyTorch ConvNet (CNN) és a 19 osztály definíciója
│   │   └── manager.py        # Betanított modellek betöltése (.pt, .joblib) és inferencia
│   ├── pipeline/
│   │   ├── preprocessor.py   # OpenCV képfeldolgozás és karakter szegmentálás
│   │   ├── parser.py         # Térbeli szintaxis és mátrix elrendezés elemző
│   │   └── solver.py         # SymPy szimbolikus matematikai megoldó
│   └── static/               # Webes felület (HTML, CSS, JS)
│       ├── index.html
│       ├── css/style.css
│       └── js/
│           ├── canvas.js     # Rajztábla logika és események
│           └── app.js        # API hívások és KaTeX renderelés
├── train/
│   ├── dataset.py            # MNIST + szintetikus matematikai szimbólum adathalmaz
│   └── train_models.py       # CNN és SGDClassifier tanítása, CV, metrikák és ábrák
├── saved_models/             # Betanított modellek (cnn_model.pt, sgd_model.joblib, comparison_metrics.json)
├── assets/                   # Mentett összehasonlító diagramok és konfúziós mátrixok
├── requirements.txt          # Szükséges Python csomagok listája
├── run.py                    # Alkalmazás indító script
├── AI_USAGE.md               # Kurzus előírás szerinti MI használati dokumentáció
└── README.md
```

---

## Telepítés és Futtatás

### 1. Előfeltételek
- Python 3.9 vagy újabb.

### 2. Telepítés
```bash
# Virtuális környezet létrehozása
python3 -m venv venv

# Környezet aktiválása
# Mac / Linux:
source venv/bin/activate
# Windows:
# venv\Scripts\activate

# Csomagok telepítése
pip install -r requirements.txt
```

### 3. Modellek betanítása (opcionális — az előre betanított modellekkel azonnal indul)
```bash
python train/train_models.py
```
A script ~50 másodperc alatt betanítja a `ConvNet (CNN)` és `SGDClassifier (+ StandardScaler)` modelleket, lefuttatja a 3-szoros keresztvalidációt, kiszámolja az Accuracy, Precision, Recall és F1-score mutatókat, elmenti a modelleket (`cnn_model.pt`, `sgd_model.joblib`) és az ábrákat az `assets/` mappába.

### 4. A Webalkalmazás Indítása
```bash
python run.py
```
Ezután nyisd meg a böngészőben:
👉 **`http://127.0.0.1:8000`**

---

## Gépi Tanulási Eredmények és Modellek Összehasonlítása

A modellek **22 800 mintán** (18 240 tanító, 4 560 teszt) lettek kiértékelve **19 osztályon**:
- Számok (MNIST): `0, 1, 2, 3, 4, 5, 6, 7, 8, 9`
- Műveleti jelek: `+, -, *, /, =`
- Zárójelek: `[, ]`
- Algebrai változók: `x, y`

| Modell | Architektúra | Accuracy | Precision (macro) | Recall (macro) | F1-Score (macro) | 3-fold CV | Tanítási Idő | Inferencia | Fájlméret |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConvNet (CNN)** | 2 Conv blokk + MaxPool + FC (PyTorch) | **98.36%** | **98.34%** | **98.31%** | **98.32%** | — | 39.60 s | 0.079 ms | 1659.2 KB |
| **SGDClassifier** | StandardScaler + SGD (`log_loss`, Sklearn) | **84.10%** | **84.41%** | **83.96%** | **84.08%** | 83.85% | 10.12 s | 0.003 ms | 78.5 KB |

### Eredmények értelmezése:
1. **Miért sokkal pontosabb a CNN (+14,26 százalékpont)?**
   - Az órai `SGDClassifier` a 28×28-as képet egy 784 elemű 1D vektorrá lapítja (`reshape`), és egyetlen lineáris döntési határt próbál illeszteni osztályonként. Ha a rajzolt karakter pár pixellel eltolódik, megdől vagy vastagabb, a lineáris modell könnyebben téveszt.
   - A **ConvNet (CNN)** 3×3-as konvolúciós szűrőket alkalmaz közvetlenül a 2D képen, így helyfüggetlen lokális mintázatokat (élek, ívek, kereszteződések) tanul meg — ezért éri el a **98,36%-os** pontosságot és F1-értéket.
2. **Sebesség és méret:**
   - Az `SGDClassifier` rendkívül könnyű (**78,5 KB** `joblib` fájl), nagyon gyorsan tanul (10 s) és szinte azonnali a válaszideje (0,003 ms), ezért kiváló baseline modell.
3. **Adathalmaz-torzítás (Domain Shift) megfigyelés:**
   - Az MNIST adathalmaz amerikai kézíráson alapul, ahol az `1`-es számjegyet szinte mindig egyenes függőleges vonalként (`|`) írják, míg a `7`-est áthúzás nélkül. Emiatt az európai, nagy felcsapású „orros” 1-est a modell hajlamos 7-esnek nézni — ez egy tanulságos valós adat-torzítási jelenség.

### Generált Eredményábrák

![Modellek összehasonlítása](assets/model_comparison.png)

![ConvNet CNN Konfúziós Mátrix](assets/confusion_matrix_cnn.png)

![SGDClassifier Konfúziós Mátrix](assets/confusion_matrix_sgd.png)

![Tanulási görbék](assets/learning_curves.png)

---

## Csapatmunka és Feladatmegosztás (2 fő)

- **Karolina (Gépi Tanulás & Adatfeldolgozás):**
  - Adathalmaz előkészítése és augmentálása (MNIST + szintetikus matematikai szimbólumok).
  - A 8. laboros `SGDClassifier` + `StandardScaler` pipeline kiterjesztése 19 osztályra, keresztvalidáció (`cross_val_score`) és `joblib` mentés.
  - A PyTorch `ConvNet (CNN)` architektúra és a kiértékelési metrikák (Precision, Recall, F1, konfúziós mátrixok) kidolgozása.
- **Ákos (Képfeldolgozás, Backend & Webes Felület):**
  - OpenCV alapú képi előfeldolgozás (Otsu binárizálás, kontúrkeresés, szegmentálás, tömegközéppont-igazítás).
  - Térbeli szintaxis elemző (`parser.py`) és a SymPy matematikai motor (`solver.py`) integrálása.
  - FastAPI webszerver (`main.py`, `manager.py`) és az interaktív HTML5 Canvas + KaTeX webes felület elkészítése.

---

## Mesterséges Intelligencia Használata
A kurzus követelményeinek megfelelően az MI-eszközök használatának részletes dokumentációját az **[AI_USAGE.md](AI_USAGE.md)** fájl tartalmazza.
