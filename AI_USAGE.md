# Mesterséges Intelligencia Használati Nyilatkozat

## 1. Általános összefoglaló

A féléves projektfeladat (**Kézírott Számjegy- és Matematikai Képletfelismerő Rendszer**) elkészítése során a kurzus szabályzatának megfelelően használtunk generatív mesterséges intelligencia eszközt fejlesztési támogatásként.

- **Becsült MI-hozzájárulás a frontend területén:** ~50%
- **Becsült MI-hozzájárulás a backend területén:** ~30%
- **Fő felhasználási területek:** Webes felhasználói felület (HTML/CSS/JavaScript), FastAPI végpontok váza, képfeldolgozási és SymPy hibakeresés.
- **Felhasznált eszköz:** Google Gemini

> **Megjegyzés:** Maga a futó alkalmazás **nem használ külső MI/LLM API-t**. A kézírás-felismerést és a matematikai megoldást teljes egészében lokális, saját betanítású gépi tanulási modellek (`PyTorch ConvNet`, `Scikit-Learn SGDClassifier`) és a `SymPy` szimbolikus motor végzi.

---

## 2. Mire használtuk az MI-t a fejlesztés során?

### Frontend (~50%)

A projekt fő fókusza a Python-alapú gépi tanulási és képfeldolgozási pipeline volt, ezért a webes megjelenítésnél (HTML, CSS, vanilla JS) alkalmaztunk jelentősebb MI-támogatást a gyorsabb és letisztultabb felület kialakításához:

1. **Felület elrendezése és sötét módú stíluslap (`app/static/index.html`, `app/static/css/style.css`):**
   - CSS változókon (`:root`) alapuló sötét téma és színpaletta összeállítása.
   - Kétoszlopos, reszponzív `CSS Grid` elrendezés (bal oldalon rajztábla, jobb oldalon fülekre bontott eredménypanel).
   - Egyedi UI-komponensek (pl. *Élő felismerés* toggle kapcsoló, vonalvastagság csúszka, szimbólum badge-ek, Top-3 valószínűségi sávok) stílusozása.

2. **Interaktív rajztábla alapfunkciók (`app/static/js/canvas.js`):**
   - Az egér- és érintőképernyős (`touchstart`, `touchmove`) események egységes kezelése, valamint a CSS-méretezés miatti koordináta-skálázás (`getBoundingClientRect`).
   - A visszavonási előzmények (`ImageData` alapú history stack) és a 450 ms-os debounce mechanizmus (`canvas:strokeFinished` egyedi esemény) megvalósításának megtervezése.

3. **Kliens oldali API-kapcsolat és képletmegjelenítés (`app/static/js/app.js`):**
   - Aszinkron `fetch` hívások sablonkódjának elkészítése a `/api/recognize` és `/api/metrics` végpontokhoz.
   - A `KaTeX` könyvtár bekötése és hibakezelése (`throwOnError: false`) a felismert kifejezések és levezetési lépések rendereléséhez.
   - A modell-összehasonlító kártyák (CNN vs. SGDClassifier), a Top-3 valószínűségi eloszlás és a benchmark táblázat dinamikus DOM-frissítése.

### Backend (~30%)

A backend oldalon a rendszerarchitektúrát és a feldolgozási logikát magunk terveztük meg, a Google Geminit elsősorban sablonkódokhoz (boilerplate) és hibakereséshez vettük igénybe:

1. **FastAPI webszerver váza (`app/main.py`):**
   - A `Pydantic` kérésmodell (`RecognizeRequest`), a statikus könyvtárak (`/static`, `/assets`) csatolása (`StaticFiles`), valamint az egységes `HTTPException` / `JSONResponse` hibakezelési séma összeállítása.

2. **Képfeldolgozási és SymPy segédrészletek (`app/pipeline/preprocessor.py`, `app/pipeline/parser.py`, `app/pipeline/solver.py`):**
   - A böngészőből érkező Base64 data-URL dekódolása OpenCV képtömbbé, illetve tippek a karakterek MNIST-kompatibilis középre igazításához.
   - A `SymPy` eredmények LaTeX-konverziójának finomítása és a szélsőséges/érvénytelen kifejezések biztonságos kivételkezelése.

3. **Inferencia-kezelés segédfüggvényei (`app/models/manager.py`):**
   - A Top-3 valószínűségi eloszlás kinyerése (`np.argsort`), az inferencia-idő mérése és a két modell összehasonlításához használt JSON válaszstruktúra letisztázása.

---

## 3. Feladatmegosztás: MI-támogatás vs. saját munka

| Modul / Fájl | MI-használat | MI szerepe | Saját munka és ellenőrzés |
| :--- | :---: | :--- | :--- |
| `app/static/css/style.css` | ~60% | Sötét téma, Grid layout, kártyák, animációk és gombstílusok alapja | Színek, térközök, mobil/desktop töréspontok és olvashatóság kézi finomhangolása |
| `app/static/index.html` | ~50% | Szemantikus HTML szerkezet, 3 füles elrendezés és komponensek váza | Magyar nyelvű feliratok, gyors tesztsablonok (`data-text`), modellválasztó és ábrák bekötése |
| `app/static/js/canvas.js` | ~50% | Touch/egér koordináta-transzformáció, `ImageData` undo stack, debounce minta | Rajzvastagság és radírméret összehangolása az OpenCV/MNIST elvárásokkal, üres vászon ellenőrzés és preset rajzolás |
| `app/static/js/app.js` | ~45% | `fetch` hívások váza, KaTeX renderelés, dinamikus DOM építés | FastAPI JSON válaszformátumhoz igazítás, fülváltáskori párhuzamos modell-összehasonlítás, hibaágak tesztelése |
| `app/main.py`, `app/models/manager.py` | ~30% | FastAPI `StaticFiles` / Pydantic sablonkód, hibakezelés, Top-3 kinyerés | Végpontok megtervezése, pipeline-összekötés, PyTorch + joblib betöltés és valós idejű összehasonlítás |
| `app/pipeline/` (`preprocessor.py`, `parser.py`, `solver.py`) | ~30% | Base64 dekódolás, SymPy LaTeX formázási és hibakeresési javaslatok | Otsu binárizálás, kontúrszűrés, többvonásos `=` összevonás, mátrix/egyenlet térbeli elemzés és lépésenkénti megoldás |
| `train/`, `app/models/architectures.py` | 0% | — | Teljes egészében saját implementáció (adathalmaz, CNN architektúra, SGDClassifier pipeline, CV, metrikák és ábrák) |

---

## 4. Példák a használati módra (iteratív munkafolyamat)

A Google Geminit nem teljes fájlok egyben történő legenerálására, hanem konkrét részfeladatok megoldására és hibakeresésre használtuk, például:
- *„Hogyan lehet HTML5 Canvas-en pontosan átszámolni az egér- és touch-koordinátákat, ha a canvas CSS-sel reszponzívan át van méretezve?”*
- *„Írj egy tiszta CSS toggle switch komponenst sötét témához, külső UI keretrendszer nélkül.”*
- *„Hogyan érdemes FastAPI-ban statikus fájlokat (`/static`, `/assets`) és egy Base64 képet fogadó POST végpontot Pydantic modellel összerakni?”*
- *„Hogyan lehet a SymPy által megoldott egyenletet és mátrix-eredményt biztonságosan LaTeX formátumra alakítani kivételkezeléssel?”*

Minden felhasznált kódrészletet átnéztünk, megértettünk, a saját architektúránkhoz igazítottunk, és helyi futtatással leteszteltünk.

---

## 5. Nyilatkozat

Kijelentjük, hogy a projektben található összes forráskód működését ismerjük és megértettük, a mesterséges intelligencia által javasolt frontend és backend kódrészleteket kritikusan ellenőriztük, módosítottuk és teszteltük. A beadandó érdemi szakmai magját (gépi tanulási modellek, adathalmaz-előkészítés, képfeldolgozási és matematikai logika, valamint a rendszerintegráció) saját munkával készítettük el.

**Készítette:** Karolina, Ákos  
**Dátum:** 2026. december 2.
