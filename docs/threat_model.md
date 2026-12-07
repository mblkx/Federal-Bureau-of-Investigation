# Model zagrożeń (M3.5)

Dokument opisuje założenia bezpieczeństwa i prywatności projektu **Scenariusz 2** (FedAvg, NSL-KDD). Szczegóły kanału klient–serwer: [privacy_protocol.md](privacy_protocol.md). Plan etapów: [PLAN_REALIZACJI.md](PLAN_REALIZACJI.md) (sekcje 1.2, 5.1).

---

## 1. Kontekst

Trzy niezależne organizacje (symulowane **3 klientów**) współdzielą model detekcji ataków sieciowych przez **uczenie federacyjne (FedAvg)**. Każdy klient trenuje na własnym shardzie ruchu; **surowe rekordy nie są centralizowane**. Celem biznesowym jest ochrona **tajemnicy przedsiębiorstwa** przy wspólnej obronie (m.in. DoS, Probe).

Implementacja: Flower (`src/server.py`, `src/client.py`) oraz równoważna symulacja in-process (`src/run_federated.py`) — patrz [TRAINING.md](TRAINING.md) (M3.C).

---

## 2. Aktywa

| Aktywum | Właściciel | Opis |
|---------|------------|------|
| **Lokalne dane treningowe** | Klient *k* | Shard `data/shards/.../client_k.npz`: macierz cech `X`, etykiety `y`, kategorie ataku `cat`. Surowe pliki `KDDTrain+.txt` pozostają poza kanałem FL. |
| **Lokalna walidacja (20% shardu)** | Klient *k* | Holdout stratyfikowany; strojenie lokalne (np. próg autoencodera) bez udostępniania wektorów serwerowi. |
| **Zbiór testowy `KDDTest+`** | Serwer / eksperyment | Używany wyłącznie po stronie oceny globalnej (serwer, `run_federated`); **klienci Flower go nie ładują** (`build_client`). |
| **Wagi modelu globalnego** | Współdzielone | Parametry MLP lub autoencodera po agregacji FedAvg. |
| **Metadane federacji** | Serwer | Numery rund, `num_examples` per klient, zagregowane metryki z fazy `evaluate` (skalary, bez `X`). |

---

## 3. Profile przeciwnika

### 3.1 Przeciwnik w zakresie projektu (M3): **honest-but-curious server**

- Wykonuje protokół FedAvg **poprawnie** (nie usuwa klientów, nie fałszuje agregacji w kodzie referencyjnym).
- **Analizuje** wszystko, co otrzymuje: aktualizacje wag w każdej rundzie, liczby próbek `n_k`, model globalny, opcjonalnie zagregowane metryki walidacyjne z klientów.
- **Nie powinien** mieć dostępu do macierzy cech ani etykiet treningowych klientów (cel: tajemnica przedsiębiorstwa).

### 3.2 Rozszerzenie planowane (M4 / 4.4): **membership inference**

- Przeciwnik z dostępem do modelu (lub jego aktualizacji) próbuje wnioskować, czy konkretny rekord był w zbiorze treningowym klienta.
- Metryka ataku: **ROC-AUC** klasyfikatora „był w treningu” (plan: 0,5 = brak sygnału wycieku).
- **Wartości progowe i wyniki** — do uzupełnienia po eksperymentach 4.4 w sekcji 7 poniżej.

### 3.3 Poza zakresem ochrony (granice)

| Zagrożenie | Status |
|------------|--------|
| **Przeciwnik aktywny** (fałszowanie wag, zatrucie danych, odpowiedzi Byzantine) | Nie modelowany; brak robust aggregation w implementacji. |
| **Odzyskiwanie danych z gradientów / wag** (gradient inversion, deep leakage) | Nie mitigowane; privacy smoke nie obejmuje tych ataków ([privacy_protocol.md](privacy_protocol.md)). |
| **Podsłuch poza TLS** | Lokalny setup Flower (gRPC) **bez TLS**; ryzyko akceptowane w symulacji laboratoryjnej. |
| **Kompromitacja maszyny klienta** | Poza modelem — wtedy i tak widać lokalne dane. |

---

## 4. Granice zaufania i przepływ informacji

```mermaid
flowchart LR
  subgraph client_k [Klient_k]
    Xy[("X, y, cat\n(shard lokalny)")]
    M[Lokalny model]
    Xy --> M
  end
  subgraph server [Serwer_FedAvg]
    Agg[Agregacja wag]
    Global[Model globalny]
    Agg --> Global
  end
  M -->|"fit: wagi + num_examples"| Agg
  Global -->|"broadcast wag"| M
```

### 4.1 Dozwolone w kanale `fit` (klient → serwer)

Zgodnie z implementacją `NSLKDDClient.fit` i testami T4:

- Wyłącznie **wagi sieci** (`get_parameters()`).
- Skalar **`num_examples`** (liczba próbek użytych w lokalnym treningu, do weighted FedAvg).
- Pusty słownik metryk w `fit` (`{}`).

Weryfikacja: `src/privacy.py`, `tests/test_privacy.py`, `tests/test_client.py`.

### 4.2 Faza `evaluate` (Flower)

- Klient ocenia **model globalny na lokalnej walidacji** (20% shardu), nie na `KDDTest+`.
- Do serwera trafiają **loss** i **metryki skalarne** (np. `f1`), nie wektory predykcji ani `X`.
- Serwer może ważyć metryki liczbą próbek walidacyjnych (`weighted_evaluate_metrics` w `src/server.py`).

### 4.3 Ocena globalna po stronie serwera (M3.2)

- W trybie in-process: po każdej rundzie metryki na **`KDDTest+`** liczy wyłącznie komponent „serwerowy” (`src/federated_eval.py`), z logiem w JSON (`--rounds-log-out`).
- Operator z dostępem do plików wynikowych widzi **zagregowane metryki testowe**, nadal **nie** widzi surowych shardów klientów.

### 4.4 Czego serwer **nie** otrzymuje

- Macierzy `X`, wektorów `y` / `cat` jako payloadu FL.
- Batchy o rozmiarze `(n_samples, n_features)`.
- Surowych plików NSL-KDD klientów.

---

## 5. Zasada Kerckhoffsa

**Publiczne (znane przeciwnikowi):**

- Kod źródłowy repozytorium, architektury (MLP, autoencoder), algorytm FedAvg (w tym `src/fedavg.py` w symulacji).
- Hiperparametry z `src/config.yaml` (po ich zamrożeniu w raporcie eksperymentalnym).
- Liczba klientów, schemat partycji (IID / Dirichlet / category).

**Tajne:**

- Zawartość lokalnych shardów (reprezentacja ruchu sieciowego organizacji).

Bezpieczeństwo opiera się na **nieprzesyłaniu danych**, a nie na ukryciu algorytmu.

---

## 6. Kryteria sukcesu (iloczynowe)

### 6.1 Zadanie detekcji (MSIwC / ZTKiK)

- Model globalny po FedAvg: **F1 > 0,89** na **`KDDTest+`** ([evaluation_protocol.md](evaluation_protocol.md)).
- Jeśli próg nie zostanie osiągnięty — raport uczciwy + analiza driftu (np. R2L), bez zmiany zbioru ani progu po fakcie.

### 6.2 Prywatność operacyjna (M3)

- **Brak ujawniania lokalnych rekordów treningowych** w kanale `fit` — weryfikowane testem privacy smoke.

### 6.3 Analiza prywatności zaawansowana (4.4 — szkielet)

| Metryka | Znaczenie | Próg / wynik (TBD) |
|---------|-----------|-------------------|
| **ROC-AUC Membership Inference** | Skuteczność ataku „rekord w treningu” | Cel odniesienia: **≈ 0,5** (brak wycieku) |
| **ΔF1** | Koszt ochrony: F1 bez ochrony − F1 z DP-SGD / secure agg / obroną | Do raportu po wdrożeniu 4.4 |

*Po przeprowadzeniu eksperymentów 4.4 uzupełnij tabelę konkretnymi wartościami i odniesieniem do konfiguracji.*

---

## 7. Uproszczenia symulacji (ujawnione)

- **Preprocessing globalny:** preprocessor dopasowany na całym `KDDTrain+` przed podziałem na shardy — w rzeczywistym FL żaden podmiot zwykle nie widzi wszystkich danych ([evaluation_protocol.md](evaluation_protocol.md), sekcja ograniczeń).
- **Walidacja federacyjna** jako suma lokalnych holdoutów — nie zastępuje niezależnego zbioru „poleowego”.
- **In-process vs Flower:** oficjalne logi rund i pełna powtarzalność eksperymentów — ścieżka `run_federated`; Flower służy demonstracji transportu (M3.C).

---

## 8. Powiązane artefakty

| Dokument / moduł | Rola |
|------------------|------|
| [privacy_protocol.md](privacy_protocol.md) | Kontrakt payloadu `fit` / testy T4 |
| [evaluation_protocol.md](evaluation_protocol.md) | Metryki, `KDDTest+`, progi |
| [TRAINING.md](TRAINING.md) | Uruchomienie FL, M3.2, Flower vs in-process |
| `tests/test_integration_fl.py` | Integracja serwer + 3 klienty; parity wag in-process ↔ gRPC |

---

## 9. Historia

| Data | Zmiana |
|------|--------|
| 2026-12-04 | Szkic M3.5: aktywa, honest-but-curious server, granice, Kerckhoffs, kryteria; placeholder 4.4 (MIA, ΔF1). |