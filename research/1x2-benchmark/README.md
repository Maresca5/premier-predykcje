# Zipybets: benchmark 1X2 poza aplikacją

Porównanie nie zmienia aplikacji, nie używa kont, prognoz z produkcyjnej bazy ani płatnych danych.

## Odtworzenie

Potrzebujesz Pythona 3.11+ (test wykonano na wersjach bibliotek z requirements.txt) i pliku app.py z commitu 1c6dba0d83100533547c1880afeeece567e1058b repozytorium Maresca5/premier-predykcje. Skrypt nie importuje interfejsu Streamlit ani go nie uruchamia: ładuje cztery zaufane funkcje modelu ze wskazanego pliku. Podawaj wyłącznie swój zaufany app.py.

```bash
pip install -r requirements.txt
python -m unittest -v
OPENBLAS_NUM_THREADS=1 python benchmark.py --app /sciezka/app.py --download --leagues E0 E1 D1 SP1 I1 F1 N1 P1 --seasons 2025 > raport-2025-26.json
OPENBLAS_NUM_THREADS=1 python benchmark.py --app /sciezka/app.py --download --leagues E0 --seasons 2025 2026 > raport-premier-league.json
```

Bez --download użyj lokalnych CSV, np. data/2526-E0.csv. Pliki źródłowe nie są dołączone; adresy, stan danych i SHA-256 są w raporcie (bieżący sezon będzie się aktualizować). Domyślne kody odpowiednio: Premier League, Championship, Bundesliga, La Liga, Serie A, Ligue 1, Eredivisie, Primeira Liga.

## Metoda

- Ten sam zestaw meczów dla wszystkich modeli; wykluczenia to najczęściej brak historii gospodarza u siebie lub gości na wyjeździe. Raport podaje liczebność na tle sumy wyników w CSV. Kursy zamknięcia porównywane osobno, na podzbiorze z pełnymi wartościami AvgCH/AvgCD/AvgCA, po proporcjonalnym usunięciu marży.
- Każde dopasowanie widzi tylko daty wcześniejsze od dnia meczu; żadnych wyników z tej samej daty ani z przyszłości. Dzień meczu jest przybliżony przez północ (pierwsze prognozy w konkretnym dniu odtwarzane z CSV, nie z zapisanych prognoz aplikacji). Odtworzenie obecnego modelu zaczerpnięto bezpośrednio z w/w commitu i stosuje trzy poprzednie sezony jak w aplikacji.
- Porównanie: ważona baza ligowa, obecna prognoza Zipybets, jej wariant bez mnożnika formy oraz niezależnie zaimplementowany Poisson z regularyzacją L2. Używa siły ataku i obrony, osobnej średniej gospodarzy i gości, stałej zaniku 240 dni (nie okresu połowicznego) i kary L2 = 3. Ten sam moduł macierzy Dixon–Colesa (rho = -0,13) przelicza oczekiwane gole każdego z modeli; różnią się źródła oczekiwanych goli. Kandydat nie korzysta z penaltyblog, strzałów, kursów ani danych z niższej ligi. Zmiana modelu obejmuje jednocześnie kilka różnic; wyniki nie przypisują efektu konkretnemu elementowi.
- Zespół bez historii w danej lidze ma neutralne początkowe parametry. Grupa "promoted" to mecze z klubem, którego nie było w tej lidze rok wcześniej (w Championship obejmuje także spadkowiczów z Premier League; nie interpretować jako samych beniaminków).
- Log loss i Brier: mniejsze wartości są lepsze. Różnice względem obecnego modelu podają orientacyjny 95-procentowy przedział z 5000 replik sparowanego bootstrapu po miesiącach; kilka miesięcy to mało bloków, a zależności między miesiącami nie są modelowane. Wyniki badają spisany wariant bez strojenia parametrów na tych danych, ale sezon bieżący nie jest niezależnym przyszłym testem prospektywnym.
- "favorites70" ocenia jedynie mecze, którym konkretny model nadał minimum 70% dla faworyta; to różne grupy meczów i może ich być niewiele. Nie mierzy rentowności; kursy nie są danymi wejściowymi. Rożne, kartki i interfejs pozostają bez zmian.
