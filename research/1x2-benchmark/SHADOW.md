# Zipybets: prywatny pomiar 1X2 przed meczem

Wersja zamrożona do testu szans przedmeczowych. Nie zapisuje do Streamlit, produkcyjnej bazy ani do giełdy kursów. Nie pobiera terminarza: operator podaje świeżo potwierdzony terminarz z oficjalnym źródłem. Bez uruchomienia zadania nie powstają kolejne prognozy.

Zapisz metadane terminarza jako tablicę JSON:

```json
[
  {
    "id": "premierleague:2645352",
    "league": "E0",
    "home": "Man City",
    "away": "Hull",
    "kickoff_utc": "2026-12-19T15:00:00Z",
    "observed_utc": "TUTAJ RZECZYWISTY CZAS POTWIERDZENIA W UTC Z KOŃCOWYM Z",
    "source": "https://www.premierleague.com/en/match/2645352/manchester-city-vs-hull-city/lineups",
    "status": "scheduled"
  }
]
```

Użyj nazw CSV Football-Data, identyfikatora danego źródła i najnowszego **rzeczywistego** czasu potwierdzenia (nie starszego niż 24 godziny). ID Premier League nie jest ID Football-Data.org. Termin bez potwierdzenia, po rozpoczęciu albo przełożony nie kwalifikuje się. W razie przełożenia zachowaj wcześniejszą prognozę jako niedopasowaną; nie zmieniaj jej i nie dobieraj zastępczego ID.

```bash
pip install -r requirements.txt
python -m unittest -v
OPENBLAS_NUM_THREADS=1 python shadow.py capture --fixtures fixtures.json --out ./captures \
  --app /sciezka/do/app.py --download
python shadow.py score --snapshot ./captures/PLIK.json --result wynik.json
```

Użyj zaufanego `app.py` z commitu 1c6dba0d83100533547c1880afeeece567e1058b. Lokalną alternatywą dla `--download` jest `--data KATALOG` z oficjalnymi CSV opisanymi w głównym README. Wyniki z daty UTC zapisu ani kick-offu włącznie i z późniejszych dni nie są używane. Nie oceniamy na prawdziwych kursach ani wynikach asymilowanych po dacie zapisu. Użytkownik procesu powinien mieć zaufany zegar.

Polecenie tworzy najwyżej jeden lokalny plik na ID, zapis atomowy z zakazem nadpisania; wewnątrz są dane i skróty SHA-256 źródeł oraz kodu. To nie jest zewnętrzny notariusz: właściciel systemu plików może plik usunąć albo podmienić poza narzędziem. Trzymaj zapisy w prywatnym katalogu, poza drzewem wdrożeniowym.

Aby rozliczyć mecz, przekaż plik z tym samym ID, ligą, nazwami zespołów i dokładnym UTC kick-offu oraz polami `source`, `observed_utc`, `status: "finished"`, `home_goals`, `away_goals`. Użyj oficjalnego końcowego wyniku i czasu jego sprawdzenia. Rozliczenie niczego nie zapisuje. Nie porównuj modeli na jednym spotkaniu.
