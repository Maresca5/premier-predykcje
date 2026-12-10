# Walidacja prognoz

## Próba i odtworzenie

Dane pochodzą z archiwum Football-Data dla Premier League, La Liga, Bundesligi, Serie A i Ligue 1. Sezon 2023/24 dostarcza historii początkowej. Sezon 2024/25 służy do porównania rozkładów, a 2025/26 do sprawdzenia wyniku na późniejszym okresie. W każdym sezonie oceniono 1752 zakończone spotkania. Prognozy goli udało się policzyć dla odpowiednio 1725 i 1726 spotkań (98,5%). Ocenę każdej pary modeli wykonano na tych samych meczach z dostępną statystyką.

Kompletność par pól dla rożnych, żółtych kartek i strzałów celnych wyniosła 100% we wszystkich badanych wycinkach poza Bundesligą 2024/25, gdzie każda z tych statystyk miała pokrycie 99,7%. Gole były kompletne w oczyszczonych zbiorach meczów.

Dla każdego spotkania wykorzystano dane z poprzedniego sezonu i wcześniejszych dni bieżącego sezonu. Liga jest punktem odniesienia obliczonym z ważonych średnich goli i zdarzeń. Porównanie goli używa tej samej korekty Dixon–Colesa zarówno dla średniej ligowej, jak i dla prognozy pary. Aplikacja domyślnie może używać dłuższej historii, więc raport opisuje tę konkretną konfigurację pomiaru.

Aby powtórzyć analizę, pobierz pliki z [archiwum Football-Data](https://www.football-data.co.uk/data.php) i zapisz je np. jako `2324-E0.csv`, `2425-E0.csv`, `2526-E0.csv`, analogicznie dla SP1, D1, I1 i F1. Uruchom:

```sh
python validate_forecasts.py /ścieżka/do/csv 2023 2024 2025 --output wyniki.csv
python -m unittest discover -s tests
```

## Wnioski

| Sezon | Zdarzenie | Błąd liczby zdarzeń MAE, model / liga | Log loss, model / liga | Log loss, kandydat ujemny dwumianowy |
|---|---|---:|---:|---:|
| 2024/25 | Rożne | 2,724 / 2,720 | 2,639 / 2,635 | **2,630** |
| 2025/26 | Rożne | 2,739 / 2,721 | 2,645 / 2,640 | **2,636** |
| 2024/25 | Żółte kartki | 1,689 / 1,690 | 2,157 / 2,160 | 2,152 |
| 2025/26 | Żółte kartki | 1,606 / 1,609 | 2,098 / 2,098 | 2,097 |
| 2024/25 | Gole | 1,457 / 1,332 | 1,083 / 1,088 | — |
| 2025/26 | Gole | 1,491 / 1,317 | 1,112 / 1,081 | — |

Dla goli log loss dotyczy rozstrzygnięcia meczu, a MAE dotyczy sumy bramek. Średnie prawdopodobieństwo remisu wyniosło 25,7% i 26,1% wobec zaobserwowanych 25,1% i 25,6%. To kontrola średniej kalibracji dla remisu. Wyniki Brier dla modelu / ligi wyniosły 0,645 / 0,660 i 0,661 / 0,654. Potrzeba jeszcze kalibracji w zakresach prawdopodobieństwa i pomiaru wpływu formy i strzałów celnych.

Dla rożnych rozkład ujemny dwumianowy ma niewielką przewagę log loss w obu sezonach. Wykres meczu używa go, gdy wariancja historyczna liczby rożnych przekracza średnią. Średnia oczekiwana pozostaje tą samą liczbą, więc zmiana rozkładu nie zmienia MAE. Dla kartek różnica w późniejszym sezonie jest marginalna, więc w widoku pozostaje Poisson.
