# Instrukcje dla Codexa

## Cel projektu

Football Analytics to polskojęzyczna aplikacja Streamlit do przedmeczowej analizy piłki nożnej. Priorytetem są prognozy liczby rożnych i żółtych kartek, a następnie goli i wyniku. Statystyki historyczne pomagają zrozumieć dane stojące za prognozą.

## Gdzie pracować

- `app.py` to aktywny punkt wejścia. Zawiera pobieranie i łączenie danych, modele oraz interfejs. Kod prognoz działa w tym pliku po poprawce błędu importu na Streamlit Cloud; przy zmianie struktury sprawdź start z czystego checkoutu i ponowne uruchomienie aplikacji po aktualizacji.
- `requirements.txt` zawiera zależności. Instalacja lokalna to `python -m pip install -r requirements.txt`, a uruchomienie to `python -m streamlit run app.py`.
- Wyniki i statystyki sezonowe pochodzą z CSV football-data.co.uk. Terminarz pochodzi z football-data.org i używa opcjonalnego sekretu `FOOTBALL_DATA_API_KEY`. Przy braku terminarza dostępny jest ręczny wybór pary, jeśli pobrano wyniki bieżącego sezonu.
- W repozytorium są skrypty starszej wersji, m.in. `backtest.py` i `odds_api.py`. Zakres aktywnej aplikacji obejmuje prognozy sportowe i statystyki. Pomiar jakości modelu wykonuj w narzędziach deweloperskich.

## Jak prowadzić zmiany

1. Przeczytaj `ROADMAP.md`, sprawdź stan gałęzi i prześledź kod od wejścia danych do widoku. W przeglądzie podaj konkretne problemy według wpływu na użytkownika.
2. W ramach zadania samodzielnie wybieraj małe, odwracalne poprawki i sprawdzaj je w działającym widoku. Zachowuj istniejące zmiany użytkownika. Przy publikacji potwierdź docelową gałąź i faktyczny wynik wysłania; stan wdrożenia w Streamlit sprawdzaj osobno.
3. Prognozę wyliczaj z danych dostępnych przed datą spotkania. Rozróżniaj brak pomiaru od zera. Sprawdź zespoły z małą próbą, dopasowanie nazw klubów, dostępność danych w poszczególnych ligach i sumę prawdopodobieństw.
4. Przy zmianie modelu porównaj go z dotychczasową wersją na tych samych meczach w kolejności chronologicznej. Przed zmianą wybierz miary, próbę i prosty model odniesienia. Raportuj trafność, kalibrację i pokrycie danych; rozkład prezentowanych wyników jest osobnym pomiarem.
5. Projektuj najpierw pod telefon. Prognoza wyniku powinna być odróżnialna od rzeczywistego wyniku, wykresy mieć czytelne etykiety, jednostki i kontrast, a historia własną przestrzeń. Używaj polskich nazw spójnych z aplikacją.
6. Przy zmianie kodu sprawdź odpowiednią ścieżkę w Streamlit lub `streamlit.testing.v1.AppTest`. Dla zmian w widoku meczu uwzględnij spotkanie zaplanowane, zakończone i ręczny wybór pary. Dla źródeł danych sprawdź też brak klucza API i niepełny CSV. Trzymaj klucze w sekretach Streamlit lub zmiennych środowiskowych; pomijaj je w logach, commitach i zrzutach.
7. Dopisz istotną zmianę do `CHANGELOG.md`. Zaktualizuj `ROADMAP.md`, jeśli zmienia się status lub priorytet prac.
