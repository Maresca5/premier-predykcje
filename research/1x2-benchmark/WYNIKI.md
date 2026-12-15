# Pierwszy test historyczny 1X2 — 15 grudnia 2026

Wspólna próba, wyłącznie wyniki z wcześniejszych dni dostępne dla każdego meczu. Niższe wartości log loss i Brier oznaczają lepsze prognozy. Dane: [archiwum Football-Data](https://www.football-data.co.uk/data.php); wariant rynku służy wyłącznie do porównania, nie do trenowania.

| Próba | Mecze | Log loss: wdrożony | Log loss: liga | Log loss: bez formy | Log loss: kandydat | Log loss: rynek |
|---|---:|---:|---:|---:|---:|---:|
| Osiem lig, 2025/26 | 2894 z 2916 | 1,07264 | 1,08141 | 1,06740 | **1,00285** | 0,98309 |
| Premier League, 2025/26–14.12.2026 | 525 | 1,0963 | 1,0858 | 1,0876 | **1,0254** | 1,0181 |

W ośmiu ligach Brier: 0,64220 (wdrożony) i 0,59932 (kandydat). W Premier League: 0,6630 i 0,6156. Kandydat miał niższy log loss niż wersja wdrożona i średnia ligowa w każdej z ośmiu lig. Porównanie dotyczy rekonstrukcji prognoz z kodu, nie odczytu zapisanych prognoz z bazy.

Podgrupa meczów Premier League z beniaminkami (145 spotkań): log loss 1,0528 → 0,9976, ale orientacyjny przedział różnicy po bootstrapie miesięcznym obejmuje zero. Kandydat nie korzysta z osobnego modelu drużyn awansujących ani z wyników z niższej ligi.

Wyniki uzasadniają dalsze porównanie bez zmiany aplikacji, nie wdrożenie w ciemno. Następny krok: zamrozić parametry i sprawdzić nowe mecze osobno, w tym kalibrację faworytów. Nie dostrajać do pojedynczego spotkania ani nie interpretować przewagi nad własnym modelem jako przewagi nad rynkiem.
