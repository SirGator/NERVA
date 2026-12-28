# Erholung einer lokal gebildeten Schaltung bei Reizwechsel

Die [Steigungsregel](local-sensitivity.md) passte zwei vorhandene
Eingangskontakte an zunächst unbekannte, konstante Reizstärken an.
Bei einem Sprung von schwach zu stark kann der Zellstrom weit rechts
vom Übertragungsmaximum liegen. Dort ist die Ableitung klein.
Wir prüfen, ob eine rein lokale Änderung am Eingang die vorhandenen
erregenden und hemmenden Pfade wieder nutzbar macht.

## Gleicher Anfangszustand

40 neue Graphen 15671 bis 15710. Jeweils dieselben vier Häufigkeiten
wie zuvor, 8.192 Beobachtungspaare mit gemeinsamer Entwicklung.
Die 64 gemischten Zellen, die vorhandene weiche Übertragung und
die beidseitige Regel für bis zu 16 Kontakte bleiben unverändert.

* In der Hauptprüfung haben die beiden Eingänge die Stärken 0,4 und
  1,6, vertauscht für ungerade Seeds. Nach der Ausbildung tauschen
  die beiden Stärken ihre Plätze. Nach 512 weiteren Paaren kehren
  beide zu den Anfangswerten zurück, wieder für 512 Paare.
* Ergänzend starten beide Kanäle wie bisher mit unabhängig gezogenen
  d im Bereich 0,4 bis 1,6. Der Wechsel führt pro Kanal zu 2 − d.
  Die Rückkehr folgt demselben Zeitplan wie in der Hauptprüfung.

Zustand und Gewichte werden einmal ausgebildet und anschließend
für die vier Bedingungen verzweigt. Die Prüfungen auf dem Gitter
von 1.024 Reizkombinationen laufen in eigenen Kopien. Die
Beobachtungspaare im fortlaufenden Netz bleiben davon unbeeinflusst.

## Nur die zwei Eingangskontakte dürfen sich weiter ändern

Bei aktiver Stärke d sei x = F(d), u = w x, a = σ(2 − u/2),
F(u) = u a und G(u) = 1 − u(1 − a)/2. Die bestehende
Paarungsregel aktualisiert je Kontakt nach je acht Paaren.
Sie multipliziert die empfangene Korrektur mit x und normiert
wie bisher durch das mittlere x² plus 0,01. Stille liefert x = 0.
Die Korrekturen der vier Varianten sind

| Variante | Korrektur pro Reiz |
|---|---|
| Unverändert | 0 |
| Bisherige Steigung | a G(u) |
| Vierfache Steigung | 4 a G(u) |
| Relativ | G(u)/2 |

Die letzte Regel ergibt sich aus der Steigung geteilt durch den
lokalen Übertragungsfaktor und halbiert. Wir werten sie direkt
ohne Division aus. Am Maximum ist a = 1/2. Beide Regeln haben
dort dieselbe lineare Näherung. Die tatsächliche neue Stärke
und die korrekte Antwort sind für alle Anpassungen unsichtbar.

## Vorab festgelegte Entscheidung

Wir prüfen nach 0, 8, 32, 64, 128, 256 und 512 Paaren jedes
Abschnitts. Primär zählt die vollständige Lösung aller 1.024
Kombinationen nach **128 Paaren** auf den starken Wechseln.
Für jede Häufigkeit und beide Richtungen verlangen wir bei der
relativen Regel mindestens 32 von 40 vollständigen Lösungen und
höchstens vier weniger als vor dem ersten Wechsel. Beim ersten
Wechsel muss sie je Häufigkeit mindestens acht mehr als die bisherige
Regel und acht mehr als die eingefrorene Variante erreichen. Wir
melden den Einfluss der vierfachen Lernrate sowie der unabhängigen
Kanalstärken separat.

Bei der relativen Regel müssen nach 128 Paaren in jedem Abschnitt
die getrennten Sperren der neu entstandenen E- und I-Kontakte alle
vollständigen Lösungen beseitigen. Die Verbindungen und Gewichte
dieser Pfade bleiben in den intakten Verläufen nach der Ausbildung
unverändert. Wir berichten alle Zeitpunkte, Abstände vom Maximum,
Ressourcen und negative Befunde. Die Prüfung umfasst keine neuen
Zellfunktionen und keine Änderung der Modelle Token und Sensory.
