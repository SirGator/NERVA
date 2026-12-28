# Erholung bei vertauschter Reizstärke

Bei einem Sprung der beiden aktiven Reizstärken von 0,4 auf 1,6 und
umgekehrt verlieren zunächst alle Graphen die vollständige Lösung.
Nach **128 Beobachtungspaaren** lösen mit der relativen Korrektur
dieselben 39 bis 40 von 40 Graphen wie vor dem Sprung alle 1.024
Reizkombinationen. Die ursprüngliche Regel und ihre vierfach schnelle
Variante erreichen zu diesem Zeitpunkt jeweils null. Beim späteren
Rückwechsel ergibt sich dasselbe Bild. Die schnellere Variante der
ursprünglichen Regel holt nach 256 Paaren auf.

Die [vorab festgelegten Anforderungen](local-recovery-protocol.md)
sind erfüllt. Nach dem Lernen der Schaltung passen sich nur die
zwei erregenden Eingangskontakte an. Alle bis zu 16 lokal gebildeten
E- und I-Kontakte zum Empfänger bleiben erhalten und unverändert.

## Was die Regel nutzt

Ein aktiver Rezeptor überträgt x an den Empfänger mit Aktivität
u = wx. Die vorhandene Übertragung lautet F(u) = u a mit
a = σ(2 − u/2). Die [bisherige Regel](local-sensitivity.md)
verwendet deren Ableitung a G mit G = 1 − u(1 − a)/2 als
Korrektursignal. Die neue Regel nimmt G/2. Das lässt sich mit
denselben lokalen Größen ohne Division auswerten. Bei großem u
bremst ein sehr kleines a die bisherige Anpassung.

Der [Lean-Beweis](https://github.com/SirGator/NERVA_Math/blob/e03b716/docs/local-recovery.md)
zeigt für beide Regeln dieselbe Steigung am Maximum. Für die
relative Korrektur ergibt sich zusätzlich eine Schranke für
die Erholung von beiden Seiten, solange die aktiven Reize im
jeweiligen Abschnitt konstant sind. Die Lage des Maximums folgt
aus der vorgegebenen Übertragung. Die Paarungsregel erhält
weder eine Zielantwort noch ein Signal über das Eintreten des
Wechsels.

## Vollständige Lösungen auf den Graphen 15671 bis 15710

Die Zahlen geben die Anzahl erfolgreicher Graphen im ersten
Abschnitt nach dem Tausch an. Jede Häufigkeit verwendet dieselben
40 Graphen. Die erste Zahl in jedem Paar ist die Erfolgszahl
der relativen Korrektur, die zweite gehört zur vierfachen
Steigungsregel. Bei 0, 8 und 32 Paaren lösen beide Verfahren
auf keinem Graphen sämtliche Fälle. Bei eingefrorenen Gewichten
und der bisherigen Steigung bleibt es bis 512 Paare bei null.

| Aktivierung | Vorher | 64 Paare | 128 Paare | 256 Paare | 512 Paare |
|---|---:|---:|---:|---:|---:|
| 25 / 25 % | 39 | 31 / 0 | 39 / 0 | 39 / 39 | 39 / 39 |
| 50 / 50 % | 40 | 38 / 0 | 40 / 0 | 40 / 40 | 40 / 40 |
| 75 / 75 % | 39 | 36 / 0 | 39 / 0 | 39 / 39 | 39 / 39 |
| 25 / 75 % | 40 | 31 / 0 | 40 / 0 | 40 / 40 | 40 / 40 |

Nach der Rückkehr zur alten Reizstärke lösen nach 64 Paaren
30, 38, 36 und 31 Graphen alle Fälle mit relativer Korrektur.
Nach 128 Paaren sind es wieder 39, 40, 39 und 40. Eingefrorene
Eingangskontakte funktionieren unmittelbar bei Rückkehr zum alten
Maßstab. Beide anderen lernenden Kontrollen erreichen nach dem
Rückwechsel dieselben Anzahlen wie nach dem Hinwechsel.

Nach 128 Paaren liegt auf den starken Wechseln der größte
beobachtete Abstand der aktiven Zelle vom Maximum bei vier unter
0,285 mit relativer Korrektur. Mit der bisherigen Regel erreicht
er 9,819, mit vierfacher Lernrate 7,218. Eine getrennte Sperre
der neu entstandenen E- oder I-Kontakte beseitigt bei der
relativen Regel jeweils alle vollständigen Lösungen.

## Kleinere und ungleiche Wechsel

Die zweite Prüfung spiegelt zwei unabhängig gezogene Anfangsstärken
d am Wert eins. Die relative Regel erreicht nach 128 Paaren
wieder dieselben Lösungen wie vor dem Wechsel, 39, 40, 39 und 40.
Bei der ursprünglichen Regel sind es 31, 32, 32 und 32, bei
vierfacher Lernrate 37, 39, 38 und 38. Nach nur acht Paaren
liegt hier die vierfache Lernrate vorn, mit 20 bis 22 vollständigen
Lösungen gegenüber vier bis fünf bei der relativen Korrektur.
Ein allgemeiner Geschwindigkeitsvorteil folgt daraus nicht.

## Reproduktion und Reichweite

~~~sh
python3 -B docs/research/local-circuit/run.py recovery /tmp/new-recovery
python3 -B docs/research/local-circuit/recovery.py /tmp/new-recovery
python3 -B docs/research/local-circuit/recovery.py
~~~

Die letzte Zeile prüft das [Archiv](local-circuit/recovery.tsv.xz).
Der [native Versuch](../../examples/local_circuit/recovery.rs)
verzweigt den laufenden Graphen für jede Bedingung, Prüfung und
Sperre. Die unabhängige Auswertung rekonstruiert die aktiven
Reize aus der Zufallsfolge, die beiden Eingangskontakte aus
den Fenstern und alle 19.988.480 Einzelentscheidungen aus den
aufgezeichneten Kontaktlisten. Laufzeit 216,77 s, maximale
Prozess-RSS 12.904 KiB.

Die Reizstärken streuen im Prüfgitter um bis zu 30 %. Beim
Nachlernen ist die aktive Reizstärke pro Abschnitt konstant,
Ruhe ist exakt null. Damit bleibt offen, wie stark schwankende
Sensoren, Hintergrundsignale und Rückkopplung die Anpassung
beeinflussen.

[Schwankende Reize und positive Hintergrundwerte](local-background.md)
prüfen die Entwicklung bei wechselnder Stärke innerhalb des Fensters.
