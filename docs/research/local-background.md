# Lokale Entwicklung bei schwankenden Signalen und positivem Hintergrund

Mit zwei anpassbaren Eingangskontakten und einem lokalen Mittelwert
pro Kanal lösen **33 bis 37 der 40 Graphen** sämtliche 3.072
Prüffälle. Beide Kanäle sind auch bei fehlendem Reiz aktiv.
Die bisherige Unterscheidung von null und positiver Aktivität
erkennt unter diesen Umständen keinen gemeinsamen Wechsel mehr.
Das [vorab festgelegte Kriterium](local-background-protocol.md)
ist bei allen vier untersuchten Häufigkeiten erfüllt.

## Wie sich die Kontakte bilden

Die beiden Eingangskontakte lernen über die
[relative Steigung](local-recovery.md) der empfangenden Zelle.
Jede dieser Zellen misst die eigene Abgabe relativ zum Mittelwert
ihres letzten abgeschlossenen Fensters von 64 Beobachtungen.
Wechseln beide bei zwei aufeinanderfolgenden Reizen die Seite
ihres jeweiligen Mittels, tragen beide Beobachtungen zur lokalen
Korrektur der Empfängerantwort bei. Die Antwortschätzung verwendet
die stetigen Abgaben. Es gibt keinen externen Zielreiz. Nach je
16 angenommenen Paaren kann höchstens ein neuer Kontakt zum
Empfänger entstehen. Die vorhandenen Kontakte passen ihre Gewichte
an. Die Kontrolle mit bekannten Anwesenheitsbits ist ausdrücklich
von den lokalen Verfahren getrennt.

Die Zahl in jeder Spalte zählt erfolgreiche Graphen bei der
angegebenen Aktivierungshäufigkeit pro Kanal. Alle Spalten verwenden
dieselben 40 Graphen 15711 bis 15750. Zum Bestehen müssen auf
dem ganzen Gitter bei Hintergrund 0, 4 und 8 % sowohl Einzelreize
als auch Ruhe und Doppelreize korrekt unterschieden werden.

| Lernbedingung | 25 / 25 % | 50 / 50 % | 75 / 75 % | 25 / 75 % |
|---|---:|---:|---:|---:|
| Lokaler Mittelwert der Zellabgabe | 33 | 36 | 37 | 36 |
| Derselbe Vergleich am Rohreiz | 32 | 35 | 9 | 17 |
| Binäre statt stetige Antwortschätzung | 32 | 37 | 37 | 35 |
| Tatsächliche Anwesenheit bekannt | 33 | 37 | 37 | 35 |
| Gegen null vergleichen | 0 | 0 | 0 | 0 |
| Alle Paare | 0 | 34 | 5 | 25 |
| Zufall mit gleicher Anzahl | 9 | 26 | 10 | 11 |
| Eingangskontakte fest bei eins | 0 | 0 | 0 | 0 |
| Frühere Steigungsregel | 7 | 35 | 37 | 18 |
| Lokaler Mittelwert, gewachsene E gesperrt | 0 | 0 | 0 | 0 |
| Lokaler Mittelwert, gewachsene I gesperrt | 0 | 0 | 0 | 0 |

Die mittleren Fallquoten der lokalen Regel betragen 97,04 %,
99,72 %, 99,33 % und 97,55 %. Jeder der vier Fälle zählt dabei
gleich. Bei 25 / 25 % bereiten vor allem Doppelreize Schwierigkeiten.
Bei 25 / 75 % gehen Treffer bei den Einzelreizen verloren.

## Welche Wechsel erkannt werden

Die Auswertung vergleicht nach dem ersten Mittelwertfenster
326.400 Beobachtungspaare pro Häufigkeit mit den nur dem
Versuchsaufbau bekannten Anwesenheitswechseln.

| Aktivierung | Tatsächliche gemeinsame Wechsel | Lokal zusätzlich | Lokal verpasst | Roh zusätzlich | Roh verpasst |
|---|---:|---:|---:|---:|---:|
| 25 / 25 % | 46.072 | 73 | 38 | 0 | 0 |
| 50 / 50 % | 81.777 | 0 | 0 | 7 | 10 |
| 75 / 75 % | 46.118 | 0 | 0 | 25.540 | 9.611 |
| 25 / 75 % | 46.105 | 59 | 21 | 12.396 | 5.020 |

Über beide Kanäle und alle Häufigkeiten gibt es 81.600 Paare
aus vorigem und folgendem 64er-Fenster. Für 35.637 dieser
Kanalvergleiche erfüllt die numerische Rekonstruktion die
[hinreichende Trennbedingung](https://github.com/SirGator/NERVA_Math/blob/9ec7776/docs/local-background.md).
In diesen Fenstern treten keine Zuordnungsfehler auf. Insgesamt
gibt es 148 Kanalvergleiche mit mindestens einem falsch erkannten
Zustand. In den übrigen Fällen kann der Vergleich auch außerhalb
der bewiesenen Schranke funktionieren. Die Rechnung in Lean gilt
für reelle Werte unter den angegebenen Annahmen.

## Reproduktion

~~~sh
python3 -B docs/research/local-circuit/run.py background /tmp/new-background
python3 -B docs/research/local-circuit/background.py /tmp/new-background
python3 -B docs/research/local-circuit/background.py
~~~

Die letzte Zeile prüft das [Archiv](local-circuit/background.tsv.xz).
Die Auswertung rekonstruiert aus den Zufallsfolgen die schwankenden
Reize, Eingangskontakte, Wechselzahlen und aus den entstandenen
Kontakten alle 5.406.720 geprüften Entscheidungen. Der
[native Versuch](../../examples/local_circuit/background.rs)
lief 231,14 s mit maximal 12.792 KiB Prozess-RSS.

Die Belegung der beiden lokalen Vergleichskanäle, der Paarabstand
und die Form der Übertragung sind festgelegt. Die E- und I-Partner
zum Empfänger und ihre Gewichte entwickeln sich im Graphen.
Der Befund betrifft diesen Zwei-Kanal-Versuch. Die selbstständige
Auswahl geeigneter Vergleichskanäle in einem größeren Netz ist offen.

[Seltene Reize und Lerngelegenheiten](local-scarcity.md) trennt die
Erkennung eines Wechsels vom Erfolg der entstandenen Schaltung.
