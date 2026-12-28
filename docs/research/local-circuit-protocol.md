# Wann bilden sich erregende und hemmende Pfade?

Der [vorige Versuch](cell-interaction.md) enthält eine absichtlich gebaute
Schaltung. Hier starten alle zu lernenden Kontakte zum Empfänger **leer**.
Eine feste Reizantwort des Empfängers während des Trainings gibt nur
das Zielverhalten vor. Weder die Wahl seiner Quellen noch deren Stärke
oder Vorzeichen folgen aus einem Verdrahtungsplan für die Aufgabe.

## Erste Prüfung

Zwei gleichzeitig anregbare Rezeptoren stimulieren 64 gewöhnliche
ReLU-Zellen. Pro Zelle ziehen wir die zwei festen erregenden Gewichte
unabhängig in [0,6; 1,4] und eine Schwelle in [0; 2]. Von den 64 Zellen
sind 32 erregend und 32 hemmend, unabhängig zufällig auf die Schwellen
verteilt. Alle sind gleich nah am Empfänger. Dieser startet mit Schwelle
null. Kein Rückweg, kein Zeitgedächtnis der Zellen. Die Reizfolge
00, 10, 01, 11 hat in jedem Durchgang die Amplitude eins. Der Empfänger
soll bei genau einem Reiz aktiv sein.

Zuerst prüfen wir die vorhandene lokale Bildung durch positive
Kovarianz (`ActivityFormation`). Am dritten Schritt wird die isolierte
Empfängerzelle durch den zugeordneten Reiz 0, 1, 1, 0 erregt. Ein
Beobachtungsfenster enthält die vier Übergänge von den Zwischenzellen
zum Empfänger. Wir prüfen die gemessene Kovarianz am Laufzeitgraphen
gegen [die Rechnung in Lean](https://github.com/SirGator/NERVA_Math/blob/7527f44/src/NERVA/Development/LocalCircuit.lean)
mit Toleranz 0,000001. Bei derselben positiven Zulassungsschwelle
prüfen wir auch Korrelation und gewichtete Kovarianz. Der Befund gilt
für diesen ausgeglichenen Reizsatz und die beschriebene Zellklasse.

## Lokale Alternative und Kontrollen

Im weiteren Versuch bleibt Schritt drei frei. Erst in Schritt vier
erhält der Empfänger den zugeordneten Reiz. Zwischenzellen und Rezeptoren
sind dann still. Das Antwortpaar besteht aus der gemessenen freien und der
später gemessenen angeregten Aktivität desselben Empfängers. Diese zeitliche
Zuordnung ist eine Lernhilfe. Freie Selbstorganisation ohne Zielreiz
wird gesondert beurteilt.

Jeder mögliche Kontakt misst im Durchgang die mittlere vorzeichenrichtige
Koinzidenz g = Mittel[p x (angeregt − frei)] und Leistung q = Mittel[x²]
mit p = ±1 aus der Polarität der Quelle und x als ihrer Aktivität bei
Ankunft des Signals. Je Durchgang bildet sich höchstens ein neuer
Kontakt mit dem höchsten positiven g / √(q + 0,01) über 0,000001.
Bei Gleichstand entscheidet die kleinere Quell-ID. Maximal 16 Kontakte,
auch Nullgewichte belegen Platz. Alle zugelassenen Beträge einschließlich
des neuen Kontakts werden synchron um η g / (q + 0,01) verändert
und auf [0; 4] begrenzt. Keine Änderung der Polarität.

| Kontrolle | Unterschied |
|---|---|
| Koinzidenz | Der freie Term entfällt. |
| Ohne Zielreiz | Der Empfänger bekommt in Schritt vier keinen Reiz. |
| Unabhängig | In jedem Durchgang wechseln die vier Zuordnungen zyklisch um einen Platz. |
| Gleichbleibender Antrieb | Jeder der vier Fälle löst denselben zweiten Reiz 0,5 aus. |
| Zufällige Kontakte | Dieselbe Zahl und Folge der Polaritäten wie beim lokalen Wachstum, zufällige Quellen dieser Polarität, identische Gewichtsregel. |
| Feste Kontakte | Von Beginn an dieselben zufälligen Kontakte wie in der vorigen Kontrolle, Startgewicht null, identische Gewichtsregel. |

Wir messen die Wirkung der gebildeten Pfade im eingefrorenen Graphen
ohne Zielreiz. Ausgehend von derselben Lösung schalten wir getrennt
nur erregende und nur hemmende Kontakte zum Empfänger aus. Anschließend
wird die unveränderte Schaltung erneut gemessen. Keine Anpassung der
Entscheidungsschwelle 0,5. Gleichstände zählen als Fehler.

## Entscheidung vor Sichtung der Ergebnisse

Zunächst Startwerte 15301 bis 15310, η in {0,02; 0,05; 0,1} und
{32, 128, 512} Durchgänge. Wir testen alle 484 unterschiedlichen
Reizpaare mit je Kanal aus {0} und dem Gitter 0,90 bis 1,10 in
Schritten von 0,01. Nur die Amplitude eins kam im Training vor.
Primär zählt ein Graph mit **allen 484 richtigen Entscheidungen**.
Zusätzlich berichten wir Einzelreiztreffer, Ruhe, Doppelreize, das Mittel
der vier Fallquoten und den kleinsten Abstand zur Entscheidungsschwelle.
Ein Graph ist die unabhängige Einheit.

Auswahl nach Anzahl vollständiger Graphen, dann Median der kleinsten
Abstände, dann kürzeres Training, dann kleinere Lernrate. Ab acht von
zehn vollständigen Graphen prüfen wir die gewählte Variante auf den
unbenutzten Startwerten 15311 bis 15350. Als Funktionsnachweis der
lokalen Paarung verlangen wir dort mindestens 32 von 40 vollständige
Graphen, Ausfall aller vollständigen Lösungen bei jedem der beiden
Eingriffe und höchstens vier vollständige Lösungen ohne informative
Paarung. Für einen **zusätzlichen Vorteil der Quellenauswahl** verlangen
wir mindestens acht vollständige Graphen Vorsprung gegenüber beiden
Zufallskontrollen. Die Kriterien sind voneinander unabhängig. Erst
anschließend folgen Versuche mit anderen Zeiten, Reizen oder Modellen.
