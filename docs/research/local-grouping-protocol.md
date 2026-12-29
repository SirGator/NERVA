# Welche Folgen hat die Bündelung lokaler Reizwechsel?

Im [Vorgängervergleich](local-practice.md) fanden bei großem
Vergleichsbereich viele lokale Gewichtsänderungen auf sehr
einseitigen Fenstern statt. Die Zahl der Vergleiche und die
Änderungen pro Beobachtung stiegen gleichzeitig. Wir trennen die
Bündelung bei gleicher Paarfolge von der Stärke der Updates.

## Fünf Verläufe auf 16331 bis 16430

Je Graph und Verteilung sind die ersten 16 Änderungen an jeweils
16 Paaren mit bis zu vier Vorgängern gleich. Der Wechsel findet
nach der Beobachtung statt, bei der die letzte dieser Änderungen
erfolgte. Bereits gezählte Paare bleiben erhalten. Die fünf
Bedingungen gelten für die folgenden Änderungen.

| Kürzel | Vorgänger | Paare je Fenster | Rate |
|---|---:|---:|---:|
| kurz | 4 | 16 | 0,05 |
| lang | 16 | 16 | 0,05 |
| klein | 16 | 16 | 0,0125 |
| breit | 16 | 64 | 0,05 |
| mittel | 16 | 32 | 0,025 |

Bei klein, breit und mittel ist die nominelle Rate pro gezähltem
Paar gleich. Eine identische Gewichtsentwicklung folgt daraus
wegen der Schätzung im selben Fenster und der Zustandsabhängigkeit
der Antwort nicht. Wir prüfen, dass die vier langen Varianten
dieselben Paare aus denselben Reizen verwenden. Die 16 Partner
und die Rezeptoranpassung müssen für alle Varianten übereinstimmen.
Für breit prüfen wir die akute Sperre jeder neuen Polarität.

## Hauptvergleich

Wir messen auf den sieben Verteilungen aus dem Vorgängervergleich,
wie viele Verläufe alle 3.072 Entscheidungen bestehen. Maßgeblich
ist die gemeinsame Mittelung mit Teiler zwei. Zusätzlich berichten
wir den letzten Stand und die Wirkung bei den drei seltenen
Verteilungen. Der Mittelungszeitraum umfasst dabei je nach
Fensterbreite unterschiedlich viele Vergleiche.

* Eine Erholung durch Bündelung verlangt bei breit gegenüber lang
  mindestens 70 vollständige Lösungen mehr auf mindestens 45 der
  100 Graphen mit positivem Saldo.
* Für einen Beitrag über die Reduktion der nominellen Änderungsrate
  hinaus verlangen wir bei breit gegenüber klein mindestens 20
  zusätzliche Lösungen, mindestens 20 positive Graphen und eine
  positive Differenz auch vor der Mittelung.
* Für einen Fortschritt gegenüber kurz verlangen wir bei breit
  mindestens 15 zusätzliche Lösungen bei den drei seltenen
  Verteilungen zusammen, dort auf mindestens zwölf Graphen
  einen Vorteil und bei den übrigen vier Spalten insgesamt
  höchstens zwei verlorene Lösungen im Saldo.

Die Primärvergleiche betreffen die Gruppierung der Beobachtungen
und den Takt der Schätzung. Auch bei gleichem Ratenbudget kann
sich der Verlauf durch die Anzahl der Eingriffe verändern. Der
Anteil beider Wechselrichtungen dient nur der Diagnose.
