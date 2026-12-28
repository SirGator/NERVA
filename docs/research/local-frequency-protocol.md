# Reicht häufigere lokale Anpassung bei gleichem Reizbudget?

Der [Versuch mit seltenen Reizen](local-scarcity.md) trennt die
Erkennung der Reizwechsel von der Ausbildung funktionaler Pfade.
Hier ändern wir zwei Zeitskalen der lokalen Regel. Alle Varianten
nutzen die selektive Änderung der Eingangskontakte mit einem
Bezugswert über die letzten abgeschlossenen 256 Beobachtungen.
Häufigkeiten, Eingangsstärken, 16.384 Reize je Durchgang,
16 mögliche neue Kontakte und Prüfbedingungen bleiben gleich.

* Bei **getrennten Paaren** vergleicht der Empfänger Beobachtung
  1 mit 2, 3 mit 4 und so weiter nach der Anfangsphase.
* Bei **fortlaufenden Paaren** vergleicht er jeweils die letzten
  beiden Beobachtungen, also auch 2 mit 3. Es bleibt genau eine
  vorige Beobachtung pro Kontakt und Vergleichskanal verfügbar.
  Eine Beobachtung kann zweimal beitragen. Die Messung des früheren
  Zustands bleibt auch bei zwischenzeitlicher Gewichtsänderung
  unverändert. Es erfolgt keine zweite Netzwerkberechnung.
* In beiden Fällen testen wir 1, 2, 4, 8 und 16 angenommene
  Paare pro Lernfenster. Je abgeschlossenem Fenster ist ein
  Wachstumsschritt möglich. Der bisherige Schätzer nutzt weiterhin
  genau das vorherige abgeschlossene Lernfenster. Kürzere Fenster
  können dadurch zugleich die Streuung der Schätzung erhöhen.

## Auswahl

Zehn neue Graphen 15791 bis 15800 dienen der Auswahl. Wir maximieren
zuerst die kleinste Zahl vollständiger Lösungen über die sieben
Verteilungen, dann deren Summe, dann die mittlere gleichgewichtete
Fallquote. Bei Gleichstand bevorzugen wir getrennte Paare und dann
das längere Fenster. Die Referenz aus getrennten Paaren und 16er-
Fenster ist in der Übersicht enthalten und steht als Vergleich fest.
Für die Bestätigung wählen wir unter den anderen neun Varianten.

## Bestätigung

40 weitere Graphen 15801 bis 15840. Neben der Auswahl und der Referenz
prüfen wir beide Paarbildungen sowohl bei der ausgewählten Länge
als auch bei 16 Paaren. Identische Bedingungen werden nur einmal
ausgeführt. Wir sperren die neuen erregenden und hemmenden Verbindungen
der Auswahl jeweils einzeln nach dem Lernen. In jeder Verteilung
verlangen wir wieder mindestens 30 vollständige Lösungen und
mindestens 25 mehr als nach jeder Sperre. Für die drei extremen
Verteilungen mit 1/16 oder 15/16 verlangen wir je mindestens 16 mehr
als bei der Referenz. Bei 8/16 und 8/16 dürfen höchstens vier
vollständige Lösungen gegenüber der Referenz verloren gehen.
Wir zählen die tatsächlichen Lernfenster, Kontakte und die Zahl
der falschen bzw. verpassten Wechsel. Gleiche Anzahl äußerer
Reize bedeutet hier unterschiedliche Kosten des Lernens.
