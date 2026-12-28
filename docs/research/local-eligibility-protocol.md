# Wie lange sollte eine vorangegangene Aktivität lernwirksam bleiben?

Im [Versuch zur Häufigkeit](local-frequency.md) erhöhte die Auswertung
jedes Übergangs die Zahl der Wachstumsgelegenheiten. Seltene gemeinsame
Wechsel begrenzen die Leistung weiterhin. Wir prüfen, ob schon ein
etwas längerer zeitlicher Vergleich hilft.

## Lokale Regel

Die gleichen zwei Rezeptorsignale und die gleiche stetige
Aktivitätsschätzung bleiben erhalten. Während der Ausbildung trägt
jede mögliche Synapse für eine feste Zahl $h$ zurückliegender
Beobachtungen ihre eigene Aktivität im Lernzustand. Beim Empfänger
bleiben die dazugehörigen Vergleichssignale und Reaktionen erhalten.
Nach jeder neuen Beobachtung kann höchstens **ein** Paar entstehen.
Es zählt die jüngste vorangegangene Beobachtung, bei der beide
Vergleichszellen auf der jeweils anderen Seite ihres lokalen
Bezugswertes lagen. Wir wiederholen keinen Netzwerkschritt.
Der Vergleich findet nur während der Entwicklung der Kontakte statt.
Bei der Prüfung bestehen keine Zeitfenster für diesen Vergleich.

Bei $h=1$ ergibt sich der bisherige fortlaufende Vergleich. Längere
Fristen erlauben, dass dieselbe seltene Beobachtung mehrfach als
frühere Seite eines Paars zur Korrektur beiträgt. Bei einem aktuellen
binären Zustand mit Wahrscheinlichkeit $p$ für den Gegenfall ist
die Chance eines Treffers unter unabhängigen Ereignissen
$1-(1-p)^h$. Die Treffer können untereinander abhängig sein.
Der Vergleich kann auch die Häufigkeit von Einzel- gegenüber
Doppelreizen in den zugelassenen Paaren verändern.

## Auswahl

Zehn neue Graphen 15841 bis 15850. Fristen 1, 2, 3, 4, 6, 8, 12
und 16 Beobachtungen, jeweils mit acht oder 16 Paaren pro
Anpassung. Die übrigen Bedingungen einschließlich 16.384 Eingaben,
Anfangsphase und sieben Verteilungen bleiben unverändert.
Unter den Varianten mit $h>1$ wählen wir zuerst nach der kleinsten
Zahl vollständiger Lösungen, dann der Summe vollständiger Lösungen,
der mittleren gleichgewichteten Fallquote, dann kürzerer Frist und
danach größerem Anpassungsfenster.

## Unabhängige Prüfung und Eingriffe

40 neue Graphen 15851 bis 15890 mit der gewählten Variante,
der Frist eins bei beiden Anpassungsfenstern und der gewählten
Frist beim jeweils anderen Anpassungsfenster. Bei der Auswahl
prüfen wir außerdem getrennt die folgenden Eingriffe.

* Jede Beobachtung darf höchstens einmal, auf welcher Seite
  des Paars auch immer, verwendet werden.
* Nach jeder Gewichtsänderung am Empfänger werden die früheren
  Vergleichsbeobachtungen verworfen.
* Wir sperren die neu entstandenen erregenden und hemmenden
  Kontakte jeweils separat nach der Ausbildung.

Wir prüfen auf jeder Verteilung mindestens 30 vollständige
Lösungen von 40 und mindestens 25 mehr als nach jeder der
beiden Sperren. Bei jeder der drei extremen Verteilungen
verlangen wir mindestens acht mehr als bei Frist eins mit
acht Paaren. In den übrigen vier dürfen es jeweils höchstens
vier weniger sein. Alle Kosten der Vergleiche und zusätzlichen
Gewichtsänderungen fallen in der Lernphase an. Wir erfassen
Laufzeit, Speicherbedarf, Paarzahlen, Abstände und den Anteil
der Paare zwischen zwei Einzelreizen. Anwesenheitsbits dienen
außerhalb der Reizerzeugung ausschließlich der Auswertung.
