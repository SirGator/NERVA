# Kann sich die Empfindlichkeit aus lokaler Übertragung einstellen?

Die [Amplitudenstudie](local-amplitude.md) setzt bereits beim
Rezeptor die Stärke vier voraus. Jetzt unterscheiden sich die
unbekannten Reizskalen der beiden Kanäle. Als Eingang dienen pro Kanal
eine feste Rezeptorzelle und eine zweite Zelle mit einer erregenden
Synapse von diesem Rezeptor. Diese Zelle übernimmt die bisherige Rolle
des kalibrierten Rezeptors. Alle Zellen benutzen dasselbe weiche
Routing F(x) = x / (1 + exp(x/2 − 2)). Die übrigen Synapsen sind bei
jeder Initialisierung vor der Entwicklung in allen Bedingungen gleich.

## Regel an einer bestehenden Synapse

Am Rezeptor wird die abgegebene Aktivität x gemessen, an der zweiten
Zelle ihre Aktivität u. Die bestehende Paarungsregel erhält als
Differenz die lokale Steigung F'(u) der Signalübertragung dieser
Zelle. Ein positiver Schritt erhöht die Abgabe bei zu kleiner
Aktivität, ein negativer senkt die überhöhte Aktivität. Für ein
Fenster ist die Aktualisierung

$$w' = \mathrm{clip}_{[0,32]}
\left(w+\frac{\langle xF'(u)\rangle}{\langle x^2\rangle+0,01}\right).$$

Kein Zielwert für die Aktivität geht hier ein. Der Arbeitspunkt ist
jedoch durch die globale Form der Übertragung festgelegt. Alle
inneren Verbindungen verwenden weiter die synaptische Nachbarschaft,
Ausgaberegulation und beidseitige Lernregel des Amplitudenversuchs.
Der lokale Vergleich erhält die Aktivitätszustände der ersten beiden
Rezeptoren (aktiv oder in Ruhe), keine Reizskalen.

## Versuch

40 neue Graphen 15631 bis 15670 mit den vier bisherigen Häufigkeiten.
Je Graph werden zwei feste unbekannte positive Reizskalen unabhängig
gleichverteilt von 0,4 bis unter 1,6 gezogen. Aktivierung bei nominellem
Reiz entspricht dieser jeweiligen Stärke, Ruhe bleibt null. Die
Skalen bleiben während Training und Prüfung konstant. Alle Bedingungen
sehen dieselben 8.192 Ereignispaare. Jedes Ereignis dauert vier
neuronale Schritte. Die erste Lernphase umfasst die ersten 256 Paare,
die zweite die übrigen 7.936. Bei jeder Variante analysieren wir
die Aktivität der beiden zweiten Zellen am Ende beider Phasen.

* delayed startet mit Gewicht eins und aktualisiert zunächst nur
  die beiden Eingangsgewichte nach je acht Paaren. Ab Paar 257
  bleiben sie fest und die innere Schaltung wächst.
* together hat dieselbe erste Phase, beginnt aber sofort mit dem
  inneren Wachstum und passt die Eingangssynapsen auch während
  der weiteren Entwicklung nach je acht Paaren an.
* fixed hat durchgehend Gewicht eins.
* nominal hat durchgehend die feste Kompensation 4 / F(1).
* calibrated kennt als Oberkontrolle jede Eingangsgröße d und
  erhält das feste Gewicht 4 / F(d).
* swapped vertauscht nach der ersten Phase die beiden lokal
  angepassten Gewichte im selben Graphen.

Bei fixed, nominal, calibrated und swapped beginnt das Wachstum
ebenfalls bei Paar 257. Die 32 ersten Anpassungen sind bei swapped
identisch zu delayed. Vor der Prüfung endet das gesamte Lernen.
Bei delayed und together sperren wir die gewachsenen erregenden bzw.
hemmenden Kontakte getrennt, ausgehend von demselben Graphen.
Der Test bleibt das Gitter der [Amplitudenstudie](local-amplitude-protocol.md)
mit 1.024 Fällen. Primär bewerten wir delayed. Das Kriterium verlangt
in jeder Verteilung mindestens 32 von 40 vollständigen Lösungen,
mindestens acht mehr als bei jeder der drei Kontrollen fixed, nominal
und swapped, höchstens vier weniger als bei calibrated und null bei
jeder der beiden Sperren. Für together gilt dasselbe Kriterium als
separate Prüfung. Die ungleiche Zahl der Lerngelegenheiten für die
inneren Kontakte bei together bleibt bei der Auslegung zu beachten.
