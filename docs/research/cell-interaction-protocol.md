# Welche Kombinationen kann eine vorhandene Zelle unterscheiden?

Der gemeinsame Prüfstand verwendet die vorhandenen Rechenfunktionen
`ContinuousParams::forward_state` und `Neuron::integrate_input_batch`.
Es gibt keine neuen Zelltypen, Änderungen der Netzparameter während
einer Folge oder Rückmeldungen über korrekte Antworten. Uns interessiert
zunächst die Darstellbarkeit. Die getrennte Untersuchung trainierter
Netze muss zeigen, ob solche Kombinationen tatsächlich erlernt und
genutzt werden.

## Gleicher Anfangszustand und vier Bedingungen

Wir verändern das Auftreten zweier erregender Reize A und B einzeln und
gemeinsam. Alle vier Bedingungen beginnen in Ruhe und dauern gleich lang.
Gemessen wird die Ausgabe im letzten Schritt. Bei gleichzeitigem Auftreten
erhält die Zelle den summierten Strom. Bei verzögertem Auftreten kommt A
im ersten Schritt, B nach 1, 2, 4, 8 oder 16 weiteren Schritten, dazwischen
liegt kein Reiz an. Auch bei fehlendem A oder B vergeht die volle Zeit.

* Die Wechselwirkung ist Δ = y₁₁ − y₁₀ − y₀₁ + y₀₀. Wir protokollieren
  beide Vorzeichen. Mindestens 0,05 in Ausgabeeinheiten gilt hier als
  deutliche Überadditivität bei zwei positiven Einzelwirkungen.
* Eine einzelne Antwort kann die Fälle „genau einer“ und „beide oder
  keiner“ mit Abstand trennen, wenn das Intervall der beiden Werte
  jeder Gruppe das andere nicht berührt. Wir prüfen beide Richtungen
  und verlangen eine gemeinsame Lücke von mindestens 0,05.
* Für die Robustheit variieren beide Reizstärken unabhängig mit Faktoren
  0,9, 1 und 1,1. Die Lücke muss zwischen den gesamten Wertebereichen
  aller neun Kombinationen bestehen. Es gibt keine nachträgliche
  Schwellenanpassung pro Eingabe.
* Bei simultaner Anregung vergleichen wir zwei Ströme mit einem
  einzelnen gleich großen Gesamtstrom. Eine unterschiedliche Antwort
  auf verschiedene Aufteilungen bei gleicher Summe würde über eine
  reine Funktion des Gesamtstroms hinausgehen. Dieses Kriterium ist
  unabhängig von der Größe von Δ.

## Parameter und Kontrollen

Als Grundstärken dienen 0,25, 0,5, 0,75, 1, 1,5 und 2. Die kontinuierlichen
Zellen nutzen Biaswerte −3, −2, −1, −0,5, 0, 0,5, 1, 2, 3. Bei verzögerten
Reizen variiert der rekurrente Faktor über 0, 0,3, 0,85 und 0,98.
Für einen gemeinsamen Schritt genügt der Referenzwert 0,3.

| Zelle | Zusätzliche Einstellungen |
|---|---|
| Identity | Lineare Kontrolle |
| Tanh | Zellfunktion der direkten Tokenreferenz |
| ReLU | Knick bei null |
| SiLU | Vorhandene glatte Aktivierung |
| Tanh mit öffnendem Update | Aktualisierungsanteil σ(4 I − 2) |
| Tanh mit schließendem Update | Aktualisierungsanteil σ(6 − 4 I) |
| Tanh mit langsamem Zustand | Retention 0,9, Eingang 0,5, Kopplung 1 |

Bei den Aktualisierungsanteilen ist I der aktuelle Gesamtstrom.
Die Spike-Zelle nutzt Ruhe und Reset 0, Schwelle 1, Membranzeit
20 ms und Refraktärdauer 5 ms. Die beiden Ströme treffen gemeinsam
oder im Abstand von 1, 5, 10, 20 und 50 ms ein. Ausgewertet wird ein
Spike am letzten Zeitpunkt. Die Schrittzahlen der kontinuierlichen
Zelle haben keine feste Umrechnung in Millisekunden. Wir berichten
die Ergebnisse der beiden Modelltypen getrennt.

Wir veröffentlichen alle vier nominalen Antworten, die Extremwerte
der Störungen, absolute Lücken und Δ. Die Anzahl positiver Fälle in
diesem gewählten Raster ist keine Häufigkeit in trainierten Netzen.
