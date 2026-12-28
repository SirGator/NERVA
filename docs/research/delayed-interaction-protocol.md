# Wann lässt sich eine verzögerte Kombination trennen?

Der [Einzelzellversuch](cell-interaction.md) ließ die Aktualisierung
nur vom augenblicklichen Reiz abhängen. Wir prüfen zwei verbleibende
Möglichkeiten mit vorhandenen Mechanismen.

## Rückwirkung auf den Aktualisierungsanteil

Wir behalten tanh, die vier rekurrenten Faktoren, sechs Reizstärken,
neun Biaswerte und die fünf positiven Abstände des ersten Versuchs.
Das ergibt jeweils 1.080 Fälle. Für die beiden bisherigen Regeln
σ(4 I − 2) und σ(6 − 4 I) addieren wir im Argument den Term k h
mit k ∈ {0, ±2, ±4, ±8, ±16}. Der Fall null muss die bisherigen
Ausgaben wiedergeben. Alle Kombinationen und alle neun unabhängigen
Stärkevariationen werden ausgewertet. Für Erfolg ist weiterhin eine
gemeinsame Trennlücke von mindestens 0,05 erforderlich.

## Zusammenspiel zweier Pfade

Wir prüfen eine konkrete, bewusst gesetzte Verschaltung im
vorhandenen kontinuierlichen Graphen. Diese Konstruktion beantwortet
eine Frage der Darstellbarkeit. Sie wird keinem trainierten Modell
hinzugefügt. Das Testsignal ist die Antwort auf genau einen von
zwei erregenden Reizen mit unabhängiger Stärke zwischen 0,9 und 1,1.

Eine ReLU-Zelle empfängt beide Reize und trägt ihren Zustand mit dem
Faktor m fort. Bei Abstand d ist der Strom zur Messzeit x = mᵈ A + B.
Die zweite Schicht hat eine erregende Zelle mit Aktivität x und eine
hemmende Zelle mit Aktivität max(0, x − 0,65). Das Gewicht zur
Entscheidungszelle beträgt 1 bzw. 2. Die Entscheidung vergleicht ihre
ReLU-Aktivität mit einem zweiten Ausgang mit Bias 0,165. Die vier
weiteren Zellen haben keinen eigenen Übertrag des vorherigen Zustands.
Die Ausgabe erfolgt zwei physische Schritte nach dem zweiten Reiz.

Für alle mᵈ in [0,3, 1] erwarten wir mindestens 0,07 Abstand zwischen
den Klassen und mindestens 0,035 zur Schwelle. Wir prüfen dafür auch
eine analytische Schranke über das ganze Intervall. Wir verwenden die
ursprünglichen Abstände, ergänzen gleichzeitige Eingaben und testen
m ∈ {0, 0,3, 0,85, 0,98, 1}. Je Reiz werden 21 Stärken in Schritten
von 0,01 geprüft. Auf denselben Eingaben schalten wir die hemmende
Kante zum Entscheidungsausgang durch Gewicht null aus. Wir protokollieren
alle Fälle einschließlich derer außerhalb der vorhergesagten Grenze.
Ein einziges festes Netz je m muss alle Zeitabstände abdecken. Jedes
Reizpaar beginnt im Ruhezustand. Kein Reiz enthält eine Klassenkennung.
