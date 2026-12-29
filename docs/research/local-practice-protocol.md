# Brauchen die entstandenen Schaltungen mehr lokale Vergleiche?

Nach [kurzer Konsolidierung](local-consolidation.md) blieben
nur bei seltenen Wechseln Fehler übrig. In jedem der 700 Verläufe
waren alle Kontakte nach 16 Aktualisierungen gebildet. Hier
ändern wir erst die danach zugelassenen Vorgänger. Die 16.384
Reize, die lokale Regel, die Messung der Rezeptoren, der Empfänger
und die mittlere Stärke bei Ende der Entwicklung bleiben nach
demselben Verfahren festgelegt.

## Vier unabhängige Wiederholungen derselben Vorgeschichte

Auf den 100 neuen Graphen 16231 bis 16330 mit sieben Verteilungen
gelten zunächst vier mögliche Vorgänger, das Verfahren der
[laufenden Summen](local-statistics.md) und 16 akzeptierte
Reizpaare pro Aktualisierung. Nach dem Beobachtungsschritt mit
der 16. Aktualisierung ändern wir den Bereich. Die vier letzten
Beobachtungen und die schon gezählten Paare bleiben erhalten.

* **4** behält den bisherigen Bereich.
* **8** und **16** verlängern ihn auf acht bzw. sechzehn
  Beobachtungen. Bei jedem gleichzeitigen Wechsel beider Kanäle
  zählt jeder passende Vorgänger, vom jüngsten zum ältesten.
* **Wiederholung** zählt genau so viele Paare wie 16 und
  verwendet dafür immer den jüngsten passenden Vorgänger.
  Hier fallen Aktualisierungen zu denselben Zeitpunkten an.

Pro Beobachtung gibt es höchstens 16 Paare. Wir halten für alle
Varianten den aktiven Endstand und das gemeinsame gleitende
Mittel mit Teiler zwei fest. Maßgeblich ist dieses Mittel.
Bei 16 prüfen wir zusätzlich die akute Sperre der erregenden
oder hemmenden Kontakte. Alle 16 Partner samt Reihenfolge und
Geburtszeit müssen in allen vier Varianten übereinstimmen.
Falls sich weniger Kontakte bilden, dokumentieren wir die
Abweichung und lassen den Vergleich nicht als isoliert gelten.

## Entscheidung

Hauptvergleich ist 16 gegen 4. Gefordert sind mindestens 15
zusätzliche vollständig gelöste Verläufe in den letzten drei
Verteilungen zusammen, ein positiver Saldo in jeder dieser
drei Spalten und auf mindestens zwölf Graphen in diesen drei
Verteilungen. Die ersten vier Spalten dürfen insgesamt höchstens
zwei Lösungen einbüßen. Als absolute Zielmarke gelten mindestens
98 von 100 je Verteilung. Ein Durchgang erfordert alle 3.072
Entscheidungen. Die sieben Durchgänge je Graph werden jeweils
neu trainiert. Wir zählen auch Graphen, bei denen alle gelingen.

Für einen zusätzlichen Vorteil verschiedener älterer Messwerte
gegenüber der Wiederholung verlangen wir mindestens zehn
Lösungen mehr bei den drei seltenen Bedingungen und denselben
Vorteil auf mindestens acht Graphen. Ein kleinerer Abstand
belegt keine Gleichwertigkeit. Wir berichten die Zahl der
durchgeführten Aktualisierungen, das Abschneiden mit acht
Vorgängern und die Ergebnisse vor der Mittelung. Mehr Vergleiche
bei derselben Eingabemenge beanspruchen zusätzliche Rechenzeit
und Beobachtungsspeicher während der Entwicklung.
