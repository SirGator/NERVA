# Welche lokalen Ereignisse sollten Plastizität auslösen?

Bei [lokaler Dekorrelation](local-decorrelation.md) scheiterte die
Rezeptorvariante nach seltenen Reizen auf allen 40 Graphen. In dieser
Studie trennen wir die Verteilung der Eingaben von der Verteilung
der Ereignisse, die zur lokalen Entwicklung beitragen. Es gibt
weiterhin keinen Zielreiz. Die Regel beeinflusst nur das Lernen.

## Annahme

Für einen unabhängigen binären Kanal mit Aktivitätswahrscheinlichkeit p
haben Einschalten und Ausschalten in einem Paar unabhängiger Beobachtungen
dieselbe Wahrscheinlichkeit p(1 − p). Wechseln zwei voneinander unabhängige
Kanäle gleichzeitig, hat jede der vier Richtungen dieselbe
Wahrscheinlichkeit p(1 − p)q(1 − q). Die aktuelle Beobachtung unter
dieser Bedingung ist ausgeglichen. Ihr Anteil kann sehr klein werden.
Bei gekoppelten Kanälen oder gemeinsam auftretenden Reizen folgt die
Aussage nicht. Die Regel ist als Studie an zwei lokalen Vergleichssignalen
gedacht. Sie auf sämtliche Neuronen eines großen Netzes anzuwenden wäre
unpraktisch.

## Vorab festgelegter Messplan

Jede Folge umfasst 4.096 unabhängige Reizpaare mit je zwei nacheinander
dargebotenen Ereignissen. Der laufende Graph verarbeitet alle 8.192
Ereignisse. Beim zweiten Ereignis jedes Paars kann der Empfänger eine
Beobachtung zu seiner Statistik hinzufügen. Die bisherigen beiden
Rezeptoraktivitäten sind bis dahin das einzige notwendige Vergleichsgedächtnis.
Die Fälle werden unabhängig pro Kanal mit (p, q) aus (0,25; 0,25),
(0,5; 0,5), (0,75; 0,75) und (0,25; 0,75) gezogen. Jede Bedingung
eines Starts verarbeitet dieselben Eingaben. Jeder vollständige Block
von 16 zugelassenen Ereignissen aktualisiert die Kontaktregel. Ein
unvollständiger Rest führt zu keiner Änderung. Wir übernehmen κ = 8,
η = 0,1 und alle anderen Parameter sowie die 484 Testpunkte unverändert.

| Bedingung | Aufnahme in die lokale Statistik |
|---|---|
| Alle | Jede Gelegenheit |
| Einer oder beide | Mindestens ein geändertes Signal |
| Beide | Beide Signale haben sich geändert |
| Zufall | Gleiche Gesamtzahl wie bei beiden, ohne Zurücklegen zufällig verteilt |

Für den Gegenversuch mit passender Anzahl wird nur im Versuchsprogramm
gezählt und gelost. Die Wechselregel selbst benötigt keine Kenntnis
der Gesamtzahl, Reizhäufigkeiten oder Fallbedeutungen. Primär zählen
Graphen mit 484/484 korrekten Fällen. Zusätzlich erfassen wir die
angenommenen Fälle, den Anteil an allen Gelegenheiten und die mittlere
Fallquote. Die unabhängige Einheit ist ein Start mit eigener
Initialisierung und Reizfolge. Für 15501 bis 15540 verlangen wir bei
beiden gleichgerichteten Verschiebungen mindestens 32 vollständige
Graphen sowie mindestens acht mehr als bei allen und zufälligen
Gelegenheiten. Der symmetrische Fall und die gegenläufige Verschiebung
sind Kontrollen. Zur Diagnose schalten wir die beiden Vorzeichen nach
dem Lernen mit beiden Wechseln getrennt aus. Es werden keine Einstellungen
an diesen Startwerten ausgewählt.
