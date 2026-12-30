/goal Untersuche in NERVA, ob die innere Verschaltung einer Region ihre Spezialisierung und die Stabilität gelernter Zusammenhänge beeinflusst und unter welchen Bedingungen sich eine wirksame Struktur durch lokale Erfahrung selbst entwickelt.

## Leitfrage

Gib zwei Netzen dieselben Sinneseindrücke, dieselben Lernmöglichkeiten
und dieselben Anschlüsse an die Umwelt. Verändere nur die Schaltung
innerhalb einer Region. **Welche Fähigkeit lässt sich dadurch leichter
erwerben, genauer übertragen oder länger erhalten?** Beginne danach mit
einer einheitlichen Verteilung. Prüfe, welche der zuvor wirksamen
Eigenschaften auch ohne vorgegebene innere Gliederung entstehen.

Dieser Auftrag ergänzt das [Programm zu Hemisphären und
Regulationsregionen](architecture-research-goal.md) und die
[Untersuchung von Regelverständnis und Wiedererlernen](understanding-recovery-goal.md).
Er behandelt Gewebe als eigene experimentelle Ebene. Biologische Namen
bezeichnen hier Anregungen für künstliche Graphen. Ein günstiges Ergebnis
in NERVA wäre keine Aussage über die Fähigkeiten einer Tierart.

### Sechs Ebenen der Beschreibung

| Ebene | Was beschreibt sie? | Was wird bei der ersten Gewebeprüfung festgehalten? |
|---|---|---|
| Gesamtnetz | Welche Wege hat das System von der Wahrnehmung bis zur Handlung und zurück? | Umwelt, Sensor, Aktor, Zeitbudget, zugängliche Information |
| Hemisphären | Wie stark können Teilpopulationen unabhängig arbeiten? | Zahl, Größen, Brücken, gemeinsame Rückwege |
| Regionen | Wo liegen die Außengrenzen eines erprobten Bereichs? | Zellen, alle ein- und austretenden Kontakte samt Endpunkten |
| Gewebe | Welche lokalen Wege und Schleifen verbinden diese Zellen? | Gesamtbudget, Gradbedingungen und Ansprüche an Erreichbarkeit. Die innere Anordnung wird variiert. |
| Neuronen | Wie entwickelt sich der Zustand einer einzelnen Zelle? | Initialzustand, Polarität, Schwelle, Zeitkonstanten, Refraktärzeit |
| Synapsen | Wie wird eine einzelne Wirkung übertragen und verändert? | Verteilung der Startgewichte, Verzögerungen und Lernparameter sowie Zahl der verfügbaren Kontakte |

Ein Gewebebereich kann in mehreren Hemisphären vorkommen. Eine
Hemisphäre kann mehrere Regionen enthalten. Gemeinsame Regionen und
Rückleitungen müssen im Graphen ausdrücklich sichtbar sein. Ein
Zellname, eine Farbe oder eine Koordinate, die keine Rechnung beeinflusst,
ist nur eine Beschriftung. Ändert sich nach bloßem Umbenennen die
Antwort, muss zuerst der Prüfstand untersucht werden.

## 1. Was bisherige Versuche schon eingrenzen

- Bei der [lokalen Umbelegung in Sensory][development] erzielten
  38 Tauschpaare einen Gewinn von 203 im verwendeten lokalen Zeitmaß.
  Bei neuen Ansichten blieben sowohl die umgebaute als auch die feste
  Variante bei 22 von 32 zeitlichen Zuordnungen. Deshalb muss jede
  Regel an **anderen Beobachtungen als ihren Auswahlkriterien**
  gemessen werden.
- Im [räumlichen Entwicklungsversuch][morphogenesis] beeinflusste
  der Ressourcenzugang die Lage neuer Kontakte. Bei motorisch
  angestoßenen Bildantworten hing der gemessene Erhalt stark vom
  Zeitfenster ab. Verfolge deshalb frühe und späte Antworten und
  vergleiche ein vorab bestimmtes Fenster mit dem Gesamtverlauf.
- Bei der [Suche nach funktionalen Gruppen][regionalization] waren
  Eingangsverteilung und ein direkter Sensorweg plausible Erklärungen
  für scheinbare Spezialisierung. Vergleiche jeden Fund mit einer
  Suche auf dem ursprünglichen Graphen und einem passenden Zufallsgraphen.
- Im [Token-Vorversuch][paths] erreichte ein künstlicher Impuls bei
  16 Gruppen ohne direkte Brücken über gemeinsame Ausgänge 238 von
  240 gerichteten Gruppenpaaren nach zwei Takten. Die Rückkontakte
  zu sperren beseitigte die beobachtete Übertragung. Die Messung
  stammt aus nur einem untrainierten Ausgangsnetz. Wiederhole die
  Wegprüfung im jeweiligen Sensory-Graphen.

Nutze bestehende NERVA-Zellen, trainierbare neuronale Verbindungen
und lokale Verfahren. Die adaptive API bleibt vollständig außen vor.
Führe keine neue Zellfunktion ein. Ein Beobachter darf zählen,
protokollieren und eine vorab definierte Störung setzen. Er darf
keine Aufgabe einer Region zuweisen, eine Handlung auswählen, ein
verborgenes Ziel einspeisen oder nach einer Probe den besten der
beobachteten Wege für das Netz öffnen. Veröffentliche den Signalfluss
einschließlich der Stellen, an denen die Umwelt auf eine Handlung reagiert.

## 2. Die erste Gegenprobe mit festem Rand

Wähle die Zellmenge R vor dem ersten Lernschritt. Teile die Kontakte
des vollständigen Graphen eindeutig in vier Klassen auf.

| Klasse | Bedingung für Quelle und Ziel | Kontrolle |
|---|---|---|
| Eintritt | außerhalb → R | Quelle, Ziel und Kontaktparameter identisch |
| Austritt | R → außerhalb | Quelle, Ziel und Kontaktparameter identisch |
| Umgebung | außerhalb → außerhalb | vollständig identisch |
| Innen | R → R | nur hier werden Kontakte neu angeordnet |

Im ersten Vergleich bedeutet *identisch* beim Start auch gleiche
Kontaktkennungen, Gewichte, Leitungslaufzeiten, Plastizität und
Zellparameter. Prüfe den tatsächlichen Graphen nach der Konstruktion.
In einer Reihe mit freiem Lernen dürfen gleiche Startkontakte später
unterschiedliche Gewichte annehmen. Das kann Teil der Wirkung sein.
Unterscheide diese Reihe von der strengeren, in der nur innere
Kontakte lernen. Kontrolliere jeweils, ob und wo sich Gewichte
tatsächlich verändert haben.

Halte in R pro Zelle den Ein- und Ausgangsgrad fest. Wenn möglich,
bewahre die Zahl hemmender Quellen pro Ziel, die Zuordnung von
Anfangsstärken zu Zielen, die Verzögerungsklassen und die
Verteilung der räumlichen Dämpfung. Eine Konstruktion über Tausche
kann dazu zwei gleichartige Eingänge u → v und x → y durch
x → v und u → y ersetzen. Verwerfe Selbstkanten, Doppelkontakte
und Verletzungen der vorab gesetzten Grenzen. Protokolliere
Kollisionen, mögliche Alternativen, gemischte Kontakte, Anteil
unveränderter Kanten und unerreichbare Zellen.

Führe zusätzlich einen Vergleich mit vertauschten Anschlüssen auf
einer **eigenen** Reihe aus. Permutiere dabei Eingänge und Ausgänge
gepaart in allen Armen. Ein Vorteil, der nur bei einer Ausrichtung
auf den Sensor entsteht, ist eine Wechselwirkung mit dem Anschluss.
Dafür ist eine andere Anwendung plausibel als für einen Vorteil bei
vielen zufälligen Ausrichtungen.

### Ein baubarer Maßstab

Als kleine, separat prüfbare Geometrie dienen sechs gleich große
Felder mit je 20 Zellen. Eine Zahl Mᵢⱼ gibt für jedes Ziel in Feld i
die Zahl seiner Quellen aus Feld j an. Bei zwölf Eingängen und zwölf
Ausgängen je Zelle müssen alle Zeilen **und** Spalten die Summe zwölf
haben. Die Diagonale darf höchstens 19, jeder andere Eintrag höchstens
20 betragen. Nummeriere die Zellen in jedem Feld nach einer unabhängigen
Permutation. Für jedes Feldpaar wähle so viele verschiedene zyklische
Verschiebungen wie gefordert. Lasse auf der Diagonalen die Verschiebung
null weg. Jede Verschiebung liefert eine bijektive Zuordnung. So
entstehen genau 1.440 innere Kontakte mit beiden geforderten Graden.

Die [in Lean geprüfte Richtungsbilanz][balance] hat eine Konsequenz
für die Versuchsplanung. Sind der innere Ein- und Ausgangsgrad jeder
Zelle gleich, besitzt jeder innere Kontakt einen gerichteten Rückweg.
Er kann durch alle übrigen Zellen der Region führen. Prüfe
seine Länge, Zeit und tatsächliche Wirksamkeit. Eine strikt einseitige
Kette verbundener Schichten erfordert einen gesonderten Vergleich mit
veränderter Gradverteilung.

| Beispiel | Quellen je Ziel | Welche Frage ist damit erreichbar? |
|---|---|---|
| Verteilt | Zwei aus jedem der sechs Felder | Wirkung räumlicher Trennung bei breitem Austausch |
| Sechs Schichten | Vier aus jedem unmittelbar benachbarten Feld, Rest im eigenen | Kurze lokale Rückkopplung, längere Wege zwischen den Enden |
| Zellgruppen | Neun aus dem eigenen Feld, drei aus dem vorigen im Ring | Starke Binnenkopplung bei gleichem Gesamtaufwand |
| Drei Stufen | Fasse je zwei Felder zusammen. Je vier Quellen lokal und acht aus der vorigen Stufe im Dreierzyklus, gleichmäßig auf beide Felder verteilt. | Regelmäßige Folge mit Rückweg und kürzerem Zyklus |

Diese Beispiele sichern das Kontaktbudget. Sie garantieren weder
Gleichheit der Verzögerungen und Polaritätsmuster noch die Erreichbarkeit
jedes Zieles. Erzeuge für jede Variante auch gradgleiche zufällige
Gegenstücke. Vergleiche sie mit mindestens einer anderen Realisierung
der gleichen Feldmatrix. Treten Unterschiede nur in der zyklisch
gebauten Variante auf, untersuche die dadurch erzeugte Regelmäßigkeit.

## 3. Welche Bauformen es zu unterscheiden gilt

Probiere jede Struktur als veränderbare Eigenschaft aus. Wähle die
nächste Prüfung anhand einer vorab begründeten Unsicherheit über den
Mechanismus. Ein Name einer Tiergruppe ist keine Bedingung im Programm.

| Organisationsidee | Veränderung im Graphen | Was könnte sie leisten? | Schärfste einfache Alternative |
|---|---|---|---|
| Schichtung, etwa wie im Cortex | Drei oder sechs Felder in einer Reihe, laterale Wege und Rückprojektionen | Getrennte frühe und späte Antworten, Korrektur einer Reihenfolge | Gleiche Leitungslängen ohne bevorzugte Richtung, spiegelverkehrte Reihenfolge |
| Dichte Gruppen, inspiriert von Vogelgehirnen | Mehr lokale Kontakte, begrenzte Verknüpfungen zu anderen Gruppen | Erhalt früherer Bindungen bei lokalem Neulernen | Gleiche Gradfolge mit verteilten Übergängen, gleiche Zahl tatsächlich aktiver Zellen |
| Lappen mit gemeinsamer Mitte, inspiriert von Oktopussen | Mehrere Randgruppen erreichen ein gemeinsames inneres Verbindungsgebiet | Verschiedene Wege können Hinweise am gleichen Ort zusammenführen | Gleiche Konzentration der Grade auf verstreute Zellen, Anschlussreihenfolge vertauscht |
| Auffächerung und Zusammenführung, inspiriert von Pilzkörpern | Kleine Eingangspopulation projiziert auf viele Zwischenzellen, danach Konvergenz | Seltene, besser unterscheidbare Kombinationen bei überlappenden Reizen | Gleicher Grad je Zelle, aber gemischte Zwischenwege, gleiche Aktivität und gleicher Engpass |
| Regelmäßige dreistufige Schleife, inspiriert vom Kleinhirn | Wiederholte gleichartige Pfade mit einem Rückweg | Zeitlich passende Änderung kurz vor einer Handlungsfolge | Gleiche Verzögerungsverteilung mit vertauschten Pfaden, Sperre vor und nach dem kritischen Zeitpunkt |
| Rückgekoppelte Teilfelder, inspiriert vom Hippocampus | Asymmetrische Kette mit rekurrentem Teilfeld und Rückprojektion | Ergänzung eines unvollständigen Kontextes | Gleiche Zahl an Schleifen an anderer Stelle, isolierte Hinweise, widersprüchlicher Kontext |
| Mehrere Kerne mit Schleifen | Kurze Wege innerhalb kleiner Kerne sowie konkurrierende und gemeinsame Rückwege | Selektive Weiterleitung, Unterdrückung einer Alternative oder Stabilisierung von Aktivität | Gleiche Anzahl hemmender Kontakte mit anderer räumlicher Verteilung, Kontrolle der Gesamtaktivität |

Trenne beim Lappenmodell zwei Darstellungen. Kann der Graph nur
Zellpositionen und direkte Kanten abbilden, prüfe zuerst die Lage der
Zellen und die räumlich abhängigen Wirkungen. Eine gemeinsame Zone,
in der sich gezeichnete Kanten kreuzen, verarbeitet keine Information.
Ein aktives inneres Relais ist eine **zweite Hypothese** mit eigenen
Zellen, Laufzeiten und Kosten. Zähle sie vollständig mit. Ähnlich ist
zwischen einer breiten Schicht und einer tatsächlich dünn besetzten
Antwort zu unterscheiden. Verifiziere die Belegung pro Reiz.

### Zehn gezielt veränderbare Eigenschaften

| Eigenschaft | Erste zulässige Variation | Entscheidende Kontrolle |
|---|---|---|
| Zelldichte | Bei fester Zellzahl das belegte Volumen ändern | Dieselben Kontakte einmal mit gleicher, einmal mit distanzabhängiger Wirkung. Einheiten und Verteilung der Abstände angeben. |
| Zelltypen | Bereits verfügbare Schwellen, Zeitkonstanten und Refraktärzeiten variieren | Dieselbe Liste elektrischer Profile räumlich mischen. Die Änderung der Feuerrate mitmessen. |
| Schichtbildung | Zahl, Breite, gerichtete Übergänge und Rückwege | Tiefe und Wege bei gleicher Zahl innerer Kontakte getrennt prüfen |
| Synapsendichte | Grad bei fester Zellzahl ändern, dann Zellzahl bei fester Kontaktzahl | Eingehende Gesamtstärke, Zahl aktiver Kontakte, Ereignislast und Gradstreuung ausweisen |
| Verbindungsrichtung | Vorwärts, rückwärts, lateral und reziprok | Bei gleicher Gradfolge die Richtung tauschen. Prüfen, ob ein Rückweg strukturell erzwungen ist. |
| Erregung und Hemmung | Gleicher Anteil gemischt oder lokal konzentriert, später Anteil ändern | Polarität der Quelle bewahren. Pro Ziel erregende und hemmende Eingänge, tatsächlich eintreffende Beträge und Reihenfolge messen. |
| Plastizität | Vorhandene lokale Lernregeln und langsame oder schnelle Teilgruppen | Gleiche Verteilung über zufällige Orte, gleiche Exposition und Vergleich bei ähnlicher Änderungsnorm |
| Signalgeschwindigkeit | Unterstützte Verzögerungen nach Wegklasse variieren | Gleiche Menge von Verzögerungen auf andere Kontakte verteilen. Auswertung bei gleicher physischer Modellzeit und getrennt bei gleicher Zahl möglicher Übergänge. |
| Dendritische Integration | [Konkurrierende Dendriten](competitive-recovery.md) und [verzweigte Rezeptorwege](retinal-field.md) in getrennten Versuchen nutzen | Gleiche Gesamteingabe, vertauschte Partner und einfacher Pfad. Getrennte Integration mehrerer Äste derselben Zelle nur dann behaupten, wenn der verwendete Pfad sie ausführt. |
| Neurogenese und Differenzierung | [Vorhandenes Gewebe hinzufügen](spatial-tissue.md), [Ressourcen räumlich verteilen](development-field.md) oder bestehende Kontakte ersetzen | Spät hinzugefügte Zellen gegen gleich große von Beginn an aktive und zunächst ruhende Populationen vergleichen. Zellzahl, Zellalter, Kontaktalter und bisherige Gelegenheit zum Lernen trennen. |

Schalte zunächst immer nur **einen wirksamen Unterschied** frei.
Sind zwei Größen zwangsläufig gekoppelt, beschreibe den gemeinsamen
Eingriff. Nutze anschließend ein gekreuztes Design, etwa Schichtung
mal Verzögerung oder Gruppierung mal Verteilung der Hemmung. Prüfe
den Unterschied der Wirkungen direkt. Ein Vorteil in einem Arm und
ein unsicheres Ergebnis im anderen belegen für sich keine Wechselwirkung.

## 4. Kann eine Gliederung von selbst entstehen?

### Start und verfügbare Information

Starte von derselben Verteilung elektrischer Parameter, von Kontakten
ohne vorgegebene innere Aufgabe und von ungekennzeichneten Eingaben.
Stelle fest, welche Asymmetrie bereits durch die Geometrie, Polaritäten,
die Kontakte der Rezeptoren, Zeitverzögerungen, Randlage, Zufallsfolge,
Anfangsgewichte oder die Reihenfolge der Erfahrungen vorliegt. Eine
wirklich symmetrische Kopie dient der Prüfung auf zufällige oder implizite
Symmetriebrüche. Eine Verteilung aus demselben Zufallsgesetz kann bereits
im ersten Graphen große lokale Unterschiede zeigen.

Erlaube als Lernhinweise nur die im gewählten NERVA-Verfahren
vorhandenen lokalen Größen. Halte Zeitfenster, Nachbarschaft, Kosten
einer Ersetzung, Informationsquellen und Höchstzahl der Änderungen
fest. Dokumentiere auch das Ausbleiben, die Ablehnung und die Rücknahme
von Veränderungen. Die Umwelt darf Reize anbieten. Zielantworten und
später gemessene Gruppenzugehörigkeiten bleiben außerhalb der
Lernentscheidung.

Trenne vier Möglichkeiten in der Auswertung.

1. Bleiben die Kontaktpartner gleich, können sich Gewichte und
   dadurch ein **wirksames** Teilnetz unterscheiden.
2. Wechseln Partner oder kommen Kontakte hinzu, verändert sich
   die **Verdrahtung**. Vergleiche exakte Quell-Ziel-Paare und
   beachte, dass ein Platz seine Kennung behalten kann.
3. Ändert sich die Antwort nur während einer aktiven Vorgeschichte,
   ist das ein Zustandseffekt. Teste ihn nach einer Pause, mit einer
   unabhängigen Folge und durch Wiederherstellung des gespeicherten
   Zustands.
4. Wachstum und Differenzierung brauchen eigene Nachweise über
   tatsächlich neu entstandene Zellen oder veränderte Zellprofile.
   Eine neue Gruppeneinteilung im Bericht genügt dafür nicht.

### Parallele Verläufe aus demselben Anfangszustand

| Arm | Freigegebener Vorgang | Welche Erklärung wird geprüft? |
|---|---|---|
| Unverändert | Nur die normale Zustandsdynamik | Zufällige Anfangsstruktur und kurzlebige Reizspuren |
| Gewichte | Lokales Gewichtslernen auf festen Kanten | Funktionale Änderung bei fester Struktur |
| Partner | Vorhandene lokale Kontaktwahl bei kontrollierter Stärke | Änderung der Verdrahtung und Folgen der Ersetzung |
| Beides | Kontaktwahl und Gewichtslernen | Zusätzlicher Wert ihrer Kombination |
| Zufallstausch | Fremde, zulässige Partner bei abgeglichener Häufigkeit, Zeit und Zielklasse | Zusätzliche Variation, Verjüngung und Rücksetzen von Lernspuren |
| Zeitkontrolle | Vertauschte Vorgeschichten oder Paarungen bei gleichen Einzelhäufigkeiten | Abhängigkeit von der Reihenfolge statt bloßer Häufigkeit |
| Vorgegebene Vergleichsform | Beste durch getrennte Entwicklung ausgewählte feste Struktur | Abstand zu einer von außen vorgegebenen Lösung bei gleichem Budget |

Sind einzelne Kombinationen im Verfahren technisch untrennbar,
kennzeichne sie und prüfe das erreichbare Bündel. Ein Zufallsarm,
der die Zeitpunkte des lokalen Arms übernimmt, ist eine kontrollierte
Wiedergabe. Er ist kein Modell der selbständigen Entwicklung. Berichte
abgelehnte Ersatzversuche und Nettoveränderungen zusätzlich zur
Anzahl der Tausche. Die zeitlichen Lernspuren alter Kontaktpartner dürfen
keinen unbemerkten Vorteil für neue Partner erzeugen.

### Struktur finden, ohne die Testantwort zu sehen

Speichere den Anfang, mindestens zwei voneinander getrennte Lernstände
und eine spätere Prüfung mit anderen Reizen. Verwende markierte
Entwicklungsdaten, um das Suchverfahren festzulegen. Wähle Fenster,
Auflösungen, Zahl der Gruppen oder deren Auswahlregel und Mindestgröße
vor dem Bestätigungslauf. Die Gruppensuche erhält weder die korrekten
Antworten noch den späteren Leistungsausfall. Lasse dieselbe Suche,
einschließlich aller Optimierungsschritte, auch auf den Kontrollgraphen
laufen. Die beste von mehreren Aufteilungen auf dem echten Graphen
muss mit einer ebenso gründlichen Suche auf jedem Nullgraphen
verglichen werden.

- **Räumlich** prüfe Abstände, Dichte, bevorzugte Achsen und
  Schichtgrenzen relativ zu einer Kontrolle mit gleicher Grundgeometrie.
  Eine nachträglich gewählte Achse erfordert dieselbe Achsensuche auf
  den Kontrollen.
- **Strukturell** miss Kontaktanteile innerhalb und zwischen Gruppen,
  Gegenseitigkeit, gemeinsame Nachbarn, Verzweigung, Engpässe und
  früheste Erreichbarkeit. Trenne rohe Kanten, Gewichtsbeträge und
  tatsächlich übertragene Ereignisse. Eine Zunahme dichter Gruppen
  kann mit dem Verlust von Hin- oder Rückwegen einhergehen.
- **Zeitlich** vergleiche die Paarzugehörigkeit einzelner Zellen über
  Lernstände. Die Nummern gefundener Gruppen haben keine feste Bedeutung.
  Prüfe die Struktur nach neuer Erfahrung bei pausierter und bei freier
  Entwicklung.
- **Funktional** miss die Antwort auf neue Reize, den Beitrag zu
  einem vollständigen Erfolg und die Auswirkung eines gezielten
  Eingriffs. Protokolliere fehlende Spikes, Gleichstände und falsche
  Ausgaben. Eine besonders aktive Gruppe kann schlicht mehr Eingänge
  haben.

Ein vorab definierter einfacher Strukturkontrast ist die Änderung
des Anteils innerer Verbindungen innerhalb einer ermittelten Gruppe
gegenüber der gleichen Änderung nach Zufallstausch. Halte dabei die
gewählte Gruppierung für die separate Prüfung fest. Sind die Gruppen
erst nach dem Lernen entdeckt worden, darf die Auswahl allein schon
eine positive Änderung erzeugen. Nutze deshalb eine unabhängige
Fortsetzung und messe die Auswahlverzerrung auch im Zufallsarm.

## 5. Der erste Sensory-Versuch

Nutze nach Abschluss der laufenden Token-Reihe einen isolierten,
wiederholbaren Sensory-Versuch. Beginne mit archivierten visuellen
Eingaben oder reproduzierbaren Bildfolgen und dem bestehenden
NERVA-Sensor. Halte den Zustand vor jeder Probe fest. Wo derselbe
Zustand weiterlernen soll, werte die Probe an einer getrennten Kopie
aus. Weder ein echter Tastendruck noch ein Zugriff auf den laufenden
Desktop ist für die erste Gegenüberstellung nötig.

1. **Signal prüfen.** Verifiziere, dass die relevanten Ansichten den
   Sensor überhaupt unterscheidbar erreichen. Miss Signalstärke,
   Zeitlage und Adressmengen. Teste eine einfache Referenz auf den
   unverarbeiteten Eingaben und eine vollständige stumme Kontrolle.
2. **Lernen belegen.** Verwende mindestens zwei verschiedene
   Zuordnungen derselben Reize zu ihren Folgen. Biete dem Netz in der
   Lernphase nur die jeweils gültige zeitliche Folge. Frage danach
   ohne die Folge nach. Bei einer geänderten Erfahrung muss sich
   die Antwort in der erwarteten Richtung ändern. Eine Antwort aus
   den angelegten Anschlüssen allein ist damit leichter zu erkennen.
3. **Aufteilung untersuchen.** Vergleiche einen zusammenhängenden
   Kern mit den im [Architekturauftrag](architecture-research-goal.md)
   genannten Hemisphärenzahlen. Trenne direkte und indirekte
   Austauschwege. Baue eine zeitliche Seitenschleife und eine weitere
   Schaltung zur Weiterleitung, zum Kontext oder zur Auswahl aus
   denselben Zell- und Kontaktressourcen. Fixiere die Regionengrenzen
   für die folgenden inneren Variationen.
4. **Gewebe kreuzen.** Führe für mindestens eine Teilung und die
   zusammenhängende Referenz mehrere innere Formen aus. Untersuche
   anschließend eine zusätzliche Region einmal mit derselben inneren
   Organisation wie der Kern und einmal mit einer anderen. Wechsle
   nur einen Bereich pro Vergleich. Gibt es eine Wirkung der
   Gewebeform auch ohne die besondere äußere Schleife?
5. **Entwicklung beobachten.** Lasse eine lokale Variante und ihre
   Kontrollen mit identischer Ausgangsverteilung lernen. Vergleiche
   sie auf neuer visueller Darstellung, geänderter zeitlicher Lage
   und vor und nach weiterem Lernen. Wiederhole eine ausgewählte
   Gegenüberstellung auf zurückgehaltenen Starts.
6. **Ursache prüfen.** Sperre den vermuteten Weg in einer Kopie, löse
   die Sperre und prüfe eine gleich große, hinsichtlich Aktivität,
   Polarität, Gewicht und Ziel passende Gegenprobe. Untersuche
   getrennt, ob der Weg beim Erwerb oder nur beim Abruf gebraucht
   wird. Wenn der Eingriff den gesamten Graphen stilllegt, lässt
   sich daraus keine spezifische Funktion ableiten.

Eine am Bildmuster gemessene Zuordnung ist eine Messung des
sensorischen Ergebnisses. Eine motorische Behauptung erfordert eine
eigene neuronale Auswahl am Ausgang. Eine tatsächliche Handlung mit
Wirkung in einer Umwelt erfordert zusätzlich eine geschlossene,
beobachtete Folge von Eingabe, Wahl und Reaktion. Weise diese
Nachweisstufen in jedem Bericht aus.

### Welche Antworten bewahrt die Struktur?

Gib sowohl die Menge richtiger Antworten als auch den vollständigen
Übergang pro Fall an. Beim Erhalt ist der Nenner die Zahl der vorher
korrekten Fälle. Bei leerem Nenner ist diese Quote undefiniert.
Ergänze einen Vergleich auf allen Fällen, damit ein geringer
Anfangserwerb keinen scheinbar perfekten Schutz erzeugt.

| Frage | Beobachtung | Verwechslungsgefahr |
|---|---|---|
| Was wurde gelernt? | Neue korrekte Zuordnungen relativ zum Ausgang und zum eingefrorenen Graphen, passende Änderung bei gegensätzlicher Lernerfahrung | Symmetrie der Anschlüsse, Häufigkeit, zufällig passende Ausgabe |
| Was wird übertragen? | Andere Darstellung, Position, Zeit oder Kombination bei derselben Regel, alle Gegenfälle eines Satzes | Direktes Auftreten derselben Eingabe oder Trennung schon im Sensor |
| Was wird rekonstruiert? | Wiedergewonnene Folgemuster aus Teilen eines Hinweises, mit den fehlenden Informationen getrennt kontrolliert | Kopie eines verbliebenen Zielteils oder ergänzender Hinweis auf die Lösung |
| Was bleibt nach B? | Erhaltene, verlorene und neue A-Fälle zusammen mit eigenständigem Erwerb von B | Verweigerung neuen Lernens, vorübergehende Aktivitätsänderung |
| Was übersteht eine Störung? | Leistungsabfall bei zunehmender Störstärke und Erholung nach Aufhebung | Schweigen, allgemeiner Aktivitätsverlust, unbeabsichtigt geänderte Antwortzeit |
| Was kehrt beim Lernen zurück? | Aufwand bis zu demselben vorab fixierten Kriterium bei altem, frischem und anders vortrainiertem Netz | Allgemeine Übung, anderer Startwert, unterschiedliches Budget, vorherige Tests als Training |

Ein schnellerer Wiedererwerb ist ein Hinweis auf nutzbare Reste.
Eine erfolglose Hilfe innerhalb eines endlichen Budgets lässt offen,
ob ein anderer Zugang möglich wäre. Verwende den Arbeitsbegriff
„entverstanden“ nur im eingeschränkten Sinn des
[Erholungsprotokolls](understanding-recovery-goal.md).

## 6. Was als Ergebnis zählt

Lege für jede Reihe vor Öffnen zurückgehaltener Daten eine messbare
Vorhersage, eine wirksame Gegenprobe und einen kleinsten nützlichen
Unterschied fest. Begründe die Zahl unabhängiger Starts. Halte
Startgraph, Reizbelegung, Zeitfolge, Störungen und Messfenster im
Vergleich gepaart. Ziehe bei Unsicherheitsintervallen stets vollständige
Startfamilien gemeinsam. Wiederholte Bilder, verschiedene Schichten
und Zellen desselben Graphen sind keine unabhängigen Bestätigungen.
Trenne offene Auswahl und Prüfung auf frischen Daten. Berichte
alle ausgewählten Gegenproben und alle erfolglosen Starts.

| Befund | Tragfähige Schlussfolgerung | Nächster entscheidender Test |
|---|---|---|
| Eine vorgegebene Schaltung hilft reproduzierbar | Die innere Anordnung hat bei diesen Anschlüssen einen Beitrag | Andere Orientierung, Kostenabgleich und unabhängige Aufgabe |
| Eine Gruppe entsteht, Eingriffe sind wirkungslos | Strukturentwicklung ist sichtbar. Die Funktion bleibt offen. | Redundanz und späte Wirksamkeit auf separaten Kopien prüfen |
| Die Gruppierung ist gleich, gelernte Gewichte tragen die Wirkung | Wirksame Bahnen haben sich bei gleicher Verdrahtung verändert | Gewichte passend vertauschen und wiederherstellen |
| Lokaler Umbau und Zufallstausch helfen gleich stark | Die gewählte Partnerregel hat keinen belegten Zusatznutzen | Anzahl und Alter der erneuerten Kontakte kontrollieren |
| Der Vorteil hängt nur an schnelleren Signalen | Eine Zeitwirkung ist plausibel | Verzögerungen angleichen und Antwortverlauf erneut messen |
| Selektive Wirkung nach lokaler Entwicklung, stärker als in Kontrollarmen | Funktionale Spezialisierung ist für die geprüfte Bedingung gestützt | Zweite Aufgabenform und veränderte Außenanschlüsse |
| Kein auswertbarer Erwerb | Für den Erhalt ist diese Reihe nicht aussagekräftig | Sensor, Ankunft, Aktivität und Lernänderung getrennt prüfen |

Veröffentliche pro Stufe die Graphdaten oder den vollständigen
deterministischen Bau, die Prüfung der Außengrenzen, Entwicklungsstände,
verwendeten Eingaben, Rohantworten, Ausfälle, Eingriffe und
Rücknahmen. Liste Zell- und Kontaktzahlen, Ereignisse, aktive
Zellen, Laufzeiten, Speicherbedarf und Zeitfenster neben den
Leistungswerten. Zeige für den wichtigsten Befund einen vollständigen
Verlauf vom sichtbaren Reiz bis zur gemessenen Antwort. Verknüpfe
die Ergebnisse der Projekte über feste Revisionen. Committe und
pushe regelmäßig geprüfte Zwischenstände.

Beantworte zum Abschluss getrennt, **welche innere Form ausreicht,
wann sie einen nachweisbaren Vorteil bietet, welche Teile davon
sich unter lokalen Regeln selbst bilden und woran eine Erklärung
durch bloße Anschlussgeometrie scheitert**. Wenn mehrere Formen
gleich gut tragen, bevorzuge die einfachste durch die Daten
gestützte Variante. Bei ungenauer Messung bleibt die Wahl offen.

[development]: https://github.com/SirGator/NERVA_Modell/blob/ab08876b7db139b17a61bdb62ac83ca183ced304/research/regional_development/README.md
[morphogenesis]: https://github.com/SirGator/NERVA_Modell/blob/ab08876b7db139b17a61bdb62ac83ca183ced304/research/morphogenesis/README.md
[regionalization]: https://github.com/SirGator/NERVA_Modell/blob/ab08876b7db139b17a61bdb62ac83ca183ced304/research/regionalization/README.md
[paths]: https://github.com/SirGator/Nerva-Token/blob/7514813471f878745f1de2c2e8e56c566e1501be/docs/benchmarks/hemispheres/README.md
[balance]: https://github.com/SirGator/NERVA_Math/blob/7f69a7e4d6145f6a58ff2e3f12524d683343ab53/docs/tissue-balance.md
