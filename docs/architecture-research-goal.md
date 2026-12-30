/goal Erforsche in NERVA, wann mehrere Hemisphären und lernfähige Regulationsregionen Interferenz verringern, Reihenfolgen besser verarbeiten und gemeinsam neue Fähigkeiten ermöglichen.

## Leitfrage

**Welche räumliche und zeitliche Organisation hilft einem Netz, neue Aufgaben
zu lernen, ohne frühere Zusammenhänge zu verlieren, und wann kostet die
Aufteilung mehr, als sie nützt?**

Entwickle ein experimentelles Forschungsprogramm mit ausführbaren Versuchen.
Beginne mit einer tragfähigen Referenz. Verändere zuerst nur die Vernetzung.
Prüfe anschließend, ob sich aus zunächst gleichartigen Bereichen verschiedene
Funktionen entwickeln. Untersuche gezielt, ob ein zusätzlicher neuronaler
Rückweg einen Fehler früh genug vorhersagen und korrigieren kann. Liefere
am Ende die kleinste durch die Daten gestützte Architektur für jede geprüfte
Fähigkeit. Auch eine einzige zusammenhängende Population kann das Ergebnis sein.

Mit **Hemisphäre** bezeichnen wir hier eine Teilpopulation des rekurrenten
Kerns. Sie hat einen messbaren Anteil lokaler Kontakte und kann über
Synapsen mit anderen Teilpopulationen kommunizieren. Eine **Regulationsregion**
ist eine Population, für die wir eine konkrete Wirkung auf andere neuronale
Abläufe prüfen. Ihr Name beschreibt eine Hypothese. Eine **Brücke** ist ein
gerichteter Kontakt zwischen zwei solchen Bereichen. Berichte Hin- und
Rückweg getrennt. Unterscheide vorgegebene Grenzen, nach dem Lernen
entdeckte Aktivitätsgruppen und experimentell nachgewiesene Funktionen.

Die Bezeichnungen aus der Hirnforschung geben Ideen für Experimente.
Leite daraus weder notwendige Regionen noch Zellzahlen, Volumenanteile,
angeborene Aufgaben oder eine bevorzugte Zahl von Hemisphären ab. Prüfe
jede Behauptung am Verhalten von NERVA. Beschränke die Folgerungen auf die
untersuchten Graphen und Lernbedingungen.

Der [ergänzende Forschungsauftrag zur Gewebearchitektur](tissue-research-goal.md)
geht eine Ebene tiefer. Halte die Außengrenzen einer Region fest und
prüfe, welche inneren Schaltungen ihre mögliche Funktion unterstützen.
Untersuche anschließend, ob eine ähnliche Gliederung unter lokaler
Plastizität aus einer anfangs einheitlichen Verteilung entsteht.

## 1. Verbindlicher Rahmen

- Verwende durchgehend das vorhandene NERVA-Framework. **Die adaptive API
  bleibt vollständig außen vor. Führe keine neuen Zellfunktionen ein.**
  Verwende bestehende Zellen, Synapsen, Zustände, Lernverfahren, Zeitmodelle
  und Ports. Ergänze bei Bedarf Graphkonstruktion, Versuchswerkzeuge,
  reproduzierbare Eingriffe, Exporte und Tests.
- Die Regionen kommunizieren im lernenden Netz über trainierbare neuronale
  Verbindungen. Keine Aufrufe wie `predict_next()`, `select_action()`,
  `recall_context()` oder `regulate_drive()` zwischen Regionen. Keine
  vom Host berechnete Expertenwahl, Adresstabelle, symbolische Ablage,
  Sonderbehandlung bestimmter Namen, Uhr mit Sollzeit, Abstimmung fertiger
  Antworten oder heimliche Rückführung der richtigen Lösung.
- Der Prüfstand darf Umwelt, Eingaben, Taktung, erlaubte Trainingsziele,
  Messung und Eingriffe festlegen. Die Aufgabenkennung, die spätere
  Testantwort, der Fehler einer künftigen Handlung und die zum Erfolg
  führende Region dürfen keine zusätzlichen Eingangssignale sein. Eine
  tatsächlich sichtbare Frage oder wahrnehmbare Folge einer Handlung
  gehört zur Aufgabe. Halte den Informationsstand vor jedem Schritt fest.
- Alle Hemisphären dürfen sich eigenständig verändern. Binde keine
  Gewichte zusammen, erzwinge keine Spiegelung und halte Lernstände
  verschiedener Bereiche getrennt. Starte im ersten Vergleich mit gleicher
  Verteilung und gleichartigen Gelegenheiten. Prüfe später ungleiche
  Bedingungen ausdrücklich. Eine Aufgabe fest einer Hemisphäre zuzuteilen
  ist höchstens eine gekennzeichnete technische Kontrolle.
- Trenne [gemeinsame Grundlage](research/shared-foundation.md), direktes
  Training in Token und lokale Plastizität im ereignisgetriebenen Netz.
  Beschreibe je Versuch, welche Größen tatsächlich geändert werden und
  welche Signale dem Verfahren zur Verfügung stehen. Ein Ergebnis mit
  Zieltraining begründet keinen Befund zu selbständigem lokalem Lernen.
  Vergleiche Laufzeiten und Takte innerhalb des jeweiligen Verfahrens.
- Halte laufende und bereits vorab registrierte Studien unverändert. Lege
  für die Architektur eigene Startnummern, Verzeichnisse, Protokolle und
  Prüfdaten an. Kopiere Referenzen schreibgeschützt. Verändere weder alte
  Archive noch ihre Bewertungsregeln.

## 2. Ausgangsbefunde und erste Reproduktion

Lies den [Auftrag zu Regelverständnis und Wiedererlernen](understanding-recovery-goal.md),
das [Vorabprotokoll zum Erhalt](research/retention-protocol.md), die
[gemeinsame Kontaktbildung](research/shared-foundation.md#gemeinsame-startverbindungen-von-regionen),
die [Versuche zur regionalen Entwicklung](emergent-functional-regionalization.md)
und die [Versuche zur Eigenaktivität](intrinsic-motivation.md). Prüfe im
Schwesterprojekt Nerva_Tokens den [Graphaufbau][graph], das
[Training][train] und die zugehörigen Rohantworten.

Drei Beobachtungen motivieren verschiedene Versuche.

1. Beim [Weiterlernen][loss] gingen in einem Entwicklungsversuch nach
   einer zweiten Aufgabe vollständige Gruppen der ersten Aufgabe verloren.
   Wiederholung verändert den Befund. Vergleiche Verschaltung und
   Übungsfolge unabhängig voneinander. Prüfe zusätzlich jede zuvor
   richtige Einzelantwort und das Lernen der zweiten Aufgabe.
2. Beim [späten Auswählen][order] mit `square` nach 2.040 Updates gelingen
   über fünf Starts alle 180 bekannten Einzelentscheidungen. Von 30 neuen
   Paaren gelingen sieben in beiden Anordnungen mit beiden Fragen. Bei
   34 von 60 neuen Anordnungen bleibt der Gewinner trotz anderer Frage
   gleich. Sechs Pausenschritte senken die neuen Einzeltreffer von 79
   auf 28 von 120. Prüfe getrennt, ob Inhalt, Reihenfolge, Auswahl oder
   Zeitpunkt scheitert.
3. Im [Versuch mit Unterbrechungen][interrupt] schadet ein Zwischensatz
   auch dann, wenn die Abfrage kurz nach dem gesuchten Namen folgt.
   Trenne störenden Inhalt, Eingabelänge, verstrichene Zeit und einen
   Wechsel des Kontexts. Verallgemeinere den einzelnen Start erst nach
   unabhängiger Wiederholung.

Führe zunächst im Framework, dann in Nerva_Tokens die passenden Prüfungen
aus. Diese Befehle prüfen vorhandene Bausteine und den historischen
Reihenfolgebefund. Ein Architekturvergleich braucht einen eigenen Lauf.

~~~sh
# NERVA
cargo test --offline --locked --release --lib framework::contacts
cargo test --offline --locked --release --test indexed_ports
cargo test --offline --locked --release --features development --lib regionalization

# Nerva_Tokens
cargo test --offline --locked --release --features checkpoint --lib neural_token::regions
python3 -B docs/benchmarks/tools/dialog_role_order.py docs/benchmarks/dialog-roles/order.json.gz
~~~

Speichere Codeversionen, Optionen, Graph- und Datenprüfsummen. Belege vor
der ersten Variation, dass eine leere Intervention, das Laden eines
Checkpoints und bloßes Einzeichnen von Grenzen dieselben Ausgaben liefern.
Verfolge ein konkretes Beispiel vom letzten Reiz über die beteiligten
Kontakte bis zur freien Ausgabe. Falls es bei der Reproduktion scheitert,
kläre zuerst den Messpfad.

## 3. Priorität 1 – Hemisphären und Lerninterferenz

**Kernhypothese.** Lokale Wiederverwendung und begrenzter Austausch können
eine gelernte Zuordnung gegen spätere Änderungen schützen. Zu starke
Trennung könnte zugleich die Kombination neuer Inhalte erschweren. Eine
Alternative ist, dass nur weniger wirksame Lernschritte oder günstigere
Zugänge zu Ein- und Ausgängen den scheinbaren Schutz bewirken.

### 3.1 Zahl, Größe und zulässige Graphen

Prüfe **1, 2, 3, 4, 6, 8 und 16 Hemisphären**. Vergleiche innerhalb jeder
Größenklasse bei konstantem Gesamtbudget. Die Referenz mit H = 1 hat keine
innere Gebietsgrenze. Jedes H erhält zusätzlich eine bloße Beschriftung
desselben unveränderten Referenzgraphen als Negativkontrolle.

Prüfe **vor dem Training** die Machbarkeit. Bei N inneren Zellen, L
gerichteten Kernkontakten und Gruppengrößen nᵢ ohne Mehrfachkontakte
oder Selbstkanten passen höchstens Σ nᵢ(nᵢ−1) Kontakte innerhalb der
Gruppen. Mindestens max(0, L−Σ nᵢ(nᵢ−1)) müssen die Grenze überschreiten.
Bei genau d eingehenden Kernkontakten je Zelle ist bereits die Summe
Σ nᵢ max(0, d−nᵢ+1) notwendig. Prüfe zusätzlich Quellgrade, Polaritäten,
Portabdeckung, erreichbare Gruppenpaare und die geforderte Richtung.
Die [in Lean geprüften Kontaktgrenzen][bridges] geben auch an, wann
die geforderte Zahl äußerer Kontakte für eine einzelne Zielzelle
realisierbar ist.

| H | Möglichst gleiche Aufteilung von 32 Zellen | Mindestens externe Kernkontakte bei d = 12 | Gleiche Aufteilung von 240 Zellen |
|---:|---|---:|---:|
| 1 | 32 | 0 | 240 |
| 2 | 2 × 16 | 0 | 120 |
| 3 | 2 × 11 und 10 | 74 | 80 |
| 4 | 4 × 8 | 160 | 60 |
| 6 | 2 × 6 und 4 × 5 | 244 | 40 |
| 8 | 8 × 4 | 288 | 30 |
| 16 | 16 × 2 | 352 | 15 |

Der kleine [Referenzgraph](research/retention-protocol.md) besitzt 23
Ports je Richtung, 32 innere Zellen und 1.557 Kontakte. Davon verlaufen
384 zwischen inneren Zellen. Bei H = 16 müssten mindestens 352 davon
zwischen Gruppen liegen, also rund 91,7 %. Auch die sechs hemmenden
Kernzellen reichen dort nicht für eine pro Gruppe. Bewahre diese Referenz
zur Reproduktion und als enges Größenlimit. Markiere unmögliche Bedingungen
in der Matrix. Eine erzwungene hohe Kopplung darf keinen Versuch mit
schwacher Kopplung ersetzen.

Plane für den vollständigen Vergleich als überprüfbaren Ausgangspunkt 240
innere Zellen mit je zwölf rekurrenten Eingängen. Bei H = 16 sind noch 15
Zellen je Gruppe verfügbar. Verteile die 48 hemmenden Zellen im ersten
Vergleich gleichmäßig, bei H = 16 also drei pro Gruppe. Teste bei H > 1
zunächst 0, 1, 3 und 6 äußere von zwölf Eingängen pro Zelle. Für H = 1
entfällt die Variation. Vergleiche alle mit dem einheitlichen
Kern und einer gradgleichen Zufallsverdrahtung. Nutze bei 23 Zeichenports
und Grad 24 für diese Reihe 552 Eingangs-, 2.880 rekurrente, 552
Ausgangs- und 69 Rückkontakte, zusammen **4.053 Kontakte**. Prüfe den
tatsächlichen Bau im Export. Die Größe ist ein Versuchsplan. Ihre
Lernfähigkeit muss der Pilot zeigen.

Baue zuerst eine kontrollierbare Ringvariante. Bei gleich großen Gruppen
nummeriere die Zellen innerhalb jeder Gruppe nach einer unabhängigen
zufälligen Permutation.
Für b Brücken pro Ziel ziehe die d−b lokalen Quellen mit zyklischen
Verschiebungen 1 bis d−b und die b Quellen der Vorgängergruppe mit
Verschiebungen 0 bis b−1. Bei H = 1 verwende nur lokale Verschiebungen.
Das liefert einen einfachen Test für die geforderten Ein- und Ausgrade.
Die Ringordnung selbst kann Abkürzungen erzeugen. Ziehe deshalb zusätzlich
mehrere zufällige Graphen durch zulässigen Tausch zweier Kanten mit
erhaltenen Randbedingungen. Melde verworfene Tausche und Restkorrelationen.

### 3.2 Kontrollierte Erweiterungen

| Faktor | Gezielte Variation | Erforderliche Gegenprobe |
|---|---|---|
| Austausch | Keine direkten Brücken, gerichteter Ring, beidseitige Nachbarn, verteilte zufällige Brücken, dichte Verteilung auf Gruppenpaare, gemeinsamer Vermittler | Gleiche Zahl tatsächlich genutzter Kontaktplätze und vergleichbare Grade. Zähle Zellen eines Vermittlers mit. Bei zwei Gruppen fallen manche Varianten zusammen. |
| Richtung und Zeit | Hinweg, Rückweg, beides, kurze und längere Wege, kontrollierte Verzögerung im unterstützten Zeitmodell | Gleiche Zahl zusätzlicher Übergänge im ungeteilten Kern. Separate Messung bei gleicher verfügbarer Antwortzeit. |
| Größenverhältnis | Gleich, 2:1 für zwei Gruppen, 3:2:1 für drei, danach eine doppelt große Gruppe neben gleich großen übrigen | Tausche die große Gruppe und ihre Anschlüsse. Prüfe die Gradgrenzen erneut und protokolliere ganzzahlige Rundung. |
| Sinneszugang | Gleich verteilte gemeinsame Reize, teilweise Überlappung, getrennte Teilansichten | Vertauschte Zuordnung, gleicher Informationsgehalt und gleiche Abdeckung aller möglichen Antworten. |
| Lernen | Einheitliches vorhandenes Verfahren, langsame und schnelle Teilpopulationen, langsame Brücken, umgekehrte Zuordnung | Gleiche Verteilung der Lernstärken zufällig über Kontakte statt regional verteilt. Vergleiche auch bei gleicher tatsächlich gemessener Änderungsnorm. |
| Entwicklung | Erst feste Topologie mit freien Gewichten, später vorhandene Kontaktbildung und lokale Konkurrenz | Eingefrorene Kopie und zufälliger Umbau mit gleicher Zahl ausgetauschter Kontakte und gleichen Erreichbarkeitsbedingungen. |

Behandle ein Lernverfahren und seine Schrittweite als verschiedene Faktoren.
Prüfe im lokalen Framework etwa vorhandenes Paarlernen allein und mit
vorhandener lokaler Aktivitätsregulation. Halte den übrigen Graphen
konstant. Im Token-Pfad vergleiche separat die unterstützten Trainingsphasen.
Benutze nur Kombinationen, die das jeweilige Verfahren wirklich ausführt.

Prüfe versteckte Wege über gemeinsame Ausgänge mit Rückprojektion, globale
Parameter, geteilte Normalisierung, äußere Rückkopplung und Lernsignale.
**Null direkte Brücken bedeutet noch keine Isolation.** Belege am
zeitlich entfalteten Graphen, wie Information vor der Entscheidung von
einer Seite auf die andere gelangen kann. Prüfe bei Bedarf separat eine
von Rückwegen getrennte Kontrolle samt Gegenstück mit gleichem Budget.
Eine gemeinsame lineare Ausgabe kann bereits Informationen kombinieren.

Der [erste Signalversuch][paths] prüft alle 25 Ringbedingungen auf
untrainierten Token-Graphen derselben Startfamilie. Bei H = 16 und
b = 0 veränderte ein Impuls nach zwei Takten 238 von 240 gerichteten
Gruppenpaaren, nach Sperren der Rückkontakte keines. Der Bericht
verfolgt auch einen vorhandenen, aber stummen Weg über zwei Synapsen.
Eine entsprechende Prüfung gehört vor den Vergleich der Lernergebnisse.

### 3.3 Was eine Aufteilung leisten muss

Trainiere auf A und anschließend auf B. Verwende mindestens voneinander
unabhängige Inhalte, überlappende Inhalte mit sichtbarem Kontext und als
Belastung eine widersprüchliche Fortsetzung ohne Kontext. Kennzeichne den
letzten Fall als Überschreiben. Identische Eingaben mit verschiedenen
Sollwerten sind ohne zusätzliche Information unlösbar. Drehe A und B um.
Vergleiche gleich lange Fortsetzung mit A, nur B, dieselben Eingaben ohne
Updates und eine gemischte Folge derselben Lernbeispiele. Halte den
Abstand zur letzten Übung fest.

Prüfe Fakten, Regeln, neue Namen, indirekte Verweise und neue Kombinationen
zwischen Teilansichten. Eine Regel muss bei einem getauschten Bezug auch
die Ausgabe entsprechend wechseln. Füge eine Aufgabe hinzu, bei der
jede einzelne Teilansicht höchstens Zufallsniveau erlaubt. Beispielsweise
erscheinen zwei unabhängig balancierte Zeichen getrennt. Nur Gleichheit
oder Verschiedenheit beider entscheidet über die richtige Ausgabe.
Prüfe Teilansichten, vollständige Eingabe und gemeinsame Ausgabeschicht
einzeln auf Abkürzungen.

Lege vorab für die Hauptfrage ein Leistungsmaß je Start fest. Ein geeigneter
erster Vergleich ist der Zugewinn an **erhaltenen, zuvor gelösten
Regelanwendungen auf neuen Namen** nach B gegenüber H = 1. Führe für
jede Architektur denselben Versuch ohne Lernen als Scheinkontrolle.
Ergebnisse gehören zusammen, wenn sie dieselbe Startfamilie, dieselbe
Aufgabe und dieselben Testfälle betreffen.

- Zähle vor und nach B richtig, verloren, hinzugewonnen und beide Male
  falsch. Gib den Erhalt bezogen auf frühere Treffer, den absoluten Anteil
  zweimal richtiger Fälle und den Vergleich auf gemeinsam gelösten
  Ausgangsfällen an. Leere Nenner bleiben unbestimmt.
- Prüfe vollständige Gegenproben zusätzlich. Bei 840 von 896 richtigen
  Antworten können [zwischen 0 und 52 von 56 Gruppen][groups] vollständig
  sein. Berechne beim Gruppenerhalt die zugehörige Einzelquote über genau
  jene Gruppen, die vor der Störung vollständig waren.
- Verlange vorab definierte Mindestleistungen für A und B und eine Grenze
  für zulässige Einbußen an beiden Aufgaben. Berichte sämtliche Starts.
  Verlangsamtes Lernen, gesättigte oder stumme Zellen und ein wirkungsloses
  B können scheinbar hervorragenden Erhalt erzeugen.
- Vergleiche den Schutz von Regeln und Fakten im selben Graphen. Prüfe,
  ob zuvor verlorene Fälle durch Pausen, Wiederherstellen der Dynamik
  oder erneutes Lernen an anderen Beispielen zurückkehren. Vergleiche
  mit einem frischen Netz und einem gleich lange anders vortrainierten
  Netz. Halte die Lernzeit bis zur Schwelle, Nichterreichen und die
  verbleibende Leistung auf B fest.
- Miss pro Bereich Aktivität, Sättigung, wirksame Übertragung, Gewichts-
  und Kontaktänderung, Überlappung zwischen A und B und die Richtung
  der Änderung an gemeinsam benutzten Synapsen. Prüfe, ob geringere
  Überlappung tatsächlich mit weniger Verlust und ausreichender
  Zusammenarbeit auf den kombinierten Aufgaben einhergeht.

## 4. Priorität 2 – Vorhersage und zeitliche Koordination

**Kleinhirnhypothese.** Eine neuronale Seitenschleife könnte aus früherer
Aktivität und der eigenen Ausgabe die nächste wahrnehmbare Folge erlernen.
Ein rechtzeitiger Rückweg könnte die Auswahl stabilisieren und nach einer
Störung einen Fehler korrigieren. Prüfe drei getrennte Aussagen. Ist eine
Folge vorhersagbar? Nutzt das Netz die Information? Verbessert sie das
Verhalten im richtigen Zeitfenster?

### 4.1 Reihenfolge, Abruf und Umschalten auseinanderhalten

Beginne mit vier Fällen derselben Zeichen. Die letzte Eingabe fragt nach
der Position.

| Folge | Sollantwort |
|---|---|
| `AB1` | `A` |
| `AB2` | `B` |
| `BA1` | `B` |
| `BA2` | `A` |

Halte ganze ungeordnete Paare einschließlich beider Reihenfolgen und beider
Fragen aus dem Training heraus. Jedes Zeichen muss in Übung und Test
beide Rollen einnehmen und als mögliche Ausgabe geübt sein. Halte
Fragehäufigkeit, Paarhäufigkeit und Abstand zur Antwort im direkten
Vergleich gleich. Zähle je Paar alle vier richtigen Antworten, beide
richtigen Fragen je Anordnung, unveränderte Antwort trotz notwendigem
Wechsel, Wahl des falschen enthaltenen Zeichens, Fremdzeichen und
Ausbleiben einer Antwort. Gib Einzelquoten und Abstand zum stärksten
falschen Ausgang zusätzlich an.

Prüfe alleinige Wiedergabe der ersten und letzten Position, eine frühe
oder späte Frage, vertauschte Fragesymbole und anschließend drei oder
mehr Positionen. Variiere getrennt die Lücke zwischen den Reizen, vor der
Frage und vor der Antwort. Verwende zuerst 0, 1, 2, 4, 6 und 24 zusätzliche
Schritte. Vergleiche echte Ruhe, gleich lange neutrale Reize und einen
plausiblen Ablenker. Verschiebe oder entferne einzelne Reize. Halte ganze
Zeitmuster, Längen und neue Kombinationen für Transfer zurück.

### 4.2 Folgen vorhersagen und Störungen korrigieren

Baue aus einem Teil des vorhandenen Kerns eine Schleife mit lernbaren
Zugängen aus dem Kern und, wo bereits verfügbar, der eigenen Ausgabe.
Lasse ihre Signale über normale Synapsen zurückwirken. Vergleiche mit
dem unveränderten Kern, einem gleich großen unspezialisierten Zusatzweg
innerhalb desselben Budgets, einer einseitigen Seitenpopulation und einem
zeitlich vertauschten Rückweg. Trenne mehr Rechenzeit vom Effekt einer
bestimmten Rückkopplung. Gib dem Vergleichsnetz gleich viele Übergänge
und dieselbe Frist.

Nutze eine zweite Aufgabe mit geschlossener Rückkopplung. Eine von zwei
Handlungen verändert einen beobachtbaren Zustand nach wechselnder Verzögerung.
Der nächste sinnvolle Schritt hängt vom vorherigen Zustand und der
tatsächlich ausgeführten Handlung ab. Balanciere die Übergänge so, dass
weder ein Taktzähler noch die letzte Handlung allein ausreicht. Prüfe
gleiche Ausgangslage mit anderer Handlung und gleiche Handlung bei
anderer Ausgangslage. Tausche anschließend die Konsequenz, lasse sie
einmal ausfallen oder verzögere sie unerwartet.

1. Speichere den Zustand unmittelbar **vor** der Folge. Prüfe die
   Vorhersagbarkeit des nächsten Reizes, seiner Zeit und des eigenen
   Fehlers an unabhängigen Fällen. Eine getrennt kalibrierte Auslese ist
   ein Messgerät. Speise ihr Ergebnis niemals wieder ein. Vergleiche
   letzte Beobachtung, letzten Motorimpuls, Häufigkeitsmodell und
   permutierte Ziele.
2. Erlaube im freien Test nur selbst erzeugte Ausgaben und tatsächliche
   Umweltfolgen. Prüfe mit zwei bis zum Eingriffszeitpunkt identischen
   Verläufen, dass ein späteres Ereignis frühere Aktivität nicht ändern
   kann. Halte Lernziele, zusätzliche Rückmeldungen und eventuelle
   Hilfsaufgaben in allen Vergleichsarmen gleich.
3. Unterbrich Hin- oder Rückweg jeweils vor der Handlung, während der
   Wartezeit, unmittelbar nach der Rückmeldung und nach der Entscheidung.
   Verschiebe gleich starke Rücksignale um einen oder mehrere Schritte
   ausschließlich in die Zukunft. Prüfe die zeitliche Zuordnung mit einer
   Scheinunterbrechung und einem Eingriff an vergleichbaren Kernkontakten.
4. Miss erste Fehlentscheidung, Vorhersagegüte, verfrühte und verspätete
   Antworten, Zeit bis zur Korrektur, Zahl weiterer Fehler, Erholung nach
   Taktwechsel und Übertragbarkeit auf neue Verzögerungen. Prüfe, ob nach
   Übung weniger Schritte oder neuronale Ereignisse für dieselbe
   Zuverlässigkeit genügen. Das ist die hier geprüfte Automatisierung.

Eine gut auslesbare Zukunft bei wirkungslosem Rückweg stützt nur
Vorhersagbarkeit. Eine bessere letzte Position ohne Verbesserung des
Umschaltens lässt das Reihenfolgeproblem offen. Verfolge beide Befunde
getrennt weiter.

## 5. Weitere Regionen als prüfbare Funktionshypothesen

Gib jeder Kandidatenpopulation zuerst einen neutralen Namen. Baue einen
Vergleich mit gleicher Zellzahl, gleicher Eingabeinformation, gleichem
Zeitbudget und derselben Anzahl erreichbarer Synapsen. Prüfe jede
Population zunächst am einfachen Kern und dann am bestbelegten geteilten
Kern. Ändere pro erster Gegenüberstellung nur eine vermutete Ursache.

### Priorität 3 – Handlungsauswahl wie bei den Basalganglien

Zwei gleichzeitig plausible Handlungen konkurrieren. Ein früher oder
später wahrnehmbarer Hinweis entscheidet, welche Folge im aktuellen
Kontext günstig ist. Füge Fälle hinzu, in denen Abwarten richtig ist.
Wechsle die Folgen nach einer längeren stabilen Phase. Untersuche
Wiederholung, Gewohnheit und Umlernen getrennt.

Lasse eine Population konkurrierende Aktivität empfangen und über
vorhandene erregende und hemmende Kontakte zurückwirken. Erfasse alle
Aktivitäten vor der äußeren Entscheidung, Doppelaktivierung, Schweigen,
Reaktionszeit, falsche Unterdrückung und Festhalten an der alten Wahl.
Vertausche die Motorports und die Zuordnung der Folgen. Vergleiche mit
unspezifischer Hemmung bei gleicher Gesamtrate. Ein äußerer Gewinnerfilter
könnte die ganze Auswahl erledigen. Lege sein Verhalten offen und prüfe
die Trennung bereits im neuronalen Signal.

### Priorität 4 – Selektive Weiterleitung wie beim Thalamus

Zeige zwei gleich informative Ströme mit widersprechenden Hinweisen.
Mal entscheidet der eine, mal der andere. Tausche Quelle, Ort,
Signalstärke und Zeitpunkt unabhängig vom gefragten Inhalt. Vergleiche
direkte Wege, einen gemeinsamen lernenden Zwischenbereich und mehrere
verteilte Zwischenwege mit gleicher Kapazität. Zähle die zusätzliche
Verzögerung jedes Weges.

Ändere denselben Reiz einmal im relevanten und einmal im irrelevanten
Strom. Miss die Wirkung bis zur Ausgabe, den Wechsel nach einer neuen
Frage und die Robustheit gegen Ablenkung. Sperre gezielt auf- und
absteigende Verbindungen. Unterscheide selektive Weiterleitung von
pauschaler Dämpfung durch gleich starke neutrale Störung und Aufgaben,
bei denen beide Quellen gebraucht werden. Keine vom Host schaltbare
Weiche.

### Priorität 5 – Kontextbindung wie im Hippocampus

Derselbe Name bezeichnet je nach vorheriger Episode etwas anderes.
Binde Person, Ort und Reihenfolge in neuen Kombinationen. Variiere
einmalige und wiederholte Begegnung, Zeitabstand, ähnliche Konkurrenzfälle
und spätere Wiederaufnahme einer alten Episode. Ändere bei identischem
Fragetext nur den früheren Kontext. Halte ganze Bindungen zurück.

Vergleiche eine rekurrent angebundene Teilpopulation mit verteilter
Rekurrenz bei gleicher Zahl verfügbarer Zustände. Unterbrich sie getrennt
beim Einprägen, während der Ablenkung und beim Abrufen. Prüfe falsche
Verknüpfungen, Verwechslung der Episode, vollständige Rekonstruktion aus
Teilangaben und spätere Einsparung an Übung. Trenne laufende Aktivität,
schnelle Spuren und langfristige Parameter durch bereits unterstützte
Rücksetzungen. Eine externe Liste früherer Episoden bleibt unzulässig.

### Priorität 6 – Innere Regulation wie beim Hypothalamus

Prüfe, ob ein Netz nach eigenen Aktivitäts- und Belastungsverläufen zwischen
Erkunden, Handeln, Wiederholen und Ruhe wechselt. Verwende vorhandene
interne Dynamik, etwa lokale Aktivitätsspuren und Homöostase. Lege einen
neutralen Aufgabenstrom und eine Umwelt fest, in der eine Handlung das
spätere Reizangebot tatsächlich verändert. Berechne Nutzen und Lernerfolg
nur für die Auswertung.

Vergleiche identische äußere Reize bei verschiedener Vorgeschichte und
identische Vorgeschichte bei verschiedener Handlungsmöglichkeit. Spiele
einer Kontrollkopie dieselbe Reizfolge ohne Einfluss der eigenen Handlung
vor. Vergleiche die verteilte lokale Regulation mit einer gekoppelten
Population und mit bloßer Ermüdung. Miss Rückkehr aus Überaktivität und
Stille, Schwankung, Dauer der Ruhe, zielgerichtete Wiederaufnahme,
Erkundung und Gewinn auf ungeübten Übergängen. Mehr Bewegung allein
belegt keine eigenständige Motivation. Gib dem Netz keinen vom Prüfstand
berechneten Bedarf, Fortschritt, Neuigkeitswert oder Lösungsbonus vor.

### Querschnitt vor der Integration – Präfrontale Funktionen

Prüfe Arbeitsgedächtnis, Zielverfolgung, Planung und flexibles Umsteuern
als eigenständige Hypothese. Verwende ein sichtbares Ziel, eine
Unterbrechung und einen Umweg mit lokal verlockender, später ungünstiger
Option. Bei identischer aktueller Beobachtung verlangt ein anderer
früherer Zielhinweis eine andere Handlung. Ändere das Ziel erst nach
einem gemeinsamen Anfang. Halte neue Wege und längere Planungshorizonte
zurück.

Vergleiche eine länger rekurrente Population mit allgemeiner zusätzlicher
Rekurrenz, einem reinen Merkversuch und einer bekannten eingeübten
Handlungsfolge. Störe getrennt Zielaufnahme, Behaltensphase, Abzweigung
und Zielwechsel. Miss Zieltreue, unnötige Schritte, Ausdauer am alten
Ziel und Anpassung ohne erneutes Training. Bezeichne die Leistung nur
dann als Planungshinweis, wenn die Reaktion auf neue künftige Folgen
über das bloße Erinnern des Ziels hinausgeht. Keine externe Suche.

## 6. Priorität 7 – Zusammenspiel

Ein möglicher Ablauf für den Prüfstand ist unten dargestellt. Die Pfeile
im inneren Netz stehen für untersuchbare neuronale Projektionen. Die
genaue Lage und Richtung sind Versuchsvariablen.

~~~text
sichtbare Umwelt  ──→  Eingangsports  ──→  Kern mit H Teilpopulationen
                                             ↕      ↕       ↕
                                  Weiterleitung   Kontext   Zielerhalt
                                             ↕      ↕       ↕
                              innere Regulation ↔ Auswahl ↔ Zeitschleife
                                                    ↓
    folgende Wahrnehmung  ←──  Umwelt  ←──  freie Ausgangsaktivität
~~~

Verwende eine zusammenhängende Episode. Zwei Hinweise erscheinen in
wechselnder Reihenfolge. Eine spätere Frage bestimmt den relevanten
Hinweis. Nach einer Ablenkung ist zwischen zwei Handlungen zu wählen.
Eine unerwartete Folge zwingt zur Korrektur. Ein früheres Ziel bestimmt,
ob anschließend fortgesetzt oder gewechselt werden soll. Prüfe jede
Teilfähigkeit separat, ehe du die gesamte Episode bewertest. Halte neue
Kombinationen mehrerer bekannter Anforderungen zurück.

Beginne mit zwei Faktoren, etwa Aufteilung H und Zeitschleife Z. Baue alle
vier Graphen mit demselben Gesamtbudget. Frei werdende Zellen und Kontakte
kehren in die neutrale Kernpopulation zurück. Für eine vorab bestimmte
Erfolgsquote Y ist die Wechselwirkung pro Start

~~~text
I = Y(H,Z) − Y(H,ohne Z) − Y(1,Z) + Y(1,ohne Z)
~~~

Berichte die vier Ausgangswerte, das Intervall für I und mögliche
Boden- oder Deckeneffekte. Eine positive Wechselwirkung kann trotz
schlechter absoluter Leistung entstehen. Prüfe weitere Paare entlang
konkreter Fehlermuster, etwa Kontext mit Weiterleitung oder Zielerhalt
mit Handlungsauswahl. Prüfe zum Schluss das gemeinsame Modell, eine
gleich große homogene Kontrolle, die kleinste erfolgreiche Kombination
und das Weglassen jeder Region einzeln. Falls zwei Regionen einander
ersetzen könnten, prüfe ihren gemeinsamen Ausfall.

Unterscheide den akuten Eingriff im fertig trainierten Netz, ein von
Anfang an ohne diese Region gelerntes Netz und das Lernen nach Ausfall.
Damit trennst du aktuelle Abhängigkeit, alternative Entwicklung und
Kompensation. Suche bei allen drei nach Kosten für andere Fähigkeiten.
Eine neue gemeinsame Fähigkeit erfordert erfolgreichen Transfer der
ganzen Episode und einen nachvollziehbaren Beitrag der beteiligten Wege.

## 7. Wann liegt Spezialisierung vor?

Prüfe für jede benannte Rolle mindestens eine konkurrierende Erklärung.
Beobachte den untrainierten Graphen, erste Teilerfolge, vollständigen
Erwerb, späteres Lernen und Wiedererlernen. Trenne durch den Bau
bevorzugte Rollen von solchen, die erst im Lernverlauf sichtbar werden.

1. **Beobachten.** Protokolliere Größe, tatsächliche Verzahnung, Wege
   und Verzögerungen, Polaritäten, aktive Kontakte, Signalstärke,
   Zeitverläufe und Lernänderung je Bereich. Ermittle auf Entwicklungsdaten,
   wo und wann sich eine Rolle erkennen lässt. Erlaube, dass dieselbe
   Rolle je Start an einer anderen Stelle oder verteilt auftritt.
2. **Vorhersagen.** Lege die Zuordnung von Aktivitätsmuster, möglicher
   Funktion und erwarteter Ausfallwirkung vor der Prüfung fest. Bei
   datengetriebener Gruppierung lerne die Grenzen nur aus unabhängigen
   Beispielen. Prüfe neue Aufgaben, Umkehrungen und Zeiten. Bewerte
   zufällig beschriftete und untrainierte Graphen mit derselben Suche.
3. **Eingreifen.** Schwäche oder sperre Kontakte einer Richtung in
   steigenden Dosen. Vergleiche mit gleich vielen zufälligen Kontakten,
   passend zu Aktivität, Gewicht, Vorzeichen, Verzögerung und Grad.
   Prüfe Scheineingriff, Rücknahme und unterschiedliche Zeitfenster.
   Sichere, dass ein Eingriff funktioniert und das Netz noch antwortet.
4. **Unterscheiden.** Zeige etwa, dass Eingriff X besonders die Zeitwahl
   und Eingriff Y besonders die Kontextwahl beeinträchtigt. Vergleiche
   den Unterschied der beiden Effekte direkt. Kontrolliere die
   Ausgangsschwierigkeit. Ein allgemeiner Zusammenbruch nach Trennen
   eines Engpasses belegt vor allem Abhängigkeit von diesem Weg.
5. **Wiederholen.** Prüfe, ob die Vorhersage bei neuen Initialisierungen,
   vertauschten Anschlüssen und einer zweiten Aufgabenform gilt. Berichte
   auch Rollenwechsel, Redundanz und Fälle ohne erkennbare Trennung.

## 8. Entscheidungen, Aufwand und Nachprüfbarkeit

Lege für jede Stufe vor Öffnung des Tests ein kurzes versioniertes
Versuchsprotokoll ab. Benenne Hauptvergleich, Richtung, unabhängige
Einheit, kleinsten nützlichen Unterschied, tolerierbare Einbußen,
Störbedingungen, Fallzahlbegründung, technische Ausschlüsse und
Entscheidungsregel. Kennzeichne Entwicklung, Bestätigung und spätere
Erklärung getrennt.

- Paare über Initialisierung, Eingaben, Folge, Startbelegung, Zeit und
  Störungen. Ziehe Graph, Präsentationsfolge und Eingriffe aus getrennten
  dokumentierten Zufallsströmen. Ändert sich die Kantenliste, belege,
  welche Gewichte und Randbedingungen tatsächlich gepaart bleiben.
- Nutze unabhängige Startfamilien für Unsicherheitsintervalle. Halte
  zusammengehörige Welten, Reihenfolgen, Wiederholungen und Zeitpunkte
  beim erneuten Ziehen zusammen. Gib die Einzelwerte aller Starts,
  gepaarte Unterschiede und Intervalle aus. Korrigiere mehrere
  bestätigende Vergleiche oder friere genau einen Vergleich aus einem
  offenen Entwicklungsfeld für neue Daten ein. Keine Auswahl des
  besten Modells auf seinem späteren Test.
- Miss Zell- und Kontaktzahl, zusätzliche Parameter und Zustandswerte,
  Optimiererspeicher, aktive Synapsen, Ereignisse, Schritte, Updates,
  gelesene Beispiele, Antwortlatenz, reale Laufzeit und Spitzenspeicher.
  Vergleiche zunächst bei gleichem Baubudget, anschließend bei gleicher
  Rechenzeit oder Arbeit. Ereigniszahlen sind ein Aufwandsmaß.
  Energieaussagen erfordern eine eigene Messung.
- Zeichne für jedes H den Erhalt gegen das Lernen von B und den
  Transfer gegen die Kosten. Zeige getrennte Kurven für Kopplung,
  Verzögerung und Störstärke. Markiere unmögliche, ausgefallene und
  nicht eindeutig entscheidbare Bedingungen unterschiedlich.
- Ein Vorteil braucht einen ausreichenden Effekt bei tragfähigem
  Erstlernen, Neulernen und Transfer. Ein Intervall, das sowohl einen
  relevanten Vorteil als auch einen relevanten Nachteil zulässt, lässt
  die Frage offen.
  Begrenze Gleichwertigkeitsaussagen auf ausreichend enge Intervalle.
  Halte technische Fehler und inhaltliche Misserfolge auseinander.

## 9. Konkrete Arbeitsfolge und Abnahme

**Erster Arbeitsblock.** Erzeuge eine Tabelle aller sieben H mit den
realisierbaren Kopplungen und den tatsächlich exportierten Graphdaten.
Teste falsche Budgets, fehlende Ports, Doppelkontakte, unerreichbare
Bereiche, Richtungsfehler und identische Exporte bei gleichem Start.
Lege den Test für eine lediglich beschriftete H = 1-Referenz und die
Wiederholung des Reihenfolgearchivs ab. Committe und pushe diesen
prüfbaren Stand.

**Entwicklung.** Beginne mit vier neuen, vorab reservierten
Startfamilien, etwa 19081 bis 19084 nach Kollisionsprüfung. Prüfe zuerst
Erwerb und Kosten bei H = 1 und eine geteilte Variante. Dann untersuche
bei gleichem Budget H = 1 und sechs geteilte Größen mit jeweils vier
Brückenzahlen, also 25 Grundbedingungen pro Start vor weiteren Kontrollen.
Führe Größenverhältnisse, Lernregeln und alternative Topologien in
getrennten, begründeten Teilvergleichen ein. Halte die ungeteilte
Referenz in jeder Reihe. Registriere eine geänderte Größe separat, falls
die Referenz keinen auswertbaren Erwerb zeigt.

**Bestätigung.** Wähle anhand der Entwicklung einen nachvollziehbaren
Vergleich. Fixiere Protokoll, Code, Zufallsströme und neue Starts in Git
vor dem ersten Bestätigungslauf. Beginne dann mit der zeitlichen
Seitenschleife. Prüfe danach Handlungsauswahl, Weiterleitung,
Kontextbindung, Regulation und präfrontale Funktionen, schließlich das
Zusammenspiel. Wenn eine Variante scheitert, sichere den Befund und die
aussagekräftigste Gegenprobe. Andere Regionen können am einfachen Kern
weiter untersucht werden.

**Lieferumfang je Stufe.** Hinterlege ausführbare Befehle, Tests,
Konfigurationen, Prüfsummen, kompakte Rohantworten oder verlustfrei
nachvollziehbare Archive, Kosten und eine lesbare Auswertung. Ordne
allgemeine Mechanismen und den Forschungsstand NERVA zu, konkrete
Token-Versuche Nerva_Tokens und beweisbare Graphgrenzen bei Bedarf
NERVA_Math. Verlinke feste Revisionen zwischen den Projekten.
Bewahre fremde Änderungen. Committe und pushe regelmäßig abgeschlossene,
geprüfte Zwischenstände auf den vereinbarten Entwicklungsbranch.
Kontrolliere, dass lokale und entfernte Revision übereinstimmen.

Beende jede Stufe mit einer Entscheidungstabelle.

| Frage | Erforderliche Antwort |
|---|---|
| Was wurde tatsächlich verändert? | Exportierte Struktur, Lernweg, verfügbare Information und Kosten relativ zur Referenz |
| Was gelang dadurch besser oder schlechter? | Effekt, Intervall, Nenner, Ausfälle, Erstlernen, Erhalt, Neulernen und Transfer |
| Wodurch könnte es wirken? | Zeitlich passende Beobachtung, gezielter Eingriff, Gegenprobe und Rücknahme |
| Was ist noch offen? | Stärkste verbleibende Alternativerklärung und kleinster unterscheidender Folgeversuch |
| Was bleibt im Modell? | Einfachste hinreichende Variante, nur bedingt nützliche Komponenten und verwerfbare Zusätze |

Die zentrale Antwort soll benennen, **unter welchen Bedingungen Aufteilung
Interferenz reduziert, wann Kommunikation dafür nötig wird und welche
zeitlich oder funktional spezialisierten Wege einen eigenen messbaren
Beitrag leisten**. Halte für jede behauptete Wirkung fest, welches
Experiment sie widerlegen könnte.

[graph]: https://github.com/SirGator/Nerva-Token/blob/7da60ed05549dc08a7a7e8c5595f5e9504a83289/src/model/neural_token/regions.rs
[train]: https://github.com/SirGator/Nerva-Token/blob/7da60ed05549dc08a7a7e8c5595f5e9504a83289/examples/neural_dialog/train.rs
[loss]: https://github.com/SirGator/Nerva-Token/blob/7da60ed05549dc08a7a7e8c5595f5e9504a83289/docs/benchmarks/dialog-words-category-pairs.md
[order]: https://github.com/SirGator/Nerva-Token/blob/7da60ed05549dc08a7a7e8c5595f5e9504a83289/docs/benchmarks/dialog-roles-order.md
[interrupt]: https://github.com/SirGator/Nerva-Token/blob/7da60ed05549dc08a7a7e8c5595f5e9504a83289/docs/benchmarks/dialog-interruption.md
[bridges]: https://github.com/SirGator/NERVA_Math/blob/ca119a7505f58518b9591f8225b7b42aa77f7a30/docs/bridge-budget.md
[groups]: https://github.com/SirGator/NERVA_Math/blob/9c04a537991e4584fc0a02a3fff8c26fde3d68d8/Token/Research/GroupRetention.lean
[paths]: https://github.com/SirGator/Nerva-Token/blob/7514813471f878745f1de2c2e8e56c566e1501be/docs/benchmarks/hemispheres/README.md
