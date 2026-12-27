# Von NERVA Token zu Sensory · Befunde H70–H102

**Gemeinsam prüfen lassen sich die Identität von Ein- und Ausgängen, der
zeitliche Verlauf eines Reizes und seine Wirkung auf die Entscheidung.**
Die Messwerte unten stammen aus Token-Versuchen. Eine Übertragung auf Sensory
lässt sich mit tatsächlichen Bildsignalen und Motorantworten prüfen.

## Welche Implementierungen wurden verglichen?

| Stand vor dem gemeinsamen Portversuch | Zustand und Lernen | Beobachtung und Rückweg |
|---|---|---|
| [Token, dfb3441][token] | Kontinuierliche Aktivität und eine kurzlebige Spur je Kante. Im Fast-Pfad bestimmt jede Quelle lokal den [Schreibzeitpunkt][release]. Das [Training][training] nutzt den Vorhersageverlust und differenziert durch die ausgeführten Übergänge. | Seit H101 je Token eine Eingabe- und eine Ausgabezelle. Vier Ticks je Impuls. Ausgabeaktivität geteilt durch 0,125, dann Softmax. Bei freier Erzeugung wird das gewählte Token zur nächsten Eingabe. |
| [Sensory, e246c2b][sensory] | Ereignisse mit Zeitstempeln, Zellpotenziale, Refraktärzeiten und verzögerte Ankünfte. Im rekurrenten Standardmodell wirkt [Pair-STDP](../../src/learning/pair_stdp.rs), bei automatischer Auswahl mit Neuromodulation oder hippocampaler Architektur die Dreifaktorregel. | [Bildraten][sensor] erzeugen Impulse. Der [Decoder][decoder] wertet Motorimpulse im Zeitfenster aus. Interne Motorkanten und Kopien [tatsächlich ausgeführter Aktionen][copies] bilden zwei getrennte Rückwege. |
| [Framework, e12bd0c][framework] | Der [iterative Pfad](../../src/runtime/iterative/execution.rs) und die [Ereignissimulation](../../src/runtime/simulation.rs) besitzen jeweils eine eigene Zeitbasis und Zustandsfortschreibung. | [Mapping](../../src/nerves/mapping.rs) bindet Kanäle an Fasern. [Routing](../../src/nerves/routing.rs) berücksichtigt deren Verzögerungen und Verstärkungen. |

Die [Token-Abhängigkeit][token-build] und die [Sensory-Abhängigkeit][sensory-build]
referenzieren das jeweils benachbarte Framework. Zur Reproduktion alle drei
Revisionen nebeneinander als `Nerva_Tokens`, `NERVA_Modell` und `NERVA`
auschecken. Die früheren Messungen verlinken teils eigene Versionsstände.
Der zusätzliche Versuchszweig `research/adaptive-motor-checkpoint`
(74ae071) betrifft das separate Programm unter
`research/action_effect/debian_goal_choice/adaptive_motor`. Für das
visuelle Modell gilt das [Modellarchiv auf main][checkpoint].

## Zustand, Zeit und gezielter Abruf

| Nachweis | Ergebnis im Versuch | Übertragbare Kontrolle |
|---|---|---|
| [H70-A][a], [B][b], [B2][b2] | B erreicht nach 1.024 Ablenkungen und Aktivitätsreset 9.222/9.600 Antworten, nach zusätzlicher Spurlöschung 3.200. Die Schreibzeitpunkte waren in B vorgegeben. B2 scheitert an täuschend ähnlichen Einträgen trotz Rollenlabels. | Aktivität, Spuren und zugespielte Hilfsinformation separat manipulieren. |
| [H70-C][c] bis [F][f] | Bei reinem Zerfall bleiben 88,58 % nach 1.024 Tokens richtig, bei laufender Schreibung 31,17 %. [D][d] schützt frühe Inhalte auf Kosten späterer. [E][e] zeigt Fehler beim Ersetzen. Gemeinsames Lernen in F erfüllt das Änderungskriterium auf 9/10 neuen Graphen bei 0 und 16 Tokens. Bei 64 fällt die Quote unter 2 %. | Neuen Reiz aufnehmen, frühere Information erhalten und falsche Zuordnung ersetzen getrennt bewerten. |
| [H70-G][g], [H][h], [I][i] | Angepasstes Lesen senkt bei 64 Tokens den vollständigen Erfolg von 21,91 auf 8,44 %. Mehrere Trainingsgraphen führen zu fast offenem Lesen. Die zusätzliche lokale Übertragungsdynamik erreicht 28,34 % gegenüber 29,27 % bei offenem Lesen. | Rezeptordynamik, Hemmung und Modulation gegen eine unveränderte Grundregel prüfen. Die Token-Regeln modellieren andere Zustände als die chemische Modulation der Ereignissimulation. |
| [H70-J][j], [K][k], [L][l] | Bei offenem Lesen bleiben nach 64 Tokens 53,26 % der Vierergruppen korrekt, bei Schreibpause 96,51 %. Mehr verschiedene Trainingsfolgen helfen bei neuen gemischten Ablenkungen. Periodische Blöcke senken in L vollständige Änderungen von 60,11 auf 2,60 %. Lokale Dämpfung vermeidet dort Sättigung und verfehlt das Verhaltensziel. | Identische, neu geordnete und periodische Bildfolgen mit kontrollierter Ereignismenge testen. |
| [H70-M][m], [N][n], [O][o] | Der lokale Korrekturhinweis hängt von der Position ab. Die Prognose verliert nach Ablenkung an Trennkraft. Umverteilung derselben Schreibmenge gewinnt 389 und verliert 344 Fälle unter 38.400. Kein Graph erfüllt das Hauptkriterium. | Bei gleicher Gesamtänderung gewonnene und verlorene Entscheidungen einzeln zählen. |
| [H75–H81][clock], [H82][fast] | Gleiche Zustände und Übergänge ergeben dieselben Ausgaben über Paketgrenzen. Nach 64 gemischten Ablenkungen gelingen 994/1.200 Fälle bei einem Schreibvorgang pro vier Schritte und 357/1.200 bei Schreibung in jedem Schritt. In H82 erreicht die schnelle lokale Freigabe 73,25 %, die feste Phase 82,75 %. | Reizdauer, interne Uhr, Schreibfreigabe und Zeitpunkt der Beobachtung getrennt variieren. |
| [H83][prediction], [H84][delay] | Kein verlässlicher Vorteil der Prognose. Nach 64 ruhigen Schritten und Aktivitätsreset erkennt eine für späte Abfragen trainierte Auslese den alten Wert bei passendem Schlüssel zu 62,05 % nach gemischter und 64,56 % nach periodischer Ablenkung. Ohne Spurenlesen sind es 33,33 %. Spontane Reaktivierung bleibt offen. | Nach derselben Pause einen passenden, einen fremden und keinen Reiz vergleichen. |

Der [Tokenstrom][stream] verwaltet zusätzlich noch laufende Reize und
lokale Detektoren. Ein neues Stromobjekt verliert diese Informationen.
Ein Trainingsarchiv beginnt an einer Sequenzgrenze. In Sensory muss
eine Fortsetzung außerdem ausstehende Ereignisse, Sensorhistorie,
Decoderfenster und Aktionskopien berücksichtigen. Eine bloße Liste
von Port-IDs reicht für keine der beiden Fortsetzungen.

## Lernen, Transfer und nutzbare Ausgabe

| Nachweis | Ergebnis im Versuch | Übertragbare Kontrolle |
|---|---|---|
| [H85][story], [H86][general] | 1.440/1.440 exakte Fortsetzungen in einer kontrollierten Sieben-Token-Aufgabe. Mit zufällig gezogenen Zwischensätzen und ausgelassener Kombination bleiben 15,56 %. Im Größenvergleich mit neuen Seeds gewinnen 6/10 statt der geforderten 8/10 mindestens fünf Punkte. | Ganze Kombinationen und neue Abläufe zurückhalten. Eingabeenergie und Auslesebreite mitführen. |
| [H87–H93][scale] | Der kurze Ressourcenversuch erreicht eine Million Zellen. Der Qualitätsversuch reicht bis 10.000. [Reihenfolge][order] und [adaptive Auswahl][selection] verfehlen die Konsistenzschwellen. Die direkte Prüfung von H90, H91 und H93 bleibt offen. | Rechnerzeit, Speicher, Zahl bewerteter Ziele und zusätzliche Auswahlkosten getrennt ausweisen. |
| [H94][lm], [H95][probe], [H96][reference] | In H94 sinkt die Test-NLL auf 0,714 Nats je Ziel. Abschalten der Schreibung verändert die Zahl der Verbtreffer im langen Lauf nicht. In H95 erkennt eine gesondert trainierte Auslese 178/192 Verben aus denselben Merkmalen, der native Kopf 24/192 unter acht Verben. In H96 löst der kleine Transformer bei gleichem Datenbudget 96/96 Paare, Fast 0/96. | Messung im Kern, am nativen Ausgang und bei der ausgeführten Handlung getrennt berichten. |
| [H97][pair], [H98][fit] | [Gemeinsame Batches][batches] allein ergeben 0/96 vollständige Paare. Mit Paarverlust und zusätzlicher Vorwärtsrechnung gelingen 10/96. Nach separatem Fit bleiben von 28 Paaren beim gemeinsamen Lernen sieben, mit einem Zehntel der Lernrate 26 bei höherem Gesamtverlust. | Lernbedingungen und Zusatzkosten offenlegen. Fähigkeiten unmittelbar vor und nach jeder Phase erneut messen. |
| [H99][out], [H100][in] | Beide festen Ausgaben im Ring verfehlen die trainierbare Referenz. Blockieren der Rückkanten vor oder nach Training verändert den Verlust in entgegengesetzte Richtungen. Der feste Code mit 16 aktiven Eingängen löst mit Paarverlust 7/96 Paare. Die [ON/OFF-Variante][onoff] nutzt einen festen Referenzwert. | Rückwege ab Trainingsbeginn und nachträglich blockieren. Visueller Kontrast verwendet das vorige Bild. |
| [H101][direct], [Paarversuch][direct-pairs] | Die direkte Dreiphasenvariante wählt auf den Geschichten 4.224-mal den Punkt. Zellbias senkt den Verlust, alle 192 Verben bleiben falsch. Bei Buchtext liegt Direct mit 4,536 Nats nahe dem Unigramm mit 4,533. Auch der direkte Festgraph mit Paarverlust löst 0/96 Paare. | Häufigstes Ausgangssignal, Schweigen, Verteilung und vollständige richtige Handlungswechsel ausweisen. |
| [H102][reach], [Wachstum][growth], [Matrixaufgabe][matrix] | Alle 54.675 Portpaare sind verbunden. Bei Tick 4 reagieren 98,10 %, bei mindestens 0,0001 Aktivitätsänderung 26,98 %. 1.536 Relais erzeugen keine neue Erreichbarkeit zwischen alten Zellen. Kurze Wege und Präfixtraining treffen bei acht Tokens explorativ 95/96 unbekannte Präfixfälle. Die Verteilung verfehlt das Ziel. | Gerichtete Wege, Ankunftszeit, Signalgröße und Wahl messen. Ein Relais parallel zu einer bestehenden Kante kann getrennte Komponenten nicht verbinden. |

Im separaten [H96-Phasenversuch][phases] mit lokaler Oja-Regel,
Relaiswachstum und Pruning entstehen je Graph 64 Relais. Nach der
Stabilisierung fehlen 512 Kanten gegenüber dem Zwischenstand. Alle
Phasenvarianten lösen 0/96 Verbpaare.
Die kurzfristige Fast-Schreibung bleibt auch beim Einfrieren der
Struktur aktiv.

Die H70- und H75–H100-Studien verwenden verschiedene Versuchsarchitekturen
und Auslesehilfen. H101 führt die vollständig direkten Ein- und Ausgänge
ein. Die Prozentzahlen erlauben keinen gemeinsamen Leistungsvergleich.
H71–H74 bleiben als eigenständige Aussagen zu Halluzinationen,
adaptiver Tiefe, Effizienz und Sampling durch diese Reihe ungeklärt.

## Kleinster gemeinsamer Porttest

1. **Bindung.** Im [rekurrenten Sensory-Aufbau][topology] ergeben
   8 × 8 Grauwerte, 32 Kernzellen und Tastaturlayout A/D 64
   visuelle Eingänge, zwei Motorausgänge und zwei Aktionskopien.
   Auch die Kopien tragen die Rolle `Sensory`. Deshalb die Eingänge
   über die Sensorwurzel und `Mapping::sensory_fiber` bestimmen,
   Motorausgänge in Tastenreihenfolge gegen `motor_fibers` prüfen.
   A und D haben die [Kanalnummern][keys] 1 und 3. Nach einer
   Graphänderung die aktuellen Zeilen aus stabilen IDs neu auflösen.
2. **Beobachtung.** Je zwei identische Läufe mit und ohne Zwischenablesung
   vergleichen. Im Tokenpfad bleibt [observe][stream] zeitneutral.
   In Sensory ermöglicht [step_with_motor_prefix][prefix] eine Messung
   innerhalb eines gehaltenen 50-ms-Bildes. Das Bild dabei genau einmal
   kodieren. Mehrere gleichzeitig eintreffende Sensorimpulse müssen
   mitsamt Ankunftszeit und Amplitude erhalten bleiben.
3. **Wirkung.** Die native Entscheidung sowie getrennt die Rückwege
   [Motorzelle und bestätigte Aktionskopie][feedback] beobachten.
   Für echte neue Kontakte [lokale Bildung](../../src/development/formation.rs)
   gegen [paralleles Relais](../../src/training/neurogenesis.rs) prüfen.
   Eine korrekte Kanalbindung allein belegt noch keine neue Fähigkeit.

[token]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/src/model/neural_token.rs
[release]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/src/model/event_stream/activity.rs
[training]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/src/model/fast_training/language.rs
[stream]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/src/model/event_stream.rs
[token-build]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/Cargo.toml
[sensory]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model.rs#L360-L457
[sensor]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model/sensory.rs
[decoder]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/nerva-qemu/src/motor_decoder.rs#L170-L251
[copies]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model.rs#L1638-L1654
[checkpoint]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model/checkpoint.rs
[sensory-build]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/Cargo.toml
[topology]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model/topology.rs#L16-L170
[keys]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/nerva-qemu/src/keyboard.rs#L15-L46
[prefix]: https://github.com/SirGator/NERVA_Modell/blob/e246c2b00bbd5f1711b0fd340dbb507e673ac136/Modell/src/model.rs#L1571-L1614
[framework]: https://github.com/SirGator/NERVA/blob/e12bd0c0f0bd710435e0f4f2c3d8133e4f073889/src/runtime/mod.rs
[a]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-matrix.md
[b]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-edge.md
[c]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-diagnosis.md
[d]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-local.md
[e]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-update.md
[f]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-joint.md
[g]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-read.md
[h]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-multigraph.md
[i]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-dynamics.md
[j]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-continuous.md
[k]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-diversity.md
[l]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-repetition.md
[m]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-novelty.md
[n]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-prediction.md
[o]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-credit.md
[b2]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h70-stream.md
[clock]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h75.md
[fast]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h82.md
[prediction]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h83.md
[delay]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h84.md
[story]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h85.md
[general]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h86.md
[scale]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h87-93.md
[order]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h88.md
[selection]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h89.md
[lm]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h94.md
[probe]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h95.md
[reference]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h96-reference.md
[pair]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h97.md
[fit]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h98.md
[batches]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h97-pair-order.md
[out]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h99.md
[in]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h100.md
[onoff]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h100-sensory.md
[feedback]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h99-sensory.md
[direct]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h101-training.md
[direct-pairs]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h101-pair.md
[reach]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h102-reachability.md
[growth]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h102-growth.md
[matrix]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h102-matrix.md
[phases]: https://github.com/SirGator/Nerva-Token/blob/dfb344161bda1a0b05f3d39af8267eb8447d7a6c/docs/benchmarks/h96-phases.md
