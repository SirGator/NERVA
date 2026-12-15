# Architekturaudit vor der Framework-Migration

Stand 15. Dezember 2026, LR-0074. Die Referenz umfasst drei voneinander
versionierte Arbeitsbäume. Die folgenden Verträge beschreiben den Bestand
**vor** der Migration. Die Einstufung bezeichnet den Umfang der
Regressionsprüfung und gibt keine Zusage über künftige API-Versionen.

| Repository | Geprüfte Revision | Rolle |
|---|---|---|
| NERVA | `33cc6086212a30bb68d8ae4c9fd242e72dd69b1e` | Rust-Bibliothek mit zwei Konstruktionswegen und einem Ereigniskern |
| [NERVA_Modell](https://github.com/SirGator/NERVA_Modell/tree/91c54cfbcd88d6eb1c68bd3432c0904b7059d8a0) | `91c54cfbcd88d6eb1c68bd3432c0904b7059d8a0` | Gerätemodell, Debian-Labor, Versuchsaufbau, Auswertung und Referenzdaten |
| [NERVA_Math](https://github.com/SirGator/NERVA_Math/tree/ac4b7145dd964c83d463822b5ec967b61c7b1ae9) | `ac4b7145dd964c83d463822b5ec967b61c7b1ae9` | Lean-Modelle, Untersuchungsberichte und Wissenskarte |

**Zentrale Entscheidung.** Das Framework muss sowohl ein räumliches
`NervousSystem` als auch eine explizit konstruierte `Simulation<R>`
betreiben können. LR-0073 und LR-0074 verwenden verschiedene Wege.
Schon die Umwandlung der ersten Architektur in eine Folge einzelner
Regionsaufrufe könnte den Startgraphen ändern. Eine gemeinsame Verwaltung
sollte die jeweilige Konstruktion, Uhr und Lernregel erhalten.

## Abhängigkeiten und Zuständigkeiten

Die Bibliothek `nerva` 0.1.0, Rust-Edition 2024, hat im Standardbau keine
externen Crate-Abhängigkeiten. Die Schalter aus [Cargo.toml](../Cargo.toml)
lassen sich einzeln anwählen.

| Feature | Wirkung und Abhängigkeit | Migrationsrisiko |
|---|---|---|
| Standard | CPU, Ereigniswarteschlange, Graph, lokale Regeln, räumliches System und Geräte | Neue Pflichtabhängigkeiten würden alle Anwender betreffen. |
| `development` | Entwicklungsregeln, Ressourcen, Retina und Relay sowie Erweiterungen an `system` | Aktiviert zusätzliche Typen und Konfigurationsfelder. Konkrete Mechanismen und Parameter pro Versuch festhalten. |
| `diagnostics` | Macht `debug` und `metrics` öffentlich. Ohne Schalter bleiben diese Module intern. | Messung darf Ereignisse weder erzeugen noch neu sortieren. |
| `visualization` | CSV- und JSON-Ausgabe | Export außerhalb des Simulationspfads halten. |
| `checkpoint` | Optionales `serde` 1 mit Derive für unterstützte Zustände | Die Kompatibilität hängt auch von Regeltyp, Backend, Features und dem Format des Hosts ab. |
| `cuda` | Optionales `cudarc` 0.19.9 mit dynamischem Laden und NVRTC für CUDA 12.8 | Separater numerischer Pfad. Ein erfolgreicher Build belegt keine Gleichheit zur CPU. |

Im Modell-Repository bindet `Modell` (`nerva-vm`) den Kern über den Pfad
`../../NERVA` mit `development` und `checkpoint` ein.
`nerva-qemu` betreibt die Verbindung zur VM. Der Forschungshost
`research` (`nerva-research`) nutzt beide sowie den Kern mit zusätzlichen
Diagnosen. Ein Modell-Commit allein fixiert damit die simulierte Dynamik
nicht. Bei Replays alle Pfadabhängigkeiten und den tatsächlichen
Feature-Satz erfassen. Der Kern kennt weder QEMU noch die Aufgaben.

Die [Lean-Sammlung](https://github.com/SirGator/NERVA_Math/blob/ac4b7145dd964c83d463822b5ec967b61c7b1ae9/research/lean/Research/Scaling.lean)
mit Lean und Mathlib 4.36.0 ist ein unabhängiges Prüfmodell. Beispielsweise
liefert `Locality.delay_floor` eine Laufzeituntergrenze,
`RegionalMass.vertex_total` und `edge_total` prüfen Summen bei normierten
Gewichten. Für ihre Anwendung muss der Versuch jeweils die vorausgesetzte
Zeit- oder Gewichtskonvention erfüllen. Es besteht keine automatische
Korrespondenz zwischen den Lean-Objekten und einem Rust-Zustand.

## Öffentliche Schnittstellen am Ausgangspunkt

Die Einstiegspunkte stehen in [src/lib.rs](../src/lib.rs). Für die
vollständigen Signaturen der gewählten Features dient
`cargo doc --locked --offline --all-features --no-deps`. Die Tabelle benennt
die für den Umbau relevanten Aufrufgrenzen.

| Bereich | Öffentliche Schnittstellen | Einordnung |
|---|---|---|
| Werte und Parameter | `primitives`, `math::Position3D`, `config::{NetworkConfig, RuntimeConfig, NeuronConfig, LearningConfig, HomeostasisConfig, IntrinsicDynamicsConfig}` | Basiskontrakt. IDs, Position, exakte Zeit in µs, Distanz, Zerfall und validierte Parameter erhalten. |
| Graph | `core::{Network, Neuron, Synapse, Spike, Polarity}`, `Network::new`, `add_neuron`, `add_synapse`, `incoming_synapses`, `outgoing_synapses` | Basiskontrakt. Nach Übergabe an die Simulation laufen Änderungen über ihre Methoden. |
| Numerik | `compute::ComputeBackend::{advance_neurons, integrate_neurons}`, `CpuCompute`, optional `CudaCompute` | CPU als Referenz. Backend verarbeitet geordnete dichte Daten. Graph, Zeitplanung, Leitung und Lernen verbleiben in der Laufzeit. |
| Laufzeit | `runtime::Simulation<R>`, `new`, `from_config`, `with_compute_backend`, `with_utility_rule`, `schedule_external_input`, `schedule_chemical_release`, `step`, `run_until`, `run` | Basiskontrakt. Zeitpunkte, Reihenfolge, Berichte und Fehler bleiben beobachtbar. |
| Lernen | `learning::{PlasticityRule, NoPlasticity, PairStdp, SpatialPlasticity, UtilityRule, LocalHomeostasis, IncomingCompetition}` | Die Regelgrenze bleibt erhalten. `SpatialPlasticity` führt lokale Regeln je postsynaptischer Zelle. Die Wirkung jeder Regel bleibt Untersuchungsgegenstand. |
| Chemie | `neuromodulation` mit `ChemicalConfig`, `ReleaseProfile` und `ReceptorProfile` | Optionaler Mechanismus mit eigenem zeitlichem Zustand. |
| Räumlicher Aufbau | `NervousSystem`, `SystemConfig`, `Region`, `RegionId`, `RegionConfig`, `LinkConfig` aus `system` am Crate-Einstieg | Zweiter zu erhaltender Konstruktionsweg. Er besitzt eine `Simulation<SpatialPlasticity>` und zusätzliche Zustände. |
| Peripherie | `io::{Receptor, Effector, ChannelId}`, `roots::{Root, RootChannel, RootRegistry}`, `nerves`, `transduction::{SensoryTransducer, MotorTransducer}` | Kanäle, feste Faserzuordnung und Übersetzung äußerer Werte. Diese Grenze gilt für Geräte. Interne Zellen kommunizieren über den Graphen. |
| Entwicklung | `development`, `NervousSystem::with_directed_growth`, `with_radial_growth`, `with_development_field`, `with_tissue_regulation` | Experimentell. Kandidatenauswahl, Wachstumsfenster, Abbau, Versorgung, Retina und Relay getrennt protokollieren. |
| Beobachtung | `runtime::ObservationEvent`, `event_log`, `drain_event_log`, `debug::NetworkSnapshot`, `metrics`, optional `visualization` | Beobachter lesen Resultate. Das Leeren eines Protokolls beeinflusst weitere Leser. |
| Versuchsaufbau | `experiment::{ExperimentRunner, ClosedLoop, BitWorld, run_m0_study}` | Referenzstudie M0 mit eigener Umgebung und Auswertung. Ihre Konventionen gehören zum Versuch. |

## Zwei Konstruktionswege und ihre Uhren

### Explizites Netz

1. Der Host setzt Zellen und Kanten mit Identitäten, Parametern, Ort,
   Gewicht und Verzögerung ein. `Simulation::new(network, rule, runtime,
   distance_decay_length)` übernimmt den Graphen.
2. Der Scheduler ordnet Ereignisse nach `SimTime` und bei gleichem Zeitpunkt
   nach Einfügereihenfolge. `step()` liefert je bearbeitetem Zeitpunkt
   einen `BatchReport` oder bei leerer Warteschlange `None`. Eingaben in
   die Vergangenheit oder an bereits abgeschlossene Zeitpunkte sind ungültig.
3. `run_until(t)` schließt Ereignisse bei `t` ein. Bei Stille bleibt
   `current_time()` am letzten Ereignis. Ein zusätzlicher Takt zum
   Erreichen der Frist würde die Fortsetzung verändern. Für wiederkehrende
   Wartung oder autonome Aktivität kann `run()` mit
   `RunRequiresDeadline` abbrechen.
4. Bei Eingriffen über `Simulation` die Wirkung auf unterwegs befindliche
   Impulse unterscheiden. `set_synapse_weights` lässt die bereits
   eingeplante Amplitude bestehen. Für einen Versuch mit unterbrochener
   Leitung gibt es `disable_synapses_and_cancel_arrivals`.
   Nach einem teilweise fehlgeschlagenen Ereignisschritt den Zustand über
   `is_poisoned` und `poison_reason` prüfen und den Fehler weiterreichen.

### Räumliches System

[`NervousSystem`](../src/system/mod.rs) verwaltet zusätzlich Raum,
Geburtsprofile, nächste IDs, Geräte, den abgeschlossenen Zeithorizont und
optionale Entwicklungszustände. Die Ausgangswerte von `SystemConfig`
umfassen `Smooth`, Seed 0, Fan-in 8 und Zerfallslänge 10. Chemie ist
zunächst aus. Unter `development` ist die voreingestellte Abtastperiode
für Wachstum 1.000 µs.

* Bei `spawn_regions` liegen alle neuen Felder vor der Stichprobe für
  neue Zellen vor. Die Chargengrenze beeinflusst Zufallsfolgen,
  Geburtsprofile und die Menge möglicher Partner. IDs laufen fort.
  Bereits geborene Zellen und geplante Ereignisse bleiben bestehen.
  Wiederholtes `spawn_region` ist deshalb ein eigenes Design.
* `region(id).neurons` beschreibt die erzeugte Kohorte. Das exportierte
  `system::RegionId(usize)` bezeichnet deren Index. Daneben existiert
  `primitives::RegionId(u64)`. Die beiden Typen getrennt behandeln.
  `cell_profile` liefert die Geburtsbedingungen. Für heutige weiche
  Anteile `space().influences(position)` verwenden. `Sharp` und
  `Homogeneous` sind eigene Vergleichsbedingungen. Die vorhandenen
  benannten Gewichte in `AreaField` sind eine konkrete Vorstruktur.
* `connect_regions` und `connect_bidirectional` legen explizite Synapsen
  zwischen Kohorten an. `attach_sensor`, `attach_sensor_with_transducer`
  und `attach_effector` erzeugen periphere Zellen. Bei Massenvergleichen
  periphere Zellen und Verarbeitungszellen separat zählen.
* `run_until(t)` plant Geräteeingänge, koordiniert Entwicklungsfenster
  mit dem nächsten Ereignis, verfolgt Spikes und leitet Ausgaben weiter.
  Bei gleicher Zeit wird ein fälliges Lernfenster vor dem Ereignis
  abgeschlossen. Auch nach einer stillen Frist gilt der Systemhorizont
  bis einschließlich `t` als abgeschlossen. Frühere Fristen und neue
  Eingaben bis zu diesem Horizont sind unzulässig.
* `set_learning_enabled(false)` unterbindet Lernaufrufe. Das Umschalten
  am System bereinigt Wachstumshistorie. Die Zeit läuft weiter.
  Externe Rezeptorgewichte, Transduktion und Hostzustände brauchen
  getrennte Kontrollen. Ein Vergleich mit eingefrorenem Lernen muss die
  tatsächlich verwendeten Schalter nennen.

## Determinismus und Checkpoints

| Ebene | Was die Referenz leistet | Was der Host zusätzlich sichern muss |
|---|---|---|
| Laufzeit | `same_replay_state` vergleicht den Simulationszustand ohne Beobachter und Profiling. `diagnostic_fork` hängt von der Unterstützung des Backends ab. | Dieselben Implementierungen von Backend und Utility sowie deren eventuell externe Zustände. |
| [Serde-Pfad](../src/runtime/simulation/checkpoint.rs) | Unterstützt vertrauenswürdige lokale Zustände mit CPU und den eingebauten Utility-Regeln `NoUtility`, `ExcitatoryCausalUtility`, `ExcitatoryRecruitmentUtility`. Fremde Backends und beschädigte Laufzeiten werden abgewiesen. `validate_checkpoint()` prüft Struktur, Zeit und Warteschlange. | Regeltyp und Features festhalten. `into_parts` verliert die Warteschlange. Für das komplette räumliche System mit Geräten und Entwicklung gibt es hier keinen automatischen Rundlauf. |
| [VM-Modell](https://github.com/SirGator/NERVA_Modell/blob/91c54cfbcd88d6eb1c68bd3432c0904b7059d8a0/Modell/src/model/checkpoint.rs) | Format NERVA-VM v1 mit Kennung, Länge, CRC32, Postcard und Modellvalidierung. | Gastzustand, QEMU-Steuerung, Eingabestrom und Protokolle an der passenden Zeitgrenze getrennt sichern. |
| [LR-0074](https://github.com/SirGator/NERVA_Modell/blob/91c54cfbcd88d6eb1c68bd3432c0904b7059d8a0/research/examples/neural_scaling.rs) | E00 prüft Fortsetzung mit und ohne Relay-Gain. Der Versuch wechselt für die Serialisierung einer Kopie auf ein unterstütztes Backend und rekonstruiert die Variante beim Fortsetzen. | Konfiguration, externes Rezeptorfeld, Zeit, Belastung, Zufallszustand und Geburten gemeinsam mit der Laufzeit halten. Das Verfahren setzt das konkrete Backend voraus. |

Ein gleicher Endscore kann unterschiedliche Spikefolgen verdecken.
Für einen Vergleich aus demselben Startzustand Eingaben, Reihenfolge,
Ereignisberichte, Spikezeiten, Gewichte, Warteschlange und Fortsetzung
prüfen. Laufzeit und RAM bleiben separate technische Messungen.
Bytegleichheit nur für ein festgelegtes Format und denselben Build prüfen.

## Regressionsmatrix

| Referenz | Empfindlicher Teil des Aufbaus | Prüfung |
|---|---|---|
| Kern und M0 | Graph, lokale Regeln, Geräte, Reihenfolge und gleichzeitige Ankünfte | Unter anderem `architecture_boundaries`, `deterministic_replay`, `compute_regression`, `propagation`, `io_contract`, `nervous_system`, `m0_sequence` |
| LR-0072 | `research/examples/morphogenesis.rs` verändert Gewebe während des Betriebs. | Bestehende Geburtsprofile, IDs, laufende Ereignisse und Entwicklungsfenster beim Erweitern erhalten. |
| [LR-0073](https://github.com/SirGator/NERVA_Modell/blob/91c54cfbcd88d6eb1c68bd3432c0904b7059d8a0/research/examples/sensory_field.rs) | Vier Kohorten à 128 in einer Charge auf z = −3, −1, 1, 3. Fan-in 16, Zerfallslänge 20, Wachstum, optionales Relay, externe Projektion und 64-ms-Fenster. | `sensory_field/verify.sh` vergleicht 13 CSV-Dateien einschließlich Beobachter, Lernkontrollen und Doppelreiz mit dem aktiven Quellstand. |
| [LR-0074](https://github.com/SirGator/NERVA_Math/blob/ac4b7145dd964c83d463822b5ec967b61c7b1ae9/research/investigations/LR-0074.md) | Eigener Startgraph, `Simulation<PairStdp>`, externe Afferenten und 24-ms-Fenster. Die Motorkopie liegt bei 1.100 µs, der Bildreiz bei 2.500 µs. | Vollständiges Replay umfasst 4.068 Ausgaben, davon vier technische Prüfungen und 4.064 Auswertungen. Die 73.152 Entscheidungen teilen sich Seeds und Reize. |

### Befehle für die Referenzprüfung

Von einem Verzeichnis mit allen drei Repositories, vorhandenen
Abhängigkeiten und frischen Ausgabepfaden ausführen. Die beiden
Replays verwenden archivierte Reize und benötigen keine laufende VM.

```bash
(cd NERVA && cargo test --offline --locked)
(cd NERVA && cargo test --offline --locked --all-targets --all-features)
(cd NERVA_Math && bash check.sh)
(cd NERVA_Modell/research && bash sensory_field/verify.sh /tmp/nerva-active-73)
(cd NERVA_Modell/research && bash neural_scaling/verify.sh --full /tmp/nerva-active-74)
```

Der kurze Aufruf von `neural_scaling/verify.sh` prüft Tests und vorhandene
Artefakte. `--full` baut zusätzlich die historische LR-0073-Referenz aus
fixierten Git-Ständen und führt das LR-0074-Replay aus. Um Änderungen am
aktuellen LR-0073-Pfad zu entdecken, bleibt der direkte Aufruf von
`sensory_field/verify.sh` erforderlich. Diese Befehle definieren die Prüfung.
Ein Prüfergebnis braucht den tatsächlich geprüften Stand und seine Ausgabe.

## Reihenfolge der Migration

1. Beide alten Erzeugungswege als direkte Vergleichspfade behalten.
   Dieselben Konfigurationen zusätzlich über die Framework-Ebene aufbauen.
   Die vorhandene Laufzeit bleibt Eigentümerin der Ereigniswarteschlange.
2. Pro Konstruktion Startgraph, aktive Mechanismen, leere Zeitabschnitte,
   Fehlerrückgaben und Fortsetzung vergleichen. Geräte und Beobachtung
   über die vorhandenen Grenzen anbinden. Keine zusätzlichen Ereignisse,
   Zufallsziehungen oder automatisch eingeschalteten Regeln einführen.
3. Beide Forschungsprogramme über die neue Erzeugung wiederholen.
   Jede Abweichung zuerst auf Konfiguration, Chargen, Zeit und externen
   Zustand eingrenzen. Die fixierten Vergleichsdaten bleiben unverändert.
4. Erst nach dieser Prüfung weiche regionale Messungen vereinheitlichen.
   Für spätere `RegionalRelations` zuerst Bezugsmasse, Zeitpunkt, Einheit
   und Normalisierung festhalten. Beobachtende Beziehungen dürfen den
   Organismus nicht verändern. Einen steuernden Eingriff als getrennten
   Versuchsarm mit eigener Kontrolle ausweisen.

Die Prüfung schützt die reproduzierten Trajektorien im jeweiligen
Versuchsbereich. Sie liefert weder allgemeine Äquivalenz für alle
Konfigurationen noch einen Nachweis von Lernen, Aufmerksamkeit oder
biologischen Skalierungsgesetzen.
