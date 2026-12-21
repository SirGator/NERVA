# NERVA Framework 2.0 – Bestandsaufnahme

Diese Bestandsaufnahme ergänzt das [historische Architekturaudit](framework-audit.md)
und die [Roadmap des gemeinsamen Frameworks](framework-roadmap.md).
Sie erfasst Mechanismenfamilien und ihre Integrationsgrenzen im Arbeitsstand
auf Basis von NERVA `ef516f4`, NERVA Token `c64bcda` und NERVA Math
`e6cec61`. Der Arbeitsstand enthält außerdem lokale Änderungen am
Sensory-Token-Transfer und an der Größenplanung. Rust-Implementierungen,
numerische Prüfungen und Lean-Aussagen sind getrennte Evidenz.

## Mechanismenkatalog

| Funktion | Mechanismen und Quelle | Zustand und Parameter | Voraussetzungen und Auswirkungen |
| --- | --- | --- | --- |
| Graph und Konstruktion | `core::Network`, `framework::layered`, `TissuePlan`, `GraphBuilder`, regionale Relationen | Stabile IDs, geordnete Adjazenz, Positionen, Polarität, Rollen, Gewichte, Verzögerungen | Sensory und Token teilen Graphobjekte. Laufzeiten besitzen eigene Ausführungszustände. |
| Zellübergang | Ereignisbasierte biologische Dynamik in `core::{dynamics,intrinsic,modulation}`; `core::continuous` mit Aktivierung, Memory, Update-Gate, langsamem Zustand und Rauschen | Membran und Spuren oder kontinuierliche Aktivität und langsamer Zustand; Bias, Memory, Gates und Rauschparameter | Biologische Schwellen und Reset sind diskret. Kontinuierliche Varianten haben lokale Ableitungen bei unterstützter Aktivierung. |
| Kontakt und Aggregation | `core::{synapse,short_term}`, `runtime::propagation`, `EdgeTable`, Dense-Batches | Magnitude, Verzögerung, Kurzzeitplastizität beziehungsweise effektive Amplitude und Gate | Ereignisse erfassen Amplituden bei Emission. Iterative Schritte lesen die vorherige Aktivität synchron. |
| Routing und Selektion | Statisch, Soft, Sparse, adaptiv, Gate-Kanäle, Eingangsbudget in `runtime::iterative::routing`; Nerven und Roots für Geräte-I/O | Gate-Bias, Verstärkung, Schwelle, Top-k-Auswahl, Kanalzuordnung | Harte Auswahl ist stückweise definiert. BPTT über gewählte Pfade liefert keinen Gradienten für diskrete Auswahlwechsel. |
| Gedächtnis | Rekurrente Aktivität, langsamer Zellzustand, synaptische Spuren, Kurzzeitplastizität, Token-Key/Value-Fenster | Zellzustand, Lernspuren, Key/Value-Zeilen und Position; jeweils eigener Besitzer | KV-Fenster sind begrenzt und sitzungsgebunden. Assoziative, komprimierte, mehrskalige und eigenständige State-Space-Speicher fehlen als austauschbare Verträge. |
| Kontext und Informationsverarbeitung | Skalarprodukt-Attention mit kausalen Masken, RoPE, relativem Bias und diagonalen Projektionen; RMSNorm, LayerNorm und Residualmischung | Query, Key, Value, Position, Scale, Bias, Fenster, Mischgewicht | Tensorformen und Positionsbereich müssen passen. Selektion, Kompression, Rekonstruktion und Fusion bilden noch keine allgemeine Familie. |
| Lokales Lernen und Regulation | Pair-STDP, Oja, Homöostase, Neuromodulation, Wettbewerbs- und Kontaktregeln | Prä-/Postspuren, lokale Zielwerte, Modulation, Nutzungs- und Kontaktzustand | Regeln hängen von Ereignissen oder Schrittprotokollen ab. Oja und BPTT sind im Token-Pfad bereits gekoppelt. |
| Globale Optimierung | `training::{gradients,unrolling,reference,optimizer}`, SGD, AdamW, Replay, Sequenz-BPTT | Schrittprotokoll, Gradienten, Optimizer-Momente nach Identität, RNG-Position | Speicher wächst mit aufgezeichneten Schritten. Replay verlangt reproduzierbare Zustände und Zufallsströme. |
| Entwicklung | Lokale Bildung und Pruning in `development` und `system::growth`; gradientengetriebene Relais und Entfernungen in `training` | Evidenzfenster, Ressourcen, Identitätsgrenzen, `StructuralPlan` | Mutationen an Runtime-Grenzen. Lokale und globale Kriterien erzeugen unterschiedliche Pläne. |
| Phasen und Terminierung | `PhaseScheduler`; feste Tiefe, Konvergenz, Budget und Scorer in `HaltingController` | Phasenbeobachtung, Schritt- und Updatezähler, Hard Cap | Token braucht pro Inferenz einen endlichen Schrittdeckel. Ereignissimulation kann autonome Aktivität unter einer expliziten Zeitgrenze betreiben. |
| Ausführung und Persistenz | CPU, CUDA, Sparse-Graph, Dense-Batches, Tensoroperationen; Token-Archive, INT8-Zeilen und kompakte Synapsen | Backend-Puffer, Archivversion, Skalen, Parameter, ausgewählte Laufzeitdaten | Backend-Abdeckung und Rundung sind mechanismusspezifisch. Trainings-, Modell- und Sitzungszustand haben unterschiedliche Lebensdauer. |
| Messung und Theorie | Framework-Profile und Experimente, Token-`compare`, Lean `MetaModel`, `Termination`, `Stability`, `ModelSize`, `Pareto` | Seeds, Datenaufteilung, Budgets, Messdaten und Beweisvoraussetzungen | Vorhandene Referenzversuche decken einzelne Konfigurationen ab. Die Lean-Modelle sind keine durchgängige Verifikation des Rust-Pfads. |

## Fähigkeitsmatrix

| Ebene | Vorhandene Träger | Lücke für Framework 2.0 |
| --- | --- | --- |
| Zelle und Kontakt | Aktivierung, dynamische Gates, Spuren, Polarität, Verzögerung, Rauschen | Gemeinsamer Vertrag für Ein-/Ausgänge, Bindung und Lebensdauer des Zustands |
| Gruppe und Graph | Schichten, räumliche Regionen, Zyklus, Sparse- und Dense-Ausführung | Wiederverwendbare Mechanismeninstanzen über verschiedene Ebenen und validierte Ressourcenclaims |
| Sequenz und Kontext | Iterativer Backbone, KV-Fenster, kausale Attention, Readout-Mischung | Alternative Speicher und deklarative Verkettung, Fork/Join, Auswahl und rekurrenter Rückfluss |
| Trainingsbatch | Lokale Updates, BPTT, Phasen, Pruning, Neurogenese | Explizite Reihenfolge und Konfliktregel für mehrere Lernverfahren und Metaplastizität |
| Experiment | Feste Benchmarkmodi, Seeds, Validierung, Modellkosten und Lean-Pareto-Begriffe | Versionierte Architekturbeschreibung, automatische Generierung und kontrollierte Ablationsplanung |

## Kompatibilitätsmatrix

**Direkt** bezeichnet eine vorhandene Verbindung. **Adapter** bedeutet,
dass Daten oder Zeitgrenzen explizit übersetzt werden. **Offen**
bezeichnet eine fehlende allgemeine Schnittstelle oder Prüfung.

| Kombination | Stand | Grenze |
| --- | --- | --- |
| Sensory ↔ Token über Graph | Adapter | Stabile IDs und kompatible Kontaktmetadaten. Gewicht und Topologie werden an einer definierten Grenze übertragen. Iterative Gate-Kanäle haben keine Aktion im Ereignisgraphen. |
| Biologische Ereignisse + STDP/Homöostase | Direkt | Ereigniszeiten und Lerntraces gehören zur Sensory-Sitzung. |
| Kontinuierliche Iteration + BPTT/AdamW | Direkt | Tape oder Replay, kompatible Zellableitung und stabiler Parametersatz pro Übergang. |
| Lokale Regel + globales Lernen | Direkt für Oja/BPTT und über Sensory-Token-Übergabe | Konflikte und Update-Reihenfolge sind heute pfadspezifisch. |
| Harte Gates/Pruning + Gradienten | Adapter | Diskrete Entscheidungen werden außerhalb der Ableitung getroffen. Feste Pfade können differenziert werden. |
| Backbone + Attention/RoPE/Norm | Direkt im Token-Pfad | Fest verdrahtete Sequenzlogik. Typisierte Ports und frei verschachtelte Komposition sind offen. |
| Sequenzzustand + eingefrorene Inferenz | Direkt im Token-Pfad | Reset und begrenzte Iteration vorhanden. Der allgemeine Planer muss schreibende Mechanismen und autonome Aktivität für Token-Inferenz ausschließen. |
| CPU ↔ CUDA | Direkt für ausgewählte Zell-, Norm- und Attention-Pfade | Tensor- und Graphpfade haben unterschiedliche Abdeckung. Äquivalenz muss pro Mechanismus getestet werden. |
| Rust-Komposition ↔ Lean | Offen | Gemeinsame Begriffe vorhanden. Zuordnung eines konkreten validierten Plans zu Beweisobjekten fehlt. |

## Konsequenzen für die ersten Verträge

Ein Vertrag muss Form und Domäne der Ports, Instanzidentität, Zustandsscope,
Parameterzugriffe, Ausführungsmodus und Anforderungen an Ressourcen
ausdrücklich beschreiben. Schritt-, Sequenz-, Sitzungs- und Trainingszustand
dürfen nicht implizit ineinander übergehen. Die Registrierung bindet eine
Mechanismenkennung an diese Eigenschaften und an eine vorhandene
Implementierung. Die Grammatik definiert Reihenfolge und erlaubte
Rückkanten. Der Planer muss kompatible Typen und Formen, Zustandsisolation,
Schreibkonflikte und endliche Wiederholung vor der Ausführung prüfen.
