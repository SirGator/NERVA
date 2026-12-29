# Welche lokalen Änderungen lernen die Kombination zweier Reize?

[Eine Zelle mit gesetzten Parametern](cell-interaction.md) trennt
vier Kombinationen zweier vorzeichenverschiedener Reize durch eine
Schwelle. Wir untersuchen die Erreichbarkeit durch Lernen. Es gibt
einen Zielwert für die Zelle selbst. Das ist beaufsichtigtes Lernen
mit lokal zugänglichen Größen. Die Entstehung der Zielvorgabe sowie
der zuführenden Synapsen bleibt außerhalb dieses Versuchs.

## Versuchsplan

Jede Folge beginnt in Ruhe. Der erste Strom beträgt 0,25 oder 1, der
zweite −1,25 oder −0,75. Die beiden gleichgeordneten Kombinationen
erhalten das Ziel +0,25, die übrigen −0,25. Die Zahlenwerte der
Stromeingänge enthalten keine Klassenkennzeichnung. Das Training
verwendet das kartesische Produkt der Faktoren 0,95 und 1,05 für
beide Zeitpunkte. Ein Update mittelt über 16 Folgen. 2.048 Updates
per `Sgd::step_gated` mit Lernrate 0,75 auf dem halben quadratischen
Fehler. m liegt in [0,1], b in [−3,3] und die drei Koeffizienten
der Aktualisierung in [−16,16]. Die Projektion nach jedem Schritt
grenzt den Suchbereich ein.

Startwerte m ∈ {0,3, 0,85}, b ∈ {−0,5, 0, 0,5} und unabhängig
r, a, c ∈ {−6, −2, 0, 2, 6}. Alle 750 Punkte werden ausgewertet.

* **Lokal** verwendet die Ableitung der letzten Zellantwort bei
  gegebenem vorherigem Zustand. Dafür genügen der aktuelle und der
  vorherige Zustand, der letzte Strom, die Parameter und der Zielfehler.
* **Beide Schritte** ergänzt die Ableitung durch den ersten
  Übergang mit den gleichen Parametern. Sie isoliert den Beitrag
  der zeitlichen Fehlerzuordnung.
* **Ohne m** und **ohne r** verwenden beide Schritte mit fest
  abgeschalteter jeweiliger Rückwirkung. Die [theoretische
  Grenze](https://github.com/SirGator/NERVA_Math/blob/0a234bc/docs/cell-update.md)
  schließt eine strikte Trennung dann aus. Die Abschaltung kann
  verschiedene Startpunkte zusammenfallen lassen. Die Nenner
  zählen weiterhin die Zuordnungen im gepaarten Vergleich.
* **Unverändert** wertet die Anfangseinstellungen ohne Lernen aus.

Primärer Endpunkt ist eine Lücke von mindestens 0,05 zwischen
kleinster gleichgeordneter und größter anderer Antwort bei 21 × 21
unabhängigen Variationen von 90 bis 110 % in Schritten von 1 %.
Wir berichten zusätzlich über Entscheidungen mit fester Schwelle
null. Auswertungen nach 64 und 512 Updates sind diagnostisch,
keine Auswahl von Zwischenständen. Die gesamte Prüfung umfasst auch
die vier beim Training benutzten Stärkepaare. Der separate Erfolg auf
den 437 übrigen Paaren kontrolliert die Übertragung. Die Startwerte
sind ein Raster. Ihre Quote ist keine Erfolgswahrscheinlichkeit für
beliebige Netze.
