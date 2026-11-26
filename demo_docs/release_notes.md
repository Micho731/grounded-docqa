# Rover R2 Firmware Release Notes

*Fictional demo document. Larkspur Fleetworks is an invented company used to test document Q&A.*

## Firmware 2.3.0 (released 14 September 2026)

- New battery management: charging from 10 % to 90 % now takes 70 minutes instead of 90 minutes.
- Top speed near people reduced from 1.2 m/s to 1.0 m/s to comply with the updated site safety standard.
- New error code E615: "ChargePad contact fault". Action: clean the charging contacts and re-dock.
- Fixed: robots occasionally reported E410 after a firmware update.

Note: the Operator Manual revision 2.1 has not yet been updated for these changes. Where they differ, these release notes take precedence.

## Firmware 2.2.0 (released 2 May 2026)

- Added route priority levels (low, normal, urgent) in the Fleet Console.
- Fleet API: added the `/v2/robots/{id}/pause` endpoint.
- Battery runtime unchanged at 8 hours at typical load.

## Firmware 2.1.0 (released 10 January 2026)

- First release supporting the ceiling camera for localisation.
