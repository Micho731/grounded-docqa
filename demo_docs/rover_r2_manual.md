# Larkspur Rover R2 – Operator Manual

*Fictional demo document. Larkspur Fleetworks is an invented company used to test document Q&A.*

Manual revision 2.1, for firmware 2.1.x.

## 1. Overview

The Rover R2 is an autonomous mobile robot for moving totes and small pallets inside warehouses. It navigates with two 2-D lidars and a ceiling-facing camera, and follows routes defined in the Fleet Console.

## 2. Specifications

| Item | Value |
| --- | --- |
| Payload | 150 kg |
| Top speed | 1.8 m/s (limited to 1.2 m/s near people) |
| Battery | 48 V LiFePO4, 40 Ah |
| Runtime | 8 hours at typical load |
| Charging time (10 % to 90 %) | 90 minutes |
| Weight | 92 kg |
| Operating temperature | 0 °C to 40 °C |
| Ingress protection | IP54 |

## 3. Safety

- The emergency stop buttons are on both sides of the chassis. Pressing either one cuts power to the drive motors immediately.
- Safety fields: the robot slows down when an object is within 1.5 m and stops when an object is within 0.4 m.
- Never ride on the robot or exceed the 150 kg payload.
- Only trained operators may override a route or move the robot manually.

## 4. Charging

Dock the robot on a Larkspur ChargePad. The status ring turns blue while charging and green when the battery reaches 90 %. Do not charge below 0 °C.

## 5. Status ring colours

| Colour | Meaning |
| --- | --- |
| Green | Ready / idle |
| Blue | Charging |
| Yellow (blinking) | Obstacle detected, waiting |
| Red | Fault, see error code in the Fleet Console |
| White (pulsing) | Firmware update in progress |

## 6. Error codes

| Code | Meaning | Action |
| --- | --- | --- |
| E101 | Left lidar blocked or dirty | Clean the lidar window with a dry microfibre cloth |
| E204 | Battery temperature too high | Move the robot to a cooler area and let it rest 30 minutes |
| E305 | Wheel motor overcurrent | Check for debris around the wheels; reset with the side key |
| E410 | Localisation lost | Drive the robot manually to the nearest marker and press Relocate |
| E512 | Emergency stop pressed | Release the button by twisting it clockwise, then press Resume |

## 7. Maintenance

Clean both lidar windows weekly. Inspect the wheels and casters every month. Replace the drive wheels every 5,000 operating hours.
