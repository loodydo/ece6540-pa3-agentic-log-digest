# Spacecraft Telemetry Dictionary (LD-SAT, rev C)

Each section is one channel. The MCP server splits this file on "## " headings, so one chunk = one channel.

## TCS_RAD1_T
Subsystem: Thermal control. Description: Radiator panel 1 temperature.
Engineering unit: degC. Nominal: -20 to 40 degC. Yellow limit: 45 degC. Red limit: 60 degC.
Encoding note: sensor firmware 2.x reports this channel in degF and tags the line unit=F. Convert with C = (F - 32) * 5/9 before comparing to limits.
Fault meaning: sustained red limit indicates loss of radiator view factor or heater stuck on.
Limits: unit=degC yellow_hi=45 red_hi=60 convert_from_F=true

## TCS_BAT_T
Subsystem: Thermal control. Description: Battery pack temperature.
Engineering unit: degC. Nominal: 5 to 30 degC. Yellow limit: 35 degC. Red limit: 45 degC. Low red limit: 0 degC.
Fault meaning: low red indicates battery heater failure; high red indicates overcharge or thermal runaway precursor.
Limits: unit=degC red_lo=0 yellow_hi=35 red_hi=45

## EPS_BUS_V
Subsystem: Electrical power. Description: Main 28 V bus voltage.
Engineering unit: V. Nominal: 26 to 30 V. Low red limit: 24 V. High red limit: 32 V.
Fault meaning: low bus voltage with high battery discharge current indicates load short or array loss.
Limits: unit=V red_lo=24 red_hi=32

## EPS_BAT_I
Subsystem: Electrical power. Description: Battery current, positive = discharge.
Engineering unit: A. Nominal: -6 to 4 A. Red limit: 8 A discharge.
Fault meaning: discharge above red limit in sunlight indicates solar array loss or a load short.
Limits: unit=A red_hi=8

## EPS_SA_I
Subsystem: Electrical power. Description: Solar array output current.
Engineering unit: A. Nominal in sunlight: 5 to 9 A. Eclipse: 0 A expected.
Fault meaning: 0 A in sunlight (ECL_FLAG=0) indicates array string failure or drive lock.
Limits: unit=A red_lo_sunlit=5

## PL_HTR3_I
Subsystem: Payload. Description: Payload heater 3 current.
Engineering unit: A. Nominal when commanded on: 0.8 to 1.2 A. Off: 0 A.
Fault meaning: 0 A while HTR3_CMD=ON indicates an open circuit in the heater or its harness.
Limits: unit=A red_lo_when_on=0.8

## ADCS_WHL2_RPM
Subsystem: Attitude control. Description: Reaction wheel 2 speed.
Engineering unit: rpm. Nominal: -4000 to 4000 rpm. Red limit: |speed| > 5500 rpm.
Fault meaning: speed at red limit indicates momentum saturation; desaturation is required.
Limits: unit=rpm red_abs=5500

## COM_TX_PWR
Subsystem: Communications. Description: S-band transmitter RF output power.
Engineering unit: dBm. Nominal: 30 to 34 dBm. Low red limit: 27 dBm.
Fault meaning: drop below low red with normal bus voltage indicates amplifier degradation.
Limits: unit=dBm red_lo=27

## OBC_CPU_LOAD
Subsystem: On-board computer. Description: Flight computer CPU load.
Engineering unit: percent. Nominal: 10 to 70 percent. Red limit: 95 percent.
Fault meaning: sustained red indicates a runaway task; watchdog reset follows after 30 s.
Limits: unit=percent red_hi=95

## GNC_ST_STATE
Subsystem: Guidance. Description: Star tracker state code.
Engineering unit: enum. 0 = TRACKING, 1 = ACQUIRING, 2 = LOST, 3 = BLINDED.
Fault meaning: state 3 (BLINDED) for more than 60 s indicates sun or moon in field of view.
Limits: unit=enum red_eq=3 yellow_eq=2
