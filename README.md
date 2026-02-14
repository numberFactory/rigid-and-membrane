# rigid and membrane
This contains code to simulate a flexible membrane at the same time as rigid colloids. It is very much a work in progress.

## Main files
rigid_and_membrame.py: working semi-implicit method where bending is treated implicitly. Simulates a few colloids rolling above the flexible membrane.
membrane_explicit.py: corresponding explicit method for the above simulation. Way slower, mostly for reference at this point, and should get combined into one file w/ the implicit method if it is kept around.

## Other stuff
Fixed_Membrane codes: I don't know, old brennan codes. Probably should be removed/rewritten.