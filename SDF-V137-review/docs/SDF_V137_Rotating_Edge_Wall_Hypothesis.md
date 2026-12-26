# Rotating Edge-Adjacent Wall: Candidate Valve Hypothesis

## Status

This document records a proposed physical interpretation for investigation.
It is a hypothesis, not a result established by the current simulation or
the project reference documents.

## Hypothesis

A wall region adjacent to an edge carrying the angular deficit
`delta_0 = 2*pi - 5*acos(1/3)` may have localized curvature and may respond
differently from other wall regions during rotational phases. Such a region
is proposed as a candidate location for phase-dependent valve formation.

The proposed flexoelectric or Schwinger-related instability is not quantified
in the current model. No critical field, local curvature field, phase window,
or constitutive relation has yet been specified.

## Current model boundary

- The cycle simulator currently treats `closure_ratio` as an independent,
  constant input.
- The NCO peristaltic amplitude `epsilon_p` is not currently mapped to
  `closure_ratio`, conductance, or drive.
- The valve node contains phenomenological flexoelectric impedance logic,
  but the project does not establish a rotating-edge instability law.
- A Schwinger-instability claim requires a defined electric-field quantity
  and a threshold/model; these are not supplied by the current code or
  specifications.

## Requirements before implementing a phase-dependent valve

Specify and document:

1. The state variable and units for local wall curvature or strain gradient.
2. The electric-field variable and the intended instability criterion.
3. The phase interval or rule that identifies the candidate edge-adjacent wall.
4. A constitutive mapping from those inputs to valve aperture or `closure_ratio`.
5. A zero-coupling limit that reproduces the existing simulator behavior.
6. Unit and regression tests for both the zero-coupling and active-coupling cases.

Until these are specified, the candidate-wall mechanism should remain
documented as a hypothesis and should not silently alter the existing
phase-to-drive or closure behavior.
