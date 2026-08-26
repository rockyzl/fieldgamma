# Data provenance

FieldGamma uses two public data lanes with different purposes.

## 1. Sandia BALDR synthetic seed signatures

- Source: <https://github.com/sandialabs/BALDR-Study-07.04>
- Pinned commit: `886a1d97b9aeff5f1bc5374514d1f14b1ce58d53`
- Upstream license: BSD 3-Clause (`LICENSE.txt` in the source repository)
- Files used:
  - `U-235_th_FALCON_11MIN_fg_seeds.h5`
  - `U-235_th_FALCON_11MIN_bg_seeds.h5`
  - `U-235_th_FALCON_11MIN_ood_seeds.h5`
- Upstream description: the HDF files contain GADRAS 19.2.3 inject seed
  signatures for a Falcon 5000 detector response function. They are inputs for
  generating synthetic spectra; they are not raw field measurements.

The download script records the exact SHA-256 of every retrieved file. Generated
train, validation, and test spectra are synthetic and remain labeled as such.

PyRIID is installed from official commit
`8c365f774b1b166d232103bb071d32a2725ccda9` because the repository version used
for the study was not yet available as a matching PyPI release when this
protocol was frozen.

## 2. ANSI N42 compatibility fixtures

- NIST standard/examples: <https://www.nist.gov/pml/radiation-physics/ansiieee-n4242-2006-version>
- Sandia SpecUtils: <https://github.com/sandialabs/SpecUtils>
- Pinned SpecUtils commit: `b2b20fd5d5923996fc4c9d914c5480c420a410f2`
- Upstream SpecUtils license: LGPL-2.1

The N42 lane validates parsing, metadata preservation, and replay behavior. It
does not provide an independent measured test set for the classifier. Public
copy must not turn N42 compatibility into a claim of field performance.

## Explicit exclusions

- MAGIC Gamma Telescope data are not used; that dataset concerns astrophysical
  event classification rather than radionuclide gamma spectroscopy.
- No private, export-controlled, classified, employer-private, or access-
  restricted measurements are used.
- No hardware or in-field results are claimed.
