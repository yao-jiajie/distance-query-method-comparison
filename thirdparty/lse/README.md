# Pinned native LSE source

This directory retains a byte-for-byte copy of the 70 include/source files from the already validated `scene_minimal_audit_v8` overlay in geometry-simplification-comparison. Its upstream is the local cgal_halfspace_project at commit `c09e1d605d945e5851900cc2a45fc26d12b4601a`. The source manifest records every file digest and the original overlay patch digest.

The native halfspace MIN/MAX DAG, biased Log-Sum-Exp formula, ordered child multiplicities and analytic gradient are retained. Method04 adds its own frozen-mesh occupancy adapter and benchmark wrapper. It does not use the upstream URDF FK or per-link smooth-min. These source files are unmodified; no additional license or publication permission is inferred.
